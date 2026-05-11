# torch.special 业务逻辑梳理 —— erf 算子

> 来源：PyTorch 2.11 `torch.special` 官方文档
> 对照赛题：[[江山初赛-erf算子]]（CANN 算子挑战赛 江山赛区 初赛）
> 芯片类型：**Ascend 910B** | 目标算子：`torch.special.erf`

---

## 一、`torch.special` 模块概述

`torch.special` 模块仿照 SciPy 的 `scipy.special` 设计，提供一组**特殊函数**的 Tensor 化实现。PyTorch 2.11 共包含 **约 55 个函数**，涵盖以下类别：

### 1.1 函数分类全景

| 类别 | 函数 | 与 erf 的关系 |
|------|------|---------------|
| **误差函数族** | `erf`, `erfc`, `erfcx`, `erfinv` | ⭐ 本题核心 |
| **正态分布相关** | `ndtr`, `ndtri`, `log_ndtr` | 通过 erf 间接关联 |
| **贝塞尔函数** | `bessel_j0/j1`, `bessel_y0/y1`, `modified_bessel_i0/i1/k0/k1`, `scaled_modified_bessel_k0/k1`, `spherical_bessel_j0`, `i0/i0e`, `i1/i1e` | 无直接关系 |
| **Gamma 函数族** | `digamma`, `polygamma`, `gammaln`, `gammainc`, `gammaincc`, `multigammaln`, `psi` | 无直接关系 |
| **正交多项式** | `chebyshev_polynomial_t/u/v/w`, `shifted_chebyshev_polynomial_t/u/v/w`, `hermite_polynomial_h/he`, `laguerre_polynomial_l`, `legendre_polynomial_p` | 无直接关系 |
| **指数/对数工具** | `exp2`, `expm1`, `expit`, `log1p`, `logit`, `xlogy`, `xlog1py` | 辅助计算 |
| **激活/归一化** | `softmax`, `log_softmax`, `logsumexp`, `entr`, `sinc` | 无直接关系 |
| **其他** | `airy_ai`, `round`, `zeta` | 无直接关系 |

---

## 二、erf 误差函数族 —— 核心业务逻辑

### 2.1 `torch.special.erf` ⭐ 赛题目标算子

#### 函数签名

```python
torch.special.erf(input, *, out=None) → Tensor
```

#### 数学定义

$$\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2} dt$$

#### 参数

| 参数 | 类型 | 说明 |
|------|------|------|
| `input` | `Tensor` | 输入张量，任意维度 |
| `out` | `Tensor, optional` | 输出张量（原地操作） |

#### 返回值

- **类型**：与输入相同
- **形状**：与输入完全一致
- **值域**：$(-1, 1)$

#### 关键数学性质

| 性质 | 公式 | 实现意义 |
|------|------|----------|
| **奇函数** | $\operatorname{erf}(-x) = -\operatorname{erf}(x)$ | 只需计算 $x \ge 0$ 部分 |
| **零点** | $\operatorname{erf}(0) = 0$ | 特殊值快速路径 |
| **无穷极限** | $\operatorname{erf}(+\infty) = 1$, $\operatorname{erf}(-\infty) = -1$ | 大值截断依据 |
| **小值近似** | $\operatorname{erf}(x) \approx \frac{2}{\sqrt{\pi}}x$（$x \to 0$） | 零值附近精度保障 |
| **导数** | $\frac{d}{dx}\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}}e^{-x^2}$ | 反向传播/梯度 |

#### PyTorch 官方示例

```python
>>> torch.special.erf(torch.tensor([0, -1., 10.]))
tensor([ 0.0000, -0.8427,  1.0000])
```

#### 赛题对齐分析

| 赛题要求 | `torch.special.erf` 行为 | 对齐状态 |
|----------|--------------------------|----------|
| `dtype=float32` | 支持 float16/float32/float64 | ✅ 赛题仅需 float32 |
| 任意维度 | 逐元素操作，shape 透传 | ✅ |
| 输出 shape == 输入 shape | 完全一致 | ✅ |
| 值域 $[-1, 1]$ | 严格 $(-1, 1)$ | ✅ |
| 非 32B 对齐 | PyTorch 自动处理（CPU/GPU） | ⚠️ NPU 需手动处理尾块 |
| 精度 < $10^{-4}$ | float32 下通常 < $10^{-6}$ | ✅ 远低于要求 |

---

### 2.2 `torch.special.erfc` —— 互补误差函数

```python
torch.special.erfc(input, *, out=None) → Tensor
```

$$\operatorname{erfc}(x) = 1 - \operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_x^{\infty} e^{-t^2} dt$$

**与 erf 的关系：** $\operatorname{erf}(x) = 1 - \operatorname{erfc}(x)$

**实现启示：** 对于大值 $x$，erf 趋近于 1，直接用 $1 - \operatorname{erf}(x)$ 会产生**相消误差**。erfc 是独立实现的，提供了更好的大值数值稳定性。**但在本题中只需实现 erf，不需要直接实现 erfc。**

```python
>>> torch.special.erfc(torch.tensor([0, -1., 10.]))
tensor([ 1.0000, 1.8427,  0.0000])
```

---

### 2.3 `torch.special.erfcx` —— 缩放互补误差函数

```python
torch.special.erfcx(input, *, out=None) → Tensor
```

$$\operatorname{erfcx}(x) = e^{x^2} \cdot \operatorname{erfc}(x)$$

**设计目的：** 对于大值 $x$，erfc 会下溢为 0；而 $e^{x^2}$ 会溢出。但二者乘积 $\operatorname{erfcx}(x)$ 在 $x \to \infty$ 时趋于 $\frac{1}{\sqrt{\pi} x}$，数值稳定。

**实现启示：** 这是一个数值稳定性设计案例——通过缩放消除上下溢。本题的 erf 实现不需要此函数，但其数值稳定性思路值得借鉴。

```python
>>> torch.special.erfcx(torch.tensor([0, -1., 10.]))
tensor([ 1.0000, 5.0090, 0.0561])
```

---

### 2.4 `torch.special.erfinv` —— 逆误差函数

```python
torch.special.erfinv(input, *, out=None) → Tensor
```

定义域：$(-1, 1)$

$$\operatorname{erfinv}(\operatorname{erf}(x)) = x$$

**与 erf 的关系：** erf 的正向计算完成后，erfinv 是反函数。本题**不要求实现 erfinv**，但理解它有助于精度验证：对任意 $x$，$\operatorname{erfinv}(\operatorname{erf}(x)) \approx x$ 是精度自检手段。

```python
>>> torch.special.erfinv(torch.tensor([0, 0.5, -1.]))
tensor([ 0.0000,  0.4769,    -inf])
```

---

## 三、erf 与正态分布函数的关系

### 3.1 `torch.special.ndtr` —— 标准正态 CDF

```python
torch.special.ndtr(input, *, out=None) → Tensor
```

$$\Phi(x) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^x e^{-\frac{t^2}{2}} dt$$

**与 erf 的关系（核心恒等式）：**

$$\Phi(x) = \frac{1}{2}\left[1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]$$

即标准正态累积分布函数可以通过 erf 表达。这意味着：

- 实现 erf 后，**自动获得 ndtr 的计算能力**
- 验证 erf 精度时，可与 `scipy.stats.norm.cdf` 间接对比

```python
>>> torch.special.ndtr(torch.tensor([-3., -2, -1, 0, 1, 2, 3]))
tensor([0.0013, 0.0228, 0.1587, 0.5000, 0.8413, 0.9772, 0.9987])
```

### 3.2 `torch.special.ndtri` —— 标准正态分位数函数

```python
torch.special.ndtri(input, *, out=None) → Tensor
```

$$\operatorname{ndtri}(p) = \sqrt{2} \cdot \operatorname{erfinv}(2p - 1)$$

其中 $\operatorname{ndtri}(0.5) = 0$，$\operatorname{ndtri}(0) = -\infty$，$\operatorname{ndtri}(1) = +\infty$

**与 erf 的关系：** 依赖 erfinv，是 erf 的"孙子函数"。本题不要求实现。

```python
>>> torch.special.ndtri(torch.tensor([0, 0.25, 0.5, 0.75, 1]))
tensor([   -inf, -0.6745,  0.0000,  0.6745,     inf])
```

### 3.3 `torch.special.log_ndtr` —— 对数正态 CDF

```python
torch.special.log_ndtr(input, *, out=None) → Tensor
```

$$\operatorname{log\_ndtr}(x) = \log(\Phi(x))$$

**设计目的：** 当 $x$ 很小（如 -30）时，$\Phi(x)$ 下溢为 0；但 $\log(\Phi(x))$ 仍然有意义的负值。这是数值稳定性的又一案例。

```python
>>> torch.special.log_ndtr(torch.tensor([-3., -2, -1, 0, 1, 2, 3]))
tensor([-6.6077, -3.7832, -1.8410, -0.6931, -0.1728, -0.0230, -0.0014])
```

---

## 四、业务逻辑总结

### 4.1 erf 算子函数依赖图

```
                    ┌──────────────────────┐
                    │   torch.special.erf  │  ⭐ 本题目标
                    │  erf(x) = 2/√π ∫e^{-t²}dt │
                    └──────────┬───────────┘
                               │
            ┌──────────────────┼──────────────────┐
            │                  │                  │
            ▼                  ▼                  ▼
    ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
    │    erfc      │   │    erfcx     │   │   erfinv     │
    │  1 - erf(x)  │   │ e^{x²}erfc(x)│   │  erf⁻¹(x)    │
    └──────────────┘   └──────────────┘   └──────┬───────┘
                                                  │
                                                  ▼
                                          ┌──────────────┐
                                          │    ndtri     │
                                          │ √2·erfinv(2p-1)│
                                          └──────────────┘

              ┌─────────────────────────────────────┐
              │            ndtr  (Φ(x))              │
              │  = 1/2 [1 + erf(x/√2)]              │
              │            log_ndtr                  │
              │  = log(Φ(x))                         │
              └─────────────────────────────────────┘
```

### 4.2 赛题对齐矩阵

| 维度 | 赛题要求 | torch.special.erf | 实现建议 |
|------|----------|-------------------|----------|
| **数学定义** | $\frac{2}{\sqrt{\pi}}\int_0^x e^{-t^2}dt$ | 相同 | 一致 |
| **计算方式** | 有理多项式逼近 $x \cdot P(x^2)/Q(x^2)$ | 未公开实现细节 | 遵循赛题预置系数 |
| **输入截断** | $[-3.92, 3.92]$ | 无显式截断（内部处理） | 必须 clamp |
| **数据类型** | float32 | float16/32/64 | 只需 float32 |
| **值域** | $[-1, 1]$ | $(-1, 1)$ | 一致 |
| **奇函数优化** | 隐含支持 | 数学保证 | 可利用：$erf(-x)=-erf(x)$ |
| **精度** | rel/abs < $10^{-4}$ | float32 约 $10^{-6}$ | 有理多项式满足 |
| **非对齐** | 兼容非 32B 对齐 | 自动处理 | NPU 需手动 mask |
| **多维支持** | 任意维度 | 逐元素，任意维度 | 逐元素计算 |
| **反向传播** | 不要求 | 已实现 | 赛题不考核 |

### 4.3 实现路线图（基于 torch.special 业务逻辑）

```
输入 Tensor x (float32, 任意 shape)
  │
  ├── Step 0: 保存符号 sign = sign(x), x = |x|
  │
  ├── Step 1: Clamp x 到 [0, 3.92]
  │     └── x = min(x, 3.92f)
  │
  ├── Step 2: 计算 t = x²
  │
  ├── Step 3: Horner 求 P(t) = a₀ + t(a₁ + t(a₂ + t(a₃ + t(a₄ + t·a₅))))
  │     └── 系数见赛题 3.4 节
  │
  ├── Step 4: Horner 求 Q(t) = b₀ + t(b₁ + t(b₂ + t(b₃ + t(b₄ + t·b₅))))
  │     └── 系数见赛题 3.4 节
  │
  ├── Step 5: y = x * P(t) / Q(t)
  │
  ├── Step 6: 恢复符号 y = sign * y
  │
  └── Step 7: 向量化 + 非对齐尾块处理
        └── 主循环: Vector Add/Mul, 重复 repeatTimes
        └── 尾块: 用 mask 或标量处理
```

---

## 五、其他 torch.special 函数的业务关联

### 5.1 辅助计算函数（可用于 erf 实现）

| 函数 | 作用 | 在 erf 中的用途 |
|------|------|-----------------|
| `torch.special.exp2` | $2^x$ | - |
| `torch.special.expm1` | $e^x - 1$（小值精确） | - |
| `torch.special.expit` | $\frac{1}{1+e^{-x}}$（sigmoid） | - |
| `torch.special.log1p` | $\log(1+x)$（小值精确） | - |

> **注：** 本题的 erf 实现主要依赖 Basic API 中的 `Mul`, `Adds`, `Div` 等向量计算接口，不直接调用 torch.special 中的其他函数。上述仅列出可能的辅助关系。

### 5.2 无直接关联的函数

贝塞尔函数族（`bessel_*`, `modified_bessel_*`, `i0/i1`, `spherical_bessel_j0`）、正交多项式族、Gamma 函数族、`airy_ai`, `zeta`, `sinc`, `entr` 等与 erf 算子无业务关联，不展开分析。

---

## 六、关键差异：PyTorch 官方 vs. 赛题逼近公式

| 维度 | PyTorch `torch.special.erf` | 赛题 CANN 预置公式 |
|------|----------------------------|---------------------|
| **实现方式** | 不公开（涉及多段分段逼近） | 单一有理多项式 $x \cdot P(x^2)/Q(x^2)$ |
| **截断值** | 未公开 | 硬截断 $\pm 3.92$ |
| **值域覆盖** | 全浮点范围自动处理 | $[-3.92, 3.92]$ 内精确，外推到 $\pm 1$ |
| **多项式阶数** | 未知 | 5/5 阶有理式 |
| **系数来源** | 内部实现 | 赛题公开的 12 个系数 |
| **精度保障** | 内置测试 | 需自行验证 $10^{-4}$ |

**赛题策略：**
1. 使用赛题预置的 5/5 阶有理多项式 + Horner 求值
2. 利用奇函数性质 $\operatorname{erf}(-x) = -\operatorname{erf}(x)$ 简化计算
3. 合理选择截断值 3.92（$\operatorname{erf}(3.92) \approx 0.999994$）
4. 向量化 + 非对齐尾块 mask 处理

---

## 附录 A：torch.special 完整函数列表

| # | 函数名 | 签名 | 类别 |
|---|--------|------|------|
| 1 | `airy_ai` | `(input, *, out=None)` | Airy |
| 2 | `bessel_j0` | `(input, *, out=None)` | Bessel |
| 3 | `bessel_j1` | `(input, *, out=None)` | Bessel |
| 4 | `bessel_y0` | `(input, *, out=None)` | Bessel |
| 5 | `bessel_y1` | `(input, *, out=None)` | Bessel |
| 6 | `chebyshev_polynomial_t` | `(input, n, *, out=None)` | 多项式 |
| 7 | `chebyshev_polynomial_u` | `(input, n, *, out=None)` | 多项式 |
| 8 | `chebyshev_polynomial_v` | `(input, n, *, out=None)` | 多项式 |
| 9 | `chebyshev_polynomial_w` | `(input, n, *, out=None)` | 多项式 |
| 10 | `digamma` | `(input, *, out=None)` | Gamma |
| 11 | `entr` | `(input, *, out=None)` | 信息论 |
| 12 | **`erf`** | `(input, *, out=None)` | **⭐ 误差函数** |
| 13 | **`erfc`** | `(input, *, out=None)` | **互补误差** |
| 14 | **`erfcx`** | `(input, *, out=None)` | **缩放互补误差** |
| 15 | **`erfinv`** | `(input, *, out=None)` | **逆误差函数** |
| 16 | `exp2` | `(input, *, out=None)` | 指数 |
| 17 | `expit` | `(input, *, out=None)` | 指数(sigmoid) |
| 18 | `expm1` | `(input, *, out=None)` | 指数 |
| 19 | `gammainc` | `(input, other, *, out=None)` | Gamma |
| 20 | `gammaincc` | `(input, other, *, out=None)` | Gamma |
| 21 | `gammaln` | `(input, *, out=None)` | Gamma |
| 22 | `hermite_polynomial_h` | `(input, n, *, out=None)` | 多项式 |
| 23 | `hermite_polynomial_he` | `(input, n, *, out=None)` | 多项式 |
| 24 | `i0` | `(input, *, out=None)` | Bessel |
| 25 | `i0e` | `(input, *, out=None)` | Bessel |
| 26 | `i1` | `(input, *, out=None)` | Bessel |
| 27 | `i1e` | `(input, *, out=None)` | Bessel |
| 28 | `laguerre_polynomial_l` | `(input, n, *, out=None)` | 多项式 |
| 29 | `legendre_polynomial_p` | `(input, n, *, out=None)` | 多项式 |
| 30 | `log1p` | `(input, *, out=None)` | 辅助 |
| 31 | `log_ndtr` | `(input, *, out=None)` | 正态分布 |
| 32 | `log_softmax` | `(input, dim, *, dtype=None)` | 激活 |
| 33 | `logit` | `(input, eps=None, *, out=None)` | 辅助 |
| 34 | `logsumexp` | `(input, dim, keepdim=False, *, out=None)` | 激活 |
| 35 | `modified_bessel_i0` | `(input, *, out=None)` | Bessel |
| 36 | `modified_bessel_i1` | `(input, *, out=None)` | Bessel |
| 37 | `modified_bessel_k0` | `(input, *, out=None)` | Bessel |
| 38 | `modified_bessel_k1` | `(input, *, out=None)` | Bessel |
| 39 | `multigammaln` | `(input, p, *, out=None)` | Gamma |
| 40 | `ndtr` | `(input, *, out=None)` | 正态分布 |
| 41 | `ndtri` | `(input, *, out=None)` | 正态分布 |
| 42 | `polygamma` | `(n, input, *, out=None)` | Gamma |
| 43 | `psi` | `(input, *, out=None)` | Gamma(别名) |
| 44 | `round` | `(input, *, out=None)` | 辅助(别名) |
| 45 | `scaled_modified_bessel_k0` | `(input, *, out=None)` | Bessel |
| 46 | `scaled_modified_bessel_k1` | `(input, *, out=None)` | Bessel |
| 47 | `shifted_chebyshev_polynomial_t` | `(input, n, *, out=None)` | 多项式 |
| 48 | `shifted_chebyshev_polynomial_u` | `(input, n, *, out=None)` | 多项式 |
| 49 | `shifted_chebyshev_polynomial_v` | `(input, n, *, out=None)` | 多项式 |
| 50 | `shifted_chebyshev_polynomial_w` | `(input, n, *, out=None)` | 多项式 |
| 51 | `sinc` | `(input, *, out=None)` | 信号处理 |
| 52 | `softmax` | `(input, dim, *, dtype=None)` | 激活 |
| 53 | `spherical_bessel_j0` | `(input, *, out=None)` | Bessel |
| 54 | `xlog1py` | `(input, other, *, out=None)` | 辅助 |
| 55 | `xlogy` | `(input, other, *, out=None)` | 辅助 |
| 56 | `zeta` | `(input, other, *, out=None)` | 特殊函数 |

> 来源: PyTorch 2.11 官方文档 `torch.special`，更新时间 2025-06-18

---

## 附录 B：erf 函数族数值关系速查

| 关系 | 公式 |
|------|------|
| erf → erfc | $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$ |
| erfc → erfcx | $\operatorname{erfcx}(x) = e^{x^2} \cdot \operatorname{erfc}(x)$ |
| erf → ndtr | $\Phi(x) = \frac{1}{2}[1 + \operatorname{erf}(x/\sqrt{2})]$ |
| erfinv → ndtri | $\operatorname{ndtri}(p) = \sqrt{2} \cdot \operatorname{erfinv}(2p - 1)$ |
| ndtr → log_ndtr | $\operatorname{log\_ndtr}(x) = \log(\Phi(x))$ |
| 奇函数 | $\operatorname{erf}(-x) = -\operatorname{erf}(x)$ |

---

> **相关笔记：** [[江山初赛-erf算子]] · [[erf算子-算法知识需求分析]] · [[Ascend C算子开发指南-核心速查]]
