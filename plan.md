# erf 算子实现计划

## 1. 计划目标

基于 `docs` 下的 4 份材料与当前工程模板，在 `cann_ws` 中完成一个面向 `ascend910b` 的 Ascend C 自定义 `Erf` 算子，实现目标如下：

- 对齐赛题定义：`y = erf(x)`。
- 输入输出均为 `float32`、`ND`、任意 shape。
- 支持非 32 字节对齐场景与任意长度尾块。
- 精度目标：`absolute error < 1e-4` 且 `relative error < 1e-4`。
- 充分利用 Vector 路径，优先保证正确性，再做性能优化。

> 说明：虽然背景文档提到“多种数据类型”，但赛题文档和当前模板都收敛到 `float32`，因此首版实现范围固定为 `float32`，其余类型只作为后续扩展项。

---

## 2. 4 份文档给出的关键结论

### 2.1 赛题文档：需求边界

来自 `docs/江山初赛-erf算子.md` 的硬约束：

- 参考行为对齐 `torch.special.erf`。
- 数学实现采用赛题给定的有理多项式近似：`x * P(x^2) / Q(x^2)`。
- 输入需先截断到 `[-3.92, 3.92]`。
- 误差要求为双万分之一。
- 测试必须覆盖非对齐长度与多维输入。

### 2.2 torch.special 文档：业务逻辑对齐

来自 `docs/torch.special业务逻辑梳理-erf算子.md` 的实现路线：

- 本质上是逐元素 unary op，没有跨元素依赖。
- 可利用奇函数性质 `erf(-x) = -erf(x)` 简化思路。
- 推荐实现顺序：`clamp -> square -> Horner(P) -> Horner(Q) -> div -> mul`。
- 对 NPU 实现的关键补充是向量化和尾块处理，而不是业务逻辑本身。

### 2.3 算法文档：数值稳定与测试方法

来自 `docs/erf算子-算法知识需求分析.md` 的关键点：

- Horner 求值优先，原因是乘法次数少、寄存器/中间量更稳定。
- 大输入值不直接做积分或指数计算，采用截断 + 逼近规避溢出。
- 精度验证要同时看绝对误差和相对误差。
- 测试样本需覆盖零附近、主要变化区间、饱和区间、非对齐形状。

### 2.4 Ascend C 指南：工程落地方式

来自 `docs/Ascend C算子开发指南-核心速查.md` 的工程约束：

- 这是标准 Vector-only unary 算子，主路径应采用 `GM -> UB -> Vector -> UB -> GM`。
- Host 侧需要提供 Tiling、`blockDim`、workspace 信息。
- Kernel 侧优先采用 `TPipe + TQue + TBuf` 的 SIMD 模式。
- 性能优化顺序应为：先正确分块，再双缓冲，再考虑更细的 TilingKey/小 shape 分支。

---

## 3. 当前模板现状评估

当前工程已具备基础骨架：

- `cann_ws/op_host/erf.cpp`
  - 已完成 `OpDef` 注册。
  - 已限定 `float32` / `ND`。
  - 已有基础 `TilingFunc`，能根据 UB 大小给出 `tile_length`。
- `cann_ws/op_kernel/erf.cpp`
  - 已有多核分片、队列、双缓冲骨架。
  - 已实现 `clamp + square + P/Q Horner + div + mul` 主体流程。
- `cann_ws/op_kernel/erf_tiling.h`
  - 当前仅有 `total_length` 与 `tile_length` 两个字段。
- `cann_ws/op_kernel/tiling_key_erf.h`
  - 当前只保留 `float32` 模板选择骨架。

因此，这次工作不建议推倒重写，而应采取“补齐、收紧、验证、调优”的策略。

---

## 4. 实施范围与非目标

### 4.1 本次实施范围

- 完成 `Erf` 单算子的 Host + Kernel 版本。
- 完成尾块/非对齐场景处理。
- 完成功能、精度、基础性能验证。
- 输出可构建、可测试、可复现的版本说明。

### 4.2 本次非目标

- 不扩展 `float16`、`float64`、`int32` 等额外类型。
- 不做反向传播或训练图适配。
- 不做多段分段逼近替换，先严格遵循赛题给定系数。
- 不提前做过度优化，例如复杂 `TilingKey` 分支、寄存器级特化、多版本 kernel。

---

## 5. 分阶段实现计划

### 阶段 0：需求冻结与基线确认

目标：确认实现范围和验收口径，避免后续返工。

具体动作：

- 固定首版能力：`float32 + ND + unary + forward only`。
- 明确参考真值：以 `torch.special.erf` 输出作为对比基准。
- 明确误差口径：按元素统计 `abs err` 和 `rel err`，两者都要过线。
- 明确尾块定义：任意不是 32B 整倍数的元素数都算必须覆盖。

交付结果：

- 一份统一的实现边界说明。
- 一份测试维度清单，供开发与验收共用。

### 阶段 1：Host 侧 Tiling 方案收紧

对应文件：`cann_ws/op_host/erf.cpp`、`cann_ws/op_kernel/erf_tiling.h`

目标：让 Host 侧输出的 Tiling 参数更稳定，覆盖小 shape、空 shape、尾块和多核切分场景。

具体动作：

- 保留当前“按 UB 预算推导 `tile_length`”的大方向。
- 检查 `tile_length` 的对齐策略是否适用于 `float32` 的向量吞吐。
- 增补必要的 Tiling 字段，候选包括：
  - `block_length`
  - `loop_count`
  - `tail_length`
  - `aligned_tile_length`
- 确认 `blockDim` 取值策略：优先使用 AIV core 数，但要避免在小 shape 场景启动过多 core。
- 明确 `length_x == 0`、`length_x < blockDim`、`tile_length == 0` 等边界分支。
- 若后续性能分析显示小/大 shape 路径差异明显，再考虑增加 `TilingKey`。

验收标准：

- Host 侧对任意合法 shape 都能生成稳定 Tiling。
- 不出现 0 tile、越界分块或空核非法访问。

### 阶段 2：Kernel 主计算路径定型

对应文件：`cann_ws/op_kernel/erf.cpp`

目标：将 Kernel 主路径收敛为“稳定、可读、可验证”的标准 Vector unary 实现。

具体动作：

- 保留当前 `TPipe + TQue + TBuf` 框架，避免大改结构。
- 明确计算顺序：
  - 读入 `x`
  - `clamp` 到 `[-3.92, 3.92]`
  - 计算 `t = x * x`
  - Horner 求 `P(t)`
  - Horner 求 `Q(t)`
  - 计算 `P / Q`
  - 输出 `x * P / Q`
- 评估是否改为“`abs + sign` 恢复”的实现风格：
  - 若现有直接对带符号 `x` 计算更简单且误差满足要求，则保持现状。
  - 若 `abs + sign` 更利于表达清晰和调试，则切换到该写法。
- 检查中间 buffer 数量是否足够，尽量避免重复申请额外临时张量。
- 检查 `Div` 的吞吐与精度是否满足要求，必要时保持分子/分母求值后再统一相除。

验收标准：

- 主路径逻辑与赛题给定公式完全一致。
- 代码中每一步都能映射回文档中的数学定义。

### 阶段 3：非对齐尾块与边界场景补齐

对应文件：`cann_ws/op_kernel/erf.cpp`、必要时 `cann_ws/op_host/erf.cpp`

目标：确保“任意长度都正确”，尤其是非 32B 对齐和小 tile 场景。

具体动作：

- 检查 `DataCopy` 与向量 API 在 `count < tile_length` 时的行为是否安全。
- 若当前 Basic API 已天然支持 `count` 控制，则保持简单实现。
- 若尾块在某些指令上仍需要掩码保护，则补充 mask/分支处理。
- 重点覆盖以下长度：
  - `1, 2, 3, 7, 8, 15, 31, 32, 33, 63, 64, 65`
  - 大于单 tile 的非整倍数长度，如 `127, 129, 1025`
- 检查多核切分后每个 block 的最后一 tile 是否都正确。

验收标准：

- 任意长度输入不越界、不丢数据、不重复写。
- 非对齐用例精度与对齐用例一致通过。

### 阶段 4：功能与精度验证

目标：建立系统化验证闭环，避免只靠少量样例判断正确性。

建议验证维度：

- 形状覆盖：
  - 1D：`[1]`、`[3]`、`[31]`、`[33]`、`[1025]`
  - 2D：`[2, 17]`、`[4, 33]`
  - 3D/4D：`[2, 3, 5]`、`[2, 3, 4, 5]`
- 数值覆盖：
  - 零附近：`[-0.1, 0.1]`
  - 主要变化区间：`[-3, 3]`
  - 饱和区间：`[-10, -3] ∪ [3, 10]`
  - 边界点：`-3.92`、`3.92`、略大于截断边界的值
- 数据分布：
  - 均匀分布随机数
  - 正态分布随机数
  - 人工构造边界数组

验证方法：

- 使用 `torch.special.erf` 生成 golden。
- 统计：
  - `max_abs_err`
  - `max_rel_err`
  - 失败元素位置与输入值
- 输出至少一份精度报告，记录各 shape / 值域下的结果。

验收标准：

- 所有测试集满足 `abs/rel < 1e-4`。
- 输出 shape、dtype、值域全部正确。

### 阶段 5：性能优化与收尾

目标：在不牺牲正确性的前提下，利用 Ascend C 常规手段做第一轮提速。

优化顺序：

- 先确认双缓冲是否真正收益：
  - 大 tensor 保留 `BUFFER_NUM = 2`
  - 若小 tensor 性能变差，再考虑小 shape 特判
- 优化 `tile_length`：
  - 避免 tile 过小导致搬运占比过高
  - 避免 tile 过大导致 UB 紧张、并发下降
- 控制 kernel 代码体积：
  - 先不引入复杂分支
  - 若小/大 shape 明显两极化，再使用 `TilingKey`
- 检查核数策略：
  - 小 shape 减少 blockDim
  - 大 shape 尽量吃满 AIV

验收标准：

- 与“仅正确、不调优”的基线相比，吞吐有稳定提升或至少不回退。
- 不因为优化引入新的精度问题或尾块问题。

---

## 6. 文件级改动清单

### 必改文件

- `cann_ws/op_host/erf.cpp`
  - 收紧 Tiling 逻辑
  - 明确 blockDim 与边界分支
- `cann_ws/op_kernel/erf.cpp`
  - 定型主计算流程
  - 补齐尾块/边界处理
  - 视情况保留或微调双缓冲
- `cann_ws/op_kernel/erf_tiling.h`
  - 按最终 Kernel 需要补充 Tiling 字段

### 可能改动文件

- `cann_ws/op_kernel/tiling_key_erf.h`
  - 仅在需要多路径 kernel 时扩展
- `.script/build-cann`
  - 仅在需要补充构建参数或验证入口时调整

### 建议新增内容

- `docs/` 下补一份测试说明或验收记录
- 若仓库允许，可增加最小化验证脚本，沉淀输入生成与误差统计逻辑

---

## 7. 推荐开发顺序

建议按下面顺序推进，减少返工：

1. 先冻结 `float32` + 误差指标 + 测试集合。
2. 再收紧 Host 侧 Tiling，保证分块稳定。
3. 然后定型 Kernel 主路径，不急着做复杂优化。
4. 接着集中补齐非对齐尾块。
5. 最后统一做精度验证与性能调优。

核心原则是：**先正确、再完整、后提速**。

---

