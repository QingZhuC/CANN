# Ascend C 算子开发指南 核心速查

> 基于 CANN 商用版 9.0.0 (2026-05-09) 官方文档提炼
> 原始文档: [[CANN商用版 9.0.0 Ascend C算子开发指南 01.pdf]]

---

## 目录

1. [[#1 什么是 Ascend C|什么是 Ascend C]]
2. [[#2 硬件架构|硬件架构]]
3. [[#3 编程模型|编程模型]]
4. [[#4 语言扩展层 BuiltIn 关键字与限定符|语言扩展层 (BuiltIn 关键字与限定符)]]
5. [[#5 API 参考|API 参考]]
6. [[#6 编译与运行|编译与运行]]
7. [[#7 调试与调优|调试与调优]]
8. [[#8 数据排布格式|数据排布格式]]
9. [[#9 工程化算子开发流程|工程化算子开发流程]]
10. [[#10 性能优化技术|性能优化技术]]
11. [[#11 兼容性与硬件约束|兼容性与硬件约束]]
12. [[#附录：快速参考卡|附录：快速参考卡]]

---

## 1 什么是 Ascend C

Ascend C 是华为 CANN 平台面向昇腾 AI 处理器的**领域专用编程语言**，原生支持 C/C++ 标准，专用于算子（Kernel）开发。

### API 分层架构

| 层级 | 说明 |
|------|------|
| **语言扩展层 (C API)** | 暴露完整芯片编程能力，支持数组内存分配、指针编程 |
| **基础 API** | C++ 类库，单指令级抽象，Tensor 编程，精细控制 |
| **高阶 API** | 封装卷积/矩阵乘等常用算法，显著降低开发门槛 |
| **算子模板库** | 完整算子实现参考，简化 Tiling 开发 |
| **Python 前端 (PyAsc)** | Python 接口进行高性能算子开发 |

### 支持的 AI 处理器

| 系列 | 芯片型号 |
|------|----------|
| Atlas 350 加速卡 | Ascend 310P |
| Atlas A3 训练/推理系列 | 910B 等 |
| Atlas A2 训练/推理系列 | 910 等 |
| Atlas 200I/500 A2 推理产品 | 310 等 |
| Atlas 推理系列 / 训练系列 | Ascend 310 / 910 |

---

## 2 硬件架构

### 2.1 AI Core 核心组成

AI Core 是昇腾 AI 处理器的计算核心，一个处理器集成多个 AI Core 并行计算。

```
┌─────────────────────────────────────────────────────┐
│                      AI Core                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │  Scalar   │  │  Vector  │  │      Cube        │  │
│  │  标量单元  │  │  向量单元  │  │   矩阵计算单元     │  │
│  │(调度/控制) │  │(向量计算) │  │ (矩阵乘法/卷积)   │  │
│  └──────────┘  └──────────┘  └──────────────────┘  │
│  ┌──────────────────────────────────────────────┐   │
│  │              存储单元                          │   │
│  │  L1 Buffer │ L0A/B/C │ Unified Buffer │ BT/FP │   │
│  └──────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────┐   │
│  │              搬运单元                          │   │
│  │  MTE1 │ MTE2 │ MTE3 │ FixPipe               │   │
│  └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
         ↕ Global Memory (GM, 片外 DDR/HBM)
```

### 2.2 三大计算单元

| 单元 | 职责 | 关键规格 |
|------|------|----------|
| **Cube** | 矩阵运算 | 单次完成两个 16×16 矩阵乘法（float16）；L0A/L0B 输入，L0C 输出 |
| **Vector** | 向量运算 | SIMD，每拍 256B；数据在 Unified Buffer 与寄存器间流动 |
| **Scalar** | 标量计算/流程控制 | 类似小 CPU，负责循环、分支、地址计算、指令调度 |

### 2.3 存储层级

| 存储 | 逻辑位置 | 说明 |
|------|----------|------|
| **Global Memory (GM)** | `__gm__` | 片外存储，所有 Core 共享，通过 DMA 访问 |
| **L1 Buffer** | `__cbuf__` | AI Core 内部大容量中转区（Cube 数据暂存） |
| **L0A Buffer** | `__ca__` | Cube 左矩阵输入 |
| **L0B Buffer** | `__cb__` | Cube 右矩阵输入 |
| **L0C Buffer** | `__cc__` | Cube 累加输出/中间结果 |
| **Unified Buffer (UB)** | `__ubuf__` | Vector/Scalar 的统一工作内存 |
| **BT Buffer** | `__fbuf__` | Bias/量化参数/Relu 参数 |

### 2.4 搬运单元

| 单元 | 数据通路 | 方向 |
|------|----------|------|
| **MTE1** | L1 ↔ L0A/L0B, L1 → BT Buffer | 内部 |
| **MTE2** | GM → L1/UB/L0A/L0B | 片外→片内 |
| **MTE3** | UB → GM | 片内→片外 |
| **FixPipe** | L0C → GM/L1, L1 → FP Buffer | 内部+随路格式转换 |

### 2.5 典型数据流

**Vector 计算流：**
```
GM ──(MTE2)──→ UB ──→ Vector 计算 ──→ UB ──(MTE3)──→ GM
```

**Cube 计算流：**
```
GM ──(MTE2)──→ L1 ──(MTE1)──→ L0A/L0B ──→ Cube 计算
                                              ↓
                                          L0C ──(FixPipe)──→ GM/L1
```

### 2.6 工作模式

| 模式 | 说明 | 适用产品 |
|------|------|----------|
| **耦合模式** | Cube 和 Vector 共享同一 Scalar，同核部署 | Atlas 推理/训练系列，200I/500 A2 |
| **分离模式** | Cube (AIC) 和 Vector (AIV) 各自独立 Scalar，按比例组合 | Atlas A2/A3、Atlas 350 |

### 2.7 架构版本对照

| `__NPU_ARCH__` | 产品系列 | 模式 | 核心特性 |
|----------------|---------|------|----------|
| `1001` | Atlas 训练系列 | 耦合 | - |
| `2002` | Atlas 推理系列 | 耦合 | 仅核内同步 |
| `2201` | Atlas A2/A3 训练推理 | 分离 | FixPipe 加速、核间同步、Hccs 跨卡搬运 |
| `3002` | Atlas 200I/500 A2 | 耦合 | FixPipe 加速、仅核内同步 |
| `3510` | Atlas 350 加速卡 | 分离(1:2) | SSBuffer 通信、SIMT 支持、RegBase 架构、L0C→UB |

---

## 3 编程模型

### 3.1 三种编程范式

```
┌──────────────────────────────────────────────────┐
│              异构并行编程模型                       │
│                                                   │
│  Host 侧 (CPU)           Device 侧 (AI Processor) │
│  ┌─────────────┐        ┌──────────────────┐     │
│  │ 存储管理     │        │  AI Core SIMD     │     │
│  │ 设备管理     │  ←──→  │  (矩阵/向量计算)   │     │
│  │ Stream 管理  │        ├──────────────────┤     │
│  │ Tiling 计算  │        │  AI Core SIMT     │     │
│  │ 算子调用     │        │  (离散访存/分支)   │     │
│  └─────────────┘        ├──────────────────┤     │
│                          │  AI CPU          │     │
│                          │  (逻辑/分支密集)   │     │
│                          └──────────────────┘     │
└──────────────────────────────────────────────────┘
```

| 模型 | 适用场景 | 硬件 |
|------|----------|------|
| **SIMD** | 矩阵计算、连续向量算子、融合算子 | 全系列 |
| **SIMT** | 离散内存访问、复杂分支控制 | 仅 Atlas 350 |
| **SIMD+SIMT 混合** | 结合两者优势 | 仅 Atlas 350 |
| **AI CPU** | 非矩阵、逻辑密集型（ARM64 补充计算） | Atlas 350/A2/A3 |

### 3.2 SIMD 编程核心模式

#### 管道编程（TPipe + TQue）

标准三阶段流水线，使用双缓冲（DoubleBuffer）实现计算与搬运并行：

```cpp
class KernelAdd {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                 uint32_t totalLength, uint32_t tileNum) {
        // 多核数据划分
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 设置 GlobalTensor 偏移
        xGm.SetGlobalBuffer((__gm__ float*)x + blockLength * AscendC::GetBlockIdx(), blockLength);
        yGm.SetGlobalBuffer((__gm__ float*)y + blockLength * AscendC::GetBlockIdx(), blockLength);
        zGm.SetGlobalBuffer((__gm__ float*)z + blockLength * AscendC::GetBlockIdx(), blockLength);

        // 初始化双缓冲队列
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(float));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(float));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);    // Stage 1: GM → UB
            Compute(i);   // Stage 2: Vector 计算
            CopyOut(i);   // Stage 3: UB → GM
        }
    }

private:
    // Stage 1: 数据搬入
    __aicore__ inline void CopyIn(int32_t progress) {
        auto xLocal = inQueueX.AllocTensor<float>();
        auto yLocal = inQueueY.AllocTensor<float>();
        AscendC::DataCopy(xLocal, xGm[progress * tileLength], tileLength);
        AscendC::DataCopy(yLocal, yGm[progress * tileLength], tileLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // Stage 2: 向量计算
    __aicore__ inline void Compute(int32_t progress) {
        auto xLocal = inQueueX.DeQue<float>();
        auto yLocal = inQueueY.DeQue<float>();
        auto zLocal = outQueueZ.AllocTensor<float>();
        AscendC::Add(zLocal, xLocal, yLocal, tileLength);
        outQueueZ.EnQue<float>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // Stage 3: 数据搬出
    __aicore__ inline void CopyOut(int32_t progress) {
        auto zLocal = outQueueZ.DeQue<float>();
        AscendC::DataCopy(zGm[progress * tileLength], zLocal, tileLength);
        outQueueZ.FreeTensor(zLocal);
    }

    AscendC::TPipe pipe;
    static constexpr int32_t BUFFER_NUM = 2;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<float> xGm, yGm, zGm;
    uint32_t blockLength, tileNum, tileLength;
};
```

#### 逻辑位置 (TPosition)

| 位置 | 物理存储 | 用途 |
|------|----------|------|
| `VECIN` | Unified Buffer | 向量计算输入 |
| `VECOUT` | Unified Buffer | 向量计算输出 |
| `VECCALC` | Unified Buffer | 向量计算临时变量 |
| `A1` | L1 Buffer | 矩阵乘左矩阵 |
| `A2` | L0A Buffer | 矩阵乘左矩阵分块 |
| `B1` | L1 Buffer | 矩阵乘右矩阵 |
| `B2` | L0B Buffer | 矩阵乘右矩阵分块 |
| `C1` | L1/UB | Bias 数据 |
| `C2` | BT Buffer | Bias 分块 |
| `CO1` | L0C Buffer | 矩阵乘小块结果 |
| `CO2` | GM/UB | 矩阵乘最终结果 |

#### 矩阵编程范式（Matmul 高阶 API）

```cpp
typedef MatmulType<TPosition::GM, CubeFormat::ND, half> aType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, half> bType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, float> cType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, float> biasType;
Matmul<aType, bType, cType, biasType> mm;

REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
mm.SetTensorA(gm_a);
mm.SetTensorB(gm_b);
mm.SetBias(gm_bias);
while (mm.Iterate()) {
    mm.GetTensorC(gm_c);
}
mm.End();
```

#### 融合算子编程（Vector + Cube 混合）

```cpp
REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), matmulObj);
matmulObj.Init(&tiling);
matmulObj.SetTensorA(aGlobal);
matmulObj.SetTensorB(bGlobal);
while (matmulObj.template Iterate<true>()) {
    // Cube 输出 → Vector 输入
    reluOutLocal = reluOutQueue_.AllocTensor<cType>();
    matmulObj.template GetTensorC<true>(reluOutLocal, false, true);
    AscendC::LeakyRelu(reluOutLocal, reluOutLocal, (cType)alpha, baseM * baseN);
    reluOutQueue_.EnQue(reluOutLocal);
    // CopyOut...
}
matmulObj.End();
```

#### 静态 Tensor 编程（极致性能，手动管理同步）

```cpp
// 使用 LocalMemAllocator 线性分配内存
AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
AscendC::LocalTensor<float> xLocalPing = ubAllocator.Alloc<float, TILE_LENGTH>();

// 手动同步模式
for (int i = 0; i < loopCount; i++) {
    if (i != 0) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(xLocal, xGm[i * TILE_LENGTH], TILE_LENGTH);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    // ... Add, sync, DataCopy out ...
}
```

**注意：** 禁止与 TPipe/TQue 混合使用，仅支持部分 API。

#### Reg 矢量计算编程（寄存器级编程）

数据在 VF 寄存器中计算，消除中间 UB 读写，性能最佳：

```cpp
template<typename T>
__simd_vf__ inline void AddVF(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr,
    uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes) {
    AscendC::Reg::RegTensor<T> srcReg0, srcReg1, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, aReg);
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, aReg);
        AscendC::Reg::Add(dstReg, srcReg0, srcReg1, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// 调用方式 (在 __aicore__ 函数内)
asc_vf_call<AddVF<T>>(dstAddr, src0Addr, src1Addr, count, oneRepeatSize, repeatTimes);
```

**函数调用层级：**
```
__global__ __aicore__   →  Kernel 入口
  └─ __aicore__         →  普通 Device 函数
      └─ __simd_vf__    →  VF 入口函数 (via asc_vf_call)
          └─ __simd_callee__ → VF 子函数
```

### 3.3 SIMT 编程核心模式

**仅支持 Atlas 350 加速卡。**

#### 线程架构

```
Grid (多个线程块)
  └─ Thread Block (多个线程, 最大 2048)
      └─ Warp (32 线程, 基本调度单位)
          └─ Thread (单个线程)
```

每 AIV 核有 **4 个 Warp Scheduler**，`scheduler_id = warp_id % 4`。

#### 内存层级

| 内存 | 作用域 | 物理位置 |
|------|--------|----------|
| Global Memory | Grid (全部) | Device 片外 |
| Shared Memory (`__ubuf__`) | Block | Vector Core UB |
| 寄存器 | Thread | Vector Core |
| 栈 | Thread | Device |

#### 寄存器分配

| blockDim 范围 | 每线程寄存器数 |
|---------------|---------------|
| 1-256 | 127 |
| 257-512 | 64 |
| 513-1024 | 32 |
| 1025-2048 | 16 |

#### 代码示例

```cpp
__global__ void add_custom(float* x, float* y, float* z, uint64_t total_length) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_length) return;
    z[idx] = x[idx] + y[idx];
}

// Host 调用: 48 blocks, 256 threads/block
add_custom<<<48, 256, 0, stream>>>(x_device, y_device, z_device, 12288);
```

**同步 API：**
| API | 说明 |
|-----|------|
| `asc_syncthreads()` | Block 内所有线程到达此点后才继续 |
| `asc_threadfence()` | 确保写入顺序，不阻塞 |
| `asc_threadfence_block()` | Block 范围内内存操作顺序协调 |

### 3.4 SIMD + SIMT 混合编程

```cpp
// SIMT VF: 离散 gather
__simt_vf__ __launch_bounds__(256) inline void simt_gather(
    __gm__ float* input, __gm__ uint32_t* index, __ubuf__ float* output, ...) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[threadIdx.x] = input[index[idx]];
}

// SIMD VF: 连续计算
__simd_vf__ inline void simd_adds(__ubuf__ float* output,
    __ubuf__ float* input, uint32_t count, ...) {
    // Reg 矢量计算...
}

// 混合 Kernel
__global__ __aicore__ void hybrid_kernel(...) {
    asc_vf_call<simt_gather>(dim3(THREAD_COUNT), input, index, gather_out, ...);
    asc_vf_call<simd_adds>(result.GetPhyAddr(), gather_out.GetPhyAddr(), ...);
}
```

**UB 分配 (256KB 总计)：**
- 静态内存（编译时确定）
- 动态内存（运行时分配）
- 预留空间（8KB 固定）
- Data Cache（SIMT 用，32KB-128KB，最少 32KB）

### 3.5 AI CPU 编程

```cpp
#include "aicpu_api.h"

__global__ __aicpu__ uint32_t hello_world(void *args) {
    AscendC::printf("Hello World!!!\n");
    return 0;
}
```

**约束：**
- 返回类型必须是非 void（`uint32_t`），参数必须是单个指针
- 不能是类成员函数，不能在匿名命名空间
- 在 `.asc` 文件中必须用 `extern` 声明
- `numBlocks` 应为 1（不支持多核）
- AI Core 和 AI CPU 算子不能使用同一个 Stream

---

## 4 语言扩展层 BuiltIn 关键字与限定符

### 4.1 函数执行空间限定符

| 限定符 | 执行位置 | 调用来源 |
|--------|----------|----------|
| `__global__` | Device (Kernel 入口) | Host，`<<<>>>` 调用，返回 void |
| `__aicore__` | Device (AI Core) | `__global__` 或其他 `__aicore__` |
| `__host__` | Host | Host (默认) |
| `__aicpu__` | Device (AI CPU) | Host，必须 `extern` 声明 |
| `__inline__` | Device (强制内联) | 建议调用深度 ≤ 4 层 |

### 4.2 Kernel 执行目标限定符

| 限定符 | 说明 |
|--------|------|
| `__cube__` | 仅在 Cube Core 执行 |
| `__vector__` | 仅在 Vector Core 执行 |
| `__mix__(cube, vec)` | 同时在两种 Core 执行，支持 (1,0)、(0,1)、(1,1)、(1,2) |
| `__schedmode__(mode)` | 调度模式：0=普通, 1=批量(等 Core 就绪) |

### 4.3 地址空间限定符

| 限定符 | 物理存储 | 说明 |
|--------|----------|------|
| `__gm__` | Global Memory | 片外存储 |
| `__ubuf__` | Unified Buffer | Vector/SIMT 工作内存 |
| `__ca__` | L0A Buffer | Cube 左矩阵 (仅 DMA) |
| `__cb__` | L0B Buffer | Cube 右矩阵 (仅 DMA) |
| `__cc__` | L0C Buffer | Cube 输出 (仅 DMA) |
| `__cbuf__` | L1 Buffer | Cube 中转区 (仅 DMA) |
| `__fbuf__` | Fixpipe Buffer | FixPipe 数据 (仅 DMA) |
| `__ssbuf__` | SSBuffer | 核间通信 (Atlas 350) |

```cpp
__gm__ int *p;                          // 指针在私有空间，指向 GM
__ubuf__ int *ptr;                      // 指针在私有空间，指向 UB
__ubuf__ int * __gm__ ptr;              // 指针在 GM，指向 UB (双层限定)
```

### 4.4 SIMD VF 函数宏

| 宏 | 说明 |
|----|------|
| `__simd_vf__` | SIMD VF 入口函数，被 `asc_vf_call` 调用，参数必须是 `__ubuf__` 指针 |
| `__simd_callee__` | SIMD VF 子函数，可被入口函数调用，可有返回值 |
| `__simt_vf__` | SIMT VF 入口函数，支持 `__ubuf__*`/`__gm__*` 和标量参数 |
| `__simt_callee__` | SIMT VF 子函数 |
| `__launch_bounds__(N)` | SIMT 最大线程数声明 (1-2048) |

### 4.5 SIMT 内建变量

| 变量 | 说明 |
|------|------|
| `dim3(x,y,z)` | 三维维度结构体 |
| `blockDim` | 每 Block 线程数 (x, y, z) |
| `gridDim` | Grid 中 Block 数（仅 x 维度有效） |
| `blockIdx` | 当前 Block 索引 |
| `threadIdx` | Block 内线程索引 |
| `warpSize` | 固定 32 |
| 全局线程 ID | `blockIdx.x * blockDim.x + threadIdx.x` |

### 4.6 预定义宏

| 宏 | 说明 |
|----|------|
| `__NPU_ARCH__` | 4 位架构版本号 (1001/2002/2201/3002/3510) |
| `ASCEND_IS_AIV` | 当前为 Vector Core (用于条件编译) |
| `ASCEND_IS_AIC` | 当前为 Cube Core (用于条件编译) |
| `ASCENDC_CUBE_ONLY` | 纯 Cube 模式（需在 include matmul_intf.h 前定义） |
| `ASCENDC_DUMP` | 控制 printf/DumpTensor (设为 0 禁用) |
| `ASCENDC_DEBUG` | 控制 Ascend C API 调试开关 |

### 4.6 内建常量/变量

```cpp
// 硬件常量
g_coreType          // AscendC::AIC 或 AscendC::AIV

// 推荐使用 API 替代 (编译器会调整这些值)
block_num           // 同 GetBlockNum()
block_idx           // 同 GetBlockIdx()
```

### 4.7 C API 同步管道类型

```cpp
PIPE_S     // Scalar 流水
PIPE_V     // Vector 计算流水
PIPE_M     // Matrix (Cube) 计算流水
PIPE_MTE1  // L1→L0A/L0B 搬运
PIPE_MTE2  // GM→L1/UB 搬运
PIPE_MTE3  // UB→GM 搬运
PIPE_FIX   // L0C→GM/L1 搬运
```

**三级同步风格（精→粗）：**
1. `asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0)` / `asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0)` — 极致性能
2. `asc_sync()` — 管道无关通用同步
3. `asc_copy_gm2ub_sync` / `asc_add_sync` 等内置同步接口 — 最简单

---

## 5 API 参考

### 5.1 基础 API — 关键接口速查

#### 数据搬运

```cpp
// GM ↔ UB 数据拷贝
AscendC::DataCopy(dstLocal, srcGm, length);   // GM → UB
AscendC::DataCopy(dstGm, srcLocal, length);   // UB → GM
```

#### 资源管理

```cpp
pipe.InitBuffer(queue, buffer_num, buffer_size);     // 初始化队列缓冲
auto tensor = queue.AllocTensor<T>();                 // 分配 LocalTensor
queue.EnQue(tensor);                                  // 数据入队
auto tensor = queue.DeQue<T>();                       // 数据出队
queue.FreeTensor(tensor);                             // 释放 LocalTensor
```

#### GlobalTensor / LocalTensor

```cpp
xGm.SetGlobalBuffer((__gm__ float*)addr, length);     // 绑定 GM 地址
float val = xLocal.GetValue(offset);                  // Scalar 读取
xLocal.SetValue(offset, val);                         // Scalar 写入
```

#### 向量计算 — 连续 API (First-N)

```cpp
AscendC::Add(dst, src1, src2, n);       // dst[i] = src1[i] + src2[i], i ∈ [0, n)
AscendC::Sub(dst, src1, src2, n);
AscendC::Mul(dst, src1, src2, n);
AscendC::Abs(dst, src, n);
AscendC::Relu(dst, src, n);
AscendC::LeakyRelu(dst, src, alpha, n);
AscendC::Cast(dst, src, roundMode, n);
```

#### 向量计算 — 高维切分 API (Strided)

```cpp
// dstBlkStride, src0BlkStride, src1BlkStride  — 迭代内数据块间隔
// dstRepStride, src0RepStride, src1RepStride  — 迭代间同位置数据块间隔
AscendC::Add(dst, src1, src2, mask, repeatTime,
    { dstBlkStride, src0BlkStride, src1BlkStride,
      dstRepStride, src0RepStride, src1RepStride });
```

**参数说明：**
- `mask`：连续模式（`uint64_t`，前 N 个元素参与）或逐位模式（`uint64_t[]`，每位控制一个元素）
- `repeatTime`：迭代次数（最大 255）
- 每迭代处理 8 个 datablock × 32B = **256B**
- `dataBlockStride`：同一迭代内连续数据块的地址间隔（以 datablock 为单位）
- `repeatStride`：相邻迭代同位置 datablock 的地址间隔

#### 掩码操作

```cpp
// 普通模式 + 外部 API (isSetMask=false 时复用掩码，性能更优)
AscendC::SetMaskNorm();                                              // 普通模式
AscendC::SetVectorMask<half, AscendC::MaskMode::NORMAL>(
    0xffffffffffffffff, 0xffffffffffffffff);                         // 设置掩码
AscendC::Add<half, false>(dst, src1, src2, AscendC::MASK_PLACEHOLDER,
    1, { 2, 2, 2, 8, 8, 8 });                                       // isSetMask=false
AscendC::ResetMask();                                                // 恢复默认

// 计数器模式 (自动处理尾块)
AscendC::SetMaskCount();
AscendC::SetVectorMask<half, AscendC::MaskMode::COUNTER>(128);       // 总 128 元素
AscendC::Adds<half, false>(dst, src0, num, 1);
AscendC::SetMaskNorm();                                              // 必须恢复！
AscendC::ResetMask();
```

#### 归约计算

| API | 作用域 | 说明 |
|-----|--------|------|
| `ReduceMax/Min/Sum` | 全输入 | 全局最大/最小/求和 |
| `WholeReduceMax/Min/Sum` | 每次迭代 | 每迭代内最大/最小/求和 |
| `BlockReduceMax/Min/Sum` | 每 datablock | 每数据块内最大/最小/求和 |
| `PairReduce` | 相邻对 | 两两求和 |

### 5.2 高阶 API

#### Matmul

```cpp
// 定义矩阵类型
typedef MatmulType<TPosition::GM, CubeFormat::ND, half> AType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, half> BType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, float> CType;
typedef MatmulType<TPosition::GM, CubeFormat::ND, float> BiasType;
Matmul<AType, BType, CType, BiasType> mm;

// 注册对象
REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);

// 设置张量
mm.SetTensorA(aGlobal);
mm.SetTensorB(bGlobal);
mm.SetBias(biasGlobal);

// 迭代计算
while (mm.Iterate()) {
    mm.GetTensorC(cGlobal);
}
mm.End();
```

#### Tiling 依赖头文件

```cpp
// 标准 C++ 风格 (推荐)
#include "kernel_tiling/kernel_tiling.h"
AscendC::tiling::TCubeTiling cubeTilingData;

// 传统风格
#include "tiling/tiling_api.h"
namespace optiling { /* ... */ }
```

#### Kernel 侧临时空间

```cpp
// Host 侧获取所需空间大小
uint32_t minValue = 0, maxValue = 0;
AscendC::GetAsinMaxMinTmpSize(shape, typeSize, false, maxValue, minValue);

// 获取因子化空间信息
AscendC::GetAsinTmpBufferFactorSize(typeSize, maxLiveNodeCnt, extraBuf);
uint32_t curSize = (tmpSize - extraBuf) / maxLiveNodeCnt / typeSize;
```

### 5.3 系统变量 API

```cpp
uint32_t idx   = AscendC::GetBlockIdx();     // 当前核索引
uint32_t num   = AscendC::GetBlockNum();      // 总核数
```

### 5.4 Utils API

| 类别 | 说明 |
|------|------|
| C++ 标准库 API | 算法、数学、容器 |
| 平台信息 API | 查询硬件平台（核数、内存大小等） |
| RTC API | 运行时编译 (`aclrtc` 系列) |
| 日志 API | Host 侧 `ASC_CPU_LOG_XXX` 宏 |
| 调试接口 | SIMT VF 调试支持 |

---

## 6 编译与运行

### 6.1 bisheng 编译器

```bash
# 生成可执行文件
bisheng add_custom.asc -o demo --npu-arch=dav-2201

# 生成动态库
bisheng -shared -x asc add_custom.cpp -o libadd.so --npu-arch=dav-2201

# 生成静态库
bisheng -lib -x asc add_custom.cpp -o libadd.a --npu-arch=dav-2201

# 运行
./demo
```

### 6.2 常用编译选项

| 选项 | 必选 | 说明 |
|------|------|------|
| `--npu-arch=dav-<ver>` | ✅ | NPU 架构版本 (2002/2201/3002/3510) |
| `--npu-soc=<soc>` | ❌ | SoC 型号 |
| `-x asc` | ❌ | 指定 Ascend C 语言 |
| `-shared` / `-lib` | ❌ | 动态/静态库 |
| `-g` | ❌ | 调试信息 |
| `--sanitizer` | ❌ | 代码正确性检查 |
| `-fPIC` | ❌ | 位置无关代码 |
| `--run-mode=sim` | ❌ | 链接仿真库 |
| `--enable-simt` | ❌ | 启用 SIMT（仅 dav-3510） |

### 6.3 CMake 编译

```cmake
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(kernel_samples LANGUAGES ASC CXX)

add_executable(demo add_custom.asc)

target_compile_options(demo PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>: --npu-arch=dav-2201>
)

# 对 .cpp 文件指定 Ascend C 语言
set_source_files_properties(add_custom.cpp PROPERTIES LANGUAGE ASC)
```

```bash
mkdir -p build && cd build
cmake ..
make -j
```

### 6.4 RTC（运行时编译）

```cpp
aclrtcCreateProg(&prog, kernel_source_string);
aclrtcCompileProg(prog, "--npu-arch=dav-2201");
aclrtcGetBinDataSize(prog, &binSize);
aclrtcGetBinData(prog, binData);
aclrtcDestroyProg(prog);

// 加载执行
aclrtBinaryLoadFromData(&binary, binData, binSize);
aclrtBinaryGetFunction(binary, kernel_name, &func);
aclrtKernelArgsInit(&args);
aclrtKernelArgsAppend(&args, &xDevice, sizeof(void*));
aclrtLaunchKernelWithConfig(func, dim, stream, args);

// 编译 RTC Host 程序
g++ add_custom.cpp -I${INSTALL_DIR}/include -L${INSTALL_DIR}/lib64 -lascendcl -lacl_rtc -o main
```

### 6.5 Host 侧算子调用完整流程

```cpp
// 1. 初始化
aclInit(nullptr);
aclrtSetDevice(deviceId);
aclrtCreateStream(&stream);

// 2. 分配内存
aclrtMallocHost((void**)&xHost, byteSize);
aclrtMallocHost((void**)&zHost, byteSize);
aclrtMalloc((void**)&xDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void**)&yDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void**)&zDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);

// 3. 数据传输 H2D
aclrtMemcpy(xDevice, byteSize, xHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);

// 4. 启动 Kernel
add_custom<<<numBlocks, nullptr, stream>>>(xDevice, yDevice, zDevice, tiling);

// 5. 同步等待
aclrtSynchronizeStream(stream);

// 6. 数据传输 D2H
aclrtMemcpy(zHost, byteSize, zDevice, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);

// 7. 清理
aclrtFree(xDevice); aclrtFree(yDevice); aclrtFree(zDevice);
aclrtFreeHost(xHost); aclrtFreeHost(zHost);
aclrtDestroyStream(stream);
aclrtResetDevice(deviceId);
aclFinalize();
```

---

## 7 调试与调优

### 7.1 总体策略

**同一套 Kernel 代码，CPU 上调精度，NPU 上调性能。**

### 7.2 功能调试

#### CPU 域孪生调试

```bash
# 编译 CPU 调试版本
cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201

# gdb 多进程调试 (每个 AI Core 一个子进程)
gdb --args add_custom_cpu
(gdb) set follow-fork-mode child
(gdb) break add_custom.cpp:45
(gdb) run
```

**要求：** `#include "cpu_debug_launch.h"` (由 `#ifdef ASCENDC_CPU_DEBUG` 保护)

#### NPU 域上板调试

```cpp
AscendC::printf("xLocal size: %d\n", xLocal.GetSize());
AscendC::DumpTensor(srcLocal, 5, dataLen);  // SIMD only
```

**msSanitizer** — 内存检测、竞态检测、未初始化检测、同步检测
**msDebug** — 全功能上板调试器（断点、变量打印、单步、Core 切换）

### 7.3 性能调优

```bash
# 性能分析
msprof op ./add_custom
```

**输出文件：**

| 文件 | 内容 |
|------|------|
| `ArithmeticUtilization.csv` | Cube/Vector 指令周期比 |
| `L2Cache.csv` | L2 Cache 命中率 |
| `Memory.csv` | UB/L1/主存带宽 |
| `MemoryL0.csv` / `MemoryUB.csv` | 细粒度带宽 |
| `PipeUtilization.csv` | 流水线指令时序和占比 |
| `ResourceConflictRatio.csv` | Bank group/冲突比 |

**NPU 性能仿真 (非昇腾设备):**
```bash
cmake -B build -DCMAKE_ASC_RUN_MODE=sim -DCMAKE_ASC_ARCHITECTURES=dav-2201
msprof op simulator ./add_custom
```

---

## 8 数据排布格式

### 8.1 通用格式

| 格式 | 全称 | 说明 |
|------|------|------|
| **ND** | N-Dimensional | N 维通用格式 |
| **NHWC** | Batch-Height-Width-Channel | 通道在最后，"RGBRGB..." |
| **NCHW** | Batch-Channel-Height-Width | 通道在外层，"RRR...GGG...BBB..." |
| **NDHWC** | Batch-Depth-Height-Width-Channel | 五维（3D 卷积/视频） |
| **NCDHW** | Batch-Channel-Depth-Height-Width | 五维通道在外层 |

### 8.2 分形 (Fractal) 格式

分形格式用于 Cube 高效矩阵乘法，将大矩阵切分为固定大小的小块（分形，16×16）。

| 格式 | 排布 | 用途 | 分形大小 |
|------|------|------|----------|
| **FRACTAL_NZ (NZ)** | 列优先外层 + 行优先内层 | L0C/L1 输出 | 16 × 16 |
| **FRACTAL_ZZ (ZZ)** | 双层行优先 | L0A 左矩阵 | 16 × (32B/sizeof(T)) |
| **FRACTAL_ZN (ZN)** | 行优先外层 + 列优先内层 | L0B 右矩阵 | (32B/sizeof(T)) × 16 |

**FRACTAL_NZ 转换过程：**
```
(..., B, M, N) → pad → (..., B, M1*M0, N1*N0) 
→ reshape → (..., B, M1, M0, N1, N0) 
→ transpose → (..., B, N1, M1, M0, N0)
```

### 8.3 卷积专用格式

| 格式 | 说明 |
|------|------|
| **NC1HWC0** | 五维，C0=16 (FP16) 或 32 (INT8)，C1=ceil(C/C0) |
| **FRACTAL_Z** | 卷积权重，(C1HW, N1, N0, C0) 四维 |
| **NDC1HWC0** | 3D 卷积输入 |
| **FRACTAL_Z_3D** | 3D 卷积权重 |

### 8.4 Matmul 高阶 API 格式

| 格式 | 说明 |
|------|------|
| **BSH/SBH** | Batch × SeqLen × HiddenSize |
| **BMNK** | 矩阵乘通用：Batch, M, N, K |
| **BSNGD/SBNGD** | BSH reshape 后格式 |
| **BNGS1S2** | 矩阵乘输出格式 |
| **ND_ALIGN** | N 方向 32B 对齐 |
| **VECTOR** | GEMV (矩阵向量乘) |
| **COLUMN_MAJOR** | 列优先（ND 行优先的相反形式） |

---

## 9 工程化算子开发流程

### 9.1 四步开发流程

```
1. 环境准备      →  安装 CANN，创建算子工程 (msOpGen)
2. 算子实现      →  原型定义 + Kernel 实现 + Host Tiling 实现
3. 编译部署      →  算子包编译或动态库编译
4. 单算子调用    →  API 调用
```

### 9.2 创建算子工程

**JSON 原型定义 (`add_custom.json`)：**
```json
[
    {
        "op": "AddCustom",
        "input_desc": [
            {
                "name": "x",
                "param_type": "required",
                "format": ["ND"],
                "type": ["float16", "float", "int32"]
            },
            { "name": "y", "param_type": "required", "format": ["ND"],
              "type": ["float16", "float", "int32"] }
        ],
        "output_desc": [
            { "name": "z", "param_type": "required", "format": ["ND"],
              "type": ["float16", "float", "int32"] }
        ]
    }
]
```

```bash
msopgen gen -i add_custom.json -c ai_core-<soc_version> -lan cpp -out ./AddCustom
```

**生成目录结构：**
```
AddCustom/
  build.sh
  cmake/
  CMakeLists.txt
  CMakePresets.json
  framework/
  op_host/
    add_custom_tiling.h
    add_custom.cpp                    # 原型注册 + Tiling 实现
  op_kernel/
    add_custom.cpp                    # Kernel 实现
  scripts/
```

### 9.3 算子原型定义

```cpp
namespace ops {
class AddCustom : public OpDef {
public:
    AddCustom(const char* name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascendxxx");
    }
};
OP_ADD(AddCustom);
}
```

**命名约定：** OpType 用 PascalCase (`AddCustom`)，文件名和 Kernel 函数名用 snake_case (`add_custom`)。

### 9.4 Kernel 侧算子实现（工程模板）

```cpp
#include "kernel_operator.h"
extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z,     // 输入/输出 (固定顺序)
    GM_ADDR workspace,                    // 临时工作空间
    GM_ADDR tiling)                       // TilingData (固定最后)
{
    GET_TILING_DATA(tiling_data, tiling); // 获取 Tiling 参数
    // TODO: 用户 Kernel 实现
}
```

**可用宏：**
```cpp
DTYPE_<Arg>       // Device 侧数据类型 (如 half, float)
ORIG_DTYPE_<Arg>  // Host 侧原始类型 (如 DT_FLOAT16)
FORMAT_<Arg>      // 数据排布格式
```

### 9.5 Host 侧 Tiling 实现

**TilingData 结构定义 (标准 C++ 风格，推荐)：**
```cpp
struct AddCustomTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
};
REGISTER_TILING_DEFAULT(AddCustomTilingData);  // Kernel 侧注册
```

**Tiling 函数实现：**
```cpp
namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    auto tiling = context->GetTilingData<AddCustomTilingData>();
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    context->SetBlockDim(NUM_BLOCKS);              // 设置 Core 数量
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = 0;                                     // 无额外工作空间
    return ge::GRAPH_SUCCESS;
}
}
```

**TilingData 结构定义 (传统宏风格)：**
```cpp
namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
}
```

**numBlocks 设置指南：**
| 模式 | 设置方式 |
|------|----------|
| 耦合模式 | 设为 AI Core 总数 |
| 分离模式 (Vector-only) | 设为 AIV 核数 |
| 分离模式 (Cube-only) | 设为 AIC 核数 |
| 分离模式 (融合) | 设为 AIC 核数 (每个触发 1 AIC + N AIV) |
| 范围 | [1, 65535] |

**TilingKey：** 编译时选择不同代码分支，减少 icache miss：
```cpp
// Host 侧
context->SetTilingKey(condition ? 1 : 2);
// Kernel 侧
if (TILING_KEY_IS(1)) { ProcessA(); }
else if (TILING_KEY_IS(2)) { ProcessB(); }
```

**属性传递：**
```cpp
const gert::RuntimeAttrs* attrs = context->GetAttrs();
const uint32_t* reduceDim = attrs->GetAttrPointer<uint32_t>(0);
```

### 9.6 算子包编译

```bash
./build.sh
```

**产物：** `custom_opp_<os>_<arch>.run` 安装包

**编译模式：**
- **Source publish**：保留 `.cpp` 源码，支持在线编译和 ATC 模型转换
- **Binary publish**：编译为 `.json` + `.o`，用于直接二进制调用

**Host 侧编译产物：**
- `libcust_opsproto_*.so` — 原型定义 + Shape 推导
- `liboptiling.so` — Tiling 实现
- `libcust_opapi.so` — 单算子 API

**动态库模式（替代 .run 包）：** 设置 `ASCEND_PACK_SHARED_LIBRARY=True`

---

## 10 性能优化技术

### 10.1 DoubleBuffer（双缓冲）

**原理：** AI Core 的 Vector/Cube/MTE 指令队列独立并行执行。使用双缓冲实现计算与搬运重叠：

```
时间轴 →
无双缓冲: [CopyIn][Compute][CopyOut][CopyIn][Compute][CopyOut]...
有双缓冲: [CopyIn_0][CopyIn_1][CopyIn_2]...
          [  ---- ][Compute_0][Compute_1]...
                    [  ---- ][CopyOut_0][CopyOut_1]...
                              (计算与搬运并行)
```

**实现方式：**
```cpp
pipe.InitBuffer(inQueueX, 2, 256);  // BUFFER_NUM=2 启用双缓冲
```

**使用判断：**
- ✅ 搬运时间占比较高时收益大
- ❌ 数据量小、Vector 一次性计算完时反而降低利用率
- ❌ Vector 计算时间远大于搬运时间时收益小

### 10.2 Tiling 优化

- 让内轴对齐到 128B/256B/512B 边界
- 单次搬运尽量 ≥ 16KB（小搬运带宽差）
- 使用 Load3D（1 条指令）代替多次 Load2D（减少 Cube 指令队列深度压力）

### 10.3 核间同步优化

- 避免多核同时访问同一 GM 地址（被串行化，性能下降 10-20%）
- 错峰访问；首次加载到 L2 Cache 后后续访问反而性能提升
- CrossCoreSetFlag 同一 flagId 计数器上限 15 次

### 10.4 ICache 管理

- 32KB 限制 → 拆分 Tiling_key 或使用模板函数
- 小 Shape 时减少启动核数（避免多核同地址访问 ICache 串行化）

### 10.5 Bank 冲突避免

- UB bank group 每组有读/写口限制
- 通过软件错开地址避免 Bank 冲突

---

## 11 兼容性与硬件约束

### 11.1 跨芯片兼容原则

1. ✅ 使用公开 API
2. ✅ 用 `__NPU_ARCH__` 和 `SocVersion` 隔离平台差异
3. ✅ 使用 `<<<>>>` 直接调用或 Tiling 模板编程
4. ✅ 使用 `ascendcPlatform.GetCoreMemSize(CoreMemType::UB, ...)` 代替硬编码
5. ❌ 避免非公开接口 (`impl/` 目录内容)
6. ❌ 避免硬编码芯片规格 (如 `constexpr MAX_UB_SIZE = 256*1024`)
7. ❌ 避免编译器 BuiltIn API 和 TilingKey 编程

### 11.2 C/C++ 语法限制 (Device 侧)

| 限制 | 说明 |
|------|------|
| 虚函数/虚继承 | ❌ 不支持 |
| 运行时递归 | ❌ 不支持 |
| 动态 malloc/new/free | ❌ 不支持 |
| STL | ❌ 不支持 |
| typeid | ❌ 不支持 |
| 文件系统 I/O | ❌ 不支持 |
| 可变参数模板 | ❌ 不支持 |
| `#line` 预处理 | ❌ 不支持 |
| 全局变量 | ❌ 仅 O0 + constexpr 支持 |
| tuple / 标准库算法 | ❌ 需要标记 `__aicore__` |

### 11.3 SIMT VF 函数额外限制

- 必须 `inline`
- 标量参数不能是指针/引用
- 不能有数组参数
- 不支持多级指针解引用
- 不支持函数指针间接调用
- 不能有 struct 参数

### 11.4 主要硬件约束

| 分类 | 约束 | 建议 |
|------|------|------|
| UB 对齐 | 32B 对齐 | 非对齐场景用非对齐搬运接口 |
| L0A/L0B 对齐 | 512B 对齐 | |
| L0C 对齐 | 64B 对齐 | |
| GM 搬运 | <16KB 带宽差 | 尽量搬运 ≥16KB |
| 源/目标重叠 | 单次迭代必须 100% 重叠 | 多次迭代间不支持 |
| Scalar 写 GM | Dcache 缓存不一致 | 使用 `DataCacheCleanAndInvalid` |
| Cube float 算力 | 为 half 的 1/4 | 按需选择精度 |
| ICache | 32KB 上限 | 拆分 Tiling_key 或模板化 |

---

## 附录：快速参考卡

### Kernel 函数声明模板

```
// SIMD
__global__ __aicore__ void kernel_name(GM_ADDR x, GM_ADDR y, GM_ADDR z,
    GM_ADDR workspace, GM_ADDR tiling) { ... }

// SIMT
__global__ void kernel_name(float* x, float* y, float* z, uint64_t total_length) { ... }

// AI CPU
__global__ __aicpu__ uint32_t kernel_name(void* args) { return 0; }

// 调用
kernel_name<<<numBlocks, l2ctrl/dim3, stream>>>(args...);    // SIMD/AI CPU
kernel_name<<<grid_dim, block_dim, dyn_ubuf, stream>>>(...); // SIMT
```

### 常用 API 速查

```cpp
// --- 系统 ---
AscendC::GetBlockIdx()                    // 当前 Core 索引
AscendC::GetBlockNum()                    // 总 Core 数

// --- 资源 ---
pipe.InitBuffer(q, num, size)             // 初始化队列
q.AllocTensor<T>()                        // 分配
q.EnQue(t) / q.DeQue<T>()                // 入队/出队
q.FreeTensor(t)                           // 释放

// --- 数据搬运 ---
AscendC::DataCopy(dst, src, n)            // GM↔UB 搬运

// --- 计算 ---
AscendC::Add/Sub/Mul(dst, s1, s2, n)     // 基础运算
AscendC::Abs/Relu/LeakyRelu(dst, src, n) // 激活
AscendC::Cast(dst, src, mode, n)         // 类型转换
AscendC::ReduceMax/Min/Sum(...)          // 归约

// --- GlobalTensor ---
xGm.SetGlobalBuffer(addr, length)         // 绑定 GM 地址

// --- 矩阵乘 ---
REGIST_MATMUL_OBJ(&pipe, ws, mm, &tiling) // 注册
mm.SetTensorA/B/C/Bias(...)              // 设置
mm.Iterate() / mm.GetTensorC(...)        // 迭代
mm.End()                                  // 结束

// --- Tiling ---
GET_TILING_DATA(tiling_data, tiling)      // 获取 Tiling 参数
```

### 编译命令速查

```bash
# SIMD
bisheng op.asc -o op --npu-arch=dav-2201
# SIMT (Atlas 350)
bisheng op.asc -o op --npu-arch=dav-3510 --enable-simt
# CPU 仿真
cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201
# NPU 仿真
cmake -B build -DCMAKE_ASC_RUN_MODE=sim -DCMAKE_ASC_ARCHITECTURES=dav-2201
# 性能分析
msprof op ./op
```

---

> **参考原始文档:** CANN 商用版 9.0.0 Ascend C 算子开发指南 01 (华为技术有限公司, 2026-05-09)
