# `PDGC` 核心实现完全教程（中文版）

> 对应源码版本：`pdgc v0.1.0`（`src/pdgc/` 共 5 层、约 6.3 万行纯 Python 代码）
> 英文架构不变量速查：[IR & Layering](../architecture/ir_invariants.md) · [LLVM ABI & SIMD](../architecture/llvm_abi_and_simd.md) · [Sparse QDLDL & Solvers](../architecture/sparse_qdldl_and_solvers.md)

本系列教程面向希望**从头到尾吃透 `PDGC` 全部核心实现**的开发者与研究者。不同于面向调用方的 API 手册，这套 11 章文档沿着一条真实的数学程序穿过全库的数据流，把 `PDGC` 从 `HybridShape` 类型系统、两遍自动追踪、两级 IR、图级自动微分与隐式 KKT、自适应降级、CPU LLVM 机器码与分层 BLAS/LAPACK、零工具链 CUDA（NVPTX64）后端，一直到稀疏/块/带状/Riccati 线代引擎、12 个通用融合非线性求解器以及 `QP` / `ParametricQP` / `BatchedQP` 家族的**数据结构、算法推导、关键阈值与工程取舍**全部讲透。

读完这 11 章，你将能够只靠文档就建立起整个代码库的精确心智模型，定位任意模块的职责边界，并独立扩展新算子、新 Pass 或新求解器。

---

## 0. `PDGC` 到底解决什么问题？

在机器人运动规划、轨迹优化（MPC）、非线性最小二乘和 SLAM 因子图里，核心计算具有高度统一的结构特征——**“外层维度动态变化，内层物理/局部矩阵高度固定”**：

- 障碍物数量 $N$、预测时域步数 $T$、批规划样本数 $B$、位姿图顶点数 $V$ 与边数 $E$ 每次求解都在变，甚至可能等于 `0`（视野内无障碍物、零步递推）；
- 单个点坐标维度 `3`、状态/位姿维度 `3`/`6`、小雅可比矩阵 `6x6` 或中等控制块 `32x32` 在模型确定后固定不变。

传统数值框架在此场景下往往存在三道墙：

1. **静态形状重编译墙**：传统静态 JIT 只要 $N$ 或 $T$ 变化就重编译；手工 padding 又浪费算力并引入边界隐患。
2. **Python/FFI 调度墙**：优化器每次迭代算一次梯度只需几微秒，但 Python 外循环与 `ctypes`/回调往返动辄消耗数十微秒。
3. **重型工具链墙**：为求解稀疏线性系统或调用 GPU，往往需要绑定本地 C/C++ 编译器、Eigen、SuiteSparse、`nvcc` 或庞大的深度学习框架。

`PDGC`（Partially Dynamic Graph Compilation，部分动态图编译）给出了一套完全自洽的纯 Python 跨平台解法（运行核心仅依赖 `numpy>=1.24`、`scipy>=1.11`、`llvmlite>=0.42`）：

- **动静分离的混合维度编译**：外层批/时域/拓扑轴保留为运行时 `SymDim`（天然支持 `B == 0`），内层静态轴按预算展开或自适应切分，一次编译跨任意动态规模复用（`compile_count == 1`）。
- **单模块原生求解器融合**：把前向/反向 Oracle（含动态时域 `pg.scan` BPTT）、稀疏组装、直接/迭代线代分解与求解器主循环全部发射进**同一个 LLVM Module**（`execution_mode = "native_fused"`，单线程 `ffi_calls = 1`、`python_callbacks = 0`）。
- **零系统依赖的高性能后端**：CPU 侧通过 `llvmlite` OrcJIT/LLJIT 发射显式 IEEE-754 SIMD、寄存器分块微内核并经由 `PyCapsule` 复用 SciPy 内置 `cython_blas`/`cython_lapack`；GPU 侧直接发射 `nvptx64` PTX 并通过 `ctypes` 调用 `libcuda.so.1`/`nvcuda.dll`，零 `nvcc`/CUDA Toolkit 依赖完成通用内核与单核融合 GPU 批式求解器。

---

## 1. 全库五层单向架构与数据流全景

`src/pdgc/` 严格维护 **5 层单向依赖**（只允许上层导入下层，严禁逆向依赖），且核心代码严格保持**领域无关**（零李群、B 样条、URDF 或动力学模型；领域案例全部沉淀在 `examples/` 与 `benchmarks/`）：

```mermaid
flowchart TD
    L4["Layer 4: testing（验证工程）\ngradcheck.py · parity.py"]
    L3["Layer 3: solvers（通用非线性求解器 & QP 家族）\nunconstrained/ · least_squares/ · constrained/ · qp/ · _compiler_bridge.py"]
    L2["Layer 2: frontend（NumPy 自动建模前端）\ntraced_array.py · graph_builder.py · tracer/ · ops/ · api.py"]
    L1["Layer 1: compiler（混合维度编译器与双端运行时）\nir/ · autodiff/ · passes/ · runtime/llvm/ · runtime/cuda/"]
    L0["Layer 0: typing（类型系统、HybridShape 与 PyTree，零内部依赖）\ndtypes.py · shapes.py · pytree.py"]

    L4 --> L3 --> L2 --> L1 --> L0
```

根目录 `src/pdgc/` 只保留 3 个薄文件：`__init__.py`（统一导出公开符号）、`config.py`（13 项运行时全局配置）和 `exceptions.py`（7 种异常层次）。

一条典型程序（例如带 `pg.scan` 和盒约束的轨迹优化）穿过全库的完整流水线如下：

```mermaid
flowchart LR
    Py["1. 纯 NumPy 函数\n(含 cond / scan / vmap)"] --> Trace["2. 两遍追踪\nTracedArray + DimInference"]
    Trace --> TG["3. Tier-1 IR\nTensorGraph (33 Ops)"]
    TG --> AD["4. 图级变换\nVJP / JVP / HVP / BPTT / vmap_lift"]
    AD --> Opt["5. 图优化流水线\noptimize_graph + 稀疏/QP结构发现"]
    Opt --> Lower["6. 自适应切分与降级\n_axis_plan + cluster + lower"]
    Lower --> KIR["7. Tier-2 IR\nKernelIR (4 Stages)"]
    KIR --> CPU["8a. CPU LLVM (LLJIT)\nSIMD / BLAS / QDLDL / 融合求解器"]
    KIR --> GPU["8b. CUDA (NVPTX64)\n纯 IR 数学库 / 融合扫描 / 批式求解器"]
    KIR --> Interp["8c. 双级参考解释器\n对拍基准 / Python custom_op 兜底"]
```

---

## 2. 11 章目录与全仓源码映射

| 章节 | 主题 | 对应核心源码目录 / 文件 | 读完你将掌握 |
| --- | --- | --- | --- |
| **[第 1 章](01_typing_and_hybrid_shapes.md)** | 严格类型系统、混合形状与 PyTree 扁平布局 | `typing/`、`config.py`、`exceptions.py` | 5 种白名单 dtype、`SymDim`/`DimExpr`/`HybridShape` 铁律、`B==0` 契约、`FlatLayout` 打包解包 |
| **[第 2 章](02_frontend_tracing_and_ops.md)** | 前端自动建模：两遍追踪、DimInference、NEP-18 与控制流 | `frontend/`（除 `ops/qp_diff*`） | `TracedArray` 拦截、`GraphBuilder` 弱类型与多级闭包、`DimInference` 并查集、两遍追踪、两级分桶缓存 |
| **[第 3 章](03_two_tier_ir.md)** | 两级 IR 设计：TensorGraph、算子注册表与 KernelIR | `compiler/ir/` | 33 种 `TensorOp`、27 种 Payload、3 种嵌套区域、49 种 `ScalarOpSpec`、4 种 `KernelStage` 与 12 种访存原语 |
| **[第 4 章](04_autodiff_and_implicit_diff.md)** | 图级自动微分：VJP/JVP、高阶、Scan BPTT 与隐式 KKT | `compiler/autodiff/`、`frontend/ops/qp_diff*` | 图到图微分、数值保护、线代求导、分支安全 `cond`、两步 BPTT、`custom_jvp` 线性转置、零重分解 `qp_solve` |
| **[第 5 章](05_passes_optimization_and_lowering.md)** | 图优化、vmap 提升、自适应静态轴切分与融合降级 | `compiler/passes/`（除稀疏/QP 发现） | `optimize_graph` 定点迭代、Stencil 识别与 Gather 下推、`cond` 融合、`vmap_lift`、64/8 静态轴切分与聚类降级 |
| **[第 6 章](06_cpu_llvm_runtime_and_linalg.md)** | CPU 运行时：C ABI、64B 工作区、LLJIT、SIMD、无 GIL 并行与分层线代 | `compiler/runtime/`、`runtime/llvm/`（非求解器/稀疏） | 5 参/7 参 C ABI、64B 池化工作区、LLJIT 与两级缓存、显式 SIMD、无 GIL 线程池、2 级 `MATMUL` 与 `cython_blas/lapack` |
| **[第 7 章](07_zero_toolkit_cuda_backend.md)** | 零工具链 CUDA（NVPTX64）GPU 后端与单核融合求解器 | `compiler/runtime/cuda/`、`solvers/_cuda_runners.py`、`solvers/qp/_cuda_qp_runner.py` | 31 个 Driver API 绑定、2 次幂显存池、`DeviceArray`、20 个纯 IR 超越函数、融合批扫描、单核 GPU 批式求解器 |
| **[第 8 章](08_sparse_and_structured_linalg.md)** | 稀疏模式自动发现与四层原生 LLVM 结构化线代引擎 | `passes/sparse_pattern.py`、`_sparse_symbolic.py`、`_block_symbolic.py`、`llvm/_*ldl_emit.py`、`_chain_riccati*.py` | 因子图稀疏发现与 `CSCSparseAccum`、RCM+QDLDL、SQD-QDLDL、块 SQD-$LDL^\top$、零符号带状 $LDL^\top$ 与广义 Riccati |
| **[第 9 章](09_fused_nonlinear_solvers.md)** | 通用非线性优化求解器库与单模块原生融合架构 | `solvers/`（除 `qp/`）、`llvm/_solver_*.py`（非 QP） | `DefaultOracleCompiler`、12 个求解器（含稠密/稀疏 SQP 与弹性可行性恢复）、4 种 `execution_mode` 与回退条件 |
| **[第 10 章](10_qp_family_and_structured_fusion.md)** | 二次规划（QP）求解器家族与四路声明式结构融合 | `solvers/qp/`、`passes/qp_structure.py`、`_qp_*.py`、`llvm/_solver_qp_*.py` | `HS-SSN-ALM`、Ruiz 均衡、`admm_polish`、`ParametricQP` 四路融合（稠密/带状/稀疏/链式）、`BatchedQP` |
| **[第 11 章](11_testing_examples_and_contributing.md)** | 验证工程、机器人学实战案例、基准框架与二次开发指南 | `testing/`、`tests/`、`examples/`、`benchmarks/` | 5 个中心差分校验、零批与 NumPy 1.24 卫士、8 个机器人学案例、抗 DCE 基准、扩展新算子/求解器与排错指南 |

---

## 3. 推荐学习路线

根据你的目标，可以选择不同的阅读顺序：

- **全景通读路线（推荐，按序读完掌握全部实现）**：
    `第 1 章` → `第 2 章` → `第 3 章` → `第 4 章` → `第 5 章` → `第 6 章` → `第 7 章` → `第 8 章` → `第 9 章` → `第 10 章` → `第 11 章`
- **编译器内核专题路线（关注追踪、IR、AD、优化与代码生成）**：
    `第 1 章` → `第 2 章` → `第 3 章` → `第 4 章` → `第 5 章` → `第 6 章` → `第 7 章`
- **数值优化与结构化 QP 专题路线（关注机器人轨迹规划、SLAM 与求解器融合）**：
    `第 1 章` → `第 3 章` → `第 4 章（第 4.9 节）` → `第 8 章` → `第 9 章` → `第 10 章` → `第 11 章`
- **零工具链 GPU / CUDA 专题路线**：
    `第 3 章（第 3.3 节）` → `第 6 章（第 6.2/6.4 节）` → `第 7 章` → `第 10 章（第 10.5 节）`

---

## 4. 全库运行时配置与异常速查

阅读各章时，随时可以回来对照这两张全局速查表（定义于 `src/pdgc/config.py` 与 `src/pdgc/exceptions.py`）：

### 4.1 全部 13 项 `RuntimeConfig` 配置项

通过 `pg.get_config()` / `pg.update_config(key, value)` / `pg.reset_config()` 及 `with pg.thread_limits(n):` 控制：

| 配置键 | 环境变量 | 默认值 | 生效章节 |
| --- | --- | --- | --- |
| `num_threads` | `PDGC_NUM_THREADS` > `OMP_NUM_THREADS` | `max(1, min(cpu_count, 8))` | 第 6、9、10 章 |
| `parallel_min_batch` | `PDGC_PARALLEL_MIN_BATCH` | `256` | 第 6、9、10 章 |
| `enable_simd` | `PDGC_ENABLE_SIMD` | `True` | 第 6 章 |
| `cache_max_entries` | `PDGC_CACHE_MAX_ENTRIES` | `128` | 第 2、6 章 |
| `compilation_cache_dir` | `PDGC_COMPILATION_CACHE_DIR` | `None` | 第 6、7 章 |
| `persistent_cache_min_compile_time_secs` | `PDGC_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` | `0.1` | 第 6、7 章 |
| `inner_unroll_budget` | `PDGC_INNER_UNROLL_BUDGET` | `64` | 第 2、4、5 章 |
| `blas_min_dim` | `PDGC_BLAS_MIN_DIM` | `24` | 第 5、6 章 |
| `blas_min_flops` | `PDGC_BLAS_MIN_FLOPS` | `32768` | 第 5、6 章 |
| `lapack_min_n` | `PDGC_LAPACK_MIN_N` | `48` | 第 5、6、9、10 章 |
| `cuda_block_size` | `PDGC_CUDA_BLOCK_SIZE` | `128` | 第 7、10 章 |
| `cuda_device_id` | `PDGC_CUDA_DEVICE_ID` | `0` | 第 7、10 章 |
| `cuda_use_libdevice` | `PDGC_CUDA_USE_LIBDEVICE` | `False` | 第 7 章 |

### 4.2 全部 7 种核心异常层次

```text
Exception
└── PDGCError
    ├── PDGCUnsupportedOpError  (NotImplementedError)  不支持的 NumPy/IR 算子或无 AD 规则
    ├── PDGCTypeError           (TypeError)            非法 dtype、跨强类型混算、主机/设备数组混用
    ├── PDGCShapeError          (ValueError)           违反 HybridShape 铁律、维度冲突、非静态要求
    ├── PDGCScopeError          (ValueError)           非法跨作用域捕获（如 cond 捕获外部 TracedArray）
    ├── PDGCCompileError        (RuntimeError)         编译/降级/工作区不足/后端不支持错误
    └── PDGCBoundsError         (IndexError)           负数动态维或 gather/scatter/CSC 索引越界
```

准备好后，从第一块基石开始：[第 1 章：严格类型系统、混合形状与 PyTree 扁平布局](01_typing_and_hybrid_shapes.md)。
