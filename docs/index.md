---
hide:
  - toc
---

# PDGC 核心实现完全教程

**Partially Dynamic Graph Compilation for Real-Time Robotic Computation and Optimization**

面向机器人运动规划、最优控制（MPC）、非线性最小二乘与因子图优化的 **Python 优先部分动态图编译器与通用优化求解器库**（纯 PyPI 依赖 `numpy>=1.24`、`scipy>=1.11`、`llvmlite>=0.42`）。

本站点基于 `pdgc` 最新全仓源码（5 层架构、约 6.3 万行代码）编写，提供 **11 章系统化中文实现教程**，帮助你仅通过网页阅读就能完整掌握从 `HybridShape` 类型系统到 CPU LLVM / 零工具链 CUDA（NVPTX64）后端与全系列融合求解器的全部内部原理。

[开始系统学习（教程总览）](zh-CN/README.md){ .md-button .md-button--primary }
[直奔第 1 章：基石层](zh-CN/01_typing_and_hybrid_shapes.md){ .md-button }
[GitHub 源码仓库](https://github.com/hjd-hitsz/pdgc){ .md-button }

---

## 核心技术全景

<div class="grid cards" markdown>

-   **部分动态图编译（PDGC）**

    ---

    外层批/时域/拓扑轴（$B, T, V, E$，支持 `B == 0`）保持运行时符号 `SymDim`，内层静态物理维按 `64/8` 预算展开或自适应切分——一次编译，跨任意动态规模零重编译复用。

    [→ 第 1–3、5 章](zh-CN/01_typing_and_hybrid_shapes.md)

-   **图级自动微分与隐式 KKT**

    ---

    覆盖 VJP/JVP、FoR HVP/Hessian、分支零泄漏 `cond`、`scan` 两步 BPTT、`@custom_jvp` 自动线性转置，以及零重分解可微 QP（`pg.qp_solve` / `pg.qp_solve_sparse`）。

    [→ 第 4 章](zh-CN/04_autodiff_and_implicit_diff.md)

-   **CPU LLJIT 与零工具链 CUDA**

    ---

    CPU 侧无 `-ffast-math` 显式 SIMD、无 GIL 多线程与 `cython_blas`/`cython_lapack` 零依赖接入；GPU 侧直出 `nvptx64` PTX + 20 个纯 IR 超越函数 + 融合批扫描，零 `nvcc` 依赖。

    [→ 第 6–7 章](zh-CN/06_cpu_llvm_runtime_and_linalg.md)

-   **稀疏线代、12 个融合求解器与 QP 家族**

    ---

    自动稀疏发现与四层原生结构化线代（QDLDL/SQD-QDLDL、块/带状 $LDL^\top$、广义 Riccati）；12 个通用求解器全原生融合（含稠密/稀疏 SQP）；`ParametricQP` 四路自动结构融合。

    [→ 第 8–10 章](zh-CN/08_sparse_and_structured_linalg.md)

</div>

---

## 一张图看懂 `PDGC` 全链路

```mermaid
flowchart LR
    Py["1. 纯 NumPy 函数\n(cond / scan / vmap)"] --> Trace["2. 两遍追踪\nTracedArray + DimInference"]
    Trace --> TG["3. Tier-1 IR\nTensorGraph (33 Ops)"]
    TG --> AD["4. 图级变换\nVJP / JVP / BPTT / vmap_lift"]
    AD --> Opt["5. 优化与结构发现\noptimize_graph + 稀疏/QP 发现"]
    Opt --> Lower["6. 自适应切分与降级\n_axis_plan + cluster + lower"]
    Lower --> KIR["7. Tier-2 IR\nKernelIR (4 Stages)"]
    KIR --> CPU["8a. CPU LLJIT\nSIMD · BLAS · QDLDL · 融合求解器"]
    KIR --> GPU["8b. CUDA NVPTX64\n纯 IR 数学库 · 批式求解器"]
    KIR --> Interp["8c. 双级参考解释器\n对拍基准 · 兜底执行"]
```

---

## 五大模块 11 章学习路径

<div class="grid cards" markdown>

-   **一、基石与前端建模（第 1–2 章）**

    ---

    - [第 1 章：类型系统、HybridShape 与 PyTree 扁平布局](zh-CN/01_typing_and_hybrid_shapes.md)
    - [第 2 章：前端追踪、DimInference、NEP-18 与控制流](zh-CN/02_frontend_tracing_and_ops.md)

-   **二、IR、自动微分与优化降级（第 3–5 章）**

    ---

    - [第 3 章：两级 IR 设计与 49 种标量算子注册表](zh-CN/03_two_tier_ir.md)
    - [第 4 章：图级自动微分、Scan BPTT 与隐式 KKT](zh-CN/04_autodiff_and_implicit_diff.md)
    - [第 5 章：图优化、vmap 提升与自适应降级](zh-CN/05_passes_optimization_and_lowering.md)

-   **三、CPU LLVM 与零工具链 CUDA 后端（第 6–7 章）**

    ---

    - [第 6 章：CPU C ABI、LLJIT、SIMD、无 GIL 并行与分层线代](zh-CN/06_cpu_llvm_runtime_and_linalg.md)
    - [第 7 章：零工具链 CUDA（NVPTX64）后端与单核融合求解器](zh-CN/07_zero_toolkit_cuda_backend.md)

-   **四、稀疏线代、求解器与 QP 家族（第 8–10 章）**

    ---

    - [第 8 章：稀疏模式发现与四层原生结构化线代引擎](zh-CN/08_sparse_and_structured_linalg.md)
    - [第 9 章：12 个通用非线性求解器与单模块融合](zh-CN/09_fused_nonlinear_solvers.md)
    - [第 10 章：QP 求解器家族与四路声明式结构融合](zh-CN/10_qp_family_and_structured_fusion.md)

-   **五、验证工程与二次开发（第 11 章）**

    ---

    - [第 11 章：验证工具、8 个机器人学案例、抗 DCE 基准与扩展指南](zh-CN/11_testing_examples_and_contributing.md)

-   **English Architecture Specs**

    ---

    - [IR & Layering Invariants](architecture/ir_invariants.md)
    - [LLVM ABI, SIMD, Multithreading & Caching](architecture/llvm_abi_and_simd.md)
    - [Sparse QDLDL, Structured QP & Native Solver Fusion](architecture/sparse_qdldl_and_solvers.md)

</div>
