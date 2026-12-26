# 第 10 章：二次规划（QP）求解器家族与四路声明式结构融合

> [目录](README.md) · 上一章：[第 9 章：通用非线性优化求解器库与单模块原生融合架构](09_fused_nonlinear_solvers.md) · 下一章：[第 11 章：验证工程、机器人学实战案例、基准框架与二次开发指南](11_testing_examples_and_contributing.md)

**本章涉及源码**（约 10,800 行）：

- 前端 QP 家族：`src/pdgc/solvers/qp/` 全部 10 个文件（`types.py`、`solver.py`、`parametric.py`、`batched.py`、`_native_qp_runner.py`、`_cuda_qp_runner.py`、`_parametric_plan.py`、`_parametric_runners.py`、`_qp_registry.py`、`_structured_eq.py`）
- 声明式 QP 结构自动发现：`src/pdgc/compiler/passes/qp_structure.py` 及 `_qp_*.py`（共 10 个文件）
- LLVM 原生 QP 发射器：`llvm/_solver_qp_dense*.py`、`llvm/_solver_qp_sparse*.py`、`llvm/_sparse_qp_ops.py`、`llvm/_solver_qp_batched.py`、`llvm/_solver_qp_fused*.py`（共 22 个文件）

**本章目标**：完整掌握 `PDGC` 专为实时机器人控制与轨迹规划打造的三大 QP 求解器（矩阵模式 `QP`、声明式图编译 `ParametricQP`、多线程/GPU 批式 `BatchedQP`），深入理解其核心算法 **HS-SSN-ALM**（半光滑牛顿增广拉格朗日）、`admm_polish` 缓存分解，以及 `ParametricQP` 独创的**四路声明式结构自动发现与零重编译融合**（`dense_fused` / `banded_fused` / `sparse_fused` / `chain_fused`）。

---

## 10.1 统一数学形式、选项与三大入口

`PDGC` 的 QP 家族统一求解如下带双边线性约束与盒约束的凸二次规划标准型：

$$\min_{x \in \mathbb{R}^n} \;\frac{1}{2} x^\top P x + q^\top x \qquad \text{s.t.} \quad l \le A x \le u, \quad l_x \le x \le u_x$$

（当某一行满足 $l_i = u_i \in (-\infty, +\infty)$ 时自动识别为等式约束；无界端用 $-\infty$ / $+\infty$ 表示。）

### 核心数据类型与默认选项（`src/pdgc/solvers/qp/types.py`）

- **`QPStatus(Enum)`**（对应原生返回码）：`CONVERGED` (`0`)、`MAX_ITER` (`1`)、`PRIMAL_INFEASIBLE` (`2`)、`DUAL_INFEASIBLE` (`3`)、`BOUNDS_ERROR` (`5`)、`NUMERIC_ERROR`（其余）。
- **`QPOptions`** 全部 11 项默认值：
    - `max_outer=50`、`max_inner=40`、`eps_abs=1e-8`、`eps_rel=1e-8`
    - `sigma_init=1e-6`（原始近端正则）、`rho_init=1.0`（不等式罚因子）、`delta_init=1e-4`（等式对偶正则）
    - `ruiz_iters=10`（Modified Ruiz 均衡轮数）
    - `solve_mode="ssn"`（可选 `"ssn"` 或稀疏专用 `"admm_polish"`）
    - `linear_solver="auto"`（`"auto" | "dense" | "qdldl" | "block_ldl" | "banded" | "chain" | "pcg"`）
    - `backend="llvm"`（`"llvm"` 或 `BatchedQP` 支持 `"cuda"`）
- **`QPResult`**：除 `(x, y, z, value, primal_residual, dual_residual, num_outer_iters, num_inner_iters, status, converged, active_in, active_box)` 及 4 项遥测外，当调用 `solve(..., retain_kkt=True)` 时还会返回 **`kkt_cache`**（稠密为 `(l_out, dinv_out)`，稀疏为 `(sym, lx_out, dinv_out)`），供第 4 章的隐式 KKT 微分直接复用！

三大入口的分工一目了然：

1. **`pg.QP`**：用户手头已有稠密/稀疏矩阵 $(P, q, A, l, u, l_x, u_x)$，支持原地 `update(...)`、热启动 `QPWarmStart`、`admm_polish` 与静态结构化等式求解。
2. **`pg.ParametricQP`**：**零手工拼矩阵**！用户直接用纯 NumPy 写目标函数与约束函数（含动态时域 $T$ 或控制点数 $V$），编译器自动求导验证二次/仿射性并分派到 4 条单模块融合路径。
3. **`pg.BatchedQP`**：一次并行解 $B$ 个独立 `(n, m)` 稠密 QP（如 CBF 安全滤波器），CPU 走无 GIL 多线程 `*_range`，GPU 走单核设备常驻 `cuda_fused`。

---

## 10.2 核心算法全解：HS-SSN-ALM、Ruiz 均衡与不可行证书

源码位置：`llvm/_solver_qp_dense*.py`、`llvm/_solver_qp_sparse*.py`、`llvm/_sparse_qp_ops.py`

与单纯依赖一阶分裂（高精度迭代极慢）的 ADMM 或单纯依赖内点法（难热启动）的 IPM 不同，`PDGC` 的默认主力算法是**带近端正则的半光滑牛顿增广拉格朗日法（HS-SSN-ALM）**：既支持亚毫秒级热启动，又能以二阶速度快速收紧到 $10^{-8}\sim 10^{-11}$ 精度！

```mermaid
flowchart TD
    Start["输入 (P, q, A, l, u, lx, ux) + 可选 QPWarmStart"] --> Ruiz["1. Modified Ruiz 均衡化 (默认 10 轮)\n求缩放向量 dx, dy 与目标缩放 c_sc\n大幅改善病态条件数"]
    Ruiz --> Outer["2. 外层 ALM 循环 (k = 0 .. max_outer-1)\n固定锚点 (x̄, ȳ, z̄) 与正则 (σ, ρ, δ)"]
    Outer --> Inner["3. 内层半光滑牛顿循环 (j = 0 .. max_inner-1)\n(a) 近端投影求活跃集 (act_in, act_box) 与 (ŷ, ẑ)\n(b) 仅当 (σ, ρ, δ, active_set) 变化时重分解 SQD KKT\n(c) 精确 1D 分段二次线搜索求最优步长 α"]
    Inner --> Check{"满足原始/对偶容差\n(eps_abs + eps_rel * scale)?"}
    Check -- "是" --> Done["反缩放返回 CONVERGED (rc=0)"]
    Check -- "否" --> Inf{"k >= 2 且触发\nFarkas 不可行证书?"}
    Inf -- "原始/对偶不可行" --> Fail["返回 PRIMAL/DUAL_INFEASIBLE (rc=2/3)"]
    Inf -- "否" --> Adapt["更新锚点 (x̄, ȳ, z̄)\n自适应调整 ρ (×10 / ÷2), δ (×0.1), σ (×0.1)"]
    Adapt --> Outer
```

核心工程亮点：

1. **Modified Ruiz 均衡化（`emit_ruiz_equilibrate_fn` / `emit_ruiz_equil_sparse_fn`）**：迭代缩放行列范数并限幅（稠密 `dx, dy` 限 `[1e-4, 1e4]`、`c_sc` 限 `[1e-6, 1e6]`；稀疏 `f64` 限 `[1e-8, 1e8]`），使数量级悬殊的动力学与位置约束拥有同一尺度的数值精度。
2. **精确一维分段二次线搜索（`emit_qp_line_search_fn` / `emit_qp_1d_linesearch_fn`）**：半光滑牛顿子问题的目标函数沿搜索方向是一维分段二次凸函数，其导数单调非降；LLVM 内直接通过区间套 + 保护型牛顿/割线/二分法精确找到 $g(\alpha) = 0$ 的全局最优步长，确保全局收敛。
3. **活跃集不变免重分解**：稀疏路径在连续两步半光滑牛顿中只要 `(sigma, rho, delta, act_in, act_box)` 没有任何一位翻转，**直接跳过 SQD-QDLDL 数值分解**复用上一步的 $(L, D^{-1})$ 做三角回代！
4. **稠密路径自动接 LAPACK**：在 `_solver_qp_dense_core.py` 中，当 `n + meq >= lapack_min_n (48)` 且非 NVPTX 时，自动用 `potrf`/`potrs`（无等式）或 `getrf`/`getrs`（有等式）；中小尺寸与 CUDA 上则走内联 SQD-$LDL^\top$（主元保护 `±1e-13` f64 / `±1e-6` f32）。
5. **Farkas 不可行与无界检测（`emit_qp_infeas_check_fn`）**：从外层第 2 步起自动检测对偶射线 $(dy, dz)$（原始不可行 `rc=2`）与原始射线 $dx$（对偶不可行/目标无下界 `rc=3`）。

---

## 10.3 矩阵模式 `QP`：`admm_polish` 跨更新缓存分解与原地 `update`

源码位置：`src/pdgc/solvers/qp/solver.py`、`_native_qp_runner.py`、`_qp_registry.py`、`llvm/_solver_qp_sparse_admm.py`

在高频滚动时域控制（如 100 Hz MPC）中，相邻两帧的矩阵 $P, A$ 往往不变，只改变参考轨迹线性项 $q$ 和边界 $(l, u, l_x, u_x)$：

- **原地更新 `qp.update(q=, l=, u=, lx=, ux=, P_data=, A_data=, P=, A=)`**：
    - 仅更新 `q/l/u/lx/ux` 时，既不重做 CSC 符号分析、也不重置已缓存的分解；
    - 更新 `P_data`/`A_data`（稀疏模式数值更新）时保留符号骨架，仅失效数值分解缓存；
    - 更新新结构 `P`/`A` 时按 CSC `indptr`/`indices` 的 BLAKE2b 哈希查 `_NativeQPRegistry._sym_cache`，仅当稀疏模式真变化时才重跑符号分析。
- **`solve_mode="admm_polish"`（稀疏专属高速热更新模式）**：
    - 先跑固定 KKT 矩阵的超松弛 ADMM 预热（松弛系数 $\alpha = 1.6$，等式罚因子 $\rho_{\text{eq}} = \min(1000\rho, 10^6)$，最多 `clamp(4 * max_outer, 40, 200)` 步，每 10 步检查收敛）；
    - **关键优势**：ADMM 阶段所用的稀疏 SQD-QDLDL 因子 `(lx_cache, dinv_cache)` 保存在 `QP` 实例上，只要未改 $P$/$A$，下一次 `update(q/l/u/lx/ux=...)` + `solve()` **零矩阵分解直接三角回代完成预热**！若 ADMM 已满足精确容差则直接结束，否则将温热解无缝交给 Ruiz + HS-SSN-ALM 精修到 $10^{-8}$！

---

## 10.4 声明式图编译 `ParametricQP` 与四路结构自动融合

源码位置：`src/pdgc/solvers/qp/parametric.py`、`_parametric_runners.py`、`compiler/passes/qp_structure.py`（及 9 个 `_qp_*.py`）、`llvm/_solver_qp_fused*.py`

这是 `PDGC` 区别于 OSQP / Clarabel / CasADi 最惊艳的创新之一：**用户无需把机器人学模型手工拆成 $P, q, A, l, u$ 稀疏三元组**！直接把参数化目标 `obj_fun(x, *theta)`、等式 `eq_fun(x, *theta)`、不等式 `ineq_fun(x, *theta)` 与动态维度 `dynamic_axes` 传给 `ParametricQP`：

1. **自动微分提取与线性/二次性严格验证**：编译器联合追踪全部函数，提取目标 Hessian $P$、梯度 $q$、常数项 $c_0$ 以及约束雅可比 $A$ 与偏移 $b$，并通过 **`assert_no_x_dep`** 严格证明 $P$ 和 $A$ 不依赖决策变量 $x$（若写了非二次目标或非线性约束，编译期立刻 Fail-Fast 报错而非静默近似！）。
2. **常量矩阵提升（Constant Hoisting）**：自动识别不依赖运行时参数 $\theta$ 的静态 $P$ 或 $A_k$ 块（`p_is_const` / `a_is_const`），只在编译期预计算一次，运行时免重算！
3. **四路自动分派架构（`discover_sparse_qp_structure(..., normal_fold_max_dim=16)`）**：

```mermaid
flowchart TD
    Spec["ParametricQP(obj, eq, ineq, bounds)\n联合追踪 + optimize_graph"] --> Check{"决策变量 x 的结构?"}
    Check -- "全部叶子为静态形状" --> P1["路径 1: dense_fused (QPDensePlan)\n常量 P/A 提升 + eval_ir + __qp_dense_core\n单模块 ffi_calls = 1"]
    Check -- "双动态叶子 ((Tp1, d_z), (T, d_w))\n且含 1 条动力学等式 (±I 识别)" --> P4["路径 4: chain_fused (QPChainPlan)\n4 类不等式通道 (stage/vertex_z/init_z/term_z)\n活跃不等式折叠进 (Q,S,R) + 零符号广义 Riccati SSN"]
    Check -- "单动态顶点叶子 (V, d_x)" --> Band{"所有约束均非 saddle\n且最大块带宽 max_bw <= 16?"}
    Band -- "是 (如 B 样条走廊)" --> P2["路径 2: banded_fused (QPBandedPlan)\n活跃不等式正规方程直接折叠进 (V, b+1, d_x, d_x)\n+ 零符号带状块 LDLᵀ"]
    Band -- "否 (含等式 / 全局约束 / 大团)" --> P3["路径 3: sparse_fused (QPSparsePlan)\n按 normal_fold_max_dim=16 自适应分流：\n小局部不等式 -> 折叠进 primal P (local_terms)\n等式/大团/全局约束 -> 留鞍点块 (saddle_terms)\n+ 缓存符号 SQD-QDLDL"]
```

### 深入理解四条融合路径的精髓

1. **`dense_fused`（`_qp_dense_extract.py` + `_solver_qp_fused.py`）**：
    把静态多叶子决策变量拼接为扁平 $n$ 维，常量 `P`/`A` 由 `InterpreterKernel` 在编译期求值缓存，运行时 LLVM 内核仅算随 $\theta$ 变化的动态部分，平移 $l/u \leftarrow l - b, u - b$ 后直接在同模块调用 `__qp_dense_core`。
2. **`banded_fused`（`_qp_sparse_extract.py` + `_solver_qp_fused_banded*.py`）**：
    - 自动检测所有目标项与局部不等式项的相对块偏移最大半带宽 `max_bw`；当无鞍点项且 `max_bw <= 16` 时命中本路径！
    - **正规方程折叠（Normal-Equation Folding）**：内层每步半光滑牛顿不必把成百上千条走廊半空间约束扩成巨大的鞍点矩阵——`emit_banded_active_kkt` 只对当前活跃的局部不等式行 $r$，把 $\rho\, a_r a_r^\top$ **直接累加回 `(V, b+1, d_x, d_x)` 带状块张量**，随即调用第 8 章的零符号带状块 $LDL^\top$ 求解！哪怕控制点数 $V$ 每帧都在变，**零符号分析、零重编译、单次 FFI**。
3. **`sparse_fused`（`_qp_sparse_terms.py` + `_solver_qp_fused_sparse*.py`）**：
    - 独创的**自适应混合“正规方程折叠 + 鞍点块”划分**（阈值 `normal_fold_max_dim = 16`）：
        - 局部维度 $0 < d_{\text{loc}} \le 16$ 的局部不等式进入 `local_terms`：活跃时通过预计算的 `local_kkt_smaps` 直接把 $\rho\, a_u a_v$ 折叠进 primal $P$ 块，大幅缩减 KKT 矩阵维度与填充；
        - 等式约束、全局跨所有顶点的约束（`is_global=True`）以及局部维 $> 16$ 的稠密团约束进入 `saddle_terms`：留在鞍点块（等式对角移位 $-\delta$，活跃鞍点不等式移位 $-1/\rho$，非活跃置 $-1$），避免大团外积把 $P$ 填满！
    - 拓扑符号 `SparseFusedSymbolic` 缓存在 `ShapePolyCache(16)`，由 SQD-QDLDL（带活跃集不变免重分解）求解。（注：此融合路径故意跳过 Ruiz 缩放，取 `c_sc = 1.0`。）
4. **`chain_fused`（`_qp_chain_match.py` / `_qp_chain_extract.py` / `_qp_chain_ineq.py` + `_solver_qp_fused_chain*.py`）**：
    - 双向自动试探 `(z, w)` 角色顺序，识别 `z: (Tp1, d_z)` 与 `w: (T, d_w)`（验证 `Tp1 == T + 1`）；
    - 自动检验动力学等式满足 $\partial \text{dyn}/\partial z_{t+1} = \pm I$（`atol=1e-7`）与可选初态等式 $\partial \text{init}/\partial z_0 = \pm I$，归一化提取 $(F_t, G_t, c_t, z_{\text{init}})$；
    - 自动将不等式归类到 4 种通道：`stage`（步间）、`vertex_z`（逐顶点状态，自动拆给每步与终端）、`init_z`、`term_z`；
    - 内层 SSN 用 `emit_chain_assemble_hessian` 把所有活跃不等式与盒约束直接折叠进 $(Q_t, S_t, R_t)$，再调用第 8 章的零符号 $O(T)$ 广义 Riccati 求解牛顿步！
5. **共享模块内不可行检测**：四路融合全部接入 `_solver_qp_fused_infeas.py`（链式见 `_solver_qp_fused_chain_ssn.py`），外层第 2 步起检测原始/对偶不可行射线（`eps_inf = 1e-4` f32 / `1e-7` f64）。

---

## 10.5 批式 `BatchedQP`：CPU 多线程 vs CUDA 设备常驻

源码位置：`src/pdgc/solvers/qp/batched.py`、`_native_qp_runner.py`、`_cuda_qp_runner.py`、`llvm/_solver_qp_batched.py`、`cuda/solver_emit.py`

`BatchedQP(n, m, dtype=np.float64, backend="llvm" | "cuda")` 针对固定单题尺寸 `(n, m)`、运行时动态批大小 $B$ 的大批独立 QP（如批量 CBF 安全滤波器）：

- **CPU 路径（`backend="llvm"`）**：按 `(n, m, dtype)` 特化编译一次（含 `*_range` 入口），经 `dispatch_range_chunks` 释放 GIL 多核并行，每个线程独立持有工作区循环调用内联 `__qp_dense_core`（`execution_mode="native_fused"`）。
- **GPU 路径（`backend="cuda"`）**：按 `(n, m, dtype, device_id)` 缓存在 `_CUDAQPRegistry._batched_cache`，单核启动 `grid_x = ceil(B / block_size)`（1 线程解 1 个 QP，每线程步幅 `align64(qp_dense_workspace_bytes)`，`execution_mode="cuda_fused"`, `ffi_calls=1`）；当输入 `q` 为 `DeviceArray` 或 `__cuda_array_interface__` 时自动启用**全程设备常驻模式**（零 H2D/D2H 拷贝，输出 `(x, y, z)` 保持在显存返回 `DeviceArray`）。

---

## 10.6 本章源码精读清单 & 思考题

建议按顺序精读这 5 组核心文件：

1. `src/pdgc/solvers/qp/types.py` 与 `solver.py`
2. `src/pdgc/compiler/runtime/llvm/_solver_qp_dense_inner.py` 与 `_solver_qp_sparse_admm.py`
3. `src/pdgc/compiler/passes/qp_structure.py` 与 `_qp_sparse_extract.py`
4. `src/pdgc/compiler/passes/_qp_chain_match.py` 与 `llvm/_solver_qp_fused_chain_ssn.py`
5. `src/pdgc/solvers/qp/batched.py` 与 `_cuda_qp_runner.py`

**思考题**：

1. **在 `ParametricQP` 的 `sparse_fused` 路径里，为什么不把所有不等式都折叠进正规方程 $P$，而要设一个 `normal_fold_max_dim = 16` 把大团或全局不等式留在 `saddle_terms`？**
    - *提示*：一条耦合 $k$ 个局部标量的不等式折叠进 $P$ 会产生一个 $k \times k$ 的稠密外积团 $\rho\, a a^\top$。若是一条耦合全部 $V=500$ 个顶点的全局约束，折叠进 $P$ 会直接把稀疏 $P$ 变成完全稠密矩阵（$O(N^2)$ 填充）；留在鞍点块则只增加 1 行/列稀疏边，保住 $O(\text{nnz})$ 稀疏度！
2. **为什么 `QP(solve_mode="admm_polish")` 在连续 MPC 控制中特别快，但用户修改了 `A_data` 之后它必须置 `_factor_valid = 0`？**
    - *提示*：固定罚参数的 ADMM 每次迭代的 KKT 系数矩阵只取决于 $(P, A, \sigma, \rho)$，与 $(q, l, u, l_x, u_x)$ 无关，因此跨帧更新参考轨迹与边界时可以完全复用缓存的 `(lx_cache, dinv_cache)`；一旦 $P$ 或 $A$ 数值改动，矩阵因子失效，必须重新数值分解（但 CSC 稀疏拓扑未变时仍可跳过符号分析）。
3. **如果用户在 `ParametricQP` 里不小心把一个非线性约束 `np.sum(x**2) <= 1.0` 传进了 `ineq_fun`，会在哪一步被拦截？**
    - *提示*：在结构提取阶段（`_qp_dense_extract.py` / `_qp_sparse_terms.py` / `_qp_chain_ineq.py`）对约束求雅可比 $A$ 后，会立刻调用 `assert_no_x_dep` 检验 $A$ 是否仍依赖决策变量 $x$；发现依赖立刻抛 `PDGCCompileError`（非线性约束应改用第 9 章的 `SQP` 或 `AugmentedLagrangian`）。

---

下一章：[第 11 章：验证工程、机器人学实战案例、基准框架与二次开发指南](11_testing_examples_and_contributing.md)
