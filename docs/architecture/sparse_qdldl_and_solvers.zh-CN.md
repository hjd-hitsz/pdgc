# 零基础读懂 `PDGC`（三）：稀疏 QDLDL、结构化 QP 与原生求解器融合

> 对应英文规范：[English](sparse_qdldl_and_solvers.md) · 上一篇：[（二）LLVM ABI、SIMD、多线程与两级缓存](llvm_abi_and_simd.zh-CN.md)

读完前两篇，你已经知道怎么把一个函数编译成极快的本地机器码了。那做数值优化时，是不是把目标函数和梯度 `@pg.jit` 一下，然后丢给 `scipy.optimize.minimize` 或 Python 写的 L-BFGS 循环就够快了呢？

**在小到中等规模的实时规划问题里，远远不够！** 这一篇会带你彻底看懂 `src/pdgc/solvers/` 和 `compiler/runtime/llvm/_solver_*.py` 背后最硬核的三大绝活：

1. **单模块原生求解器融合（`native_fused`）**：把整个优化器循环（包括全部 12 个通用/非线性求解器——现已涵盖稠密与稀疏 `SQP`）搬进 LLVM 机器码，消灭每一步迭代的 Python 往返开销；
2. **SQD-QDLDL + JIT 块 SQD-$LDL^\top$ + 零符号分析带状/链式消元**：不用装任何 C++ SuiteSparse，纯靠 PyPI 包就能高速求解正定/拟定鞍点 KKT 系统、SLAM 因子图与时序控制链；
3. **完整的 QP 求解器家族（`solvers/qp/`）与零重分解隐式 KKT 微分**：覆盖矩阵模式 `QP`、图编译结构化 `ParametricQP`、多线程批式 `BatchedQP`，以及复用前向分解的 `pg.qp_solve` / `pg.qp_solve_sparse`。

---

## 1. 为什么要做“单模块融合”？看清 `ffi_calls = 1` 的威力

想象一个 50 维的机器人轨迹优化问题：用 LLVM 算一次目标值+梯度（Oracle）只需要 **3 微秒**，但用 Python 跑一轮线搜索、L-BFGS 双循环、判断收敛、再跨一次 ctypes FFI 调回机器码，光 Python 解释器调度就要吃掉 **30~80 微秒**——“算得比调度快 20 倍”，整套优化 90% 的时间全浪费在 Python ↔ C 的来回折腾上！

`PDGC` 的解法非常彻底：

> **既然目标函数、梯度、Hessian-向量积（HVP）都已经变成了 LLVM IR，那干脆把 L-BFGS / Newton / Levenberg-Marquardt / ALM / SQP 以及底层 QP 的整个迭代循环也直接写成 LLVM IR，和 Oracle 塞进同一个 LLVM Module 里编译！**

对比一下两种执行路径：

```mermaid
flowchart LR
    Req["用户调用 solver.run(x0, *args)"] --> Bridge["DefaultOracleCompiler (_compiler_bridge.py)"]
    Bridge --> Check{"backend == 'llvm' 且无 Python custom_op?"}
    Check -- "否" --> Fallback["compiled_oracle 或 python_fallback (Python 跑外循环)"]
    Check -- "是 + 有原生发射器" --> Fuse["Oracle (internal=True) + 求解器外循环 → 同一 LLVM Module"]
    Fuse --> Native["native_fused 模式 (ffi_calls = 1, python_callbacks = 0)"]
```

而且你可以随时亲自验收，绝不玩黑盒——每个 `SolverResult`（`src/pdgc/solvers/base.py`）、`QPResult` 与 `BatchedQPResult`（`src/pdgc/solvers/qp/types.py`）都自带 **4 个诚实的遥测字段**：

- **`execution_mode`**：
  - `"native_fused"`：最理想状态，整个求解过程在单一 LLVM 模块里一口气跑完。
  - `"compiled_oracle"`：Oracle 是编译好的机器码，但求解器外循环跑在 Python（例如传入了自定义 `qp_subsolver` / `hess_fun` 等回调）。
  - `"python_fallback"`：使用了解释器后端或纯 Python `custom_op`。
- **`ffi_calls`**：Python 跨越到原生代码的次数。单线程 `native_fused` 永远是 **`1`**（空问题 `x.size == 0` 或 `batch == 0` 直接短路为 `0`；多线程批式求解器按线程分块所以 `> 1`）。
- **`python_callbacks`**：求解期间回到 Python 执行用户代码的次数。`native_fused` 下严格为 **`0`**（哪怕你的目标函数里嵌了动态时域 `pg.scan` 和 `@pg.custom_vjp`，照样是 `0`！）。
- **`compile_count`**：该求解器实例触发编译的次数。改变动态批维（如障碍物数、预测步数 `T`、因子图边数 `E`）后再次 `solver.run(...)`，这个数字依然保持为 **`1`**。

> **用法小贴士**：所有 12 个通用求解器和 QP 家族都支持像 JAX/SciPy 一样**直接传选项关键字参数**（例如 `pg.LBFGS(loss, max_iter=200, tol=1e-6, gtol=1e-6)`，默认可在 `SolverOptions` 查到：`max_iter=200`、`tol=1e-6`、`gtol=1e-6`、`xtol=1e-9`、`ftol=1e-12`、`backend="llvm"`；QP 选项在 `QPOptions`：`max_outer=50`、`max_inner=40`、`eps_abs=1e-8`、`eps_rel=1e-8`、`sigma_init=1e-6`、`rho_init=1.0`、`delta_init=1e-4`、`ruiz_iters=10`、`solve_mode="ssn"`、`linear_solver="auto"`、`backend="llvm"`），不必每次手动套一层 Options 对象。

---

## 2. 非线性最小二乘里的“稀疏魔法”：因子图为什么不能直接算稠密 $J^\top J$？

源码位置：`src/pdgc/compiler/passes/sparse_pattern.py`、`src/pdgc/compiler/passes/_sparse_symbolic.py`

做 SLAM 位姿图优化或轨迹优化时，问题通常写成最小化一堆残差的平方和：
$$\min_{x} \frac{1}{2} \sum_{e=1}^{E} \| r_e(x) \|_2^2$$

高斯-牛顿（Gauss-Newton）和 Levenberg-Marquardt（LM）每一步都要解一个线性方程组：
$$(J^\top J + \lambda I)\,\Delta x = -J^\top r$$

**初学者的直觉痛点**：
假设地图里有 $V = 1000$ 个机器人位姿，每个位姿是 3 维 $(x, y, \theta)$，决策变量总维度就是 $N = 3000$。如果傻傻地把全局矩阵 $H = J^\top J$ 存成一个 $3000 \times 3000$ 的稠密数组：
- 光存这一个矩阵就要 72 MB，做一次稠密分解更是 $O(N^3)$ 级别，慢得根本没法实时跑。
- 可实际上，每条里程计或回环边 $e$ **只连接 2 个位姿节点**！绝大多数位姿之间没有任何直接约束，$H$ 矩阵里超过 **99% 的元素都是 `0`**！

`PDGC` 会自动帮你完成下面三步“零人工建图”的稀疏编译，你只需要像写普通 NumPy 一样用索引取节点（比如 `poses[i]`、`poses[j]`）：

1. **自动发现稀疏结构（`discover_sparse_gn_structure`）**：
   - 分析你的残差计算图：只要决策变量是单个动态顶点数批数组 `x`（形状 `(V, d_x)`），且每条残差通过直接索引、`GATHER`（如 `x[edge_i]`）或 `GATHER_WINDOW`（如轨迹滑窗 `x[t : t+4]`）读取局部顶点，编译器就会自动识别出每条边只依赖哪几个局部小块，产出 `SparseGNPlan`。
2. **只对局部小块求雅可比（`build_sparse_gn_kernel_ir`）**：
   - 绝对不构造全局 $N \times N$ 矩阵！对于每条动态边 $e$，只在局部收集出来的那两三个变量块上求小雅可比 $J_e$，直接在融合的 `BatchLoop` 里算出局部梯度和上三角小块 $J_e^\top J_e$。
3. **1D 扁平散射组装（`CSCSparseAccum`）**：
   - 每条边提前拿到一张轻量的地址映射表 `scatter_map_buf`，告诉它“你算出来的这几个上三角数字，直接加到压缩稀疏列数组 `H_data` 的哪几个下标里”。组装复杂度严格 $O(\text{nnz})$，而且执行前 `KernelIR.gather_bounds()` 会自动做越界校验。

---

## 3. 不用装 SuiteSparse：SQD-QDLDL、块 SQD-$LDL^\top$ 与零符号带状/链式消元

源码位置：`src/pdgc/compiler/passes/_sparse_symbolic.py`、`src/pdgc/compiler/passes/_block_symbolic.py`、`src/pdgc/compiler/runtime/llvm/_sparse_ldl_emit.py`、`src/pdgc/compiler/runtime/llvm/_block_ldl_emit.py`、`src/pdgc/compiler/runtime/llvm/_banded_ldl_emit.py`、`src/pdgc/compiler/runtime/llvm/_chain_riccati_emit.py`

有了稀疏压缩格式（CSC）的矩阵，接下来怎么在不依赖任何 C++ 外部库的前提下快速解正定方程和不定鞍点 KKT 方程？`PDGC` 按问题结构提供了四层原生 LLVM 线性代数核：

```mermaid
flowchart TD
    Topo["图拓扑（边连接关系）首次出现"] --> RCM["1. RCM 带宽重排（SciPy）"]
    RCM --> Sym["2. QDLDL / 块符号分解（_sparse_symbolic.py / _block_symbolic.py）"]
    Sym --> Cache["按拓扑缓存符号骨架（ShapePolyCache）"]
    Cache --> Loop["3. 单一 LLVM Module 主循环（ffi_calls = 1）"]
    subgraph NativeModule["单一 LLVM Module"]
      Loop --> Asm["组装 CSC 矩阵与梯度（__oracle_sparse_gn 等）"]
      Asm --> Num["数值 LDLᵀ / SQD-QDLDL 分解或对称 CSC + Jacobi PCG"]
      Num --> Pivot{"对角主元异常（非正定/非有限）?"}
      Pivot -- "是" --> Damp["留在机器码内增大阻尼 λ 或正则化重试"]
      Damp --> Num
      Pivot -- "否" --> Step["三角回代并评估试探步"]
      Step --> Loop
    end
```

用大白话理解这 4 套核心分解：

1. **RCM 排序 + 标量 QDLDL（SPD 正定）**：
   - `analyze_sparse_pattern` 先用 `scipy.sparse.csgraph.reverse_cuthill_mckee` 重排顶点减小填充，再用 `qdldl_symbolic` 算出消去树 `etree` 与 `Lp`/`Li`；数值分解（`emit_qdldl_factor_fn`）和三角回代（`emit_qdldl_solve_fn`）全在 LLVM 内完成。遇到 $D_k \le \varepsilon$ 或 `NaN`/`Inf` 直接留在机器码里增大阻尼 $\lambda$ 重试。同一模块还内置对称 CSC 矩阵向量乘和 Jacobi PCG（`emit_csc_sym_spmv_fn`、`emit_csc_sym_pcg_fn`）。
2. **SQD-QDLDL（对称拟定鞍点 KKT）**：
   - QP 与稀疏 SQP 的等式约束会产生**带正负主元符号**的鞍点 KKT 系统。`emit_sqd_qdldl_factor_fn` 引入每列符号向量 `col_signs`、对角偏移 `diag_shift_p` 与主元下界正则化 `eps_reg`，在不做主元重排的前提下稳定分解对称拟定（SQD）矩阵。
3. **JIT 块 SQD-$LDL^\top$（`_block_ldl_emit.py` / `_block_sqd_factor_emit.py`）**：
   - 面向固定块大小 `d` 的块稀疏矩阵，配合 `BlockSymbolicFactor`（`analyze_block_sparse_pattern`），对角块复用稠密带符号 $L D L^\top$ 内核（`_dense_ldlt_emit.py`），直接导出 `emit_block_sqd_ldl_factor_fn`、`emit_block_sqd_ldl_solve_fn`、`emit_block_sqd_ldl_module`。
4. **零符号分析带状块 $LDL^\top$ 与广义 Riccati**：
   - **带状块 $LDL^\top$（`_banded_ldl_emit.py`，由 `_block_ldl_emit.py` 再导出）**：直接处理 `(V, b+1, d, d)` 下带块张量，**完全省去符号分解与消去树遍历**；
   - **广义 Riccati（`_chain_riccati_emit.py` / `_chain_riccati_bwd_emit.py`）**：直接解动态时域 `T`、状态/控制块维 `(d_z, d_w)` 的链式 KKT 系统（支持 `fix_z0` 及正则化 `sigma`/`delta`），复杂度 $O(T(d_z+d_w)^3)$，同样零符号分析。
5. **兜底路径**：当跑在 `compiled_oracle` / `python_fallback` 模式（如 `backend="interpreter"` 或带盒约束最小二乘）时，`SparseLinearSolver`（`src/pdgc/solvers/linear/sparse.py`）回退到 SciPy `splu`。

---

## 4. 二次规划家族（`src/pdgc/solvers/qp/`）

除了 12 个通用/非线性求解器，`PDGC` 还在 `pdgc.solvers.qp` 与顶层 `pdgc` 导出了完整的原生 QP 家族（`QP`、`ParametricQP`、`BatchedQP` 及类型 `QPOptions`、`QPProblem`、`QPWarmStart`、`QPResult`、`BatchedQPResult`、`QPStatus`、`ParametricQPPlan`）：

| 入口 | 模块 | 核心机制与能力 |
| --- | --- | --- |
| **`QP`** | `qp/solver.py` | 矩阵模式稠密/稀疏 `HS-SSN-ALM`（`QPOptions` 默认：`max_outer=50`、`max_inner=40`、`eps_abs=1e-8`、`eps_rel=1e-8`、`sigma_init=1e-6`、`rho_init=1.0`、`delta_init=1e-4`、`ruiz_iters=10`、`solve_mode="ssn"`、`linear_solver="auto"`、`backend="llvm"`）。内置 Ruiz 均衡化（`emit_ruiz_equilibrate_fn` / `emit_ruiz_equil_sparse_fn`）、`QPWarmStart`、原地 `update(q=, l=, u=, lx=, ux=, P_data=, A_data=, P=, A=)`、稀疏缓存分解的 `solve_mode="admm_polish"`（`_solver_qp_sparse_admm.py` 的 `emit_qp_admm_warmup_fn`）、`retain_kkt=True`（返回 `QPResult.kkt_cache`），以及静态结构化等式求解 `solve_banded_eq` / `solve_block_sparse_eq` / `solve_chain_eq`（`_structured_eq.py`）。 |
| **`ParametricQP`** | `qp/parametric.py` | 声明式图编译 QP（返回 `ParametricQPPlan`）。由 `discover_sparse_qp_structure`（`compiler/passes/qp_structure.py`，默认 `normal_fold_max_dim=16`）自动分派到 4 条单模块 `native_fused` 路径（`_solver_qp_fused*.py`）：**`dense_fused`**（提升常量 `P`/`A` 块）、**`banded_fused`**（`emit_banded_active_kkt` 增量组装活跃正规方程 + 零符号带状块 $LDL^\top$）、**`sparse_fused`**（按 `normal_fold_max_dim` 自适应划分为正规方程 `local_terms` 与鞍点 `saddle_terms` + `SQD-QDLDL`）、**`chain_fused`**（识别 `((Tp1, d_z), (T, d_w))` 时序链 + 零符号广义 Riccati）。 |
| **`BatchedQP`** | `qp/batched.py` | 面向 `B` 个独立 `(n, m)` 稠密 QP 的 `solve_mode="ssn"` 批式求解器（`emit_batched_qp_module` / `emit_batched_qp_entries`），通过 `dispatch_range_chunks` 跑无 GIL 多线程 `*_range` 分块并行。 |

---

## 5. 零重分解隐式 KKT 微分

`compiler/autodiff/implicit.py` 中的 `implicit_vjp_graphs` 构造隐式微分所需的伴随最优性方程，而 `QP.solve(..., retain_kkt=True)` 会把前向活跃 KKT 分解缓存在 `QPResult.kkt_cache`（稠密 `(L, dinv)` 或稀疏 `(sym, lx_out, dinv_out)`）。可微前端算子 `pg.qp_solve` / `pg.qp_solve_sparse`（`src/pdgc/frontend/ops/qp_diff.py`）基于该复用机制，在反向传播时直接复用前向活跃 KKT 因子做三角求解（如配合预条件 GMRES），**无需重新分解 KKT 矩阵**。

---

## 6. 12 个通用/非线性求解器怎么选？全景速查与自动回退

`PDGC` 在 `src/pdgc/solvers/` 下提供了 **12 个开箱即用的通用/非线性求解器**，目前 **全部 12 个** 在默认 LLVM 后端下均直接支持单模块 `native_fused` 融合执行（`ffi_calls = 1`、`python_callbacks = 0`）：

### 无约束与盒约束优化（8 个，适合通用光滑标量目标函数）

| 求解器 | 适合什么场景 | 需要哪些 Oracle | 原生融合能力 |
| --- | --- | --- | --- |
| **`LBFGS`** | **首选通用默认**；中高维轨迹优化、带 `pg.scan` 的 MPC | `f`, `fg` | `native_fused`（Strong Wolfe / Armijo 线搜索，支持盒约束） |
| **`LBFGSB`** | 带上下界 `bounds=(lb, ub)` 的中高维优化 | `f`, `fg` | `native_fused`（底层复用 `_solver_lbfgs.py(..., has_bounds=True)`） |
| **`BFGS`** | 几十维以内的中小规模问题，比 L-BFGS 收敛步数更少 | `f`, `fg` | `native_fused`（Strong Wolfe / Armijo，支持盒约束） |
| **`BatchedBFGS`** | 同时独立求解 `B` 条互不耦合的小问题（如批量轨迹/IK） | `f`, `fg` | `native_fused`（1D 动态 `SymDim` 批，支持 `*_range` 多核并行） |
| **`DenseNewton`** | 维度很小（如 $\le 30$）、需要二阶极快收敛的静态变量问题 | `f`, `fg`, `hvp`（原生编译 `fgh`） | `native_fused`（静态决策变量，内置 Cholesky + 正则化） |
| **`BatchedNewton`** | 同时独立二阶求解 `B` 个小问题（如批量局部逆运动学 IK） | `f`, `fg`, `hvp`（批式 `fgh`） | `native_fused`（1D 动态 `SymDim` 批，支持 `*_range` 多核并行） |
| **`NewtonCG`** | 中大规模光滑问题，想用二阶曲率但不想存完整 Hessian | `f`, `fg`, `hvp` | `native_fused`（无约束，截断共轭梯度 + HVP） |
| **`TrustRegionNewtonCG`** | 强非凸、可能遇到负曲率（鞍点）的二阶优化 | `f`, `fg`, `hvp` | `native_fused`（无约束，Steihaug-Toint 信赖域 CG） |

### 非线性最小二乘（2 个，适合标定、轨迹拟合、SLAM 因子图）

| 求解器 | 适合什么场景 | 需要哪些 Oracle | 原生融合能力 |
| --- | --- | --- | --- |
| **`LevenbergMarquardt`** | **最小二乘首选**；带自适应阻尼 $\lambda$，初值不好也稳健 | `r`, `rj`, `gn`（或 `cg` 模式 `r`/`jvp`/`vjp`） | `native_fused`（无约束；自动走稀疏 QDLDL/PCG 或单静态块稠密） |
| **`GaussNewton`** | 初值较好、追求单步更激进收敛的最小二乘问题 | 同上 | `native_fused`（无约束；复用 `_solver_lm.py`，`solver_mode=1`） |

### 通用等式 / 不等式约束优化（2 个，适合避障、动力学约束 MPC）

| 求解器 | 适合什么场景 | 需要哪些 Oracle | 原生融合能力 |
| --- | --- | --- | --- |
| **`AugmentedLagrangian`** | 带等式 `eq_fun` / 不等式 `ineq_fun` / `bounds` 的轨迹优化（支持内嵌 `pg.scan`） | `f`, `fg`, `eq`, `ineq`, `alm_fg`（`newton_cg` 时再加 `alm_hvp`） | `native_fused`（内层选 `lbfgs`/`lbfgsb`，或无盒约束的 `newton_cg`） |
| **`SQP`** | 需要每步精确解二次规划（QP）子问题的紧约束问题（也支持 `residual_fun`） | `f`, `fg`, `eq`, `ineq` | `native_fused`（稠密静态与稀疏块结构均已融合：内联 LLVM QP 子问题 + 模块内弹性可行性恢复，`_solver_sqp*.py`） |

### 为什么我的求解器有时会从 `native_fused` 回退？

如果你检查 `res.execution_mode` 发现不是 `"native_fused"`，通常只会命中下面 5 条清晰规则之一：

1. **包含纯 Python 自定义算子或指定了解释器后端**：用了没有 C 函数指针（`c_fwd_addr == 0`）的 `custom_op`，或者手动设了 `backend="interpreter"`。
2. **传了用户手写的 Python 回调或不支持原生组合的选项**：例如手动传了 `grad_fun` / `value_and_grad_fun` / `jac_fun` / `eq_jac_fun` / `ineq_jac_fun` / `hess_fun` / `linear_solver` / `qp_subsolver` / `oracle_compiler`；或在没有原生边界投影的求解器（如 `DenseNewton`、`NewtonCG`、`LevenbergMarquardt`、`AugmentedLagrangian(inner_solver="newton_cg")`）上加了 `bounds`；或把 ALM 内层设为 `inner_solver="trust_region"`。（`SQP` 回退后的 `DefaultQPSubsolver` 仍会调用 LLVM 原生的 `run_dense_qp`。）
3. **问题结构超出原生融合前提**：例如给 `DenseNewton` 传了动态维度决策变量；给 `BatchedNewton`/`BatchedBFGS` 传了多叶子或非 1D 批变量；`LM`/`GN` 的残差既不是单静态块也不符合自动稀疏结构；`ALM` 含有多叶子动态约束导致 `build_alm_kernels_ir` 返回 `None`；或 `SQP` 既不是静态变量也不符合稀疏顶点批结构（`discover_sparse_gn_structure` + `discover_sparse_sqp_constraints`）。
4. **不同 Oracle 之间的动态符号维度集合不兼容**：例如 `NewtonCG` 要求 `hvp` 涉及的符号维度是 `fg` 的子集，稀疏 `SQP` 要求全部 Oracle/约束符号维度被模块已知 `sym_dims`（含 `h_len_sym`、`a_len_sym`）覆盖，否则单一模块无法统一解析维度列表。
5. **空问题短路（正常现象）**：当决策变量为空（`x.size == 0`、`batch == 0` 或 `fac.n == 0` / `topo.n == 0`）时，原生运行器会直接短路返回 `CONVERGED`、迭代次数 `0`、`ffi_calls = 0`。

---

## 7. 本篇动手打卡：挑 3 条代表主线纵深贯通

求解器目录模块较多，**千万不要挨个全读**！顺着下面 3 条纵深线索读透，其余模块扫一眼就能全懂：

1. **先读总入口与编译桥接（2 个文件）**：
   - `src/pdgc/solvers/base.py`（理解 `Solver`、`SolverOptions`、`SolverResult`）
   - `src/pdgc/solvers/_compiler_bridge.py` 与 `_bridge_constrained.py`（看懂 `DefaultOracleCompiler` 如何按需拼接 Oracle 和原生运行器）
2. **再挑 3 条典型路线各走一遍底**：
   - **路线 A（无约束融合）**：`solvers/unconstrained/lbfgs.py` → `solvers/_native_runners.py` → `compiler/runtime/llvm/_solver_lbfgs.py`
   - **路线 B（稀疏最小二乘 & 结构化 QP）**：`solvers/least_squares/lm.py` → `compiler/passes/qp_structure.py` → `compiler/runtime/llvm/_sparse_ldl_emit.py` / `_block_ldl_emit.py` / `_chain_riccati_emit.py`
   - **路线 C（约束优化 `ALM` / `SQP` + 动态时域 `scan` 实战）**：`solvers/constrained/alm.py`、`sqp.py` → `compiler/runtime/llvm/_solver_sqp.py` → `examples/rk4_nonlinear_mpc.py` 与 `tests/frontend/test_scan.py`

边读边验证这 2 个思考题：

- **问题 1**：为什么 `LBFGS` 和 `AugmentedLagrangian` 可以“零改动”直接把带 `pg.scan` 的动态时域轨迹优化跑在 `native_fused`（`ffi_calls == 1`）模式下？
  - *提示*：把前两篇的知识串起来——`pg.scan` 的前向与逆向 BPTT 都降级成了 `ScanStage`，它的子核以 `internal=True` 内联进 LLVM Module，且子核临时内存已经扁平拼进父 `KernelIR.workspaces`。对求解器发射器来说，`fg_ir` 就是个普通的 C-ABI 核函数！
- **问题 2**：在 `examples/se2_factor_graph.py` 里，如果保持位姿和边的拓扑连接不变，只是换一组新的里程计观测噪声重新调用 `lm.run(...)`，RCM 排序和 QDLDL 符号分解会重新跑吗？
  - *提示*：不会！`build_native_lm_sparse_runner` 缓存了按拓扑键索引的 `SymbolicSparseFactor`，再次求解只跑 LLVM 里的数值分解与迭代。
