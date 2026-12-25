# 零基础读懂 `PDGC`（三）：稀疏 QDLDL 与原生求解器融合

> 对应英文规范：[English](sparse_qdldl_and_solvers.md) · 上一篇：[（二）LLVM ABI、SIMD、多线程与两级缓存](llvm_abi_and_simd.zh-CN.md)

读完前两篇，你已经知道怎么把一个函数编译成极快的本地机器码了。那做数值优化时，是不是把目标函数和梯度 `@pg.jit` 一下，然后丢给 `scipy.optimize.minimize` 或 Python 写的 L-BFGS 循环就够快了呢？

**在小到中等规模的实时规划问题里，远远不够！** 这一篇会带你彻底看懂 `src/pdgc/solvers/` 和 `compiler/runtime/llvm/_solver_*.py` 背后最硬核的两大绝活：

1. **单模块原生求解器融合（`native_fused`）**：把整个优化器循环搬进 LLVM 机器码，消灭每一步迭代的 Python 往返开销；
2. **动态块稀疏自动发现 + 模块内 LLVM QDLDL**：不用装任何 C++ SuiteSparse，纯靠 PyPI 包就能高速求解几千维的 SLAM 因子图与轨迹优化问题。

---

## 1. 为什么要做“单模块融合”？看清 `ffi_calls = 1` 的威力

想象一个 50 维的机器人轨迹优化问题：用 LLVM 算一次目标值+梯度（Oracle）只需要 **3 微秒**，但用 Python 跑一轮线搜索、L-BFGS 双循环、判断收敛、再跨一次 ctypes FFI 调回机器码，光 Python 解释器调度就要吃掉 **30~80 微秒**——“算得比调度快 20 倍”，整套优化 90% 的时间全浪费在 Python ↔ C 的来回折腾上！

`PDGC` 的解法非常彻底：

> **既然目标函数、梯度、Hessian-向量积（HVP）都已经变成了 LLVM IR，那干脆把 L-BFGS / Newton / Levenberg-Marquardt / 增广拉格朗日（ALM）的整个迭代循环也直接写成 LLVM IR，和 Oracle 塞进同一个 LLVM Module 里编译！**

对比一下两种执行路径：

```mermaid
flowchart LR
    Req["用户调用 solver.run(x0, *args)"] --> Bridge["DefaultOracleCompiler\n(_compiler_bridge.py)"]
    Bridge --> Check{"backend == 'llvm' 且\n无 Python custom_op?"}
    Check -- "否" --> Fallback["compiled_oracle 或 python_fallback\nPython 跑外循环，每步调一次核函数"]
    Check -- "是 + 有原生发射器" --> Fuse["Oracle (internal=True)\n+ 求解器外循环 → 同一 LLVM Module"]
    Fuse --> Native["native_fused 模式\n单次 FFI 跑完整个优化！\nffi_calls = 1, python_callbacks = 0"]
```

而且你可以随时亲自验收，绝不玩黑盒——每个 `solver.run(...)` 返回的 `SolverResult`（`src/pdgc/solvers/base.py`）都自带 **4 个诚实的遥测字段**：

- **`execution_mode`**：
  - `"native_fused"`：最理想状态，整个求解过程在单一 LLVM 模块里一口气跑完。
  - `"compiled_oracle"`：Oracle 是编译好的机器码，但求解器外循环跑在 Python（例如 `SQP` 或开了特殊自定义回调）。
  - `"python_fallback"`：使用了解释器后端或纯 Python `custom_op`。
- **`ffi_calls`**：Python 跨越到原生代码的次数。单线程 `native_fused` 永远是 **`1`**（空问题 `x.size == 0` 直接短路为 `0`；多线程批式求解器按线程分块所以 `> 1`）。
- **`python_callbacks`**：求解期间回到 Python 执行用户代码的次数。`native_fused` 下严格为 **`0`**（哪怕你的目标函数里嵌了动态时域 `pg.scan` 和 `@pg.custom_vjp`，照样是 `0`！）。
- **`compile_count`**：该求解器实例触发编译的次数。改变动态批维（如障碍物数、预测步数 `T`、因子图边数 `E`）后再次 `solver.run(...)`，这个数字依然保持为 **`1`**。

> **用法小贴士**：所有 12 个求解器都支持像 JAX/SciPy 一样**直接传选项关键字参数**（例如 `pg.LBFGS(loss, max_iter=200, tol=1e-6, gtol=1e-6)`，默认值可在 `SolverOptions` 查到：`max_iter=200`、`tol=1e-6`、`gtol=1e-6`、`xtol=1e-9`、`ftol=1e-12`、`backend="llvm"`），不必每次手动套一层 `SolverOptions(...)`。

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

## 3. 不用装 SuiteSparse：RCM 排序 + 模块内 LLVM QDLDL

源码位置：`src/pdgc/compiler/passes/_sparse_symbolic.py`、`src/pdgc/compiler/runtime/llvm/_sparse_ldl_emit.py`、`src/pdgc/compiler/runtime/llvm/_solver_lm.py`

有了稀疏压缩格式（CSC）的 $H$ 矩阵，接下来怎么在不依赖任何 C++ 外部库的前提下快速解 $(H + \lambda I)\Delta x = -g$？`PDGC` 把最经典的三步走拆成了**“Python/SciPy 一次性算骨架 + LLVM 每次迭代狂奔填数字”**：

```mermaid
flowchart TD
    Topo["图拓扑（边连接关系）首次出现"] --> RCM["1. RCM 带宽重排（SciPy）\n给顶点重新编号，减少分解填充"]
    RCM --> Sym["2. QDLDL 符号分解（_sparse_symbolic.py）\n算出消去树 etree 与 L 矩阵的非零骨架 Lp, Li"]
    Sym --> Cache["按拓扑缓存 SymbolicSparseFactor\n（拓扑不变时直接跳过前两步！）"]
    Cache --> Loop["3. 进入单个 LLVM Module 跑 LM/GN 主循环"]
    subgraph NativeModule["单一 LLVM Module（ffi_calls = 1）"]
      Loop --> Asm["__oracle_sparse_gn\n组装 CSC 稀疏 H 与梯度 g"]
      Asm --> Num["数值 LDLᵀ 分解 + 三角回代\n（_sparse_ldl_emit.py）\n或对称 CSC + Jacobi PCG"]
      Num --> Pivot{"对角主元 D_k <= eps ?"}
      Pivot -- "是（非正定）" --> Damp["直接留在机器码里增大阻尼 λ 并重试"]
      Damp --> Num
      Pivot -- "否（成功）" --> Step["评估新代价 __oracle_sparse_c\n接受或拒绝试探步"]
      Step --> Loop
    end
```

用大白话理解这里面 4 个关键概念：

1. **什么是 RCM 排序（Reverse Cuthill-McKee）？**
   - 如果矩阵里的非零元素分布得像满天星，做消元分解时会冒出一大片原本是 0 的新非零元（叫“填充 fill-in”），拖垮速度。
   - `analyze_sparse_pattern` 先用 `scipy.sparse.csgraph.reverse_cuthill_mckee` 给顶点重新排个队，把相连的节点尽量排在一起，让非零元紧紧抱在对角线附近。
   - 算出的置换与散射表会按拓扑缓存（`ShapePolyCache(max_entries=16)`）：只要因子图连接结构没变，换初始值或观测值重解时**零符号分析开销**。
2. **什么是 QDLDL 两阶段分解？**
   - 我们想把对称正定矩阵分解成 $H + \lambda I = L D L^\top$（无需开根号的改进 Cholesky 分解）。
   - **符号阶段**（只做一次）：只看“哪些位置非零”，算出消去树 `etree` 和下三角矩阵 $L$ 每一列需要几个槽位（`Lp`、`Li`）。
   - **数值阶段**（每轮迭代做一次，全部编译成 LLVM 机器码）：按算好的槽位往里填数字，再做前后三角回代解出步长 $\Delta x$。如果你选择迭代法，同一个 LLVM 模块里还内置了对称 CSC 矩阵向量乘与 Jacobi 预条件共轭梯度（`emit_csc_sym_pcg_fn`）。
3. **遇到非正定矩阵怎么办？**
   - 在 LLVM 数值分解中，如果发现某个对角主元 $D_k \le \varepsilon$ 或出现 `NaN`/`Inf`，**不会崩溃、也不用退回 Python**——机器码当场中止这次试探，自动把 Levenberg-Marquardt 阻尼 $\lambda$ 调大，立刻重新尝试分解！
4. **兜底路径**：如果问题带有盒约束、或者跑在 `backend="interpreter"`、又或者残差图太复杂不符合自动稀疏模式，`SparseLinearSolver`（`src/pdgc/solvers/linear/sparse.py`）会自动退回到 SciPy `splu` 稀疏路径，保证总能解出来。

---

## 4. 12 个通用求解器怎么选？全景速查与自动回退

`PDGC` 在 `src/pdgc/solvers/` 下提供了 **12 个开箱即用的求解器**，其中 **11 个** 在默认 LLVM 后端下直接支持单模块 `native_fused` 融合执行：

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
| **`SQP`** | 需要每步精确解二次规划（QP）子问题的紧约束问题 | `f`, `fg`, `eq`, `ineq` | `compiled_oracle`（调用 `DefaultQPSubsolver`） |

### 为什么我的求解器有时会从 `native_fused` 回退？

如果你检查 `res.execution_mode` 发现不是 `"native_fused"`，通常只会命中下面 5 条清晰规则之一：

1. **包含纯 Python 自定义算子或指定了解释器后端**：用了没有 C 函数指针（`c_fwd_addr == 0`）的 `custom_op`，或者手动设了 `backend="interpreter"`。
2. **传了用户手写的 Python 回调或不支持原生组合的选项**：例如手动传了 `grad_fun` / `jac_fun` / `linear_solver`；或在没有原生边界投影的求解器（如 `DenseNewton`、`NewtonCG`、`LevenbergMarquardt`、`AugmentedLagrangian(inner_solver="newton_cg")`）上加了 `bounds`；或把 ALM 内层设为 `inner_solver="trust_region"`。
3. **问题结构超出原生融合前提**：例如给 `DenseNewton` 传了动态维度决策变量；给 `BatchedNewton`/`BatchedBFGS` 传了多叶子或非 1D 批变量；`LM`/`GN` 的残差既不是单静态块也不符合自动稀疏结构；或者 `ALM` 含有多叶子动态约束导致 `build_alm_kernels_ir` 返回 `None`。
4. **不同 Oracle 之间的动态符号维度集合不兼容**：例如 `NewtonCG` 要求 `hvp` 涉及的符号维度是 `fg` 的子集，否则单一模块无法统一解析维度列表。
5. **空问题短路（正常现象）**：当决策变量为空（`x.size == 0`、`batch == 0` 或 `fac.n == 0`）时，原生运行器会直接短路返回 `SolverStatus.CONVERGED`、`num_iters = 0`、`ffi_calls = 0`。

---

## 5. 本篇动手打卡：挑 3 条代表主线纵深贯通

求解器目录有 40 个文件，**千万不要挨个全读**！因为 12 个求解器的骨架高度对称，你只需要顺着下面 3 条纵深线索读透，其余 9 个扫一眼就能全懂：

1. **先读总入口与编译桥接（2 个文件）**：
   - `src/pdgc/solvers/base.py`（理解 `Solver`、`SolverOptions`、`SolverResult`）
   - `src/pdgc/solvers/_compiler_bridge.py`（看懂 `DefaultOracleCompiler` 如何按需拼接 Oracle 和原生运行器）
2. **再挑 3 条典型路线各走一遍底**：
   - **路线 A（无约束融合）**：`solvers/unconstrained/lbfgs.py` → `solvers/_native_runners.py` → `compiler/runtime/llvm/_solver_lbfgs.py`
   - **路线 B（稀疏最小二乘）**：`solvers/least_squares/lm.py` → `compiler/passes/sparse_pattern.py` → `compiler/runtime/llvm/_sparse_ldl_emit.py`
   - **路线 C（约束优化 + 动态时域 `scan` 实战）**：`solvers/constrained/alm.py` → `examples/rk4_nonlinear_mpc.py` 与 `tests/frontend/test_scan.py` 末尾的动态时域 RK4 MPC 测试！

边读边验证这 2 个思考题：

- **问题 1**：为什么 `LBFGS` 和 `AugmentedLagrangian` 可以“零改动”直接把带 `pg.scan` 的动态时域轨迹优化跑在 `native_fused`（`ffi_calls == 1`）模式下？
  - *提示*：把前两篇的知识串起来——`pg.scan` 的前向与逆向 BPTT 都降级成了 `ScanStage`，它的子核以 `internal=True` 内联进 LLVM Module，且子核临时内存已经扁平拼进父 `KernelIR.workspaces`。对求解器发射器来说，`fg_ir` 就是个普通的 C-ABI 核函数！
- **问题 2**：在 `examples/se2_factor_graph.py` 里，如果保持位姿和边的拓扑连接不变，只是换一组新的里程计观测噪声重新调用 `lm.run(...)`，RCM 排序和 QDLDL 符号分解会重新跑吗？
  - *提示*：不会！`build_native_lm_sparse_runner` 缓存了按拓扑键索引的 `SymbolicSparseFactor`，再次求解只跑 LLVM 里的数值分解与迭代。
