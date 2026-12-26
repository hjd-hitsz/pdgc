# 第 8 章：稀疏模式自动发现与四层原生 LLVM 结构化线代引擎

> [目录](README.md) · 上一章：[第 7 章：零工具链 CUDA（NVPTX64）GPU 后端与单核融合求解器](07_zero_toolkit_cuda_backend.md) · 下一章：[第 9 章：通用非线性优化求解器库与单模块原生融合架构](09_fused_nonlinear_solvers.md)

**本章涉及源码**（约 3,400 行）：

- 稀疏发现与符号分析：`src/pdgc/compiler/passes/sparse_pattern.py`、`_sparse_symbolic.py`、`_block_symbolic.py`
- 原生 LLVM 四层结构化线代发射器：`src/pdgc/compiler/runtime/llvm/_dense_ldlt_emit.py`、`_sparse_ldl_emit.py`、`_block_ldl_emit.py`、`_block_sqd_factor_emit.py`、`_banded_ldl_emit.py`、`_chain_riccati_emit.py`、`_chain_riccati_bwd_emit.py`、`_solver_lm_pcg.py`
- 结构化静态等式求解入口与兜底：`src/pdgc/solvers/qp/_structured_eq.py`、`src/pdgc/solvers/linear/sparse.py`

**本章目标**：搞懂 `PDGC` 如何在**零 C++ SuiteSparse 依赖**的前提下，先从普通 NumPy 索引代码中自动发现图稀疏结构，再按矩阵结构分派到四层全原生 LLVM 线性代数内核（标量 QDLDL / SQD-QDLDL 与 CSC-PCG、块 SQD-$LDL^\top$、零符号带状块 $LDL^\top$、零符号广义 Riccati）。

---

## 8.1 从普通 NumPy 索引到稀疏因子图：`discover_sparse_gn_structure`

源码位置：`src/pdgc/compiler/passes/sparse_pattern.py`

做 SE(2)/SE(3) 位姿图 SLAM 或 B 样条轨迹优化时，假设有 $V = 1000$ 个 3 维位姿（总决策维度 $N = 3000$），每条残差边只连 2 个位姿或 4 个控制点滑窗。如果构造稠密 $3000 \times 3000$ 的 $J^\top J$，光存储就要 72 MB、分解 $O(N^3)$ 完全无法实时运行。

`PDGC` 不要求用户手写“因子图 DSL”——你照常写 NumPy `poses[edge_i]` 或 `cp[span[:, None] + np.arange(4)]`，编译器自动完成稀疏结构发现与局部雅可比代码生成：

### 1. 自动识别条件（`discover_sparse_gn_structure`）

1. **单动态顶点批变量**：要求 `n_decision_leaves == 1`，且决策变量 `x` 形状为 `(v_dim: SymDim, *inner)`（`d_x = inner_size > 0`，浮点型）。
2. **禁止破坏局部性的算子**：任何依赖 `x` 的残差分支若出现 `BATCH_REDUCE_*`、`SCATTER_ADD*`、`AFFINE_SLICE`、`AFFINE_SCATTER_ADD`、`BATCH_PERMUTE`、`MATMUL`、`CHOLESKY`、`TRSM`、`LU_SOLVE`，立即放弃自动稀疏化并返回 `None`。
3. **三类局部访问模式匹配**：沿每个残差输出反向回溯对 `x` 的读取：
    - **`"direct"`**：直接访问 `x`（要求残差批维等于 `v_dim`，如逐顶点先验残差）；
    - **`"gather"`**：`GATHER(x, idx)`（`idx` 不依赖 `x`），支持三类索引表达：`input`（整型输入数组）、`const`（标量常量顶点，如固定首锚点 `x[0]`）、`from_end`（`DIM_SIZE(v_dim) + c`，如终端锚点 `x[-1]`）；
    - **`"gather_window"`**：`GATHER_WINDOW(x, base)`（如 B 样条 4 点连续滑窗）。

### 2. 自环对（`self_loop_pairs`）与 `sink` 槽位巧思

考虑一条边同时读取 `x[edge_i]` 和 `x[edge_j]`（局部维度 `local_dim = 2 * d_x`）：

- 常规情况下，局部 $J_e^\top J_e$ 只需要算上三角 $\frac{L(L+1)}{2}$ 个元素；
- **隐藏陷阱**：如果某条回环边退化成了自环 `edge_i[e] == edge_j[e]`，非对角块 `(b1, b2)` 的对角通道 `(b1*d_x + c, b2*d_x + c)` 在全局矩阵里会落到同一对角元上，对称位置 `(b2, b1)` 本该加**两倍**，只扫上三角会少加一次！
- `PDGC` 的解法极其干脆：
    - `discover_sparse_gn_structure` 为不同块间的同通道对（排除同一 `gather_window` 内部，因为窗口偏移互不相等）显式记录 `self_loop_pairs`，使 `block_nnz = local_dim*(local_dim+1)//2 + len(self_loop_pairs)`；
    - 符号分析 `analyze_sparse_pattern` 构造 `scatter_maps` 时，若该条边真的发生 `pu == pv`，把对应 `self_loop_pair` 映射到 **`diag_pos[pu]`**（准确补上第二次累加）；若未碰撞，则映射到全局 `H_data` 末尾多申请 1 个元素的 **`sink` 槽位（下标 `nnz`，`h_buf_size = nnz + 1`）**，主循环内零分支判断！

### 3. 局部雅可比与 `CSCSparseAccum` 核生成（`build_sparse_gn_kernel_ir`）

- 将每条残差访问到的局部顶点块替换为合成输入 `__local_u_{pos}`，根据 `res_dim <= local_dim` 自动择优跑 `jacrev_graph` 或 `jacfwd_graph`，降级后合并所有 Load 与 `ScalarNode` 到同一张 `ScalarGraph`；
- 再把 `__local_u_*` 还原为 `DirectLoad`/`GatherLoad`/`GatherWindowLoad`，在融合 `BatchLoop` 中零稠密矩阵物化地同时累加：
    - 代价 `0.5 * r·r` → `cost`；
    - 梯度 $J_e^\top r_e$ → `DirectStore`/`ScatterAdd`/`ScatterAddWindow`；
    - 上三角 $J_e^\top J_e$ + `self_loop_pairs` → **`CSCSparseAccum("H_data", "__smap_{t_idx}", ...)`**，时间与内存严格 $O(\text{nnz})$！

---

## 8.2 带宽重排与标量/块级符号分析（`_sparse_symbolic.py`、`_block_symbolic.py`）

在进入 LLVM 数值分解前，只要图拓扑不变，以下预处理**每个拓扑只跑一次**并缓存在 `ShapePolyCache` 中：

1. **RCM 填充缩减重排**：在顶点/块级对称邻接图上调用 `scipy.sparse.csgraph.reverse_cuthill_mckee(v_adj, symmetric_mode=True)` 得到降带宽排列 `v_perm`（标量级展开为 `perm = v_perm[:, None] * d_x + [0..d_x-1]`）。
2. **上三角 CSC 构造**：按排列后次序把对角块（`triu_indices(d_x)`）与上三角非对角块展开为严格排序的上三角 CSC `(Ap, Ai)`，保证每列最后一个非零元即对角元（`diag_pos = Ap[1:] - 1`）。
3. **两遍 Davis/QDLDL 符号分解（`qdldl_symbolic(n, ap, ai)`）**：
    - 第一遍扫上三角列算出消去树 `etree` 与每列下三角非零元计数 `Lnz`；
    - 第二遍前缀和得到 `Lp` 并填充行索引 `Li`；
    - 全程纯 NumPy/Python，零外部 C 库，产出 `SymbolicSparseFactor`（标量级）或 `BlockSymbolicFactor`（块级，由 `analyze_block_sparse_pattern` 生成 `BAp, BAi, Bdiag_pos, Betree, BLnz, BLp, BLi`）。
4. **`scatter_maps` 预计算**：用向量化 `np.searchsorted(keys, max(pu, pv)*n + min(pu, pv))` 算出每条边写入 `H_data` 的 `int32` 下标数组。此后哪怕观测值反复变化、迭代几十步，符号分析再也不用重跑！

---

## 8.3 四层原生 LLVM 稀疏与结构化线代引擎

不同机器人问题的线性系统结构截然不同：SLAM 因子图是不规则图稀疏，B 样条走廊是固定带宽带状块，MPC 时域控制是链式块三对角，QP/SQP 含等式约束则是带正负主元的不定鞍点 KKT 系统。`PDGC` 在 LLVM 侧按结构特化了**四层原生分解引擎**：

```mermaid
flowchart TD
    Sys["线性系统结构判定"]
    Sys -- "一般稀疏 SPD / 鞍点 KKT" --> L1["第 1 层：标量 QDLDL / SQD-QDLDL\n+ 模块内对称 CSC SpMV & Jacobi PCG\n(_sparse_ldl_emit.py / _solver_lm_pcg.py)"]
    Sys -- "固定块维 d 的块稀疏 KKT" --> L2["第 2 层：JIT 块 SQD-LDLᵀ\n(_block_ldl_emit.py / _block_sqd_factor_emit.py\n+ _dense_ldlt_emit.py)"]
    Sys -- "带宽 b 的块带状系统 (V, b+1, d, d)" --> L3["第 3 层：零符号分析带状块 LDLᵀ\n(_banded_ldl_emit.py)\n免 RCM · 免消去树 · 免符号缓存"]
    Sys -- "时序控制链 T × (d_z, d_w)" --> L4["第 4 层：零符号分析广义 Riccati\n(_chain_riccati_emit.py / _bwd_emit.py)\n严格 O(T (d_z + d_w)³)"]
```

### 第 1 层：标量 QDLDL（SPD）、SQD-QDLDL（鞍点）与对称 CSC PCG

- **SPD 标量 QDLDL（`_sparse_ldl_emit.py:emit_qdldl_factor_fn`）**：
    - 按 `etree` 深度优先遍历各列计算 $L$ 与 $D$，若任意主元 $D_k \le \varepsilon$ 或非有限（`!isfinite`），立刻返回非零失败码，让外层 LM/GN 直接**留在 LLVM 机器码内增大阻尼 $\lambda$ 重试**，零 Python 往返！
- **对称拟定 SQD-QDLDL（`emit_sqd_qdldl_factor_fn`）**：
    - 含等式或鞍点不等式的 KKT 矩阵形如 $\begin{bmatrix} H + \sigma I & A^\top \\ A & -\delta I \end{bmatrix}$，前 $n$ 列主元为正、后 $m$ 列主元为负（Symmetric Quasi-Definite, SQD）。
    - 传入每列符号向量 **`col_sign_p`（`+1` / `-1`）**、每列动态对角偏移 **`diag_shift_p`** 与主元正则下界 **`eps_reg`**——无需任何动态主元重排（pivoting），在固定符号骨架上稳定完成 $L D L^\top$ 分解！当 $s_k D_k \le \varepsilon_{\text{reg}}$ 时直接按符号正则化，支撑第 9 章稀疏 SQP 与第 10 章稀疏 QP。
- **三角回代与模块内迭代法**：`emit_qdldl_solve_fn` 负责前代/对角缩放/回代（配合 `emit_permute_vec`/`emit_unpermute_vec`）；`llvm/_solver_lm_pcg.py` 在同一模块内提供对称 CSC 矩阵向量乘 `emit_csc_sym_spmv_fn` 与 Jacobi 预条件共轭梯度 `emit_csc_sym_pcg_fn`（预条件子 $1 / \max(\text{diag} + \mu, 10^{-12})$），适合极大规模因子图免填充迭代求解。

### 第 2 层：固定块大小 `d` 的 JIT 块 SQD-$LDL^\top$

源码位置：`_dense_ldlt_emit.py`、`_block_ldl_emit.py`、`_block_sqd_factor_emit.py`

- 对块大小 `d` 固定的块稀疏 KKT（如每个节点 `d=6`），把标量操作提升为块矩阵消元，大幅减少间接寻址并提升缓存局部性。
- 对角 $d \times d$ 块调用 `_dense_ldlt_emit.py:emit_dense_signed_ldlt_factor`（支持逐维符号与正则化，`eps_floor = 1e-20` f32 / `1e-30` f64；若 `sgn * d_j <= max(reg_eps, eps_floor)` 且 `reg_delta > 0` 则正则化为 `sgn * reg_delta`，否则跳 `fail_bb`）和 `emit_dense_signed_ldlt_solve_vec`。
- 按 `BlockSymbolicFactor` 的块级消去树 `betree_p` 完成块 CSC 分解与回代，导出模块 `pdgc_block_sqd_ldl`（`_factor`, `_solve`）。

### 第 3 层：零符号分析带状块 $LDL^\top$

源码位置：`_banded_ldl_emit.py`（并经 `_block_ldl_emit.py` 再导出）

- 面向轨迹优化（如 B 样条控制点走廊）：第 $v$ 个块只与前后 $b$ 个邻居耦合，矩阵天然落在固定半带宽 $b$ 的下带块张量 **`(V, b + 1, d, d)`** 中（内存步幅 `(b + 1) * d * d`）。
- **核心优势**：**完全省去 RCM 排序、消去树构建、CSC 查表和符号缓存**！`emit_banded_block_ldl_factor_fn` / `solve_fn` 直接按带状索引原地做块 $L D L^\top$ 分解与前/后代，动态顶点数 $V$ 改变时零预处理开销、零重编译。

### 第 4 层：零符号分析广义 Riccati 递推

源码位置：`_chain_riccati_emit.py`、`_chain_riccati_bwd_emit.py`

面向动态时域 $T$、状态维 $d_z$、控制维 $d_w$ 的线性二次控制（MPC）链式 KKT 系统：

$$\min_{z_{0:T}, w_{0:T-1}} \sum_{t=0}^{T-1} \frac{1}{2}\begin{bmatrix}z_t \\ w_t\end{bmatrix}^\top \begin{bmatrix}Q_t & S_t^\top \\ S_t & R_t\end{bmatrix}\begin{bmatrix}z_t \\ w_t\end{bmatrix} + q_t^\top z_t + r_t^\top w_t + \frac{1}{2} z_T^\top Q_T z_T + q_T^\top z_T$$

$$\text{s.t. } z_{t+1} = F_t z_t + G_t w_t + c_t, \quad (\text{可选 } z_0 = z_{\text{init}})$$

- **为什么叫“广义” Riccati？** 除了标准 MPC 方程外，它同时支持可选固定初态 `fix_z0`、原始正则 $\sigma \ge 0$ 与对偶正则 $\delta \ge 0$（完美契合第 10 章 `ParametricQP` 的 ALM/SSN 内层正则 KKT 步！）。
- **算法实现**：`_chain_riccati_bwd_emit.py` 执行从 $t = T-1 \to 0$ 的后向 Riccati 递推（利用对角块 `emit_dense_signed_ldlt_factor` 分解每步 $(d_w \times d_w)$ 舒尔补），`_chain_riccati_emit.py` 再执行 $t = 0 \to T-1$ 前向滚动恢复 $(z_t, w_t, \nu_t)$；统一管理 **18 块 64B 对齐工作区缓冲**，复杂度严格 $O(T(d_z + d_w)^3)$，零符号分析，动态 `T` 全多态。

---

## 8.4 静态结构化等式求解 API 与兜底路径

除了被融合在 LM/SQP/ParametricQP 内部外，用户也可以通过 `QP` 的 3 个静态类方法直接调用后三层结构化引擎（定义于 `src/pdgc/solvers/qp/_structured_eq.py`）：

- `QP.solve_banded_eq(band_blocks, rhs, *, shift=None, signs=None, reg_eps=0.0, reg_delta=0.0)`
- `QP.solve_block_sparse_eq(fac: BlockSymbolicFactor, block_values, rhs, ...)`
- `QP.solve_chain_eq(Q, S, R, q, r, F, G, c, *, z_init=None, nu_bar=None, fix_z0=True, sigma=0.0, delta=0.0)`

而当运行在 `compiled_oracle`/`python_fallback` 路径（如带盒约束的最小二乘或 `backend="interpreter"`）时，`SparseLinearSolver`（`src/pdgc/solvers/linear/sparse.py`）则安全回退到 SciPy `splu`（带最多 8 轮 $10\times$ 对角正则重试）。

---

## 8.5 本章源码精读清单 & 思考题

建议按顺序精读以下 5 个文件：

1. `src/pdgc/compiler/passes/sparse_pattern.py`
2. `src/pdgc/compiler/passes/_sparse_symbolic.py` 与 `_block_symbolic.py`
3. `src/pdgc/compiler/runtime/llvm/_sparse_ldl_emit.py`
4. `src/pdgc/compiler/runtime/llvm/_banded_ldl_emit.py`
5. `src/pdgc/compiler/runtime/llvm/_chain_riccati_emit.py`

**思考题**：

1. **在 `analyze_sparse_pattern` 中，为什么要为 `self_loop_pairs` 在 `H_data` 末尾多分配 1 个元素作为 `sink` 槽位（下标 `nnz`），而不是在 LLVM 核里加一条 `if (pu == pv)` 分支？**
    - *提示*：图拓扑在进入主循环前就已经已知！提前把未碰撞自环对的 `scatter_map` 指到末尾废弃槽 `nnz`，碰撞对指到 `diag_pos[pu]`，就能让热循环里所有边走完全统一的零分支直写代码，并且 `gather_bounds()` 依然严格合法。
2. **为什么带等式约束的 SQP/QP 必须用 SQD-QDLDL（`emit_sqd_qdldl_factor_fn`）而不能直接复用 LM 的 SPD QDLDL（`emit_qdldl_factor_fn`）？**
    - *提示*：KKT 鞍点矩阵在对偶块对应的列上有负对角元 $-\delta I < 0$；SPD QDLDL 遇到 $D_k \le \varepsilon$ 会判非正定失败，而 SQD-QDLDL 通过 `col_sign_p`（`+1` / `-1`）分别按正负方向判主元并正则化，免主元交换即可稳定分解。
3. **对于 $T = 100$ 步的线性 MPC，使用零符号广义 Riccati 相比直接走标量 SQD-QDLDL 有哪两项关键优势？**
    - *提示*：（1）完全省去每次 $T$ 变化时的 RCM 排序和消去树符号分析开销；（2）直接在紧凑 $(d_z, d_w)$ 连续小块上运算，访存连续性远高于标量间接索引 CSC。

---

下一章：[第 9 章：通用非线性优化求解器库与单模块原生融合架构](09_fused_nonlinear_solvers.md)
