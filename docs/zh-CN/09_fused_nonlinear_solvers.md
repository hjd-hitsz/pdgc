# 第 9 章：通用非线性优化求解器库与单模块原生融合架构

> [目录](README.md) · 上一章：[第 8 章：稀疏模式自动发现与四层原生 LLVM 结构化线代引擎](08_sparse_and_structured_linalg.md) · 下一章：[第 10 章：二次规划（QP）求解器家族与四路声明式结构融合](10_qp_family_and_structured_fusion.md)

**本章涉及源码**（约 11,500 行）：

- 核心协议与编译桥接：`src/pdgc/solvers/base.py`、`protocol.py`、`unconstrained/plan.py`、`_compiler_bridge.py`、`_bridge_graphs.py`、`_bridge_constrained.py`
- 12 个通用求解器与支持模块：`solvers/line_search/*`、`solvers/linear/*`、`solvers/unconstrained/*`、`solvers/least_squares/*`、`solvers/constrained/*`
- 原生/CUDA 运行器：`solvers/_native_runners.py`、`_native_extra_runners.py`、`_native_lm_runner.py`、`_native_alm_runner.py`、`_native_sqp_runner.py`、`_cuda_runners.py`
- LLVM 融合求解器发射器：`llvm/solver_emit.py`、`_solver_common.py`、`_solver_line_search.py`、`_solver_lbfgs.py`、`_solver_bfgs.py`、`_solver_dense_newton.py`、`_solver_batched_newton.py`、`_solver_newton_cg.py`、`_solver_tr_ncg.py`、`_solver_lm.py`、`_solver_lm_pcg.py`、`_solver_alm.py`、`_solver_sqp*.py`

**本章目标**：全面掌握 `PDGC` 的 12 个通用/非线性优化求解器——从统一的 `Solver` 基类、多态计划缓存与 `DefaultOracleCompiler` 桥接，到把 Oracle + 自动微分 + 线性代数 + 求解器主循环全部熔铸进单一 LLVM Module 的实现细节（包括稠密与稀疏 SQP 的模块内弹性可行性恢复），以及诚实遥测字段与精确回退规则。

---

## 9.1 统一求解器架构、遥测契约与编译桥接

### 1. 统一接口与 4 项诚实遥测（`base.py`、`protocol.py`）

全部 12 个通用求解器继承自 `Solver(ABC)`，共享一致的选项与结果模型：

- **`SolverOptions`**（默认值）：`max_iter=200`、`tol=1e-6`、`gtol=1e-6`、`xtol=1e-9`、`ftol=1e-12`、`backend="llvm"`。支持直接传关键字参数（例如 `pg.LBFGS(loss, max_iter=100, tol=1e-8)`），禁止同时传 `options` 和单个选项 kwargs（抛 `ValueError`）；生效梯度容差为 `min(tol, gtol)`（当只传 `tol` 未传 `gtol` 时自动把 `gtol` 对齐为 `tol`）。
- **`SolverStatus(Enum)`**：`CONVERGED`、`MAX_ITER`、`LINE_SEARCH_FAILED`、`NUMERIC_ERROR`、`INFEASIBLE`。
- **`SolverResult` 四大诚实遥测字段**（绝不隐瞒是否真的走上了融合机器码）：
    - `execution_mode`：全库精确只有 **4 种取值**——
        1. **`"native_fused"`**：全部 12 个求解器在 CPU LLVM 下命中单模块融合的默认模式；
        2. **`"cuda_fused"`**：`BatchedBFGS` / `BatchedNewton`（及第 10 章 `BatchedQP`）在 `backend="cuda"` 下的单核 GPU 融合模式；
        3. **`"compiled_oracle"`**：Python 跑外层求解循环，每次迭代调用编译好的 PDGC Oracle 核（`python_callbacks == 0`、`ffi_calls > 1`）；
        4. **`"python_fallback"`**：含纯 Python `custom_op`（`c_fwd_addr == 0`）、用户自定义 Python 梯度/雅可比回调或 `backend="python"` 时（`python_callbacks > 0` 或无编译 bundle）。
    - `ffi_calls`：单线程 `native_fused` / GPU `cuda_fused` 严格为 **`1`**；空问题（`x.size == 0` 或 `batch == 0`）短路为 **`0`**；CPU 多线程批式求解器为切分块数 `> 1`。
    - `python_callbacks`：`native_fused` 与 `cuda_fused` 下严格为 **`0`**（哪怕目标函数内嵌动态时域 `pg.scan` 和 `@pg.custom_vjp`）。
    - `compile_count`：求解器实例缓存未命中触发编译的总次数；改变动态批/时域/图规模后仍保持为 **`1`**。

### 2. 多态计划缓存与 `DefaultOracleCompiler`（`plan.py`、`_compiler_bridge.py`）

```mermaid
flowchart TD
    Call["solver.run(x0, *args)"] --> Plan["build_solver_plan (unconstrained/plan.py)\n先在 ShapePolyCache 查 plan_matches_runtime"]
    Plan -- "多态命中（动态维变化也命中）" --> Exec
    Plan -- "未命中" --> Bridge["DefaultOracleCompiler (_compiler_bridge.py)"]
    Bridge --> Route{"求解器类别"}
    Route -- "无约束 / 盒约束" --> U["_compile_unconstrained\n降级 f / fg / fgh / hvp"]
    Route -- "批式 BFGS / Newton" --> B["_compile_batched\n加 BATCH_REDUCE_SUM -> 单样本 (f, g[, H])\n分派 CPU LLVM 或 CUDA"]
    Route -- "最小二乘 LM / GN" --> LS["_compile_least_squares\n优先稀疏发现 -> 稠密单块 -> 兜底 bundle"]
    Route -- "约束 ALM / SQP" --> C["compile_constrained (_bridge_constrained.py)\n联合追踪 (head, eq, ineq)"]
    U & B & LS & C --> Fuse["若满足融合条件：\nOracle 以 internal=True 内联进求解器 LLVM/NVPTX Module\n（LS/SQP 命中原生时甚至跳过独立 Oracle 编译！）"]
    Fuse --> Exec["run_native_if_available\n执行 native_fused / cuda_fused 或回退 Python 循环"]
```

**值得注意的懒编译优化**：在 `_compile_least_squares` 与 `compile_constrained`（SQP 路径）中，只要原生融合运行器构建成功，根本**不会**浪费时间去把独立的 `r`/`gn`/`f`/`eq`/`ineq` 编译成 Python 可调用核——直接返回空 `OracleBundle` + `native_runner`，显著降低冷启动编译耗时！

---

## 9.2 12 个通用非线性求解器深度拆解（含原生 vs Python 精确对照）

公共 LLVM 基础设施位于 `llvm/_solver_common.py`（64B 对齐工作区切片 `emit_ws_slice`、基于 `_simd_emit.py` 的 SIMD 向量点积/AXPY/投影梯度范数、`emit_is_finite`）和 `llvm/solver_emit.py`（统一导出）。原生状态码统一解码（`decode_native_status`）：`0→CONVERGED`、`1→MAX_ITER`、`2→LINE_SEARCH_FAILED`、`3→NUMERIC_ERROR`、`4→抛 PDGCBoundsError`、`5→INFEASIBLE`（SQP 专属）。

### 一、无约束与盒约束家族（8 个）

| 求解器 | 关键默认参数 | 原生 LLVM / CUDA 融合算法核心 | 原生融合 vs Python 参考版的关键差异 |
| --- | --- | --- | --- |
| **`LBFGS`** | `history_size=10`, `line_search="wolfe"`, `c1=1e-4`, `c2=0.9`, `bounds=None` | `_solver_lbfgs.py`：环状历史缓冲 `(s_mat, y_mat, rho_ptr)`、经典双循环 + Barzilai-Borwein 初始缩放 $\gamma = (s^\top y)/(y^\top y)$、曲率过滤 $s^\top y > 10^{-12}\sqrt{\|s\|^2\|y\|^2}$；无界支持 Strong Wolfe（区间扩张上限 $10^6$ + 二分 zoom 最多 40 步）与 Armijo（最多 40 步） | 若设 `bounds` 且原生不可用，Python 端自动委托给 `LBFGSB` |
| **`LBFGSB`** | `history_size=10`, `c1=1e-4`, `c2=0.9` | 复用 `_solver_lbfgs.py(has_bounds=True, use_strong_wolfe=False)`：**活跃集掩码**（将贴在边界且指向外侧的变量在双循环前后清零）+ `emit_vec_clamp` + L2 投影梯度范数 + Armijo 回溯 | **重要差异**：Python `lbfgsb.py` 实现完整的 Byrd-Lu-Nocedal-Zhu 紧致 BFGS 表示（$W=[Y,\theta S], M^{-1}$）+ 广义柯西点断点扫描 + 子空间极小化；原生版用轻量活跃集掩码 + Armijo 换取极低单步延迟 |
| **`BFGS`** | `line_search="wolfe"`, `c1=1e-4`, `c2=0.9` | `_solver_bfgs.py`：稠密逆 Hessian $H$（初值 $I$，首次接受更新按 $(s^\top y)/(y^\top y) I$ 缩放），标准 BFGS 秩-2 更新；支持盒约束活跃掩码 | 两者行为高度一致 |
| **`BatchedBFGS`** | `c1=1e-4` | CPU：`_solver_bfgs.py:emit_batched_bfgs_module`（`*_range` 多线程，每样本调用 `internal` `__bfgs_one`，Armijo）；GPU：`cuda/solver_emit.py`（1 线程/样本，单核 `cuda_fused`） | 原生/CUDA 不支持 `bounds` |
| **`DenseNewton`** | `line_search="backtracking"`, `init_reg=1e-8` | `_solver_dense_newton.py`：编译 `fgh_ir`（`value_and_grad` + `jacfwd`），$n \ge \text{lapack\_min\_n} (48)$ 走 LAPACK `potrf`/`potrs`，否则内联 Cholesky；最多 12 次正则递增 `max(reg*10, 1e-6)`，全失败则退 `-g`，配 Armijo（30 步） | 仅限静态决策变量、无盒约束 |
| **`BatchedNewton`** | `c1=1e-4`, `init_reg=1e-8` | CPU：`_solver_batched_newton.py` 采用**锁步批评估 + 每样本 `active_ptr` 掩码**（3 输出 `(f, g, H)` 走阻尼 Cholesky + 最多 20 步锁步 Armijo；2 输出 `(g, H)` 走阻尼 LU 无搜索），支持 `*_range` 多线程；GPU：每线程独立跑 `emit_batched_newton_one_fn` | CPU 锁步同步等待批内最慢样本；GPU 每线程独立推进 |
| **`NewtonCG`** | `cg_max_iter=None`（原生 `max(2n, 20)`）, `line_search="wolfe"` | `_solver_newton_cg.py`：Eisenstat-Walker 强迫项 $\eta = \min(0.5, \sqrt{\|g\|})\|g\|$；曲率守卫 $d^\top H d \le 10^{-14} d^\top d$（第 0 步退 `-g`，否则截断在当前 `p`） | **重要差异**：原生版用 **Armijo** 回溯（30 步），Python 参考版默认 `line_search="wolfe"` |
| **`TrustRegionNewtonCG`** | `init_radius=1.0`, `max_radius=1e3`, `min_radius=1e-12`, `eta=1e-4` | `_solver_tr_ncg.py`：LLVM 内实现完整 Steihaug-Toint CG，遇负曲率或越界直接求二次方程正根 $\tau$ 截断到球面；$0.25/0.75$ 缩扩半径；带 `tiny_ok` 数值微步保护防误判停滞 | 两者算法完全对齐 |

### 二、非线性最小二乘家族（2 个）

- **`LevenbergMarquardt`**（`solver_mode=0`，默认 `linear_solver="dense"`, `tau=1e-3`, `min_damping=1e-12`, `max_damping=1e16`, `max_inner_steps=20`）与 **`GaussNewton`**（`solver_mode=1`，默认 `damping=1e-8`, `c1=1e-4`）：
    - **稀疏原生路径（`_solver_lm.py`）**：自动调用第 8 章的 `discover_sparse_gn_structure` + `build_sparse_gn_kernel_ir`，符号骨架按拓扑缓存于 `ShapePolyCache`；支持 `lin_mode=0`（模块内标量 QDLDL）与 `lin_mode=1`（模块内对称 CSC Jacobi-PCG，由 `linear_solver="cg"` 触发）。
    - **稠密原生路径（`_solver_lm_pcg.py:emit_lm_dense_module`）**：单静态决策块 + 单残差叶子，$n \ge 48$ 调 LAPACK `potrf`/`potrs`，否则内联 Cholesky。
    - **模块内 Nielsen 自适应阻尼**：LM 初始化 $\mu = \max(10^{-12}, \tau \cdot \max_i H_{ii})$，接受时 $\mu \leftarrow \max(10^{-12}, \mu \cdot \max(\frac{1}{3}, 1 - (2\rho - 1)^3))$、$\nu \leftarrow 2$，拒绝或分解失败时 $\mu \leftarrow \min(\mu \nu, 10^{16})$、$\nu \leftarrow 2\nu$；GN 失败时最多 10 次 $10\times$ 递增阻尼并配 Armijo 线搜索。

### 三、通用约束优化家族（2 个）

#### 1. `AugmentedLagrangian`（ALM）

- 源码：`solvers/constrained/alm.py`、`_bridge_graphs.py:build_alm_kernels_ir`、`_native_alm_runner.py`、`llvm/_solver_alm.py`。
- **合成增广拉格朗日图**：`build_alm_kernels_ir` 把 `eq_fun` 打包为 $h(x)$、`ineq_fun` 打包为 $c(x)$，直接拼出光滑可微的 Rockafellar-Wets 增广拉格朗日张量图：

    $$\mathcal{L}_\rho(x, \lambda, \mu) = f(x) + \lambda^\top h(x) + \frac{\rho}{2}\|h(x)\|_2^2 + \frac{1}{2\rho}\left(\|\max(0, \mu + \rho c(x))\|_2^2 - \|\mu\|_2^2\right)$$

    把 $(\lambda, \mu, \rho)$ 追加为图的额外输入，对它运行 `value_and_grad_graph` 得到 `alm_fg_ir`（内层选 `newton_cg` 时再跑 `hvp_graph` 得 `alm_hvp_ir`）。

- **单模块双层融合**：`_solver_alm.py` 将 `emit_lbfgs_fn`（支持 `lbfgs`/`lbfgsb`）或 `emit_newton_cg_fn`（无盒约束）与 `con_ir` 发射进同一 LLVM Module，外层循环原地更新乘子与罚因子 $\rho$；退出 LLVM 后，`_native_alm_runner.py` 用轻量 `f_kernel` 补算一次纯净的 $f(x^*)$ 写入 `result.value`。
- **原生 vs Python 细微差异**：原生版乘子硬截断为 `1e8`（Python 默认 `lam_bound=1e10`）、罚因子增长判定 `viol > 0.25 * prev_viol`（Python 默认 `violation_ratio=0.5`）、内层容差按 `0.1` 衰减（Python 按 `0.25`）；且 `inner_solver="trust_region"` 目前走 Python `compiled_oracle` 路径。

#### 2. `SQP`（稠密静态 + 稀疏块结构全原生融合！）

- 源码：`solvers/constrained/sqp.py`、`_native_sqp_runner.py`、`llvm/_solver_sqp*.py`（6 个子模块）。
- 同时支持目标模式 `fun=` 与最小二乘残差模式 `residual_fun=`（若目标模式传动态顶点变量 `x`，还会自动尝试用 `extract_sparse_sos_residuals` 从 `TensorGraph` 中反向识别平方和残差结构！）。
- **双原生路线**：
    1. **稠密静态 SQP（`_solver_sqp_dense.py`）**：维护 **Powell 阻尼 BFGS** 拟牛顿 Hessian $B$（当 $s^\top y < 0.2\,s^\top B s$ 时按 $\theta = \frac{0.8\,s^\top B s}{s^\top B s - s^\top y}$ 凸组合保正定），每步在**同一 LLVM Module 内**调用 `__qp_dense_core`（Ruiz 10 轮均衡 + HS-SSN-ALM）求搜索方向 $p$。
    2. **稀疏块 SQP（`_solver_sqp_sparse.py`、`_solver_sqp_sparse_ir.py`、`_solver_sqp_sparse_sym.py`）**：将第 8 章的 `discover_sparse_gn_structure` 与稀疏约束雅可比发现 `discover_sparse_sqp_constraints` 结合，在 `ShapePolyCache(16)` 中缓存 CSC $P$、$A$ 与鞍点 KKT 符号骨架；使用精确 Gauss-Newton Hessian $P = J_r^\top J_r$ + 自适应 Levenberg 正则（初值 `1e-9` f64 / `1e-6` f32，接受乘 `0.2`，线搜索失败乘 `100` 最多重试 4 次、上限 `1e6`），每步模块内调用 `__qp_sparse_core`（SQD-QDLDL）求解稀疏 QP 子问题！
- **Han $L_1$ 精确罚函数线搜索（`_solver_sqp_ls.py`）**：

    $$\phi_\mu(x) = f(x) + \mu\left(\|h(x)\|_1 + \|\max(0, c(x))\|_1\right)$$

    动态更新罚系数 $\mu \ge \max(\|y_{\text{qp}}\|_\infty + 1, \dots)$ 并做 Armijo 回溯。

- **模块内弹性可行性恢复（Elastic Feasibility Restoration）**：当某一步的线性化 QP 子问题不可行或病态（`emit_qp_is_bad` 检测到非有限解、`qprc >= 2`，或 `qprc == 1` 且原始残差超限）时，SQP **绝不直接崩溃退出**，而是留在 LLVM 机器码内自动切入 L2 惩罚弹性恢复：

    - 稠密路径（`emit_sqp_dense_elastic_build_fn`）：组装无等式约束的正则化二次子问题 $P_{\text{el}} = B + d_{\text{reg}}I + \mu_{\text{el}}(A_{\text{eq}}^\top A_{\text{eq}} + A_{\text{in,viol}}^\top A_{\text{in,viol}})$，直接调用 `m = 0` 的 `__qp_dense_core`；
    - 稀疏路径（`emit_sqp_sparse_elastic_body`）：调用 `__qp_sparse_core(rho=mu_el, delta=1/mu_el, ruiz_iters=0)`，若方向导数非负则退回缩放的负 L2 罚梯度；
    - 两者均配合 L2 罚函数线搜索推进，仅当 $\mu_{\text{el}}$ 达上限（`1e5` f64 / `1e4` f32）且步长 $\|p\|_\infty \le \text{xtol}$ 仍无法消除违约时，诚实返回 `SolverStatus.INFEASIBLE`（状态码 `5`）！

---

## 9.3 自动回退判定速查表

只要你的 `res.execution_mode` 不是 `"native_fused"`（或 `"cuda_fused"`），对照下表 10 秒内必能定位原因：

| 命中条件 | 实际 `execution_mode` | 根因说明 |
| --- | --- | --- |
| `backend="python"` 或传入自定义 Python `grad_fun`/`jac_fun`/`hvp_fun`/`hess_fun`/`eq_jac_fun`/`ineq_jac_fun` | `"python_fallback"` | 跳过了 `DefaultOracleCompiler`，外循环与求导均在 Python |
| 图内含 `c_fwd_addr == 0` 的 Python `@pg.custom_op` | `"python_fallback"` | `has_python_custom_op(kir)` 触发 `InterpreterKernel`（CUDA 直接抛 `PDGCCompileError`） |
| `backend="interpreter"` | `"compiled_oracle"` | 显式选择双级参考解释器执行核函数 |
| 在不支持原生边界投影的求解器上加 `bounds`（`DenseNewton`/`BatchedNewton`/`BatchedBFGS`/`NewtonCG`/`TrustRegionNewtonCG`/`GN`/`LM`/`ALM(newton_cg)`） | `"compiled_oracle"` | 退回 Python 外循环（`ALM(lbfgsb)`、`LBFGSB`、`LBFGS`、`BFGS`、`SQP` 均原生支持 `bounds`！） |
| `ALM(inner_solver="trust_region")`、或 `ALM` 含多叶子动态约束、或 `SQP` 传 `argnums != 0` / 自定义 `qp_subsolver` | `"compiled_oracle"` | 对应原生发射器不存在或无法打包多叶子动态约束（注：SQP 兜底的 `DefaultQPSubsolver` 内部仍调 LLVM `run_dense_qp`） |
| `DenseNewton` 传动态变量；`Batched*` 传多叶子/非 1D 批；`LM`/`GN`/`SQP` 既非静态又未匹配稀疏模式；或不同 Oracle 间 `sym_dims` 非子集关系 | `"compiled_oracle"` | 不满足单模块统一维度列表或融合前置条件 |

---

## 9.4 本章源码精读清单 & 思考题

建议顺着这 4 条纵深线精读（不必平铺直叙通读全部文件）：

1. **总控与桥接**：`src/pdgc/solvers/base.py` → `unconstrained/plan.py` → `_compiler_bridge.py`
2. **一阶无约束融合**：`unconstrained/lbfgs.py` → `_native_runners.py` → `llvm/_solver_lbfgs.py`
3. **稀疏最小二乘融合**：`least_squares/lm.py` → `_native_lm_runner.py` → `llvm/_solver_lm.py`
4. **紧约束 SQP 融合**：`constrained/sqp.py` → `_bridge_constrained.py` → `llvm/_solver_sqp_dense.py` 与 `_solver_sqp_sparse.py`

**思考题**：

1. **为什么把一个内含 `pg.scan` 动态时域递推的目标函数直接传给 `pg.LBFGS` 或 `pg.AugmentedLagrangian`，不写任何特殊代码就能跑出 `execution_mode="native_fused"` 且 `ffi_calls=1`？**
    - *提示*：把第 3、4、5、6 章串成闭环：`pg.scan` 的前向与逆向 BPTT 都降级成 `ScanStage`，子体核以 `internal=True` 内联，子体工作区已扁平拼入外层 `KernelIR.workspaces`。对 `_solver_lbfgs.py` 来说，`fg_ir` 就是个标准的 5 参 C-ABI `internal` 函数！
2. **为什么稀疏 `SQP` 允许用户只写 `fun=my_cost`（不传 `residual_fun`），有时依然能自动跑上稀疏 Gauss-Newton SQP？**
    - *提示*：查看 `_bridge_constrained.py` 对 `extract_sparse_sos_residuals` 的调用——它会在 `TensorGraph` 中模式匹配形如 $\sum \frac{1}{2} r_k^2$ 的平方和目标并抽取出底层残差节点。
3. **为什么 `SolverResult` 一定要暴露 `ffi_calls` 和 `python_callbacks`，而不只是打印总耗时？**
    - *提示*：在性能回归测试与基准实验中，单看耗时容易被硬件抖动掩盖；直接断言 `execution_mode == "native_fused"`、`ffi_calls == 1`、`python_callbacks == 0`、`compile_count == 1` 才能把“意外回退到 Python 循环或意外重编译”挡在 CI 门外！

---

下一章：[第 10 章：二次规划（QP）求解器家族与四路声明式结构融合](10_qp_family_and_structured_fusion.md)
