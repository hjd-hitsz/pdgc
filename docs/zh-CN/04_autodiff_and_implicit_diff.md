# 第 4 章：图级自动微分 —— VJP/JVP、高阶变换、Scan BPTT、线性转置与隐式 KKT 微分

> [目录](README.md) · 上一章：[第 3 章：两级 IR 设计 —— TensorGraph、算子注册表与 KernelIR](03_two_tier_ir.md) · 下一章：[第 5 章：图优化、vmap 向量化、自适应静态轴切分与融合降级](05_passes_optimization_and_lowering.md)

**本章涉及源码**（约 4,900 行）：

- `src/pdgc/compiler/autodiff/` 全 17 个文件：`vjp.py`、`jvp.py`、`_graph_ops.py`、`_scalar_vjp.py`、`_scalar_jvp.py`、`_linalg_vjp.py`、`_linalg_jvp.py`、`_shape_ops.py`、`_structural_ad.py`、`_vjp_cond.py`、`_jvp_cond.py`、`_scan_ad.py`、`_custom_ad.py`、`_gauss_newton.py`、`transforms.py`、`implicit.py`
- 隐式 KKT 可微 QP 算子：`src/pdgc/frontend/ops/qp_diff.py`、`_qp_diff_adjoint.py`、`_qp_diff_runtime.py`

**本章目标**：完整掌握 `PDGC` 的“图到图（`TensorGraph -> TensorGraph`）”自动微分架构——如何用同一套图引擎支撑一阶 VJP/JVP、FoR 高阶 HVP/Hessian、分支零泄漏 `cond` 微分、动态时域 `scan` 两步 BPTT、`@custom_jvp` 自动线性转置，以及零重分解的隐式 KKT 微分 `pg.qp_solve` / `pg.qp_solve_sparse`。

---

## 4.1 为什么采用“图到图”自动微分？

与 PyTorch 的运行期 Tape 不同，`PDGC` 的整个自动微分系统完全工作在 Tier-1 IR `TensorGraph` 上——**输入一张 `TensorGraph`，产出的依然是一张普通 `TensorGraph`**。这种设计带来四大结构性收益：

1. **无限阶可组合**：对导数图再跑一遍 `jvp_graph` 就自然得到 HVP 和 Hessian，无需额外编写二阶算子表。
2. **导数图享受全套优化**：微分阶段故意只管“写对数学公式”，把冗余零项、重复子表达和 `custom_ad` 壳子全部留给下一章的 `optimize_graph` 统一消除和融合。
3. **动态批维与稀疏性天然保留**：`GATHER` 的反向是 `SCATTER_ADD`，`GATHER_WINDOW` 的反向是 `SCATTER_ADD_WINDOW`，`TensorScanRegion` 的反向是逆序 `TensorScanRegion`，微分后仍然完全多态、可进单一 LLVM/CUDA 模块。
4. **单扫架构极其简洁**（`vjp.py` / `jvp.py` / `_graph_ops.py`）：
    - 先用 `clone_tensor_graph` 复制原图并记下 `fwd_count = len(cloned.nodes)`，包装进类型安全的 `GraphEmitter`（对恒等 `broadcast`/`reshape_inner`/`batch_permute` 自动短路）；
    - 校验目标输出与求导输入全部为浮点类型（`require_float_node`），插入 `__cotangent` 或 `__tangent` 节点；
    - **活跃节点剪枝（`compute_active_nodes`）**：从 `wrt_set` 正向传播可达性，仅激活浮点节点、在 `STOP_GRADIENT` 处截断、跳过 `SIGN`/`FLOOR`/`CEIL`、忽略 `SELECT` 的布尔条件及所有 gather/scatter 的整数下标；
    - **多输出单次触发**：对 `COND_OUT`、`OPAQUE_CALL`、`CUSTOM_AD_OUT`、`SCAN_OUT` 按 `region_id`/`call_id` 预先分组，仅在最小节点号 `min(slots.values())` 处触发一次整体求导；
    - `run_vjp_sweep` 按 `fwd_count - 1 .. 0` 倒序扫一遍，`run_jvp_sweep` 按 `0 .. fwd_count - 1` 正序扫一遍（并用 `ancestor_ids(output_ids)` 跳过死区，保证未被引用的 `custom_vjp` 区域不会在 JVP 时误报错）。

---

## 4.2 标量算子微分与数值保护策略（`_scalar_vjp.py`、`_scalar_jvp.py`）

全库 49 种 `ScalarOp` 中，12 种离散/比较/逻辑算子（`SIGN`、`FLOOR`、`CEIL`、`LT`/`LE`/`GT`/`GE`/`EQ`/`NE`、`AND`/`OR`/`NOT`）直接返回 `None`（零导数）。`CAST` 仅在输入输出同为浮点时穿透或转换导数精度。

其余浮点算子遵循一个清晰的工程原则——**对分支路由与典型 0/0 奇点显式用 `SELECT` 保护，而对单目定义域边界保持纯净不额外加分支**：

| 算子 | 精确微分实现与保护规则 |
| --- | --- |
| **`SELECT(c, a, b)`** | VJP：`da = select(c, dy, 0.0)`，`db = select(c, 0.0, dy)`；绝不写 `c * dy`，根除 `0.0 * NaN` |
| **`POW(a, b)`** | 对底数 `a`：`b_zero = (b == 0)`，`safe_a = select(b_zero, 1.0, a)`，`select(b_zero, 0.0, b * pow(safe_a, b - 1))`；对指数 `b`：`a_pos = (a > 0)`，`safe_a = select(a_pos, a, 1.0)`，`select(a_pos, y * log(safe_a), 0.0)` |
| **`MAX` / `MIN`** | 相等处严格 **0.5 / 0.5 平权分配**：`tie_or_zero = select(a == b, 0.5 * dy, 0.0)`，JVP 对应 `0.5 * (ta + tb)` |
| **`HYPOT(a, b)`** | 原点处保护：`nz = (y > 0)`，`safe_y = select(nz, y, 1.0)`，`scale = select(nz, dy / safe_y, 0.0)` |
| **`ATAN2(a, b)`** | 原点处保护：`denom = a^2 + b^2`，`nz = (denom > 0)`，`scale = select(nz, dy / select(nz, denom, 1.0), 0.0)`，`da = scale * b`，`db = -scale * a` |
| **`FMOD(a, b)`** | `q = a / b`，`trunc_q = select(q >= 0, floor(q), ceil(q))`，`da = dy`，`db = -(dy * trunc_q)` |
| **`SQRT`、`LOG`、`DIV`、`ARCSIN`/`ARCCOS`/`ACOSH`/`ATANH`** | 按标准解析导数直接发射（例如 `dy / (2*y)`、`dy / x`），定义域边界不做静默兜底（符合 Fail-Fast 哲学） |

---

## 4.3 形状、索引、规约与线代算子伴随对

### 1. 形状与索引算子（`_shape_ops.py`、`_structural_ad.py`）

- **对称伴随对**：
    - `AFFINE_SLICE` $\leftrightarrow$ `AFFINE_SCATTER_ADD`（互为精确转置，大静态切片反向仍保持 $O(1)$ 描述！）
    - `GATHER` $\leftrightarrow$ `SCATTER_ADD`、`GATHER_WINDOW` $\leftrightarrow$ `SCATTER_ADD_WINDOW`
    - `BROADCAST` $\leftrightarrow$ `reduce_to_shape`（按内维 keepdim → 内维 drop → 批维 drop → 批维 keepdim 四步规约）
    - `BATCH_PERMUTE(perm)` $\leftrightarrow$ `BATCH_PERMUTE(inv_perm)`
- **`SLICE_INNER` 扇出反转（`emit_slice_inner_vjp`）**：若源数组某个元素被切片多次读取（`max_mult > 1`），若存在较少读取次数则给 `dy` 拼一个零槽，再构造 `max_mult` 层 `SLICE_INNER` 累加，既精确又无需引入 `scatter`。
- **`SCATTER_ADD_2D` 值梯度（`emit_scatter_2d_values_vjp`）**：标量下标用两级嵌套 `GATHER`；静态 `(n, m)` 展平为 `row*m + col` 单次 `GATHER`；动态 `n` + 静态 `m` 先按行 `GATHER`，再对列 `k in range(m)` 切片并用 `SELECT(col_idx == k, ...)` 筛选；动态 `m` 的非标量索引则明确抛 `PDGCUnsupportedOpError`。
- **规约微分**：
    - `INNER_LOGSUMEXP`：$\text{softmax} = \exp(x - y_{\text{exp}})$，VJP 为 $\bar{y}_{\text{exp}} \cdot \text{softmax}$，JVP 为 $\sum (\dot{x} \cdot \text{softmax})$；
    - `INNER/BATCH_REDUCE_MAX/MIN`：对所有等于极值的元素平分权重 `mask / max(sum(mask), 1)`。

### 2. 矩阵线代解析微分（`_linalg_vjp.py`、`_linalg_jvp.py`）

4 个线代算子全部直接用已有 IR 组合出解析矩阵导数，避免展开标量循环：

- **`MATMUL`**：`_classify_matmul` 识别 `mm`（批矩阵乘）、`mv`（矩×向）、`vm`（向×矩）、`vv`（内积）4 类，`mm` 直接复用 `trans_a`/`trans_b` 标志反向相乘，`mv`/`vm` 用广播外积，最后用 `reduce_to_shape` 规约批广播。
- **`CHOLESKY`**（$A = L L^\top$，设 $\Phi = \text{tril}(1, -1) + \frac{1}{2} I$）：
    - **VJP**：$P = L^\top \bar{L}$，$S = \frac{1}{2}(\Phi \odot P + (\Phi \odot P)^\top)$，$Y = L^{-\top} S$，$Z = L^{-\top} Y^\top$（两次 `TRSM(lower=True, trans=True)`），$\bar{A} = \frac{1}{2}(Z + Z^\top)$；
    - **JVP**：$\dot{A}_{\text{sym}} = \frac{1}{2}(\dot{A} + \dot{A}^\top)$，$U = L^{-1} \dot{A}_{\text{sym}}$，$W = L^{-1} U^\top$，$\dot{L} = L (\Phi \odot W)$。
- **`TRSM`**（$\text{op}(A) X = B$，支持 1D 向量与 2D 矩阵右端项）：
    - **VJP**：$G = \text{trsm}(A, \bar{X}, \text{trans}=\neg\text{payload.trans})$，$\bar{B} = \text{reduce}(G)$，$\bar{A} = \text{mask}_{\text{tril/triu}}(-X G^\top \text{ 或 } -G X^\top)$；
    - **JVP**：$\dot{X} = \text{trsm}(A, \dot{B} - \text{op}(\text{mask}(\dot{A})) X)$。
- **`LU_SOLVE`**（$A X = B$）：
    - **VJP**：$G = \text{lu\_solve}(A^\top, \bar{X})$，$\bar{B} = \text{reduce}(G)$，$\bar{A} = \text{reduce}(-G X^\top)$；
    - **JVP**：$\dot{X} = \text{lu\_solve}(A, \dot{B} - \dot{A} X)$。

> 顺带一提：`transpose_last2`（`_shape_ops.py`）在转置大型矩阵时会自动查 `RuntimeConfig.get("inner_unroll_budget")`（默认 `64`），超过预算用 `BATCH_PERMUTE`，否则用 `SLICE_INNER`。

---

## 4.4 分支安全 `cond` 微分（`_vjp_cond.py`、`_jvp_cond.py`）

许多框架对条件分支求导会同时算出两条分支再用 `where` 选，一旦未走分支含 `sqrt(x)`（`x < 0`）或 `1/x`（`x == 0`），就会触发致命的 `0.0 * NaN = NaN` 梯度污染。

`PDGC` 的 `emit_cond_vjp` 从结构上杜绝这一问题：

1. 把外层存在的 output cotangents 追加到 `bwd_env_ids = region.env_ids + tuple(cot_ids)`；
2. **独立克隆 `true_graph` 与 `false_graph`**，在两条分支内部各自递归执行 `run_vjp`；
3. 发射一张**共享同一 `pred_id` 的新 `TensorCondRegion`**，分支输出就是对应分支对各 `active_env_slots` 的梯度！

于是运行时未走分支的导数计算根本不会被执行，实现真正的短路与零 `0.0 * NaN` 泄漏。`emit_cond_jvp` 完全对称。

---

## 4.5 动态时域 `scan` 微分：两步 BPTT 与单扫描 JVP（`_scan_ad.py`）

动态时域 `T` 的反向传播（BPTT）不能展开图——它必须在图大小 $O(1)$ 的前提下对任意运行时 `T` 求导。`emit_scan_vjp` 的实现非常优雅：

```mermaid
flowchart LR
    Orig["原始 TensorScanRegion\n(carry_0, xs, env) -> (carry_T, ys)"] --> Step1["Step 1: 增广前向 Scan (aug_rid)\n保持原 reverse 方向\n额外输出每步入口 carry -> saved_carries (T, *carry)"]
    Step1 --> Step2["Step 2: 逆向 BPTT Scan (rev_rid)\nreverse = not region.reverse\nCarry = (d_carry, d_env_acc)\nXS = (saved_carries, orig_xs, d_ys)"]
    Step2 --> Out["输出：\n最终 d_carry -> d_init\n最终 d_env_acc -> d_env\n序列输出 -> d_xs"]
```

- **Step 1（保存全轨迹）**：如果存在 carry（`n_c > 0`），克隆 `body_graph` 构造增广前向扫描 `aug_rid`，将其 `body_y_outs` 指向每步入口的 carry `ENV_ARG`（若循环体未读某 carry 则补一个直通 `ENV_ARG`），得到形状为 `(length_dim, *carry.shape.dims)` 的全轨迹张量 `saved_carries`（当前不做重计算 checkpointing）。
- **Step 2（逆向扫描 `rev_rid`）**：
    - 将 `reverse` 取反；
    - 逆向 carry 由两部分组成：`active_carries`（来自外层最终 carry 梯度）+ `active_envs`（捕获的外层环境变量梯度累加器，初值 `0.0`，每步做 `env_acc_in + step_g`）；
    - 逆向输入 `rev_xs` 为 `(*saved_carries, *region.xs_ids, *present_d_ys)`；
    - 用 `_remap_env_slots` 把原循环体内的 `ENV_ARG` 槽位重排到新约定的 `[rev_carries..., rev_xs..., env_ids...]` 布局，在克隆的 `bwd_body` 内部跑一遍 `run_vjp`，产出的 `rev_carry_outs` 和 `rev_y_outs` 组成完整的逆向 `TensorScanRegion`！
- **JVP（`emit_scan_jvp`）**：无需保存轨迹，只需把 primal 与 tangent 的 carry / xs / env 交错重排进一个同向 `TensorScanRegion`，在循环体内跑一遍 `run_jvp` 即可一步完成。

---

## 4.6 `@custom_vjp` / `@custom_jvp` 与自动线性转置（`_custom_ad.py`）

- **`emit_custom_vjp_vjp`**：调用 `splice_subgraph` 把 `fwd_graph` 拼入外层拿 `res_ids`，再把 `bwd_graph` 拼在 `(*res_ids, *cot_ids)` 上，把非 `None` 梯度累加回输入。
- **`emit_custom_jvp_jvp`**：直接把 `jvp_graph` 拼在 `(*input_ids, *tan_ids)` 上。
- **核心亮点：`emit_custom_jvp_vjp`（如何从用户只写的 `custom_jvp` 自动推导出 VJP？）**：
    - 用户只定义了前向切线映射 $(\dot{x}) \mapsto \dot{y} = J(x)\,\dot{x}$（存在 `region.jvp_graph` 里，输入槽 `[0..n_in)` 是 primal，`[n_in..2*n_in)` 是 tangent）。
    - 因为 $\dot{y}$ 关于 $\dot{x}$ 是线性函数，对 `jvp_graph` **关于输入切线槽位 `n_in + i` 求一次反向模式 VJP**，就把 $J(x)\,\dot{x}$ 精准线性转置成了 $J(x)^\top \bar{y}$！
    - 具体步骤：克隆 `jvp_graph` → 在输出切线 `jvp_tan_outs` 上播撒新增的 `ENV_ARG(2*n_in + slot)` 余切种子 → 对 `tan_env_ids` 运行 `run_vjp` → 把转置后的子图用 `(*region.input_ids, *zero_tans, *cot_outer)` 拼回外层图！
- 注意反向方向是不对称的：若对包含活跃 `custom_vjp` 的图求 JVP，`jvp.py` 会显式抛出 `PDGCUnsupportedOpError`。

---

## 4.7 高阶变换（`transforms.py`）与 Gauss-Newton（`_gauss_newton.py`）

| 变换函数 | 核心策略 | 产出字段 |
| --- | --- | --- |
| `value_and_grad_graph` | 要求 0D 标量浮点输出，播撒 `1.0` 跑 `run_vjp_sweep` | `(graph, value_id, grad_ids)` |
| `hvp_graph` | **Forward-over-Reverse (FoR)**：先 `value_and_grad_graph`，再对 `grad_ids` 跑 `jvp_graph` | `(graph, value_id, grad_ids, tangent_input_ids, hvp_ids)` |
| `jacrev_graph` | 逐输出行 `row_idx in range(m)` 构造单位基 `basis_node` 扫 `run_vjp_sweep` | `(graph, out_id, jac_ids)` |
| `jacfwd_graph` | 逐输入列 `col_idx in range(n)` 构造单位基 `basis_node` 扫 `run_jvp_sweep` | `(graph, out_id, jac_ids)` |
| `hessian_graph` | **FoR**：先 `value_and_grad_graph`，再逐输入列对 `grad_ids` 跑 `run_jvp_sweep` 组装分块矩阵 | `(graph, value_id, hessian_ids)` |
| `gauss_newton_graph` | 自动选 rev/fwd 构造局部或完整雅可比 $J_i$：若 `wrt.batch_dims == r_batch` 且 $m \le n_i$ 走 `vjp`，否则走 `jvp`；支持矩阵 `(..., m, m)`、全同形、向量 `(..., m)`、标量/批 4 种权重 $W$，组装 $J_i^\top W r$ 与 $J_i^\top W J_j$ | `(graph, residual_id, jacobian_ids, grad_ids, hessian_block_ids)` |

---

## 4.8 隐式微分（`implicit.py`）与零重分解可微 QP（`qp_diff.py`）

对于由最优性条件 $F(x^*(\theta), \theta) = 0$ 隐式定义的解 $x^*(\theta)$，隐函数定理给出反向传播公式：

$$\left(\frac{\partial F}{\partial x}\right)^\top \lambda = \frac{\partial L}{\partial x^*}, \qquad \frac{\partial L}{\partial \theta} = -\left(\frac{\partial F}{\partial \theta}\right)^\top \lambda$$

### 1. 通用图构造器：`implicit_vjp_graphs`（`compiler/autodiff/implicit.py`）

`implicit_vjp_graphs(optimality_graph, opt_out_id, x_node_ids, theta_node_ids)` 不绑定任何具体线性求解器，只纯粹生成两张 VJP 图封装在 `ImplicitVJPGraphs` 中：

- `adjoint_x`：计算 $v \mapsto (\partial F/\partial x)^\top v$（供线性求解器/共轭梯度/GMRES 解伴随方程）；
- `neg_adjoint_theta`：计算 $\lambda \mapsto -(\partial F/\partial \theta)^\top \lambda$（末尾自动附 `ScalarOp.NEG`）。

### 2. 端到端闭环：`pg.qp_solve` / `pg.qp_solve_sparse` 的零重分解隐式 KKT 微分

源码位置：`src/pdgc/frontend/ops/qp_diff.py`、`_qp_diff_adjoint.py`、`_qp_diff_runtime.py`

在双层优化（如端到端学习 MPC 代价或安全滤波器参数）中，传统可微 QP 在反向传播时往往要把整个 KKT 矩阵重新做一次 $O(n^3)$ 分解。`PDGC` 通过四步设计实现了**零重分解、零 Python 回调回退的隐式 KKT 微分**：

```mermaid
flowchart LR
    Fwd["前向 C-Pointer CustomOp\nLLVM __qp_dense_core / __qp_sparse_core"] -- "返回 (x*, token_i64)\n将活跃 (L, dinv, active_in/box, 缩放)\n写入 256 槽线程安全环形缓冲" --> Ring["QPDiffRuntime._ring[token & 255]"]
    Ring -- "反向读取前向缓存因子\n零重分解！" --> Bwd["反向 C-Pointer CustomOp\n右预条件重启 FGMRES"]
    Bwd -- "每次预条件调用 M⁻¹(r)\n直接调 LLVM sqd_ldl_solve / qdldl_solve" --> Grads["解析恢复 (g_P, g_q, g_A, g_l, g_u, g_lx, g_ux)"]
```

关键实现细节：

1. **双 C 指针 `CustomOp`**：`_qp_diff_runtime.py` 为 `float64`/`float32` 独立编译包含前向求解核（`emit_qp_dense_core_fn` / `emit_qp_sparse_core_fn`）与反向三角回代核（`emit_sqd_ldl_solve_fn` / `emit_qdldl_solve_fn`，稀疏含 `emit_ruiz_equil_sparse_fn`）的 LLVM 模块，把前向和反向回调都封装成 `ctypes.CFUNCTYPE` 写入 `c_fwd_addr`（前向的 `vjp_rule` 直接指向反向 `CustomOp`），因此 LLVM 后端无需降级到解释器。
2. **256 槽环形因子缓存**：前向返回 `(x_star, token_int64)`，并把活跃集与前向最终的 $LDL^\top$ / SQD-QDLDL 因子存入 `QPDiffRuntime._ring[tok & 255]`（稀疏符号分析则单独缓存于容量 256 的 `ShapePolyCache`）。
3. **右预条件重启 FGMRES（`_qp_diff_adjoint.py`）**：
    - 在活跃等式 + 活跃线性不等式 + 活跃盒约束组成的精确活跃 KKT 算子 `apply_a(vec)` 上求解 $A v = [-\bar{x}; 0]$；
    - `_preconditioned_gmres`（`max_restart=40`、`max_outer=4`、容差 `float32: 1e-5` / `float64: 1e-11`、两次修正 Gram-Schmidt + Givens 旋转）的预条件子 `apply_m_inv(res)` **直接复用前向缓存因子执行编译后的 LLVM 三角回代**，通常 1~3 次三角求解即可达到机器精度；
    - 通过 `pg.qp_diff_stats()` 返回 `QPDiffStats(forward_solves, backward_solves, factor_cache_hits, triangular_solves, refactorizations)` 实时观测零重分解指标（`refactorizations == 0`）。
4. **解析梯度恢复**：解出 $(v_x, v_y, v_z)$ 后解析给出所有输入梯度（稠密 $P$ 自动对称化 $\frac{1}{2}(v_x x^\top + x v_x^\top)$，稀疏 `p_ax` 按上三角散射累加，等式/固定边界上下界各分得 $-\frac{1}{2}v$）。

---

## 4.9 本章源码精读清单 & 思考题

建议按顺序精读这 6 个代表文件：

1. `src/pdgc/compiler/autodiff/vjp.py`（结合 `_scalar_vjp.py` 与 `_linalg_vjp.py`）
2. `src/pdgc/compiler/autodiff/_vjp_cond.py`
3. `src/pdgc/compiler/autodiff/_scan_ad.py`
4. `src/pdgc/compiler/autodiff/_custom_ad.py`
5. `src/pdgc/compiler/autodiff/transforms.py`
6. `src/pdgc/frontend/ops/_qp_diff_adjoint.py`

**思考题**：

1. **为什么 `emit_custom_jvp_vjp` 在把转置后的子图拼回外层图时，给输入切线槽位 `n_in .. 2*n_in - 1` 传的是全零数组 `zero_tans`？**
    - *提示*：因为 `jvp_graph` 关于切线输入是线性的，其偏导 $\partial \dot{y} / \partial \dot{x}$ 理论上与 $\dot{x}$ 本身取值无关，但子图前向部分（若某些乘加依赖原切线节点）在结构上仍需要合法节点 ID；传入显式 `0.0` 常量后，下一章的常量折叠会把所有无关零项彻底消除！
2. **为什么 `emit_scan_vjp` 的 Step 1 要构造一个“增广前向扫描”，而不是直接复用原 `TensorScanRegion`？**
    - *提示*：原 `TensorScanRegion` 只输出最终 `carry_T` 与用户请求的 `ys`，并不会把每一步中间的 `carry_t` 存下来；而反向传播第 $t$ 步的雅可比依赖第 $t$ 步的入口 `carry_t`，所以必须发出一个增广前向扫描把 `saved_carries` 录成 `(T, *carry_shape)`。
3. **为什么 `pg.qp_solve` 在反向传播里已经拿到了前向活跃 KKT 因子，还要套一层 FGMRES 而不是只做一次三角回代就结束？**
    - *提示*：前向 ALM/SSN 求解器的 KKT 矩阵带有正则化项 $(\sigma, 1/\rho, \delta)$，与精确无正则的活跃 KKT 算子存在微小偏差；以前向因子作为右预条件子跑 FGMRES，只需极少数次 $O(\text{nnz})$ 三角回代就能把正则偏差彻底消到 $10^{-11}$，同时完全避免重新分解！

---

下一章：[第 5 章：图优化、vmap 向量化、自适应静态轴切分与融合降级](05_passes_optimization_and_lowering.md)
