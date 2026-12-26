# 第 5 章：图优化、vmap 向量化、自适应静态轴切分与融合降级

> [目录](README.md) · 上一章：[第 4 章：图级自动微分 —— VJP/JVP、高阶变换、Scan BPTT、线性转置与隐式 KKT 微分](04_autodiff_and_implicit_diff.md) · 下一章：[第 6 章：CPU 运行时 —— C ABI、64B 工作区、LLJIT、SIMD、无 GIL 并行与分层线代](06_cpu_llvm_runtime_and_linalg.md)

**本章涉及源码**（`src/pdgc/compiler/passes/` 中除稀疏与 QP 结构发现外的 18 个文件，约 4,600 行）：

- 优化流水线：`pipeline.py`、`_custom_ad_inline.py`、`cse_dce.py`、`_dce.py`、`simplify.py`、`_const_fold.py`、`_stencil_match.py`、`_hoist.py`、`_cond_fuse.py`
- 整图向量化：`vmap_lift.py`、`_vmap_regions.py`
- 轴切分、聚类与降级：`_axis_plan.py`、`cluster.py`、`lower.py`、`_batch_lower.py`、`_lower_maps.py`、`_scalar_lower.py`、`_scan_lower.py`

**本章目标**：吃透 `TensorGraph` 变成高效 `KernelIR` 之间的全部核心 Pass——理解 `optimize_graph` 为什么按这个顺序跑定点迭代、Stencil 识别与 Gather 下推如何消灭全批中间张量、`vmap_lift` 如何在静态时域下守住 `HybridShape` 铁律、自适应静态轴切分（64/8 策略）如何避免大静态维编译爆炸，以及聚类与降级如何产出可并行的融合循环。

---

## 5.1 图优化流水线：`optimize_graph` 的精确五步架构

源码位置：`src/pdgc/compiler/passes/pipeline.py`（仅 40 行）

微分完成后，图里通常留着大量 `0.0 * x`、`1.0 * x`、重复子表达式、已完成的 `TensorCustomADRegion` 壳子以及相邻同条件的 `cond` 区域。`optimize_graph(graph, output_ids)` 按如下精确顺序对其进行瘦身：

```mermaid
flowchart TD
    In["微分/追踪后的 TensorGraph"] --> S1["1. inline_custom_ad_graph\n内联 primal_graph，擦除 STOP_GRADIENT"]
    S1 --> S2["2. eliminate_cse_dce\n公共子表达式消除 + 死代码消除"]
    S2 --> LoopStart{"3. 定点循环（最多 4 轮）"}
    LoopStart --> S3a["simplify_graph:\n(a) _algebraic_simplify\n(b) hoist_and_recognize_stencils\n(c) _algebraic_simplify"]
    S3a --> S3b["eliminate_cse_dce"]
    S3b --> Check{"节点列表完全不变?"}
    Check -- "否（且 < 4 轮）" --> LoopStart
    Check -- "是（提前收敛）" --> S4["4. fuse_cond_regions\n融合同条件且无环依赖的 cond 区域"]
    S4 --> S5["5. 最终 eliminate_cse_dce"]
```

### 各阶段核心细节

1. **为什么第一步先做 `inline_custom_ad_graph`（`_custom_ad_inline.py`）？**
    因为此时自动微分已经结束，`TensorCustomADRegion` 与 `STOP_GRADIENT` 不再需要阻止求导穿透；提前把 `primal_graph` 拼平（并递归处理 `cond`/`scan` 内部），后面的代数化简与 CSE 就能跨过自定义微分边界继续优化！（同时，后续 `_algebraic_simplify`/`_hoist`/`_cond_fuse` 重建 `TensorGraph` 时不再搬运 `custom_ad_regions`，依赖第一步已彻底清空它们。）
2. **代数化简与常量折叠（`simplify.py`、`_const_fold.py`）**：
    - 布局折叠：消除恒等 `BROADCAST`/`RESHAPE_INNER`/`SLICE_INNER`/`BATCH_PERMUTE`，复合连续的同类型布局算子（例如两个连续 `SLICE_INNER` 合并为一个组合 `index_map`，两个连续 `BATCH_PERMUTE` 合成一次或直接抵消）；均匀零常量喂给 `AFFINE_SCATTER_ADD` 直接折叠成零。
    - **`MATMUL` 免费吸收转置**：若 `MATMUL` 的 2D 内维操作数直接来自交换最后两轴的 `BATCH_PERMUTE` 或等价转置 `SLICE_INNER`，直接翻转 `MatmulPayload.trans_a`/`trans_b` 标志，省掉一次完整矩阵转置！
    - 标量恒等式与有限值常量折叠：全常量输入由 `try_fold_scalar` 在编译期直接求值（要求浮点结果 `np.isfinite`，跳过除零）；化简 `x+0`、`x*0`、`x*1`、`x*(-1)->NEG`、`x/1`、`x**2->MUL(x,x)`、`x**0.5->SQRT(x)`、双 `NEG`/双 `NOT` 抵消、`SELECT` 常量条件或双臂相等折叠。
3. **CSE 与 DCE（`cse_dce.py`、`_dce.py`）**：
    - **CSE**：绝不对 `INPUT`、`OPAQUE_CALL`、`CUSTOM_AD_OUT`、`SCAN_OUT` 去重；对 8 个交换律算子（`ADD`/`MUL`/`MAX`/`MIN`/`HYPOT`/`EQ`/`NE`/`AND`/`OR`）规范化参数顺序 `(min(a,b), max(a,b))` 提高命中率；对 `CONST` 用 `freeze_static_value` 作哈希键；对 `COND_OUT` 还会去重 `env_ids` 并递归跑分支内 CSE。
    - **DCE**：保留 `output_ids`（以及 `keep_inputs=True` 时的所有 `INPUT`）；对 `COND_OUT` 做到**按输出槽位精简**——死掉的分支输出槽位会被删除，其余槽位重新连续编号，分支内部递归跑 `run_dce(..., keep_inputs=False)`，随后扫描残留 `ENV_ARG` 剔除未使用的 `env_ids`！
4. **`cond` 区域融合（`_cond_fuse.py`）**：
    - 在不含同级 `scan_regions` 的图层上不动点扫描每一对 `(r1, r2)`，当且仅当满足 **4 条规则**时合并：
        1. 共享同一条件 `r1.pred_id == r2.pred_id`；
        2. 两者分支内部均不含 `scan_regions`；
        3. `r1` 不依赖 `r2` 的任何输出；
        4. `r2` 的环境参数中不存在“经由非 `cond` 节点间接依赖 `r1`”的路径（防止合并后破坏拓扑序）。
    - 亮点：如果 `r2` 的某个 `env_id` 直接就是 `r1` 的某个 `COND_OUT`，合并时会把它在分支内部**直连**到 `r1.true_outs`/`r1.false_outs`，彻底消灭外层中转！合并完毕后执行 `_toposort_graph` 恢复严格拓扑序。

---

## 5.2 Stencil 识别与 Gather 下推（`_stencil_match.py`、`_hoist.py`）

注意命名误区：`_hoist.py` 做的不是传统循环不变量外提，而是一项针对轨迹规划与因子图极具威力的优化——**Stencil 窗口识别**与 **Gather 下推（Gather Hoisting）**，夹在 `simplify_graph` 的两趟 `_algebraic_simplify` 之间运行。

### 场景痛点

假设用户写了一个 B 样条或局部滑窗代价，先对全轨迹 `(V, 3)` 做了逐点变换 `y = f(cp)`，再按局部边/滑窗做 `y[span_base[:, None] + np.arange(4)]`：

- 朴素编译会先分配一块 `(V, 3)` 临时工作区算完所有控制点的 `y`，再开第二个循环做 `GATHER`；
- 如果把 `GATHER` **下推穿透 `f`** 直达叶子 `cp`，不仅消灭了整块中间工作区，还能让 `GATHER` 与后续边计算彻底融合成**单趟 `BatchLoop`**！

### 实现机制

1. **受保护全批集合 `_compute_needed_full_batch`**：从 `output_ids`、区域入口和 `GATHER` 的索引 `idx_id` 反向标记（故意**不穿透 `GATHER`/`GATHER_WINDOW` 的查表端 `table`**）。凡是不在该集合里的节点，都无需物化全批，允许把 `GATHER` 下推穿透它！
2. **Stencil 识别（`_stencil_match.py`）**：
    - 识别两类连续偏移模式 `[off, off+1, ..., off+width-1]`：`base + const_int_vec` 与 `stack([base+c0, base+c1, ...])`；
    - 识别由同一张表、同一 `base_id` 连续偏移组成的 `stack([GATHER(...), ...])`，统一重写为融合的 `GATHER_WINDOW`；
    - 把匹配到 Stencil 的 `SCATTER_ADD` 重写为 `SCATTER_ADD_WINDOW`。
3. **记忆化下推 `hoist_gather`**：
    - 要求源节点不在 `needed_full_new` 中且满足单批维或静态形状，可穿透：`ELEMENTWISE`（自动保留未沿批维变化的标量/低秩操作数）、`BROADCAST`、`RESHAPE_INNER`、`SLICE_INNER`（平铺 `index_map`）、`CONCAT_INNER`、`INNER_REDUCE_*`/`INNER_LOGSUMEXP`（平移规约轴），以及在单标量索引（非窗口且 `idx.inner_shape == ()`）时穿透 `MATMUL`/`CHOLESKY`/`TRSM`/`LU_SOLVE`！

---

## 5.3 整图向量化：`vmap_lift.py` 与 `_vmap_regions.py`

`lift_graph_vmap(graph, output_ids, batch_dim, mapped_env_slots)` 接收单样本子图，为所有传递依赖于 `mapped_env_slots` 的节点在最左侧添上一维 `batch_dim: int | SymDim`：

- **常规算子抬升**：
    - 未依赖映射输入的节点（`INPUT`/`CONST`/`DIM_SIZE` 等）保持原形，按需广播，不做多余复制；
    - 对广播秩差 `pad = orig_tgt.ndim - orig_src.ndim > 0` 的映射操作数，`_broadcast_mapped` 对静态源先 `RESHAPE_INNER` 补 `1` 再广播，对动态源先广播再 `BATCH_PERMUTE` 把 `batch_dim` 移回第 0 维；
    - `AFFINE_SLICE`/`AFFINE_SCATTER_ADD` 仅在 `batch_dim` 为静态整数且节点静态时向内拼接步幅；
    - `CONCAT_INNER` 与所有规约算子把轴号全部 `+1`；
    - `GATHER`/`GATHER_WINDOW` 禁止查表端被映射（允许索引端被映射），`SCATTER_ADD*` 和 `OPAQUE_CALL` 对映射输入明确抛 `PDGCUnsupportedOpError`。
- **三大区域抬升（`_vmap_regions.py`）**：
    - **`TensorCondRegion`**：任一分支输出或 `pred` 被映射，则强制对齐两条分支输出到同一映射状态。
    - **`TensorCustomADRegion`**：同时抬升 `primal_graph`、`fwd_graph`、`bwd_graph`、`jvp_graph`；精妙之处在于 `bwd_graph`——对于**未被 `vmap` 映射的共享参数输入**，若其反向余切在 `vmap` 中变成了带批维的张量，自动插入 **`BATCH_REDUCE_SUM(axes=(0,), keepdims=False)`** 把整批梯度规约加总！
    - **`TensorScanRegion`（最重要的设计取舍）**：
        1. 先跑 **carry 不动点**：反复抬升 `body_graph`，只要某个 carry 输出变成了 mapped，就把对应 carry 输入也加入 `carry_m` 并重跑，直到收敛；
        2. **守住 `HybridShape` 铁律的分叉**：
            - **当 `batch_dim` 是动态 `SymDim` 且扫描步数 `length_dim` 是非 1 静态整数 `T != 1`**：如果直接保持 `TensorScanRegion`，扫描输出 `ys` 会变成 `(T, B, ...)`——静态整数 `T` 排在动态 `B` 前面，**直接违反 `HybridShape` 铁律**！因此 `lift_scan_region` 会在此分支自动将 `T` 步静态展开（`T == 0` 发射空零常量；`T > 0` 按正/逆序逐拍切片、拼接 `l_body` 并用 `CONCAT_INNER(stack=True, axis=1)` 拼成合法的 `(B, T, ...)`），结果自然融进单层动态 `B` 循环！
            - **当 `length_dim` 是动态 `SymDim`（或 `T == 1` 或 `batch_dim` 静态）**：保持 $O(1)$ 融合 `TensorScanRegion`！在入口用 `swap_leading_two`（`perm=(1, 0, ...)`）把映射 `xs` 从 `(B, T, ...)` 换成 `(T, B, ...)` 喂进扫描，扫描吐出的 `(T, B, ...)` 在出口再换回 `(B, T, ...)`。

---

## 5.4 自适应静态轴切分（`_axis_plan.py`）：突破“小内维展开”的天花板

早期部分动态编译有个天然瓶颈：如果用户的数组是纯静态 `(512, 512)` 或 `(B, 256, 3)`，若无脑把 `inner_shape` 全部展开成 `ScalarGraph` 标量节点，图大小和 LLVM 编译时间会瞬间爆炸！

`src/pdgc/compiler/passes/_axis_plan.py` 用一个极简而高效的算法解决了这个问题：

### 64 / 8 切分法则（`split_shape_axes`）

- 阈值来自 `RuntimeConfig.get("inner_unroll_budget")`（环境变量 `PDGC_INNER_UNROLL_BUDGET`，默认 **`64`**），展开尾容量设为 `tail_cap = min(8, budget)`（默认 **`8`**）。
- 若 `shape.inner_size <= 64`（如 `(6, 6)`、`(4, 4)`、`(64,)`）：**不切分**，返回 `((), inner)`，完全展开到寄存器级标量。
- 若 `shape.inner_size > 64`（例如 `(500, 3)` 或 `(64, 16, 4)`）：从右往左贪心把内层维度装进 `unroll_shape`，只要满足 `split > 1` 且 `tail_prod * inner[split - 1] <= 8` 就继续保留在展开尾部，剩下的左侧静态大轴全部切进 `static_loops`（**至少切出第 0 个大静态轴**）：
    - 例 1：`(500, 3)` → `inner_size=1500 > 64` → `static_loops = (500,)`，`unroll_shape = (3,)`（500 步 `BatchLoop`，每次展开 3 个标量！）。
    - 例 2：`(500,)` → `static_loops = (500,)`，`unroll_shape = ()`（1D 连续循环，无缝命中第 6 章的显式 SIMD 向量化！）。
    - 例 3：`(64, 16, 4)` → `static_loops = (64, 16)`，`unroll_shape = (4,)`。

### 哪些算子绝不切分？与 BLAS/LAPACK 的分工

- `plan_node_loop_dims` 为以下算子**严格保留纯动态批维、永不切分静态内轴**：
    `MATMUL`、`CHOLESKY`、`TRSM`、`LU_SOLVE`、`BATCH_PERMUTE`、`COND_OUT`、`OPAQUE_CALL`、`SLICE_INNER`、`GATHER`、`GATHER_WINDOW`（`SCAN_OUT` 则返回 `()`）。
- `CONCAT_INNER` 保护拼接轴及其右侧所有轴（`min_tail = len(inner) - (axis - batch_ndim)`）；非均匀 `CONST` 通过 `const_varying_tail` 保护非恒定尾部轴。
- **与 BLAS/LAPACK 的分工**：`_axis_plan.py` 本身**不查** BLAS/LAPACK 阈值；线代矩阵维度全部完整留给 `SmallLinalgStage`，由 `lower.py` 查 `blas_min_dim (24)`、`blas_min_flops (32768)`、`lapack_min_n (48)` 决定 `use_blas` 标志！

---

## 5.5 融合聚类（`cluster.py`）与降级至 `KernelIR`（`lower.py` 等）

### 1. 零拷贝 `RESHAPE_INNER` 别名与聚类融合（`cluster.py`）

- **`reshape_alias_roots(graph)`**：如果 `RESHAPE_INNER` 与源节点拥有相同 `batch_dims`，就将它们在内存层面**零拷贝别名为同一个根缓冲区**；但会显式 pin（拒绝别名）跨越 `SCATTER_ADD*`、`GATHER*`、非 carry `SCAN_OUT` 与 `SCAN_OUT.xs_ids` 边界的情况，避免破坏首维步长契约。
- **物化集合 `must_materialize`**：图输出、线代/`BATCH_PERMUTE`/切分 `INNER_LOGSUMEXP` 操作数、`SCAN_OUT` 接口、`GATHER*`/`AFFINE_SLICE` 查表与索引端、`SCATTER_ADD*` 索引及非零目标、不兼容消费者的非均匀常量，必须落盘到 `BufferSpec` 或 `WorkspaceBuf`。
- **屏障边（`barrier_edges`）与贪心 Kahn 拓扑融合**：
    - 每个节点先构造成原子单元（`COND_OUT`/`OPAQUE_CALL`/`SCAN_OUT` 按 `region_id`/`call_id` 成组，其余单节点）；
    - 凡跨越非 `batch_loop` 单元、规约/散射 sink（`BATCH_REDUCE_*`/`SCATTER_ADD*`/`AFFINE_SCATTER_ADD`/切分内规约）、`GATHER*`/`AFFINE_SLICE`、`unit_dims` 不一致，或静态切分步幅 `(dim_map, prod(unroll))` 不一致的边，全部标为屏障边；
    - 调度器跑确定性 Kahn 拓扑排序（`ready.sort()`）：每遇到一个 `"batch_loop"` 种子，用 BFS 尽可能把所有就绪且循环域相同、且与当前簇无屏障边冲突的后继 `"batch_loop"` 单元合并进**同一个融合 `BatchLoop`**！

### 2. 降级核心机制（`lower.py`、`_batch_lower.py`、`_scalar_lower.py`、`_scan_lower.py`）

- **自动工作区清零与拷贝**：`BATCH_REDUCE_SUM`、`AFFINE_SCATTER_ADD`、切分 `INNER_REDUCE_SUM` 以及目标为全零常量的 `SCATTER_ADD*` 自动标记 `zero_init=True`；目标非零的 `SCATTER_ADD*` 或共享同一根缓冲区的重复输出，则发射前置 `emit_copy_stage`。
- **切分 `INNER_LOGSUMEXP` 的三阶段数值稳定降级（`emit_split_logsumexp_stages`）**：当大静态轴被切分且跨越规约轴时，自动分配 `ws_lse_max` 和 `ws_lse_sum (zero_init=True)`，降级为 3 个连续 `BatchLoop`：
    1. `ReduceStore(MAX)` 求每行最大值 `m`；
    2. 用 `SELECT(|m| < inf, ...)` 防止空切片/`-inf` 产生 `NaN`，累加 `exp(x - m)` 到 `ws_lse_sum`；
    3. 计算 `m + log(safe_s)` 写回输出（阶段 3 支持 `parallelizable=True`）。
- **`BatchLoop.parallelizable` 精确充要条件（`_batch_lower.py:777-797`）**：
```python
  parallelizable = bool(
      loop_dims
      and not has_opaque           # 递归扫描 ScalarGraph 与所有嵌套 ScalarCondRegion
      and not scatters
      and not sparse_accums
      and not reductions
      and not strided_stores
      and stores
      and all((not st.accumulate) and (0 in st.dim_map) for st in stores)
  )
```
    只有满足“第 0 循环轴写入互不重叠、无任何累加/规约/散射/黑盒调用”时，才允许后端开启多线程 `*_range` 切分！
- **`ScanStage` 递归降级与工作区扁平化（`_scan_lower.py`）**：
    - 将 `init_ids`、`xs_ids`（去掉首维 `T`）、`env_ids` 包装成合成输入 `__sin_{slot}` 拼接进循环体子图，执行一遍 `eliminate_cse_dce` 后**递归调用 `lower_to_kernel_ir`** 得到 `body_kernel`；
    - 为每路 carry 分配 ping-pong 临时缓冲 `__scan_{stage_id}_ctmp_{k}`，并把 `body_kernel.workspaces` 里的每一块原样扁平追加到外层 `workspaces`（命名为 `__scan_{stage_id}_bws_{i}`），记录首块名 `body_ws_start_buf` 与全名元组 `body_ws_bufs`，同时把 `body_kernel.sym_dims` 和 `custom_ops` 合并到外层核。

---

## 5.6 本章源码精读清单 & 思考题

建议按执行流精读以下 6 个文件：

1. `src/pdgc/compiler/passes/pipeline.py`
2. `src/pdgc/compiler/passes/_hoist.py` 与 `_stencil_match.py`
3. `src/pdgc/compiler/passes/vmap_lift.py` 与 `_vmap_regions.py`
4. `src/pdgc/compiler/passes/_axis_plan.py`
5. `src/pdgc/compiler/passes/cluster.py`
6. `src/pdgc/compiler/passes/_scan_lower.py`

**思考题**：

1. **为什么 `vmap` 包裹一个静态长度 `T=10` 的 `pg.scan`（同时 `vmap` 的批维 `B` 是动态 `SymDim`）时，`_vmap_regions.py` 必须把 `T=10` 展开，而当 `T` 也是动态 `SymDim` 时却不需要展开？**
    - *提示*：直接对照第 1 章的 `HybridShape` 铁律——`(10, SymDim("B"), ...)` 非法，因为非 1 静态整数不能排在 `SymDim` 之前；而 `(SymDim("T"), SymDim("B"), ...)` 完全合法，只需扫描前后用 `BATCH_PERMUTE(1, 0, ...)` 换轴即可保持 $O(1)$ 图大小。
2. **如果一个循环体里同时有 `DirectStore(accumulate=False, dim_map=(0,))` 和 `StridedStore(accumulate=True)`，`BatchLoop.parallelizable` 是 `True` 还是 `False`？为什么？**
    - *提示*：`False`！`StridedStore` 带有累加语义（对应 `AFFINE_SCATTER_ADD`），不同批迭代可能写向重叠的目标切片，若多线程并发会产生数据竞争。
3. **当 `a` 形状为 `(100, 100)` 做 `np.sum(a * a)` 时，`_axis_plan.py` 会如何切分它的 `static_loops` 与 `unroll_shape`？**
    - *提示*：`100 * 100 = 10000 > 64`，`tail_cap = 8`；最内层维度 `100 > 8`，所以 `split` 停在 `rank = 2`：`static_loops = (100, 100)`，`unroll_shape = ()`——生成紧凑的二维标量循环（内层 100 维正好步幅 1，直接命中第 6 章的 SIMD 向量化！）。

---

下一章：[第 6 章：CPU 运行时 —— C ABI、64B 工作区、LLJIT、SIMD、无 GIL 并行与分层线代](06_cpu_llvm_runtime_and_linalg.md)
