# 第 3 章：两级 IR 设计 —— TensorGraph、算子注册表与 KernelIR

> [目录](README.md) · 上一章：[第 2 章：前端自动建模 —— 两遍追踪、DimInference、NEP-18 与控制流](02_frontend_tracing_and_ops.md) · 下一章：[第 4 章：图级自动微分 —— VJP/JVP、高阶变换、Scan BPTT、线性转置与隐式 KKT 微分](04_autodiff_and_implicit_diff.md)

**本章涉及源码**（Layer 1 `src/pdgc/compiler/ir/`，共 5 文件、~870 行）：

- `src/pdgc/compiler/ir/tensor_ir.py`（209 行）
- `src/pdgc/compiler/ir/_tensor_payloads.py`（307 行）
- `src/pdgc/compiler/ir/op_registry.py`（128 行）
- `src/pdgc/compiler/ir/kernel_ir.py`（388 行）
- `src/pdgc/compiler/ir/__init__.py`（140 行）

**本章目标**：掌握 `PDGC` 整个编译器的中枢语言——为什么采用两级 IR、第一级 `TensorGraph` 的全部 33 种算子与 3 种嵌套区域、单一事实源 `op_registry.py` 的 49 种标量算子，以及第二级 `KernelIR` 的 4 种执行阶段与 12 种显式访存原语。

---

## 3.1 为什么必须分成两级 IR？

任何同时支持“高阶自动微分/整图向量化”和“低层 SIMD/GPU/稀疏内存生成”的编译器，如果只用一层 IR 都会陷入两难：

- **太低层**（过早展开成标量循环和指针偏移）：求矩阵 `CHOLESKY`/`TRSM` 导数、识别 B 样条 `GATHER_WINDOW` 稀疏结构、对 `scan` 做逆向 BPTT 或对 `vmap` 做整图抬升几乎不可能；
- **太高层**（只有张量 DAG）：无法表达临时工作区复用、64 字节对齐、SIMD 向量化、多线程并行安全判定或统一 CPU/GPU 核函数 ABI。

因此 `PDGC` 在 `compiler/ir/` 划出一条极其清晰的边界：

```mermaid
flowchart LR
    subgraph T1["Tier 1: TensorGraph（张量数学层）"]
        TG["33 种 TensorOp + 27 种 Payload\n3 种嵌套区域 (Cond / CustomAD / Scan)\n承载：AD · vmap_lift · 图优化 · 稀疏/QP结构发现"]
    end
    subgraph T2["Tier 2: KernelIR（显式内存与循环层）"]
        KIR["BufferSpec + WorkspaceBuf\n4 种 KernelStage + 12 种访存原语 + ScalarGraph\n承载：参考解释器 · CPU LLVM · CUDA NVPTX"]
    end
    T1 -- "自适应轴切分 + 聚类 + 降级\n(_axis_plan / cluster / lower)" --> T2
```

> **重要事实**：`compiler/ir/` 内部所有节点和配置载荷本身没有 `validate()` 方法；它在构造期通过 `__post_init__` 强制调用 `validate_dtype` 守住 5 种白名单 dtype，并依赖构造器维护四条隐式结构不变量：
>
> 1. `node.id == graph.nodes.index(node)`；
> 2. 区域 `region.id` 严格等于其在 `regions` / `custom_ad_regions` / `scan_regions` 中的下标；
> 3. `graph.nodes` 保持严格拓扑序（使 VJP 只需倒序 `fwd_count - 1 .. 0`、JVP 只需正序 `0 .. fwd_count - 1` 扫描）；
> 4. 多输出算子（`COND_OUT`、`OPAQUE_CALL`、`CUSTOM_AD_OUT`、`SCAN_OUT`）共享 `region_id`/`call_id` 并以连续槽位编号。

---

## 3.2 第一级 IR：`TensorGraph`（33 种算子、27 种 Payload、3 种区域）

源码位置：`src/pdgc/compiler/ir/tensor_ir.py`、`_tensor_payloads.py`

一张 `TensorGraph` 包含 4 个列表：

- `nodes: list[TensorNode]`（每个节点为不可变 `(id, op, args, shape: HybridShape, dtype, payload: OpPayload)`）
- `regions: list[TensorCondRegion]`
- `custom_ad_regions: list[TensorCustomADRegion]`
- `scan_regions: list[TensorScanRegion]`

### 全部 33 种 `TensorOp` 分类总览

| 类别 | 数量 | 精确枚举成员（`TensorOp`） | 关键 Payload（`_tensor_payloads.py`） |
| --- | :---: | --- | --- |
| **图 I/O 与元信息** | 4 | `INPUT`、`CONST`、`ENV_ARG`、`DIM_SIZE` | `InputPayload(name, index, argpos, is_diff)`、`ConstPayload(value, fill, weak)`、`EnvArgPayload(slot)`、`DimSizePayload(sym)` |
| **逐元素与布局变换** | 8 | `ELEMENTWISE`、`BROADCAST`、`SLICE_INNER`、`AFFINE_SLICE`、`AFFINE_SCATTER_ADD`、`CONCAT_INNER`、`RESHAPE_INNER`、`BATCH_PERMUTE` | `ElementwisePayload(scalar_op)`、`SliceInnerPayload(index_map, out_inner)`、`AffineSlicePayload(offset, out_inner, strides)`、`AffineScatterAddPayload(offset, target_inner, strides)`、`ConcatInnerPayload(axis, stack)`、`BatchPermutePayload(perm)` |
| **规约算子** | 7 | `INNER_REDUCE_SUM`、`BATCH_REDUCE_SUM`、`INNER_REDUCE_MAX`、`BATCH_REDUCE_MAX`、`INNER_REDUCE_MIN`、`BATCH_REDUCE_MIN`、`INNER_LOGSUMEXP` | 统一使用 `ReducePayload(axes, keepdims, batch_ndim)`（注意：没有 `PROD` 规约） |
| **静态小/中矩阵线代** | 4 | `MATMUL`、`CHOLESKY`、`TRSM`、`LU_SOLVE` | `MatmulPayload(trans_a, trans_b)`、`TrsmPayload(lower, trans)`、`CholeskyPayload`、`LuSolvePayload` |
| **间接索引与散射** | 5 | `GATHER`、`GATHER_WINDOW`、`SCATTER_ADD`、`SCATTER_ADD_WINDOW`、`SCATTER_ADD_2D` | `GatherWindowPayload(width, offset)`、`ScatterAddWindowPayload(width, offset)` 等 |
| **结构化控制与微分边界** | 5 | `COND_OUT`、`OPAQUE_CALL`、`STOP_GRADIENT`、`CUSTOM_AD_OUT`、`SCAN_OUT` | `CondOutPayload(region_id, slot)`、`OpaqueCallPayload(custom_op, call_id, out_slot)`、`StopGradientPayload`、`CustomADOutPayload(region_id, slot)`、`ScanOutPayload(region_id, is_carry, slot)` |

> 特别留意 `AFFINE_SLICE` 与 `AFFINE_SCATTER_ADD` 这一对互为伴随的算子：它们用常数级元信息 `(offset, out_inner/target_inner, strides)` 表达大静态数组的切片与反向累加，是后来支持大型静态内维（超过 `inner_unroll_budget=64`）而不爆炸的关键！

### 3 种结构化嵌套区域

1. **`TensorCondRegion`**：
    - 字段：`id, pred_id, env_ids, true_graph, false_graph, true_outs, false_outs`。
    - 分支子图只能通过 `ENV_ARG(slot)` 读取 `env_ids[slot]`，输出通过外层的 `COND_OUT(region_id, slot)` 取出。
2. **`TensorCustomADRegion`**：
    - 字段：`id, kind ("custom_vjp" | "custom_jvp"), name, input_ids, primal_graph, primal_outs`，以及可选的 `fwd_graph/fwd_primal_outs/fwd_res_outs/bwd_graph/bwd_outs` 或 `jvp_graph/jvp_primal_outs/jvp_tan_outs`。
    - 仅存在于自动微分前；微分完成后由 `inline_custom_ad_graph` 彻底内联剥壳。
3. **`TensorScanRegion`**：
    - 字段：`id, length_dim (int | SymDim), reverse, init_ids, xs_ids, env_ids, body_graph, body_carry_outs, body_y_outs`。
    - 无论 `T = 0` 还是 `T = 1000`，图中永远只有这一个区域节点；外层通过 `SCAN_OUT(region_id, is_carry=True/False, slot)` 读取最终 carry 或整条 `ys` 序列。

---

## 3.3 单一事实源：`op_registry.py` 与全部 49 种 `ScalarOp`

源码位置：`src/pdgc/compiler/ir/op_registry.py`

`scalar_op_specs() -> dict[ScalarOp, ScalarOpSpec]` 是全库标量数学算子的**唯一真理源**（注意是函数而非模块级常量，遵循仓库“零模块级常量”规范），精确覆盖全部 **49 / 49** 个 `ScalarOp` 枚举成员：

```python
@dataclass(frozen=True)
class ScalarOpSpec:
    op: ScalarOp
    arity: int                         # -1 (OPAQUE_CALL), 0 (元操作), 1, 2, 3 (SELECT)
    num_kind: str                      # "special"|"cast"|"numeric"|"float"|"cmp"|"bool"|"select"
    np_name: str | None = None         # 前端 NumPy ufunc 映射名
    llvm_intrinsic: str | None = None  # LLVM 跨平台内建指令
    libm_f64: str | None = None        # C libm double 符号
    libm_f32: str | None = None        # C libm float 符号
    simd_vectorizable: bool = False    # 是否可进入 _batch_loop_simd 向量主循环
```

### 49 种 `ScalarOp` 能力矩阵

| 分组 | 数量 | 具体算子 | 后端代码生成特征 |
| --- | :---: | --- | --- |
| **元操作 / 转换** | 7 | `CONST`、`LOAD`、`ENV_ARG`、`COND_OUT`、`OPAQUE_CALL`、`DIM_SIZE`、`CAST` | 仅 `CAST` 标记 `simd_vectorizable=True` |
| **纯算术 / 比较 / 逻辑 / 选择**（直接 LLVM 指令） | 16 | `NEG`、`SIGN`、`ADD`、`SUB`、`MUL`、`DIV`、`LT`、`LE`、`GT`、`GE`、`EQ`、`NE`、`AND`、`OR`、`NOT`、`SELECT` | **全部 16 个均 `simd_vectorizable=True`** |
| **仅 `llvm_intrinsic`（无 `libm`）** | 6 | `ABS` (`llvm.fabs`)、`FLOOR`、`CEIL`、`SQRT`、`MAX` (`llvm.maximum`)、`MIN` (`llvm.minimum`) | **全部 6 个均 `simd_vectorizable=True`**（与上两组 + `CAST` 合计恰好 **23 个**可 SIMD 向量化算子！） |
| **同时有 `llvm_intrinsic` 与 `libm`** | 5 | `EXP`、`LOG`、`SIN`、`COS`、`POW` | 均 `simd_vectorizable=False`；CPU 用 LLVM intrinsic，CUDA 走 `__pdgc_nvptx_*` 纯 IR 数学库 |
| **仅 `libm`（无 `llvm_intrinsic`）** | 15 | `EXPM1`、`LOG1P`、`TAN`、`ARCSIN`、`ARCCOS`、`ARCTAN`、`TANH`、`SINH`、`COSH`、`ASINH`、`ACOSH`、`ATANH`、`FMOD`、`HYPOT`、`ATAN2` | 均 `simd_vectorizable=False`；CPU 调 `libm`（共 20 个 `libm` 算子），CUDA 全部由 `__pdgc_nvptx_*`（恰好 20 个！）接管 |

> 看到这个完美的对称性了吗？`op_registry.py` 中标记了 `libm_f64`/`libm_f32` 的恰好是 **20 个算子**，而第 7 章 CUDA 后端 `cuda/math_emit.py` 里的 `needs_nvptx_math` 集合也恰好就是这 **20 个算子**！

---

## 3.4 第二级 IR：`KernelIR`（4 种 Stage、12 种访存原语与越界汇总）

源码位置：`src/pdgc/compiler/ir/kernel_ir.py`

经过第 5 章的自适应切分、聚类与降级后，抽象的 `TensorGraph` 变成一份内存和循环完全显式的 `KernelIR`：

```python
@dataclass(frozen=True)
class KernelIR:
    name: str
    sym_dims: tuple[SymDim, ...]
    inputs: tuple[BufferSpec, ...]
    outputs: tuple[BufferSpec, ...]
    workspaces: tuple[WorkspaceBuf, ...] = ()
    stages: tuple[KernelStage, ...] = ()
    custom_ops: dict[str, CustomOp] = field(default_factory=dict)
```

### 1. 缓冲区规范：`BufferSpec` 与 `WorkspaceBuf`

- `BufferSpec(name, shape, dtype)` 描述输入/输出张量内存。
- `WorkspaceBuf(name, shape, dtype, zero_init, per_thread_scratch=False)` 描述编译期规划好的中间工作区：
    - `zero_init=True`：在阶段执行前用 `nbytes > 0` 守卫的 `llvm.memset` 清零（用于规约累加、散射累加等）；
    - `per_thread_scratch=True`：标记该临时缓冲区仅在单次批迭代内私有使用（例如 `LU_SOLVE` 的局部矩阵拷贝 `ws_lu_a_*` 和枢轴数组 `ws_lu_ipiv_*`），**因此不阻碍多线程 `*_range` 并发执行**（每个线程从自己的 `WorkspacePool` 拿独立草稿区）！

### 2. `BatchLoop` 内的 `ScalarGraph` 与全部 12 种访存原语

在 `BatchLoop` 中，所有静态内层轴都已展开为一张标量 SSA 图 `ScalarGraph(nodes: list[ScalarNode], regions: list[ScalarCondRegion])`，外部内存交互由 5 种 Load 和 7 种 Store/Accum 精确刻画：

| 方向 | 访存原语 | 语义与核心用途 |
| --- | --- | --- |
| **Load (5)** | `DirectLoad` | 按 `dim_map` 对齐当前循环索引连续读取整个 `inner_shape` |
| | `ScalarLoad` | 读取与批循环无关的纯静态缓冲区（广播进循环体） |
| | `GatherLoad` | 先读索引缓冲 `idx_buf_name`，再查表 `table_name` |
| | `GatherWindowLoad` | 读取标量基址 `base_buf_name`，连续抓取 `[base + offset, base + offset + width)` 窗口 |
| | `StridedLoad` | `AFFINE_SLICE` 降级产物：按 `(batch_inner_stride, base_offset, axis_strides, inner_strides)` 零拷贝跨步读取 |
| **Store / Accum (7)** | `DirectStore` | 连续写出（支持 `accumulate=True` 原地累加） |
| | `StridedStore` | `AFFINE_SCATTER_ADD` 降级产物（默认 `accumulate=True`） |
| | `ReduceStore` | 跨循环归约写出，`kind: ReduceOpKind` 为 `SUM` / `MAX` / `MIN` |
| | `ScatterAdd` | 间接索引散射累加 |
| | `ScatterAddWindow` | 连续窗口散射累加（`GATHER_WINDOW` 的伴随） |
| | `SparseBlockAccum` | 2D 块坐标 `(row_idx_buf, col_idx_buf)` 累加至 2D 块矩阵 |
| | `CSCSparseAccum` | 因子图/稀疏 QP 专用：通过一维 `scatter_map_buf` 将局部上三角非零元直接累加到扁平 CSC `H_data` 数组 |

### 3. 全部 4 种 `KernelStage`

1. **`BatchLoop`**：
    - `loop_dims: tuple[SymDim | int, ...]`：**注意这里既可以包含动态 `SymDim`，也可以包含第 5 章自适应切分下来的大静态 `int` 轴！**
    - 携带 `loads`、`stores`、`reductions`、`scatters`、`sparse_accums`、`csc_accums`、`strided_stores`、`body: ScalarGraph`，以及决定能否多线程分块的标志 **`parallelizable: bool`**。
2. **`SmallLinalgStage`**：
    - 专门承载 `MATMUL`、`CHOLESKY`、`TRSM`、`LU_SOLVE`（`SmallLinalgKind`），带 `use_blas: bool` 标志以及 `LU_SOLVE` 所需的 `work_buf`/`ipiv_buf`/`rhs_work_buf` 名称。
3. **`BatchPermuteStage`**：
    - 显式张量轴转置（动态批轴互换或大内维转置）。
4. **`ScanStage`**：
    - 递归持有一个已经完全降级好的 `body_kernel: KernelIR`！
    - 关键工程技巧：`_scan_lower.py` 会把 `body_kernel.workspaces` 全部扁平追加到外层 `KernelIR.workspaces`（记录在 `body_ws_start_buf` 与 `body_ws_bufs`），同时分配每路 carry 的双缓冲 `carry_tmp_bufs`。于是外层内存规划器（`WorkspacePlan`）和所有原生融合求解器无需感知 `scan` 嵌套层数，一次性就能算清整棵核树的总工作区字节数！

### 4. `KernelIR.gather_bounds()`：一次汇总、前置验界

`KernelIR` 唯一的方法 `gather_bounds() -> tuple[GatherBound, ...]` 会扫描所有顶层 `BatchLoop` 中的 `GatherLoad`、`GatherWindowLoad`、`ScatterAdd`、`ScatterAddWindow`、`SparseBlockAccum` 和 `CSCSparseAccum`，按 `(target_buf, index_name)` 归并出最小的 `min_offset` 和最大的 `max_offset_exclusive`（注意：它不递归进入 `ScanStage.body_kernel`，因为子核编译时会独立检查自己的 `gather_bounds()`）。

后端据此在主循环开始之前一次性验证全部索引是否落在 `[0, target_dim)` 内，既确保越界必抛 `PDGCBoundsError`，又把分支检查完全移出热循环内部！

---

## 3.5 本章源码精读清单 & 思考题

建议直接阅读（不到 900 行，结构一目了然）：

1. `src/pdgc/compiler/ir/tensor_ir.py`
2. `src/pdgc/compiler/ir/op_registry.py`
3. `src/pdgc/compiler/ir/kernel_ir.py`

**思考题**：

1. **为什么 `BatchLoop.loop_dims` 的类型标注是 `tuple[SymDim | int, ...]`，而 `SmallLinalgStage.loop_dims` 却是 `tuple[SymDim, ...]`？**
    - *提示*：因为 `_axis_plan.py` 会把超过 `inner_unroll_budget=64` 的大静态轴切出来放进 `BatchLoop.loop_dims` 作为循环执行，而 `MATMUL`/`CHOLESKY`/`TRSM`/`LU_SOLVE` 从不切分静态矩阵维，只在 `SmallLinalgStage` 里保留动态批维。
2. **为什么 `WorkspaceBuf` 新增了一个 `per_thread_scratch` 字段，而不是把所有带 workspace 的核函数一刀切禁止多线程？**
    - *提示*：批量 `LU_SOLVE`（如 `B=2048` 个 6×6 线性方程组）需要每条样本私有的 `ws_lu_a` 草稿缓冲；标记 `per_thread_scratch=True` 后，`has_range_entry` 允许为它生成 `*_range` 入口，每个线程用独立 `WorkspacePool` 互不干扰！
3. **`KernelIR` 为什么要把 `CSCSparseAccum` 做成一等公民访存原语，而不是靠普通 `ScatterAdd` 模拟？**
    - *提示*：`CSCSparseAccum` 直接把局部上三角非零元按预计算的 `scatter_map_buf` 映射到 1D 扁平数组 `H_data`（还支持把未碰撞的自环对扔进末尾 `sink` 槽位），让稀疏 Gauss-Newton 和稀疏 QP 共享同一套 $O(\text{nnz})$ 组装与 `gather_bounds()` 越界校验。

---

下一章：[第 4 章：图级自动微分 —— VJP/JVP、高阶变换、Scan BPTT、线性转置与隐式 KKT 微分](04_autodiff_and_implicit_diff.md)
