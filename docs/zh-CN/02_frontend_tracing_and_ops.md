# 第 2 章：前端自动建模 —— 两遍追踪、DimInference、NEP-18 与控制流

> [目录](README.md) · 上一章：[第 1 章：基石层 —— 严格类型系统、混合形状与 PyTree 扁平布局](01_typing_and_hybrid_shapes.md) · 下一章：[第 3 章：两级 IR 设计 —— TensorGraph、算子注册表与 KernelIR](03_two_tier_ir.md)

**本章涉及源码**（Layer 2 `src/pdgc/frontend/`，除 `ops/qp_diff*` 外约 5,400 行）：

- 核心追踪基础设施：`traced_array.py`、`graph_builder.py`、`tracer/dim_inference.py`、`tracer/trace.py`
- 算子前端：`ops/dispatch.py`、`ops/elementwise.py`、`ops/indexing.py`、`ops/views.py`、`ops/reductions.py`、`ops/scatter.py`、`ops/linalg.py`、`ops/linalg_products.py`
- 结构化原语：`ops/control_flow.py`、`ops/scan.py`、`ops/vmap.py`、`ops/custom.py`、`ops/custom_ad.py`、`_custom_ad_common.py`、`_custom_ad_handles.py`
- 高层入口与缓存：`api.py`、`_api_core.py`、`_api_compile.py`、`_api_compiled.py`、`_api_render.py`

**本章目标**：彻底看懂一段普通 Python/NumPy 函数是如何被“无痛拦截”、自动推断动态维度、捕获多层闭包、记录成不可变 `TensorGraph`，并通过两级分桶缓存精准路由到 CPU LLVM、CUDA GPU 或参考解释器的。

---

## 2.1 `TracedArray`：如何接管 100% 原生 NumPy 语法？

源码位置：`src/pdgc/frontend/traced_array.py`、`src/pdgc/frontend/ops/dispatch.py`

用户写的是普通 NumPy 代码（如 `np.sin(x) + np.sum(A @ x, axis=-1)`）。当 `trace_function` 用 `TracedArray` 替换真实输入数组执行该函数时，四层拦截机制同时生效：

1. **运算符优先级 `__array_priority__ = 1000.0`**：保证像 `np.array([1.0, 2.0]) + traced_x` 这类左操作数是普通 `ndarray` 的表达式，优先调用 `TracedArray.__radd__` 而非 NumPy 默认广播。
2. **NEP-13 逐元素协议 `__array_ufunc__(ufunc, method, *inputs, **kwargs)`**：
    - `method == "__call__"`：`np.matmul` 路由到 `linalg_matmul`，其余全部进入 `dispatch_ufunc`（`ops/elementwise.py`）。
    - `method == "at"` 且 `ufunc is np.add`：支持原位风格的 `np.add.at(target, idx, values)`，路由到 `emit_add_at`（会重写 `target.node_id` 与 `target.hybrid_shape`，并将 `target.weak` 置 `False`）。
    - **严守 Fail-Fast（NEP-18 卫生铁律）**：任何不支持的 ufunc 或 method（如 `reduce`/`accumulate`/`outer`、带 `out=`/`where=` 参数）**绝不返回 `NotImplemented`**（否则 NumPy 会尝试强制转对象数组或静默走慢速路径），而是立刻抛出 `PDGCUnsupportedOpError`！
3. **NEP-18 函数协议 `__array_function__(func, types, args, kwargs)`**：拍平参数并解析所属 `GraphBuilder`，经由 `dispatch_array_function`（`ops/dispatch.py`）分发到 `where`/`clip`/`reshape`/`transpose`/`concatenate`/`stack`/`sum`/`mean`/`max`/`min`/`matmul`/`dot`/`outer`/`inner`/`cross`/`trace`/`linalg.norm`/`cholesky`/`solve`/`inv`/`det` 等函数；未登记函数一律抛 `PDGCUnsupportedOpError`。
4. **防逃逸魔术方法**：
    - `__array__` 抛 `PDGCTypeError`（禁止被外部库悄悄物化成 NumPy 数组）；
    - `__bool__`、`__int__`、`__float__`、`__index__` 抛 `TypeError`（防止写 `if traced_x > 0:` 这类依赖运行期数据的 Python 控制流，引导改用 `pg.cond` 或 `np.where`）；
    - `__setitem__` 抛 `PDGCUnsupportedOpError`（`TracedArray` 语义不可变，应使用 `pg.scatter_add` 或 `np.add.at`）；
    - `__len__`：若第 0 维是 `SymDim`，调用 `builder.dims.demote(d0, "len() requires static leading dimension")`——如果第 0 维尚在试用期就退回静态整数，如果已锁定动态则立刻报错！

---

## 2.2 `GraphBuilder`：SSA 建图、弱/强类型解析与多级闭包捕获

源码位置：`src/pdgc/frontend/graph_builder.py`

每个追踪作用域（顶层函数、`cond` 分支、`scan` 循环体、`vmap` 映射体、`custom_vjp`/`custom_jvp` 子图）都持有一个独立的 `GraphBuilder`，负责三件核心工作：

### 1. 顺序 SSA 节点分配

`builder.emit(op, args, shape, dtype, payload)` 直接取 `nid = len(self.graph.nodes)` 追加 `TensorNode`，天然保证了：

- 节点 ID 严格等于它在 `graph.nodes` 中的下标；
- 节点列表天然处于拓扑序（消费者 ID 必然大于所有生产者 ID）。

### 2. 弱类型字面量 vs 强类型数组（`weak` 标志）

`TracedArray` 和 `ConstPayload` 都带有一个布尔标志 `weak`：

- Python 原生 `bool`/`int`/`float` 经 `const()` 提升后为 **`weak=True`**（`bool -> bool_`，`int -> int64`，`float -> default_float_dtype`）；
- `np.ndarray` 与 `np.generic`（如 `np.float32(1.0)`）为 **`weak=False`**（强类型）。

当二元/多元算子调用 `resolve_common_dtype` / `lift2` / `lift_many` 时：

- 所有强类型操作数的 dtype 必须**完全一致**，否则立即抛 `PDGCTypeError`（杜绝 `float32 + float64` 隐式提升）；
- 弱类型可以向强类型看齐（例如 `x_f32 + 1.0` 中弱 `1.0` 自动变成 `float32`，无需用户到处写 `np.float32(1.0)`），但严禁跨越 `bool` 与数值边界，更严禁把弱 `float` 截断成 `int`（抛 `PDGCTypeError`）；
- `_coerce_weak_traced` 还会做个漂亮的小优化：如果待转换的弱 `TracedArray` 本身是个 `CONST` 节点，直接用目标 dtype 重新发射一个干净的 `CONST`，避免平白多出一条 `CAST` 节点。

### 3. 多级闭包捕获与作用域隔离（`parent_builder` 链）

```mermaid
flowchart TD
    Outer["外层 GraphBuilder\n(顶层函数)"]
    Scan["scan 子 GraphBuilder\nparent_builder = Outer\ncapture_fn = _capture_outer"]
    Vmap["vmap 子 GraphBuilder\nparent_builder = Scan\ncapture_fn = _capture_outer"]
    Cond["cond 分支 GraphBuilder\nparent_builder = None\ncapture_fn = None\nallow_level1_ops = False"]

    Outer -. "允许逐级捕获 -> 自动提升为 ENV_ARG" .-> Scan
    Scan -. "允许逐级捕获 -> 自动提升为 ENV_ARG" .-> Vmap
    Outer -- "严禁隐式闭包捕获\n必须经 *operands 显式传入" x--x Cond
```

当你在 `scan` 里嵌套 `vmap`，并在最内层直接引用了最外层的权重矩阵 `W`：

1. 算子调用 `resolve_builder(*values)` 找出所有参数中**最深的、可捕获其余祖先的**那个子 `GraphBuilder`（若两个参数来自不可比的兄弟分支，例如 `cond` 的 true/false 分支，立刻抛 `PDGCScopeError`）；
2. `builder.capture(W)` 顺着 `parent_builder` 递归向上一路捕获，在每一层自动把 `W` 追加进该区域的 `env_ids`，并在子图里分配对应的 `TensorOp.ENV_ARG(slot)` 节点。
3. 如此一来，后续反向传播（BPTT / `vmap_lift`）天然知道这个捕获变量来自外层，并自动把梯度正确累加回外层的 `W`！

---

## 2.3 `DimInference` 状态机与两遍追踪（`dim_inference.py`、`trace.py`）

源码位置：`src/pdgc/frontend/tracer/dim_inference.py`、`src/pdgc/frontend/tracer/trace.py`

### 为什么追踪必须跑两遍？

假设用户写了一个没标 `dynamic_axes` 的函数：

```python
@pg.jit
def loss(pts, obs):
    # pts: (N, 3), obs: (M, 3)
    first = pts[0]                 # 用了静态下标 0 -> pts 第 0 维其实只能是静态！
    return np.sum(obs * first)     # obs 第 0 维没有任何静态依赖 -> 可以保持动态！
```

如果只追踪一遍：当执行到 `pts` 建图起点时，还不知道后面会出现 `pts[0]`；前面节点已经用 `__vdim_0` 建好了，中途才把 `__vdim_0` 降级，整张图里既有旧符号又有新整数，拓扑与缓存键全会乱掉。

因此 `trace_function` 采用极其干净的**两遍追踪（Two-Pass Tracing）**：

```mermaid
flowchart LR
    In["用户函数 + example_args\n(+ 可选 dynamic_axes)"] --> P1["Pass 1：探索与推断\n显式轴 -> Locked\n未标注第 0 维 -> Provisional (__vdim_k)"]
    P1 --> Canon["规范化存活符号\n显式名保留；自动推断重命名为 _v0, _v1..."]
    Canon --> P2["Pass 2：干净建图\n全部存活符号设为 Locked\n重新执行函数生成最终 TensorGraph"]
    P2 --> Prog["产出 TracedProgram\n(graph, inputs, output_ids, sym_dims, signature_key)"]
```

### `DimInference` 内部数据结构与转换规则

`DimInference` 不使用外部枚举，而是维护 5 个紧密配合的内部容器：

- `_parent: dict[SymDim, SymDim]`：带路径压缩的并查集（Union-Find），用于处理动态维度对齐；
- `_concrete: dict[SymDim, int]`：记录每个符号在本次示例输入中的具体长度；
- `_demoted: dict[SymDim, int]`：已降级为静态整数的符号映射；
- `_locked: set[SymDim]`：已锁定为动态（不可再降级）的符号集合；
- `_explicit: set[SymDim]` 与 `_provisional: set[SymDim]`：区分用户显式标注与 Pass 1 试用符号。

状态转换遵循严格单调规则：

```mermaid
stateDiagram-v2
    [*] --> Provisional: "Pass 1 未标注第 0 维\nnew_provisional(len) -> __vdim_k"
    [*] --> Locked: "用户显式标注 dynamic_axes\nregister(..., locked=True, explicit=True)"
    Provisional --> Locked: "lock_dynamic()\n(gather/scatter 轴 0 等动态索引)"
    Provisional --> Demoted: "demote()\n(静态切片 / len() / 与 int 统一 / 排在静态>1 之后)"
    Provisional --> Provisional: "unify() 两个试用符号（并查集合并）"
    Provisional --> Locked: "unify() 试用 + 已锁定/显式（保留锁定根）"
    Locked --> [*]: "尝试 demote() -> PDGCShapeError"
    Demoted --> [*]: "尝试 lock_dynamic() -> PDGCShapeError"
```

关键细节：

- **代表元优先级（`unify`）**：合并两个 `SymDim` 时首先要求具体长度相等且**不能合并两个不同的 `_explicit` 符号**（否则 `PDGCShapeError`）；优先级为 `explicit > locked > provisional`。
- **广播对齐（`broadcast_dim`）**：若某维是 `provisional` 且示例长度恰好为 `1`，而另一方是其他长度（或另一个动态维），自动调用 `demote(..., "broadcast length-1 provisional dim")` 退回静态 `1` 以完成广播。
- **反例拦截（`make_hybrid_shape`）**：若构造形状时出现非 `1` 静态整数排在某个 `SymDim` 前面，自动对该 `SymDim` 调 `demote`（若该符号已被 `Locked`，当场抛 `PDGCShapeError`）。
- **`cond` 分支协调（`merge_branch_pair`）**：`true_fn` 与 `false_fn` 各自克隆一份 `DimInference` 独立追踪；合并时禁止“一分支锁死、另一分支降级”，禁止任一分支降级外层已锁定的符号，并将分支内新产生的等价合并传回外层。
- **GPU 数组无拷贝追踪**：`_collect_leaf_meta` 遇到 `DeviceArray` 或任意带 `__cuda_array_interface__` 的对象时，直接读取其 `.dtype` / `.ndim` / `.shape`，**绝不在追踪阶段触发任何 GPU→CPU 拷贝**。

Pass 2 结束后产出冻结的 `TracedProgram`，其 `signature_key = (in_treedef, shape_sig, static_sig)` 中的 `shape_sig` 仅记录符号名称与静态内维（不含具体动态长度！），为后续多态缓存奠定基础。

---

## 2.4 前端算子全景与巧妙降级策略

`src/pdgc/frontend/ops/` 把丰富的 NumPy API 干净地映射到第 3 章的 33 种 `TensorOp`：

### 1. 逐元素算子（`elementwise.py`）

- 绝大多数 NumPy ufunc 直接查表 `scalar_op_specs()`（`compiler/ir/op_registry.py`）发射 `TensorOp.ELEMENTWISE`。
- 复合 ufunc 在前端直接展开为已有原语，不污染底层 IR：
    - `square -> x*x`，`reciprocal -> 1/x`，`exp2 -> exp(x*ln2)`，`log2/log10` 换底，`deg2rad`/`rad2deg` 缩放；
    - `floor_divide` 对整数先转 `float64` 做 `floor(a/b)` 再转回整数；
    - `remainder`（仅浮点）展开为 `FMOD` + 符号校正 `np.where`；
    - `logaddexp` 展开为数值稳定的 `max(a,b) + log1p(exp(-|a-b|))`；
    - `clip` 同时兼容 NumPy 1.x 的 `a_min/a_max` 与 NumPy 2.x 的 `min/max` 关键字，底层化为 `MAX`/`MIN`；
    - `where` 仅支持 3 参形式（`ScalarOp.SELECT`），1 参 `np.where(cond)` 会产生数据相关动态长度，直接抛 `PDGCUnsupportedOpError`。

### 2. 索引、切片与视图（`indexing.py`、`views.py`）

这里藏着两个非常关键的性能分界设计：

- **对动态轴做静态整数索引（如 `x[0]` 或 `x[-1]`）**：
    - 若轴 0 是 `Provisional`：降级该轴并走静态切片；
    - 若轴 0 已 `Locked`（例如动态轨迹 `states[-1]` 取终端状态）：不降级，而是转为 `TensorOp.GATHER`（负索引自动用 `DIM_SIZE + offset` 计算下标），保持完全多态！
- **静态内维切片的自适应分叉（`SLICE_INNER` vs `AFFINE_SLICE`）**：
    - 若切片只是重排/增删维度 1 且映射连续：退化为无成本 `RESHAPE_INNER`；
    - 若被切片张量的 `inner_size > RuntimeConfig.get("inner_unroll_budget")`（默认 `64`）且允许 Level-1 算子：发射 O(1) 描述的 **`AFFINE_SLICE`**（`offset, out_inner, strides`），避免为大矩阵生成几千个元素的显式 `index_map`！
    - 否则发射显式映射表 **`SLICE_INNER`**（`index_map, out_inner`）。
- **转置 `view_transpose` 的同样分叉**：小内维走 `SLICE_INNER`，当 `inner_size > inner_unroll_budget (64)` 或涉及动态批轴重排时走 `BATCH_PERMUTE`。

### 3. 规约与散射窗口匹配（`reductions.py`、`scatter.py`）

- **规约自动分轴**：`_emit_reduce` 把 `axis` 拆成 `inner_axes`（`>= batch_ndim`）和 `batch_axes`（`< batch_ndim`），分别发射 `INNER_REDUCE_*` 和 `BATCH_REDUCE_*`；`logsumexp` 内轴走专门的 `INNER_LOGSUMEXP`，批轴展开为稳定两遍 `max + log(sum(exp(x - max)))`；`mean` 用 `DIM_SIZE` 与静态尺寸乘积作除数，支持动态长度求均值。
- **滑动窗口识别（`_match_window`）**：像 B 样条或局部有限差分常写 `cp[span_base[:, None] + np.arange(4)]`（或等价 `scatter_add`）。前端 `_match_window` 识别出仿射步进模式 `base + [off, off+1, ..., off+width-1]`，直接发射融合算子 **`GATHER_WINDOW`** / **`SCATTER_ADD_WINDOW`**（记录 `(width, offset)`），既省掉一个索引中间数组，又让第 8 章的稀疏模式发现器一眼看出连续窗口邻接！
- **2D 稀疏散射**：`pg.scatter_add_2d(target, row_idx, col_idx, values)` 与 `np.add.at(target, (r, c), v)` 发射 `SCATTER_ADD_2D` 并同时锁定轴 0 与轴 1。

### 4. 线性代数前端（`linalg.py`、`linalg_products.py`）

- **保持动态收缩维 `k` 的特殊通道**：对于 1D×1D、1D×2D、2D×1D 以及 `(1, k) @ (k, n)`，如果收缩维 `k` 是动态 `SymDim`，`linalg_matmul` **不会降级 `k`**，而是直接改写成 `MUL` + `reduce_sum`——让向量点积与加权求和保留完整的动态多态与 SIMD 融合！
- 其他情况发射 `MATMUL`、`CHOLESKY`（支持 NumPy 2.0 `upper=`）、`TRSM`（`pg.trsm`）、`LU_SOLVE`（`np.linalg.solve`）。
- `np.linalg.det` 与 `np.linalg.inv` 不占用底层 IR 算子名额：`n = 1, 2, 3` 直接展开闭式代数公式；`n >= 4` 分别用递归分块 Schur 补（`det`）和 `linalg_solve(a, eye)`（`inv`）组合而成。

---

## 2.5 结构化控制流、循环、向量化与自定义微分原语

### 1. `pg.cond(pred, true_fn, false_fn, *operands)`（`ops/control_flow.py`）

- **严格零闭包捕获**：追踪两个分支时刻意传入 `parent_builder=None, capture_fn=None, allow_level1_ops=False`；并且在追踪分支前后记录外层 `len(outer.graph.nodes)` 和 `len(outer.graph.regions)`——一旦发现分支里偷偷对外层 `TracedArray` 发射了节点，立刻**回滚外层图切片并抛出 `PDGCScopeError`**！
- **原因**：保证分支子图完全自包含，这样后端才能安全地做到真正短路跳转（绝不计算未走分支，彻底根除 `0.0 * NaN` 梯度泄漏）。

### 2. `pg.scan(f, init, xs, length=None, reverse=False)`（`ops/scan.py`）

- **O(1) 图大小 + 多级闭包捕获**：与 `cond` 相反，`scan` 开启 `parent_builder=outer, capture_fn=_capture_outer`。循环体子图的 `ENV_ARG` 槽位严格按三段排列：
    `[0 .. n_c)` 为 carry、`[n_c .. n_c + n_x)` 为 `xs` 切片（剥掉首维 `T`）、`[n_c + n_x ..)` 为自动捕获的外层 `env_ids`。
- **强约束**：循环体输出的 carry 必须与 `init` 保持完全一致的 PyTree 结构、dtype 与统一后的形状。
- **`T == 0` 安全**：eager 模式遇到 `t_len == 0` 会用全 1 哑元在 `np.errstate(all="ignore")` 下探测一次输出形状/dtype；追踪模式则由 `TensorScanRegion.length_dim` 保留符号并在运行期天然走零次循环。

### 3. `pg.vmap(fun, in_axes=0, out_axes=0, *, backend="llvm")`（`ops/vmap.py`）

- 顶层调用返回一个 `VMapFunction`（含 `.compile_count`），它把映射轴挪到轴 0 并绑定 `SymDim("__vmap_B")` 后交给内部 `CompiledFunction` 编译，最后再把输出轴 0 挪到 `out_axes`。
- 追踪期调用（支持嵌套在 `@jit`/`grad`/`scan` 内）则在子 `GraphBuilder` 追踪单样本计算图，随后调用 `lift_graph_vmap`（第 5 章详述）整图抬升。
- **关键边界修复**：`lift_graph_vmap` 完成后、调用 `splice_subgraph` 拼回外层图之前，`vmap.py` 会遍历抬升后子图的每一个 `ENV_ARG` 节点，校验 `outer.dims.resolve_shape(outer_node.shape) == outer.dims.resolve_shape(lnode.shape)` 并对齐其 `HybridShape`（避免追踪子体期间某个试用 `SymDim` 被合并后导致拼接形状失配）。

### 4. `@pg.custom_op`、`@pg.custom_vjp`、`@pg.custom_jvp` 与 `pg.stop_gradient`

- **`@pg.custom_op`（`ops/custom.py`）**：声明外部黑盒算子（`in_shapes`/`in_dtypes`/`out_shapes`/`out_dtypes`/`py_fwd`/`vjp_rule`/`jvp_rule`/`c_fwd_addr`），在图里生成 `TensorOp.OPAQUE_CALL`。若提供 C 函数指针 `c_fwd_addr != 0`（如可微 QP 算子 `pg.qp_solve`），LLVM 后端会直接内联 C 调用且保持零 Python 回调；若 `c_fwd_addr == 0`，LLVM 自动降级走 `InterpreterKernel` 并在 CUDA 后端直接报 `PDGCCompileError`。
- **`@pg.custom_vjp` / `@pg.custom_jvp`（`ops/custom_ad.py`、`_custom_ad_*.py`）**：纯 NumPy 自定义微分规则！追踪时在独立子图里分别记录 `primal_graph` + (`fwd_graph`, `bwd_graph`) 或 `jvp_graph`，封装进 `TensorCustomADRegion`；带有重入深度守卫 `self._depth > 0`（在规则内部再次调用原函数时直接穿透，避免无限递归）。
- **`pg.stop_gradient(x)`**：对每个 traced 叶子发射 `TensorOp.STOP_GRADIENT`，前向恒等、反向/前向微分截断，且在微分完成后的优化第一阶段会被彻底擦除，零运行时开销。

---

## 2.6 高层函数式 API 与两级分桶多态缓存（`api.py`、`_api_*.py`）

`src/pdgc/frontend/api.py` 暴露了完整的类 JAX 函数式接口（全部支持 `backend="llvm" | "interpreter" | "cuda"`，默认 `"llvm"`）：

| API | 核心语义 | 备注 |
| --- | --- | --- |
| `@pg.jit` | 多态编译执行 | 支持 `@pg.jit` 和 `@pg.jit(...)`；在另一个追踪内自动透明内联 `self.fn` |
| `pg.grad` / `pg.value_and_grad` | 反向模式标量求导 | 支持 `argnums`、`has_aux=True` |
| `pg.vjp` / `pg.jvp` | 一次调用式 VJP / JVP | 共享全局 `TransformCache`；`vjp` 编译前向+反向双核，`jvp` 编译单核 |
| `pg.hvp` | Forward-over-Reverse Hessian 向量积 | 单 int `argnums=ap` 时切向量位于位置 `ap + 1`；序列时位于末位 |
| `pg.jacrev` / `pg.jacfwd` | 反向 / 前向雅可比 | 自动按输出/输入树渲染块布局（`_api_render.py`） |
| `pg.hessian` | Forward-over-Reverse 二阶 Hessian | 自动将未显式指定动态轴的求导参数锁定为静态 |

### 关键设计：两级分桶缓存（`_BucketedEntryCache`）与弱引用防泄漏

为什么传 `B=16` 编译一次后，传 `B=0, 1, 512, 2048` 每次查缓存只需微秒级，连 `trace_function` 都不必重跑？

看 `src/pdgc/frontend/_api_compiled.py` 的精妙两级查找：

1. **粗桶索引（`coarse_key`）**：仅用 `(in_treedef, dtypes_tuple, ndims_tuple, static_sig)` 做 O(1) 哈希查桶——故意不包含任何维度长度！
2. **桶内精确形状匹配（`match_specs_and_dims`）**：遍历桶中候选 `CompiledEntry`，逐一校验每个静态维是否相等、以及同名 `SymDim` 在所有输入叶子间是否绑定到一致的非负长度。一旦命中，立刻拿到 `dim_values` 并直接调用已编译核函数，**完全跳过两遍追踪、自动微分、优化与 LLVM/CUDA 编译**！
3. **淘汰同步与 GC 安全**：缓存底层复用有界 LRU `ShapePolyCache`（默认 `cache_max_entries=128`），每次检测到 `evictions` 增长就同步修剪粗桶；全局 `TransformCache` 使用 `weakref.WeakKeyDictionary` + `weakref.finalize` 令牌标识函数对象，避免短生命周期闭包/方法造成内存泄漏。
4. **后端分发原则（`_api_core.py:compile_kernel_for_backend`）**：严格由 `backend` 参数决定（**传入 `DeviceArray` 不会自动把 `backend="llvm"` 切到 `"cuda"`**）；`"llvm"` 遇到 `c_fwd_addr == 0` 的 `custom_op` 自动退回 `InterpreterKernel`，`"cuda"` 则直接报 `PDGCCompileError`。

---

## 2.7 本章源码精读清单 & 思考题

建议精读以下 5 个文件：

1. `src/pdgc/frontend/tracer/dim_inference.py`
2. `src/pdgc/frontend/tracer/trace.py`
3. `src/pdgc/frontend/graph_builder.py`
4. `src/pdgc/frontend/ops/control_flow.py` 与 `ops/scan.py`
5. `src/pdgc/frontend/_api_compiled.py`

**思考题**：

1. **为什么 `pg.cond` 禁止闭包捕获并要在分支追踪后校验外层图节点数，而 `pg.scan` 却允许甚至鼓励多级闭包捕获？**
    - *提示*：`scan` 的外层捕获变量对所有时间步共享且必然会执行循环体，提升为 `env_ids` 后 BPTT 可直接对捕获变量累加梯度；而 `cond` 必须把所有依赖收敛到显式 `env_ids` 以隔离两分支并保证分支未走时绝不求值，同时检测“分支内部偷偷对外层数组做了运算却没放进子图”的作用域泄漏。
2. **在 `a = np.zeros((B, 100))` 上执行 `a[:, 10:90:2]` 和在 `b = np.zeros((B, 10))` 上执行 `b[:, 1:8:2]`，前端分别会发射什么 `TensorOp`？分界线在哪？**
    - *提示*：查 `indexing.py` 中对 `RuntimeConfig.get("inner_unroll_budget")`（默认 `64`）的比较：`100 > 64` 走 `AFFINE_SLICE`，`10 <= 64` 走 `SLICE_INNER`。
3. **如果你把一个 `DeviceArray` 传给 `@pg.jit`（未显式指定 `backend="cuda"`），会发生什么？**
    - *提示*：`api.py` 默认 `backend="llvm"` 不会自动切换后端；传 `DeviceArray` 必须显式写 `@pg.jit(backend="cuda")`。

---

下一章：[第 3 章：两级 IR 设计 —— TensorGraph、算子注册表与 KernelIR](03_two_tier_ir.md)
