# 第 1 章：基石层 —— 严格类型系统、混合形状与 PyTree 扁平布局

> [目录](README.md) · 下一章：[第 2 章：前端自动建模 —— 两遍追踪、DimInference、NEP-18 与控制流](02_frontend_tracing_and_ops.md)

**本章涉及源码**（Layer 0，共 ~750 行，零任何上层内部依赖）：

- `src/pdgc/typing/dtypes.py`（48 行）
- `src/pdgc/typing/shapes.py`（239 行）
- `src/pdgc/typing/pytree.py`（205 行）
- `src/pdgc/config.py`（212 行）
- `src/pdgc/exceptions.py`（40 行）

**本章目标**：彻底理解 `PDGC` 最底层的四个基本契约——**5 种白名单 dtype**、**符号多项式 `DimExpr`**、**混合形状 `HybridShape` 不变量**，以及**面向动态决策变量的 `FlatLayout`**。全库上至前端追踪、下至 LLVM/CUDA 内存排布，全部建立在这四个不可变数据结构之上。

---

## 1.1 严格类型系统（`dtypes.py`）：为什么不做隐式类型提升表？

打开 `src/pdgc/typing/dtypes.py`，你会惊讶于它只有 48 行。它只做一件事：**守住全库数值类型的底线**。

### 5 种白名单 dtype

`validate_dtype(dtype)` 严格限定全库只接受以下 5 种标准 NumPy 类型：

| 分类 | 白名单 `np.dtype` | 判断函数 | LLVM 标量 / 内存类型 |
| --- | --- | --- | --- |
| 浮点 | `np.float64`、`np.float32` | `is_float_dtype` | `double` / `float` |
| 整数 | `np.int64`、`np.int32` | `is_int_dtype` | `i64` / `i32` |
| 布尔 | `np.bool_` | `is_bool_dtype` | `i1`（计算） / `i8`（内存存储） |

传入 `None` 会立刻抛出 `PDGCTypeError("dtype cannot be None")`；传入 `float16`、`uint8`、`complex128`、`object` 等任何白名单之外的类型，同样直接抛出 `PDGCTypeError`。

此外，`dtypes.py` 还提供一个零拷贝辅助函数 `cast_array(value, dtype)`（内部调用 `np.asarray(value).astype(validate_dtype(dtype), copy=False)`），用于运行时边界校验。

### 设计动机：为何 `dtypes.py` 里没有“类型提升表”？

NumPy 默认允许 `float32 + float64 -> float64`，甚至在很多地方发生静默整数截断或混合精度计算。而在实时机器人优化（尤其是 GPU `float32` 与 CPU `float64` 并存）场景中，**不小心把 `float32` 悄悄升成 `float64` 会让带宽翻倍、破坏 CUDA 核函数精度预期，而悄悄把 `float` 截断成 `int` 则是灾难性的静默 bug**。

因此 `PDGC` 采用两层分工：

1. **Layer 0（`dtypes.py`）只管“合法性白名单”**，不做任何隐式类型提升；
2. **Layer 2（`GraphBuilder`）才区分“强类型值（NumPy 数组 / `np.generic`）”与“弱类型字面量（Python `int`/`float`/`bool`）”**——不同强类型直接报 `PDGCTypeError`，只有弱标量允许向强类型单向对齐（详见第 2 章第 2.2 节）。

---

## 1.2 符号维度与符号尺寸表达式（`shapes.py`）

为了让编译期在不知道具体动态长度（如 $B, T, V, E$）的情况下，依然能精确描述**缓冲区总元素数、临时工作区字节偏移、以及多叶子扁平向量的切片位置**，`shapes.py` 构建了三层不可变（`@dataclass(frozen=True)`）代数对象：

### 1. `SymDim`：动态符号维度

```python
@dataclass(frozen=True)
class SymDim:
    name: str
```

`SymDim.__post_init__` 强制要求 `isinstance(self.name, str) and self.name.isidentifier()`，否则抛 `PDGCShapeError`。`SymDim` 的相等性与哈希仅取决于 `name`（相同名字即同一符号）。

### 2. `DimTerm` 与 `DimExpr`：符号整系数多项式

内存大小往往不是单一的 `B`，而是多维动态符号与静态常数的乘积之和，例如 `48 * B + 12 * T * B + 64`。

- **`DimTerm(coeff: int, dims: tuple[SymDim, ...] = ())`**：表示单项式 $c \cdot \prod_k d_k$。构造时强制把 `coeff` 转为 `int`，并按 `d.name` 字典序规范排序 `dims`，确保 `B * T` 与 `T * B` 拥有完全一致的规范形式。
- **`DimExpr(terms: tuple[DimTerm, ...] = ())`**：表示由多个 `DimTerm` 组成的规范多项式。构造时经 `_canonical()` 合并同类项并剔除 `coeff == 0` 的零项。

核心操作接口：

- `DimExpr.const(value: int)`：构造常数多项式。
- `DimExpr.from_shape(shape: HybridShape)`：将任意 `HybridShape` 的所有静态整数乘积作为 `coeff`，所有 `SymDim` 收集为 `dims`，得到总元素数的符号表达式。
- `__add__(other: DimExpr | int)` 与 `__mul__(factor: int)`：支持偏移累加与字节缩放（如 `numel_expr * dtype.itemsize`）。
- `eval(dim_values: dict[SymDim, int]) -> int`：运行时代入具体符号值，求得精确整数；若缺少任一符号则抛 `PDGCShapeError`。

> **伏笔**：到了第 6 章（LLVM 代码生成），`llvm/_ir_kit.py` 的 `emit_dim_expr` 会把同一份 `DimExpr` 直接翻译成 LLVM `mul`/`add` 指令，在机器码里动态算出每个工作区缓冲区的实时偏移！

---

## 1.3 全库第一铁律：`HybridShape`（混合形状）

`HybridShape` 是整套“部分动态图编译”架构的灵魂，定义在 `src/pdgc/typing/shapes.py`。

### 结构切分：`batch_dims` 与 `inner_shape`

给定元组 `dims: tuple[int | SymDim, ...]`，`HybridShape` 会找到**最后一个 `SymDim` 的索引 `last_sym_index`**（若纯静态则为 `-1`），以此将张量维度切成前后两个连续区间：

```text
dims = (  1,   SymDim("T"),   SymDim("B"),   |   6,   6  )
         |<---------- batch_dims ----------->|   |<- inner_shape ->|
                                 ^
                           last_sym_index = 2
```

- **动态批前缀 `batch_dims`**（`dims[:last_sym_index + 1]`）：只允许包含 `SymDim` 和静态 `1`（静态 `1` 用于广播对齐，不改变内层连续块步长）。
- **静态内层后缀 `inner_shape`**（`dims[last_sym_index + 1:]`）：全部是编译期已知的非负整数 `int`，其乘积记为 `inner_size = math.prod(inner_shape)`（0 维标量的 `inner_size == 1`）。

### 构造期强制检查的不变量（`HybridShape.__post_init__`）

1. **拒绝 `bool` 与非法类型**：因为 Python 中 `isinstance(True, int)` 为 `True`，代码显式拦截 `bool`/`np.bool_` 以及非 `(int, np.integer, SymDim)`，抛 `PDGCTypeError`。
2. **拒绝负整数**：任何 `int < 0` 立刻抛 `PDGCShapeError`。
3. **禁止“非 1 静态维排在动态维前面”**：遍历 `dims[:last_sym]`，只要出现 `isinstance(d, int) and d != 1`，立即抛出 `PDGCShapeError`！
    - 合法：`(SymDim("B"), 6, 6)`、`(1, SymDim("T"), 4)`、`(SymDim("T"), SymDim("B"), 3)`、`(6, 6)`（纯静态）、`(SymDim("B"), 0, 3)`（含静态 `0` 内维）。
    - 非法：`(3, SymDim("B"))`、`(4, 1, SymDim("T"), 2)`。

**为什么要把这条铁律写死在 Layer 0？**
在 C 序（行优先）连续内存中，把动态轴全部推到最左侧，意味着**对于动态批里的任意一个索引元组 `(i_0, ..., i_k)`，其对应的 `inner_shape` 子张量在内存里永远占据一块固定字节数（`inner_size * itemsize`）的连续区间**！

- 编译器降级 `BatchLoop` 时，内层展开的所有标量偏移量全部是编译期整数常量；
- 线代阶段 `SmallLinalgStage` 无需拷贝即可直接把每个 `(m, n)` 矩阵指针传给微内核或 BLAS；
- 多线程与 GPU 调度器可以沿第 0 维线性切分，零跨步冲突。

### 零批契约（`B == 0`）与常用方法

- **`concrete(dim_values) -> tuple[int, ...]`**：将每个 `SymDim` 替换为运行时长度。允许 `length == 0`，仅在缺失符号或 `length < 0` 时抛 `PDGCShapeError`。全库从 IR、解释器、LLVM 到 CUDA 都严格遵守 `B == 0` 零报错、零 `RuntimeWarning`、零越界访问。
- **`sym_dims`**：按出现顺序去重返回所有 `SymDim` 元组。
- **`is_static`**：等价于 `last_sym_index == -1`。
- **`total_size_expr() -> DimExpr`**：等价于 `DimExpr.from_shape(self)`。
- **`broadcast_hybrid_shapes(s1, s2) -> HybridShape`**：按 NumPy 规则右对齐补前导 `1`，逐维要求相等或其中之一为 `1`，否则抛 `PDGCShapeError`（同时结果必须再次满足 `HybridShape` 铁律，比如 `(3, 1)` 与 `(B, 1, 2)` 广播出的 `(B, 3, 2)` 合法，而 `(3, 1)` 与 `(1, B)` 广播出的 `(3, B)` 会直接被 `HybridShape` 构造拦截）。
- **`normalize_axis_tuple(axis, ndim, allow_duplicate=False)`**：统一规范化单轴或轴元组（拒绝 `bool`、处理负索引回绕、按需禁止重复轴）。

---

## 1.4 PyTree 与动态扁平布局（`pytree.py`）

用户在写机器人轨迹优化时，决策变量往往不是一根干巴巴的一维向量，而是结构化的字典或元组，例如 `params = {"X": states_T_6, "U": controls_Tm1_2}`。但底层优化器（L-BFGS、Newton、ALM、SQP）的线性代数操作需要连续的一维向量 `x_flat`！

`src/pdgc/typing/pytree.py` 用两套结构打通了“用户友好结构”与“求解器扁平内存”之间的桥梁：

### 1. `PyTreeDef` 与三件套操作

支持 4 类容器：`None`（`kind="none"`）、`tuple`（`"tuple"`）、`list`（`"list"`）、`dict`（`"dict"`，**按 `sorted(tree.keys())` 确定性排序键**）；其他任意对象均视为叶子（`"leaf"`）。

- `tree_flatten(tree) -> (leaves, treedef)`：递归拍平为有序叶子列表与结构描述 `PyTreeDef`。
- `tree_unflatten(treedef, leaves) -> tree`：校验叶子总数精确匹配（否则 `PDGCShapeError`）并重建容器。
- `tree_map(fn, tree, *rest)`：校验所有输入树的 `PyTreeDef` 完全一致，对对应叶子批量应用 `fn`。

### 2. `FlatBlock` 与 `FlatLayout`：支持动态维度的零拷贝打包/解包

```mermaid
flowchart LR
    Tree["用户 PyTree\n{'X': (T+1, 4), 'U': (T, 2)}"] -- "FlatLayout.pack(tree, dim_values)" --> Flat["连续 1D 浮点向量 x_flat\n长度 = 4*(T+1) + 2*T"]
    Flat -- "优化器步进 / LLVM 求解" --> Flat2["更新后的 1D 向量 x_new"]
    Flat2 -- "FlatLayout.unpack(x_new, dim_values)" --> Tree2["零拷贝视图 PyTree\n{'X': view(T+1,4), 'U': view(T,2)}"]
```

- `FlatLayout.from_specs(treedef, shapes, dtypes)`：
    - 空叶子集合特化为 `dtype=float64`、`total_size=DimExpr.const(0)`；
    - 非空集合强制要求**所有叶子都是浮点类型且 dtype 完全一致**（否则抛 `PDGCTypeError`），按顺序为每个叶子累加 `offset_expr` 和 `size_expr = shape.total_size_expr()`，生成 `FlatBlock` 元组与总长度表达式 `total_size`。
- `pack(tree, dim_values) -> np.ndarray`：计算 `total_elems(dim_values)` 并分配一维连续数组，校验每个叶子的 dtype 与具体形状，跳过 `length == 0` 的空叶子，将其余叶子拷入对应切片。
- `unpack(flat, dim_values) -> Any`：校验 `flat` 为一维且长度和 dtype 精确匹配，**直接通过 `flat[start:end].reshape(concrete_shape)` 返回视图**（不发生额外拷贝），再经 `tree_unflatten` 还原为原 PyTree。

---

## 1.5 全局运行时配置（`config.py`）与异常体系（`exceptions.py`）

`RuntimeConfig`（`src/pdgc/config.py`）是全库唯一的可变全局状态容器，遵循线程安全设计：

- 全局状态 `_state` 用类级 `threading.RLock()` 保护，首次读取时由 `_ensure_init()` 从环境变量惰性初始化全部 13 个配置项（见 [总览第 4.1 节](README.md#41-全部-13-项-runtimeconfig-配置项)）。
- 线程数覆盖采用 `threading.local()` 栈 `thread_stack`：`with pg.thread_limits(n):` 只影响当前线程（支持嵌套），离开上下文自动弹出，非常适合多线程基准测试或避免外层多进程发生线程超订。
- `RuntimeConfig.effective_threads(batch_len)` 是全库 CPU 并行的统一闸门：当 `limit <= 1` 或 `batch_len < parallel_min_batch`（默认 `256`）时直接返回 `1`，否则返回 `min(limit, batch_len)`。

---

## 1.6 本章源码精读清单 & 思考题

建议直接阅读（约 500 行）：

1. `src/pdgc/typing/dtypes.py`
2. `src/pdgc/typing/shapes.py`
3. `src/pdgc/typing/pytree.py`

**思考题**：

1. **为什么 `HybridShape((1, SymDim("B"), 3))` 合法，而 `HybridShape((2, SymDim("B"), 3))` 会立刻抛 `PDGCShapeError`？**
    - *提示*：查看 `shapes.py` 中 `HybridShape.__post_init__` 对 `dims[:last_sym]` 的检查；维度 `1` 不产生非零内存步长，仅用于广播对齐，因此每个 `B` 元素的内层 `(3,)` 依然连续。
2. **如果用户把 `{"a": np.zeros(3, np.float64), "b": np.zeros(3, np.float32)}` 传给求解器，会在哪一层、以什么异常被拦截？**
    - *提示*：在 Layer 0 的 `FlatLayout.from_specs` 处立刻触发 `PDGCTypeError`——单个扁平向量无法混合不同浮点精度。
3. **为什么 `FlatLayout` 的 `offset_expr` 和 `total_size` 要用 `DimExpr` 而不是普通 `int`？**
    - *提示*：同一个 `SolverPlan` 要在 `T=10` 和 `T=50` 之间免重编译复用，`FlatLayout` 只需在编译时建一次，每次 `run()` 时代入最新 `dim_values` 调用 `slice_offsets(dim_values)` 即可。

---

下一章：[第 2 章：前端自动建模 —— 两遍追踪、DimInference、NEP-18 与控制流](02_frontend_tracing_and_ops.md)
