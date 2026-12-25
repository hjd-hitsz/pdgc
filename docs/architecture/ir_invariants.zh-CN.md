# 零基础读懂 `PDGC`（一）：分层架构、部分动态图编译与两级 IR

> 对应英文规范：[English](ir_invariants.md) · 下一篇：[（二）LLVM ABI、SIMD、多线程与两级缓存](llvm_abi_and_simd.zh-CN.md)

欢迎来到 `PDGC`（Partially Dynamic Graph Compilation，部分动态图编译）的内部世界！如果你平时熟悉用 NumPy 写数学公式，或者用过 JAX 的 `@jit` / `grad` / `vmap` / `scan`，这篇文档会用**零前置编译器背景**的方式，带你从头看懂：`PDGC` 究竟是如何把一段普通的 Python/NumPy 函数，变成一份既快又不用频繁重编译的中间表示（IR）的。

---

## 0. 先想清楚一个问题：为什么需要 `PDGC`？

做机器人运动规划、轨迹优化（MPC）或 SLAM 因子图时，我们写的数学代码有一个很鲜明的特点——**“外面是动态的，里面是很小的固定矩阵”**：

- 比如有 $N$ 个障碍物，每个障碍物用 3 维坐标表示，数组形状是 `(N, 3)`；
- 或者一段预测轨迹有 $T$ 个时间步，每步状态是 6 维向量、雅可比是 $6 \times 6$ 矩阵，形状是 `(T, 6, 6)`；
- 下一次规划时，障碍物数量 $N$ 可能从 `12` 变成 `87`，甚至变成 `0`（当前视野里没有障碍物）；预测步数 $T$ 可能从 `20` 变成 `50`。

如果只用传统工具，往往会碰到两难：

- **纯 NumPy**：Python 解释器逐条算子调度、反复分配临时数组，在优化器每轮迭代里开销巨大。
- **传统静态形状编译（如常规的静态 JIT）**：数组长度一变（$N=12 \to 87$）就会触发重新编译；为了不重编译，大家往往得手动补零（padding）到最大长度，既浪费算力又容易引入边界 bug。

`PDGC` 的核心思路非常直白：

> **把“动态变化的批维度（如 $N, T, B$）”和“固定不变的小维度（如 $3, 6, 6 \times 6$）”彻底拆开对待。**
> 固定小维度在编译期直接展开到极致，动态维度则以符号形式留到运行时传进去——这样哪怕 $N$ 从 `0` 变到 `2000`，编译出来的机器码都是同一份，**零重编译**。

---

## 1. 全库的“楼层设计”：五层严格单向依赖

翻开 `src/pdgc/`，你会看到一百多个文件，但其实整座大楼只有 **5 层**，而且有一条铁律：**只能楼上调用楼下，严禁楼下反向导入楼上**。

```mermaid
flowchart TD
    L4["Layer 4: testing（测试校验工具）\ngradcheck.py · parity.py"]
    L3["Layer 3: solvers（通用优化求解器库）\nLBFGS · Newton · LM · ALM · SQP · 编译桥接"]
    L2["Layer 2: frontend（NumPy 自动建模前端）\napi.py · tracer/ · graph_builder.py · ops/"]
    L1["Layer 1: compiler（混合维度编译器内核）\nir/ · autodiff/ · passes/ · runtime/"]
    L0["Layer 0: typing（类型系统与 PyTree，零内部依赖）\ndtypes.py · shapes.py · pytree.py"]

    L4 --> L3 --> L2 --> L1 --> L0
```

根目录 `src/pdgc/` 下只留了 3 个薄文件作为大门：`__init__.py`（统一导出所有公开 API）、`config.py`（线程与缓存等全局开关）和 `exceptions.py`（全库异常定义）。

作为初学者，理解这 5 层只需要记住三个设计原则：

1. **核心代码绝对“领域无关”**：你在 `src/pdgc/` 里找不到任何“机械臂”“李群 $SE(3)$”“B 样条”“URDF”之类的业务词。核心只懂纯数学与张量优化，所有机器人学案例都放在 `examples/` 和 `benchmarks/` 里。这样核心才能保持小巧、通用、好维护。
2. **只依赖纯 Python 跨平台包**：运行核心只需要 Python 3.10+、`numpy>=1.24`、`scipy>=1.11`、`llvmlite>=0.42`。你不需要在电脑上装 C++ 编译器、Eigen 或 SuiteSparse。
3. **宁可当场报错，绝不偷偷兜底（Fail-Fast）**：
   - 数据类型只认 5 种白名单：`float64`、`float32`、`int64`、`int32`、`bool_`（定义在 `src/pdgc/typing/dtypes.py` 的 `validate_dtype`）。传错类型不会悄悄帮你把小数截断成整数，而是直接抛 `PDGCTypeError`。
   - 遇到不支持的 NumPy 算子，绝不默默退回慢吞吞的 Python 计算，而是立刻抛 `PDGCUnsupportedOpError`，让你第一时间发现问题。

---

## 2. 读懂全库第一把钥匙：`HybridShape`（混合形状）

源码位置：`src/pdgc/typing/shapes.py`

这是整个 `PDGC` 最重要、也最优雅的一个数据结构。请先记住它的样子：

```python
# 例子：batch 个 6x6 矩阵
# 前面的 B 是“符号维度”（SymDim），运行时才知道具体长度
# 后面的 (6, 6) 是“静态内维”（int），编译期就彻底定死
HybridShape((SymDim("B"), 6, 6))
```

`HybridShape` 会在最后一个 `SymDim` 的位置（`last_sym_index`）划一刀，把形状切成前后两段：

- **前半段 `batch_dims`（动态批前缀）**：存放动态符号 `SymDim`，以及用来对齐广播的静态 `1`（例如 `(1, T, 6, 6)`）。
- **后半段 `inner_shape`（静态内层后缀）**：全是编译期已知的非负整数（例如 `(6, 6)`），编译器在降级时会把这部分的循环彻底展开，变成寄存器级的紧凑算术。

### 一条绝不能违反的铁律

> **值不等于 `1` 的静态整数，绝对不能排在 `SymDim` 的前面！**

- 合法：`(B, 3)`、`(T, B, 6, 6)`、`(1, T, 4)`、`(6, 6)`（纯静态）。
- 非法：`(3, B, 2)` —— 构造 `HybridShape` 时立刻抛出 `PDGCShapeError`。

**初学者常问：为什么要定这么死？**
想象一下内存里的数组布局：如果动态维全在最外层（最左边），那么无论动态批数量 `B` 是 `10` 还是 `1000`，**每一个元素的内部数据块（`inner_shape`）在内存里都是连续且固定大小的**！后端只需要写一个外层循环 `for b in 0..B`，循环体里的矩阵乘法、Cholesky 分解、索引偏移量全都是编译期常量，性能才能拉满。

### 顺带记住两个配套好习惯

- **零批安全（`B == 0` 必须正常跑通）**：实际场景中经常出现“当前 0 个障碍物”或“0 步扫描”。`SymDim` 允许在运行时等于 `0`（负数会抛 `PDGCShapeError`）。整个编译与运行链条都保证 `B == 0` 时不越界、不除零、不产生任何 `RuntimeWarning`。
- **符号尺寸表达式（`DimTerm` / `DimExpr`）**：当你需要提前知道“给优化器申请多少字节临时内存”时，内存大小往往不是一个固定数字，而是一个公式，比如 `48 * B + 256`。`DimExpr` 就是用来表达这类符号多项式的，运行时填入 `B=100` 就能立刻算出精确字节数。

---

## 3. 两遍追踪与 `DimInference`：NumPy 函数怎么自动变成计算图？

源码位置：`src/pdgc/frontend/tracer/trace.py`、`src/pdgc/frontend/tracer/dim_inference.py`

当你写下一个普通函数并调用 `@pg.jit` 或 `pg.grad` 时：

```python
@pg.jit
def energy(points, weights):
    # points: (N, 3), weights: (N,)
    return np.sum(weights * np.sum(points * points, axis=-1))
```

你可能没写任何 `dynamic_axes` 标注，为什么下次传不同长度的 `N` 时，`PDGC` 依然能自动识别出 `N` 是动态维、不用重编译呢？秘密在于 **`trace_function` 会偷偷跑两遍**：

1. **第一遍（大胆假设，小心求证）**：
   - 如果你显式写了 `dynamic_axes={"points": {0: "N"}}`，这个符号会立刻被标记为 **`Locked`（锁定动态）**。
   - 如果你没写标注，`PDGC` 会很乐观地给每个数组的第 0 维先发一个**“试用期动态符号”**（`Provisional`，内部叫 `__vdim_k`）。
   - 接着，它把真实数组包装成 `TracedArray`，执行一遍你的 Python 函数。如果某个算子（比如对第 0 维做静态切片 `x[0]`、或者跟一个固定长度对齐）证明这维其实是静态的，`DimInference` 就把它**降级（`Demoted`）**回普通静态整数；如果它参与了 `gather`/`scatter` 等动态索引，就把它转正为 **`Locked`**；如果两个试用符号相乘需要广播对齐，就用**并查集（Union-Find）**把它们合并成同一个符号。
2. **规范化命名**：
   - 第一遍跑完后，统计哪些动态符号活了下来：用户显式命名的保持原名，自动推导活下来的按顺序重命名为干净的 `_v0`、`_v1`……
3. **第二遍（干净建图）**：
   - 把所有活下来的符号从一开始就设为 `Locked`，干干净净重新追踪一遍，产出最终的 `TracedProgram` 和缓存指纹 `signature_key`。

它的状态流转其实非常清晰：

```mermaid
stateDiagram-v2
    [*] --> Provisional: "未标注的第 0 维（先发试用符号）"
    [*] --> Locked: "用户显式标注 dynamic_axes"
    Provisional --> Locked: "遇到必须动态的算子（如 gather/scatter）"
    Provisional --> Demoted: "遇到静态切片 / 与静态整数对齐 / 违反 HybridShape"
    Provisional --> Provisional: "与另一个试用符号合并（并查集）"
    Provisional --> Locked: "与已锁定符号合并（保留锁定根）"
    Locked --> [*]: "试图降级 -> 直接报错 PDGCShapeError"
    Demoted --> [*]: "试图锁定 -> 直接报错 PDGCShapeError"
```

### 控制流与闭包作用域小贴士

- **`pg.cond(pred, true_fn, false_fn)`**：两个分支各自复制一份 `DimInference` 独立追踪，最后通过 `merge_branch_pair` 核对——不能一个分支把符号锁死、另一个分支把它降级。此外，`cond` 分支故意不自动捕获外层闭包（`parent_builder=None`），防止分支间偷偷依赖而破坏纯函数语义。
- **`pg.scan` 与 `pg.vmap` 的多级闭包捕获**：源码在 `src/pdgc/frontend/graph_builder.py`。与 `cond` 不同，你在 `scan` 循环体或 `vmap` 映射函数里，可以直接引用外层的 `TracedArray`（哪怕多层嵌套），`GraphBuilder` 会顺着 `parent_builder` 链自动把它提升为区域的环境参数 `env_ids`，并且**反向传播（BPTT）会自动对捕获的外层变量求梯度**！

---

## 4. 两级 IR：为什么一份代码要翻译两次？

这是编译器设计里最经典的分层思想：`PDGC` 不会把 Python 代码直接一口气变成晦涩的 LLVM 汇编，而是分成了**“数学视角的 `TensorGraph`”**和**“执行视角的 `KernelIR`”**两站。

```mermaid
flowchart LR
    Py["Python / NumPy 函数"] --> Trace["两遍追踪\ntrace_function"]
    Trace --> TG["第一级 IR: TensorGraph\n（数学与高阶变换层）"]
    TG --> High["高阶变换\nvmap_lift · VJP/JVP/BPTT"]
    High --> Opt["图优化管线\noptimize_graph"]
    Opt --> Lower["聚类与降级\nlower_to_kernel_ir"]
    Lower --> KIR["第二级 IR: KernelIR\n（显式循环与内存层）"]
    KIR --> LLVM["LLVM / 解释器后端"]
```

### 第一级：`TensorGraph` —— “还像数学公式一样好看的图”

源码位置：`src/pdgc/compiler/ir/tensor_ir.py`

`TensorGraph` 是一张不可变的有向无环图（DAG），每个节点 `TensorNode` 记录了算子类型（共 **31 种 `TensorOp`**）、输入节点 ID、输出 `HybridShape`、`dtype` 和配置载荷。除了普通节点，图里还支持 **3 种结构化嵌套子区域**：

1. **`TensorCondRegion`（条件分支）**：对应 `pg.cond`，包含 `true_graph` 与 `false_graph`。
2. **`TensorCustomADRegion`（自定义微分边界）**：对应 `@pg.custom_vjp` 与 `@pg.custom_jvp`，把用户写的纯 NumPy 前向与自定义求导规则封装在一起（`stop_gradient` 则是一个独立算子 `TensorOp.STOP_GRADIENT`）。
3. **`TensorScanRegion`（动态时域循环）**：对应 `pg.scan`，把单步状态转移子图 `body_graph` 保留成一个整体节点，而**不是**在追踪时把它展开成 $T$ 份重复节点——这样不管时域 $T=10$ 还是 $T=500$，图的大小永远是 $O(1)$！

**为什么高阶变换全部放在 `TensorGraph` 这一级？**
因为这一级还保留着完整的张量数学语义：
- **`vmap_lift`**（`compiler/passes/vmap_lift.py`）：整图重写给每个节点套上一层动态批维 `B`；碰到 `TensorScanRegion` 时，如果步数 `T` 也是动态的，就保持融合扫描再换轴；如果 `T` 是静态常数（`T != 1`）而 `B` 是动态的，为守住 `HybridShape` 铁律，会自动把 `T` 步展开成单层 `B` 批的 SIMD 循环。
- **图级自动微分**（`compiler/autodiff/`）：无论是反向 `vjp`、前向 `jvp`、二阶 `hvp`/`hessian`，还是 `scan` 的逆向时域 BPTT（`_scan_ad.py`，直接生成一个方向相反的 `TensorScanRegion`）、或是 `custom_jvp` 的自动线性转置（`_custom_ad.py`），**产出的依然是一张普通 `TensorGraph`**！这意味着导数图可以和前向图享受一模一样的优化、融合与 `vmap` 嵌套能力。

### 图优化流水线：`optimize_graph`

源码位置：`src/pdgc/compiler/passes/pipeline.py`（仅 40 行，强烈推荐第一个点开看！）

在降级之前，`TensorGraph` 会经过一趟非常干净的瘦身流水线：

1. **`inline_custom_ad_graph`**：自动微分已经做完了，此时 `TensorCustomADRegion` 的“求导隔离壳”不再需要，直接内联摊平，让自定义前向/反向逻辑也能参与全局公共子表达式消除！
2. **`eliminate_cse_dce`**：先删一遍死代码（DCE）并合并重复计算（CSE）。
3. **最多 4 轮定点迭代（`simplify_graph` + `eliminate_cse_dce`）**：不断做常量折叠（比如 `x * 1 -> x`、`x + 0 -> x`）和冗余消除，只要图不再变化就提前退出。
4. **`fuse_cond_regions` + 最终 `eliminate_cse_dce`**：把条件相同、可以合并的 `cond` 区域融合在一起，减少分支跳转。

### 第二级：`KernelIR` —— “已经能直接翻译成 C / LLVM 循环的蓝图”

源码位置：`src/pdgc/compiler/ir/kernel_ir.py`

经过 `cluster.py`（把能放在同一个循环里算的节点打包）和 `lower.py`（降级）之后，抽象的张量图就变成了**显式内存缓冲区（`inputs`、`outputs`、`workspaces`）+ 有序执行阶段（`stages`）**。整个 `KernelIR` 只有 **4 种 `KernelStage`**：

1. **`BatchLoop`（核心批处理融合循环）**：
   - 遍历动态批维 `loop_dims`，循环体内是一张极简的标量计算图 `ScalarGraph`（静态内维已经全部展开成一个个标量运算）。
   - 读写意图写得明明白白：普通读写（`DirectLoad`/`ScalarLoad`/`DirectStore`）、查表与窗口滑动（`GatherLoad`/`GatherWindowLoad`）、规约（`ReduceStore`：`SUM`/`MAX`/`MIN`）、间接散射累加（`ScatterAdd`/`ScatterAddWindow`）、以及给因子图专用的稀疏累加（`SparseBlockAccum`、`CSCSparseAccum`）。
   - 有一个关键标记 `parallelizable: bool`：只有当循环的每一次迭代写往互不重叠的内存位置（无规约、无散射、无稀疏累加、无外部不透明调用，且沿第 0 维写入）时才为 `True`，后续多线程引擎才能安全地把它切分到多核并行。
2. **`SmallLinalgStage`（静态小矩阵线代阶段）**：专门处理批式或单次的 `MATMUL`、`CHOLESKY`、`TRSM`、`LU_SOLVE`。
3. **`BatchPermuteStage`（动态批轴转置）**：例如把 `(B, T, ...)` 和 `(T, B, ...)` 互换。
4. **`ScanStage`（时域循环阶段）**：对应 `TensorScanRegion`，持有一个已经递归降级好的子核 `body_kernel`！巧妙之处在于 `_scan_lower.py` 会把子核需要的临时内存 `body_kernel.workspaces` 直接拼到父 `KernelIR.workspaces` 里——所以外层内存规划器和优化求解器**一行代码都不用改**，就能自动兼容任意嵌套的 `pg.scan`。

此外，`KernelIR.gather_bounds()` 会自动扫一遍全图所有查表与散射指令，汇总出“哪个索引数组必须落在哪个目标数组的 `[min_offset, max_offset_exclusive)` 范围内”，供后端在循环开始前统一做越界检查。

---

## 5. 算子注册表：如果要给 `PDGC` 加一个新数学函数该改哪？

源码位置：`src/pdgc/compiler/ir/op_registry.py`

初学者最怕在编译器里“加一个算子却漏改了某个角落”。`PDGC` 用 **`ScalarOpSpec` 单一事实源** 解决了这个问题——全库 **49 个 `ScalarOp`**（加减乘除、三角函数、指数对数、比较选择等）都在这里登记了它们的“身份证”：

```python
@dataclass(frozen=True)
class ScalarOpSpec:
    op: ScalarOp
    arity: int                         # 几元算子（1 / 2 / 3）
    num_kind: str                      # 浮点 / 整数 / 布尔类别
    np_name: str | None = None         # 对应的 NumPy 名称
    llvm_intrinsic: str | None = None  # LLVM 内建指令名（如 llvm.sqrt）
    libm_f64: str | None = None        # C 数学库 double 符号
    libm_f32: str | None = None        # C 数学库 float 符号
    simd_vectorizable: bool = False    # 是否支持 SIMD 向量化
```

想给 `PDGC` 新增一个标量数学算子，按着楼层从下往上改这 5 处即可：

1. **IR 注册（Layer 1）**：在 `compiler/ir/tensor_ir.py` 的 `ScalarOp` 加枚举，并在 `compiler/ir/op_registry.py` 补上它的 `ScalarOpSpec`。
2. **自动微分（Layer 1）**：在 `compiler/autodiff/_scalar_vjp.py` 和 `_scalar_jvp.py` 补上反向与前向求导公式。
3. **运行时实现（Layer 1）**：在解释器 `compiler/runtime/_scalar_eval.py` 和 LLVM 发射器 `compiler/runtime/llvm/scalar_emit.py` 补上实现；如果标记了 `simd_vectorizable=True`，再去 `_batch_loop_simd.py` 补上向量版本。
4. **前端路由（Layer 2）**：在 `frontend/ops/elementwise.py` 把对应的 NumPy ufunc 路由过来。
5. **契约与对拍测试（Layer 4）**：跑一遍 `tests/test_wave0_contracts.py`（它会自动检查注册表有没有漏项！），再用 `check_grad` / `parity` 验证导数与解释器/LLVM 结果一致。

---

## 6. 本篇动手打卡：带着 3 个问题去读源码

读完这一篇，建议按顺序打开这 **5 个文件**（总共约 1,100 行，单文件都不到 400 行）：

1. `src/pdgc/typing/shapes.py`
2. `src/pdgc/typing/pytree.py`
3. `src/pdgc/compiler/ir/tensor_ir.py`
4. `src/pdgc/compiler/ir/kernel_ir.py`
5. `src/pdgc/compiler/passes/pipeline.py`

一边读一边试着回答下面 3 个问题，答出来说明你已经吃透了第一层架构：

- **问题 1**：为什么 `HybridShape((1, SymDim("T"), 3))` 是合法的，但 `HybridShape((2, SymDim("T"), 3))` 会报错？
  - *提示*：看看 `shapes.py` 里 `HybridShape.__post_init__` 对 `last_sym` 前面维度的判断——维度为 `1` 不改变元素的内存步长（stride），只用于广播。
- **问题 2**：为什么 `optimize_graph` 的第一步就要调用 `inline_custom_ad_graph`，而不是留到 LLVM 代码生成阶段再处理？
  - *提示*：此时微分已经结束，`TensorCustomADRegion` 的职责已经完成；早早剥壳内联后，后面的 CSE/DCE 和常量折叠就能跨过边界把自定义规则和周围代码一起优化融合。
- **问题 3**：为什么 `trace_function` 不能只追踪一遍？
  - *提示*：第一遍执行到前面节点时，还不知道某个试用维度 `Provisional` 在后面会不会被切片降级或与另一个维度合并；只有第一遍跑完拿到最终存活的符号集合，第二遍才能建出拓扑完全干净、可用于缓存键匹配的图。

准备好之后，继续阅读下一篇：[（二）LLVM ABI、SIMD、多线程与两级缓存](llvm_abi_and_simd.zh-CN.md) —— 看看 `KernelIR` 是如何变成高速机器码跑起来的！
