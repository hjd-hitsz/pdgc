# 零基础读懂 `PDGC`（二）：LLVM ABI、SIMD、多线程与两级缓存

> 对应英文规范：[English](llvm_abi_and_simd.md) · 上一篇：[（一）分层架构、混合维度与两级 IR](ir_invariants.zh-CN.md) · 下一篇：[（三）稀疏 QDLDL 与原生求解器融合](sparse_qdldl_and_solvers.zh-CN.md)

在上一篇里，我们已经把一段 Python/NumPy 函数变成了 `KernelIR`。接下来最让人好奇的问题来了：

> **Python 是怎么把一堆 NumPy 数组“零拷贝”地塞给 LLVM 编译出来的机器码，让它用上 CPU 向量指令（SIMD）和多核并行，而且下次改变数组长度时还完全不用重新编译的？**

这一篇专门讲 `src/pdgc/compiler/runtime/` 和 `src/pdgc/config.py`，帮你把“从 `KernelIR` 到机器码狂奔”的每一环彻底拆透明白。

---

## 1. 统一 C ABI：Python 和机器码之间唯一的“快递交接单”

源码位置：`src/pdgc/compiler/runtime/llvm/kernel_emit.py`、`src/pdgc/compiler/runtime/abi.py`

不管你的原函数有 1 个输入还是 20 个输入、有没有 `pg.scan`、动态维度有几个，经过 `emit_kernel_into_module` 编译后，**所有核函数对外暴露的 C 函数签名永远长一个样**：

```c
int32_t kernel(
    int64_t* sym_dims,   // 1. 本次运行的动态维度值数组，比如 [B=128, T=50]
    uint8_t** inputs,    // 2. 输入 NumPy 数组的数据指针列表（零拷贝！）
    uint8_t** outputs,   // 3. 输出 NumPy 数组的数据指针列表
    uint8_t* ws,         // 4. 一次性申请好的 64 字节对齐临时工作区首地址
    int64_t ws_bytes     // 5. 这块工作区总字节数（用于安全兜底校验）
);
```

可以把这 5 个参数想象成一份“标准化快递交接单”：

1. **`sym_dims`**：告诉机器码“今天这批货 `B` 是多少、`T` 是多少”。因为动态长度是运行时当参数传进去的，所以 `B=10` 和 `B=1000` 调的是**同一份机器码**。
2. **`inputs` / `outputs`**：直接传 NumPy 底层内存地址（`arr.ctypes.data`），不经过任何 Python 对象装箱或数据拷贝。
3. **`ws` / `ws_bytes`**：计算过程中难免需要临时数组（中间结果、局部累加器、`pg.scan` 的每步草稿纸）。`PDGC` **绝不在机器码里调 `malloc`/`free`**，而是提前在外面算好总需求，一整块租给核函数用。
4. **LLVM 优化小彩蛋**：
   - 前 4 个指针参数都标了 LLVM `noalias`（承诺输入、输出、工作区内存互不重叠），这样 LLVM 编译器敢大胆做寄存器缓存和指令重排。
   - 当一个核函数被嵌入到 `pg.scan` 循环体（`_scan_emit.py`）或者融合优化求解器内部时，会加上 `internal=True` 标记——LLVM `-O3` 优化器看到 `internal` 后，会把整个被调核函数直接**内联**进外层循环，连函数调用跳转的几纳秒都省掉！

### 核函数跑完怎么汇报出错？—— `KernelStatus` 错误码

机器码里不能直接 `raise ValueError`，所以它返回一个 `int32_t` 状态码，回到 Python 侧（`LLVMKernel.call`）立刻翻译成精确的异常：

- **`0`（`OK`）**：一切顺利，直接返回结果元组。
- **`1`（`ERR_BOUNDS`）**：传了负数维度，或者 `gather`/`scatter`/稀疏索引越界 → 抛 `PDGCBoundsError`。
  - *设计亮点*：越界检查不是在循环里每算一次就查一次（那样太慢），而是由 `KernelIR.gather_bounds()` 提前统计好范围，在进入计算循环之前统一扫一遍索引数组。
- **`2`（`ERR_NUMERIC`）**：数值异常（比如小矩阵 Cholesky 分解遇到非正定矩阵，或 LU 遇到奇异矩阵）→ 抛 `PDGCError`。
- **`3`（`ERR_WORKSPACE`）**：传入的 `ws_bytes` 比实际需要的字节数小 → 抛 `PDGCCompileError`。

---

## 2. 64 字节对齐工作区：为什么热路径上“零堆分配”？

源码位置：`src/pdgc/compiler/runtime/abi.py`

初学者写高性能程序常踩一个坑：每次调用函数都 `np.empty(...)` 创建一堆临时数组，结果一半时间花在向操作系统申请和回收内存上。

`PDGC` 用两个只有几十行代码的小类优雅解决了这个问题：

1. **`WorkspacePlan`（静态排班表，运行时算精确偏移）**：
   - 编译期就知道需要哪些临时缓冲区（`WorkspaceBuf`），包括嵌套 `pg.scan` 拼上来的子体缓冲区。
   - 每次调用拿到具体的 `dim_values`（如 `B=64`）后，`WorkspacePlan.resolve` 把每个缓冲区的起始偏移量都向上凑成 **64 字节的整数倍**（`(cursor + 63) & ~63`），这正好对齐现代 CPU 的 64 字节缓存行（Cache Line）和 AVX-512 向量寄存器宽度。
2. **`WorkspacePool`（每线程专属的“循环利用草稿本”）**：
   - 通过 `threading.local()` 给每个线程维护一块可复用的 `np.uint8` 大内存，并在开头做微调填充，保证首地址满足 `addr % 64 == 0`。
   - 如果这次需要的字节数 ≤ 上次，直接把旧内存切片递出去，**0 次内存分配**；只有遇到更大的问题规模时才扩容一次。
3. **空批（`B == 0`）安全清零**：
   - 需要初始化为 `0` 的累加缓冲区，在 LLVM IR 里用 `llvm.memset` 清零前，一定会先检查 `nbytes > 0`，防止空批传 `0` 长度指针引发未定义行为。

---

## 3. 显式 SIMD 向量化：怎样既跑得快，又不牺牲数值精度？

源码位置：`src/pdgc/compiler/runtime/llvm/_simd_emit.py`、`_batch_loop_simd.py`、`scalar_emit.py`

### 什么是 SIMD？

普通标量循环一次只算 **1 个** `float64`；现代 CPU 里有宽寄存器，一条指令可以同时对 **2 个、4 个甚至 8 个** `float64` 做同样的加减乘除，这就是 SIMD（单指令多数据）。

### `PDGC` 如何自动适配你的电脑 CPU？

`detect_simd_width` 会在首次编译时通过 `llvmlite` 探测当前宿主机 CPU 支持的指令集（缓存结果，避免反复查询）：

- 支持 **`avx512f`**：一次算 **8 个 `float64`** / **16 个 `float32`**。
- 支持 **`avx2` 或 `avx`**：一次算 **4 个 `float64`** / **8 个 `float32`**。
- 支持 **`neon` / `sse2`**（或 Apple Silicon / `aarch64` / `arm64` 平台）：一次算 **2 个 `float64`** / **4 个 `float32`**。
- 若关闭了 `enable_simd=False`，或者当前不是浮点类型：退回标量宽度 `1`。

### 为什么绝不开启 `-ffast-math`？

很多新手写 C/C++ 优化喜欢一把梭加 `-ffast-math`，但在机器人数值优化里这非常危险：它会破坏 IEEE-754 规则、吞掉 `NaN`/`Inf` 检测，甚至导致线搜索或矩阵分解发散。

`PDGC` 坚持**严格遵守 IEEE-754 纪律**，靠的是“自己手写干净的显式向量 IR”：

- 对一维连续浮点 `BatchLoop`（且所有用到的算子在 `op_registry.py` 里标记为 `simd_vectorizable=True`），`_batch_loop_simd.py` 会自动把主循环改写成“每次步进 `width` 个元素”的向量循环，尾部不够一组的余数再用标量循环收尾。
- 识别到 `a * b + c` 或乘加规约时，直接发射融合乘加指令 `llvm.fmuladd.v*`（不仅更快，舍入误差还更小）。
- `sqrt`、`fabs`、`floor`、`ceil`、`maximum`、`minimum` 及向量规约都发射标准 IEEE-754 LLVM 向量 intrinsic；非向量标量则走 `scalar_emit.py` 的标准 intrinsic 或 `op_registry.py` 登记的精确 `libm` 数学库符号。
- 不只是普通 `BatchLoop`，小矩阵乘法（`_linalg_emit.py`）和融合求解器里的向量点积 `emit_vec_dot`（`_solver_common.py`）也全部复用了这套 `_simd_emit.py` 向量原语。

---

## 4. 无 GIL 多线程并行：为什么 Python 也能吃满多核？

源码位置：`src/pdgc/compiler/runtime/parallel.py`、`src/pdgc/compiler/runtime/llvm/engine.py`

大家常听说 Python 有全局解释器锁（GIL），多线程算数值没用。但这里有个极其重要的机制：

> **当你通过 `ctypes.CFUNCTYPE` 调用编译好的原生 C/LLVM 函数时，Python 解释器会自动释放 GIL！**

`PDGC` 正是利用这一点，在不引入 OpenMP 动态库（省去跨平台打包地狱）的前提下，实现了 Linux / macOS / Windows 全平台一致的多核并行：

```mermaid
flowchart LR
    Call["LLVMKernel.call(batch=1024)"] --> Check{"满足并行条件?\n1. 有 *_range 入口\n2. batch >= 256\n3. threads > 1"}
    Check -- "否（小批量）" --> Single["单线程直接调用\nkernel(...)"]
    Check -- "是（大批量）" --> Split["按 SIMD 宽度对齐切块\n[0,256) [256,512) [512,768) [768,1024)"]
    Split --> T1["工作线程 1（释放 GIL）\nkernel_range(..., 0, 256)"]
    Split --> T2["工作线程 2（释放 GIL）\nkernel_range(..., 256, 512)"]
    Split --> T3["工作线程 3（释放 GIL）\nkernel_range(..., 512, 768)"]
    Split --> T4["工作线程 4（释放 GIL）\nkernel_range(..., 768, 1024)"]
```

- **什么核函数会被生成 `*_range` 范围入口？**
  当 `has_range_entry(kernel_ir)` 为真时（单阶段、无临时工作区、且迭代间完全无写入冲突的 `BatchLoop` 或带批维的 `SmallLinalgStage`），`kernel_emit.py` 会额外生成一个带 `(..., int64_t start, int64_t end)` 尾参的 `{name}_range` 函数。批式原生求解器（`BatchedNewton`、`BatchedBFGS`）也提供同款 `*_range` 入口。
- **为什么小批量不开启多线程？**
  线程唤醒本身有微秒级开销。当 `batch < parallel_min_batch`（默认 `256`）时，`RuntimeConfig.effective_threads(batch_len)` 会直接返回 `1`，避免“杀鸡用牛刀反而变慢”。
- **每个线程互不打架**：
  持久线程池 `_RangeExecutorPool` 把切块边界对齐到 SIMD 宽度，每个工作线程使用自己独立的 `WorkspacePool`，整个并行期间零 Python 回调、零锁竞争。

### 全局运行时配置速查（`src/pdgc/config.py`）

你既可以通过环境变量配，也可以在代码里随时调用 `pg.update_config(...)`、`pg.set_num_threads(n)` 或局部上下文 `with pg.thread_limits(2):` 动态控制：

| 配置项 | 对应环境变量 | 默认值 | 什么时候调它 |
| --- | --- | --- | --- |
| `num_threads` | `PDGC_NUM_THREADS` > `OMP_NUM_THREADS` | `max(1, min(CPU核数, 8))` | 做基准测试或被外层多进程调用时，用 `with pg.thread_limits(1):` 避免线程超订 |
| `parallel_min_batch` | `PDGC_PARALLEL_MIN_BATCH` | `256` | 单条计算特别重时可以调低阈值，更早触发多核并行 |
| `enable_simd` | `PDGC_ENABLE_SIMD` | `True` | 调试数值差异或做消融实验时可临时设为 `False` |
| `cache_max_entries` | `PDGC_CACHE_MAX_ENTRIES` | `128` | 进程里缓存了上百个不同静态拓扑的函数时可调大 |
| `compilation_cache_dir` | `PDGC_COMPILATION_CACHE_DIR` | `None`（默认关） | 想让重启 Python 后也免去 LLVM 编译耗时，指向一个目录即可开启磁盘缓存 |
| `persistent_cache_min_compile_time_secs` | `PDGC_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` | `0.1` | 只有编译耗时超过该阈值的重型内核才写盘，避免小函数制造磁盘碎片 |

---

## 5. 两级编译缓存：为什么“只编译一次”这么稳？

编译 LLVM IR 需要几十到几百毫秒，因此缓存设计直接决定日常开发体验。`PDGC` 做了**“内存热缓存 + 磁盘冷缓存”**双保险：

### 第一级：内存多态 LRU 缓存（`ShapePolyCache`，`compiler/runtime/cache.py`）

- 内部用 `threading.RLock()` + `OrderedDict` 实现线程安全的有界 LRU（满 `cache_max_entries` 时淘汰最久未用的条目），并精确记录 `CacheStats(hits, misses, compiles, evictions)`。
- **缓存键里存什么，不存什么？**
  - **存**：静态内层形状、dtype、PyTree 结构、符号拓扑、静态参数指纹。
  - **不存**：动态批维的具体数值（`B`、`T`、`V`、`E`）！所以第一次用 `B=16` 编译完，后面传 `B=0`、`B=1`、`B=512` 全都是 100% 缓存命中，`compiles == 1`。
- **静态数组防碰撞指纹**：如果你把一个 NumPy 数组传为 `static_argnums`，`freeze_static_value` 会对它的原始内存字节算 16 字节 BLAKE2b 哈希（绝不用 `repr()`，因为 NumPy 打印大数组会带 `...` 省略号导致严重哈希碰撞！）；对只读连续数组还会缓存哈希结果，避免每次调用都重算。

### 第二级：可选持久化磁盘缓存（`DiskObjectCache`，`compiler/runtime/llvm/_disk_cache.py`）

- 设置 `PDGC_COMPILATION_CACHE_DIR=/path/to/cache` 后自动生效，接入在 `LLVMJITEngine.load_or_compile_module`（`engine.py`）。
- 缓存键把 **`llvmlite` 版本、目标平台三元组、宿主机 CPU 型号与特性、优化级别 `opt_level`（默认 `3`）、`enable_simd` 开关以及完整 LLVM IR 文本** 一起做 SHA-256——保证换电脑、升级依赖或改配置绝不会错用旧机器码。
- 未命中且编译耗时 $\ge 0.1\text{s}$ 时，通过 `tm.emit_object(llmod)` 导出本地目标文件 `.o`，再用临时文件 + `os.replace` 原子落盘（多进程并发写也不会写坏）。下次启动 Python 命中时，直接通过 `add_object_img` 链接进内存，彻底跳过 LLVM 优化和代码生成阶段。

---

## 6. 本篇动手打卡：带着 3 个问题去读源码

建议按下面顺序精读 **6 个文件**（约 1,700 行）：

1. `src/pdgc/config.py`
2. `src/pdgc/compiler/runtime/abi.py`
3. `src/pdgc/compiler/runtime/cache.py`
4. `src/pdgc/compiler/runtime/llvm/engine.py`
5. `src/pdgc/compiler/runtime/llvm/kernel_emit.py`
6. `src/pdgc/compiler/runtime/llvm/_scan_emit.py`（顺便看一眼 `_simd_emit.py`）

边读边思考这 3 个问题：

- **问题 1**：当你在 `pg.scan` 里跑一段动态时域 $T=50$ 的轨迹递推，`_scan_emit.py` 是怎么在 LLVM 里不靠 Python 回调完成 50 步循环的？
  - *提示*：查看 `emit_scan_stage` 开头调用 `emit_kernel_fn(..., internal=True)`，它把单步核函数直接发射成同一个 LLVM Module 里的内部函数，外层用原生计数循环调用它，每步只移动 `xs` 和 `y` 的字节指针。
- **问题 2**：为什么 `WorkspacePlan` 要把每个临时缓冲区的偏移都按 64 字节向上取整，而不是紧挨着拼在一起？
  - *提示*：现代 CPU 的缓存行是 64 字节、AVX-512 寄存器也是 64 字节；64B 对齐既能避免跨缓存行读取惩罚，也避免了多线程场景下的伪共享（False Sharing）。
- **问题 3**：如果我写了一个函数，里面包含 `np.sum(x, axis=0)`（跨批维求和），为什么它不会生成 `{name}_range` 多线程入口？
  - *提示*：跨批维规约属于 `ReduceStore`，多个线程同时累加同一个标量地址会产生数据竞争，`has_range_entry` 会主动拦截它，只走单线程安全路径（但循环内部依然可以享受 SIMD 向量规约！）。

掌握了底层引擎后，就可以进入最激动人心的最后一篇：[（三）稀疏 QDLDL 与原生求解器融合](sparse_qdldl_and_solvers.zh-CN.md) —— 看看 `PDGC` 是如何把整套优化算法塞进单个 LLVM 模块，做到单次 FFI 跑完几百步迭代的！
