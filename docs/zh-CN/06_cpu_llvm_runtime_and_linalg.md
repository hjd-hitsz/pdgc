# 第 6 章：CPU 运行时 —— C ABI、64B 工作区、LLJIT、SIMD、无 GIL 并行与分层线代

> [目录](README.md) · 上一章：[第 5 章：图优化、vmap 向量化、自适应静态轴切分与融合降级](05_passes_optimization_and_lowering.md) · 下一章：[第 7 章：零工具链 CUDA（NVPTX64）GPU 后端与单核融合求解器](07_zero_toolkit_cuda_backend.md)

**本章涉及源码**（`src/pdgc/compiler/runtime/` 除 `cuda/`、稀疏与求解器外的 26 个文件，约 7,500 行）：

- 核心运行时：`abi.py`、`cache.py`、`parallel.py`
- 双级参考解释器：`interpreter.py`、`_tensor_eval.py`、`_tensor_ops_eval.py`、`_tensor_cond_eval.py`、`_kernel_eval.py`、`_batch_loop_eval.py`、`_scalar_eval.py`
- LLVM 引擎与缓存：`llvm/engine.py`、`llvm/_disk_cache.py`、`llvm/_ir_kit.py`、`llvm/_blas_symbols.py`
- LLVM 核与线代代码生成：`llvm/kernel_emit.py`、`llvm/scalar_emit.py`、`llvm/_simd_emit.py`、`llvm/_batch_loop_emit.py`、`llvm/_batch_loop_simd.py`、`llvm/_batch_loop_sparse.py`、`llvm/_scan_emit.py`、`llvm/_linalg_emit.py`、`llvm/_linalg_factor_emit.py`

**本章目标**：彻底看清 `KernelIR` 在 CPU 上变成高速原生机器码的每一处底层机制——双级参考解释器的角色、统一 5 参/7 参 C ABI、64 字节对齐池化工作区、OrcJIT/LLJIT 与两级缓存、不依赖 `-ffast-math` 的显式 SIMD、无 GIL 多线程，以及寄存器分块微内核 + 零依赖 `cython_blas`/`cython_lapack` 分层稠密线代。

---

## 6.1 双级参考解释器：不只是兜底，更是全库正确性的“黄金标尺”

源码位置：`interpreter.py`、`_tensor_eval.py`、`_tensor_ops_eval.py`、`_tensor_cond_eval.py`、`_kernel_eval.py`、`_batch_loop_eval.py`、`_scalar_eval.py`

`PDGC` 刻意维护了一套**双级参考解释器**：

1. **Tier-1 解释器（`eval_tensor_graph`）**：直接用 NumPy/SciPy 解释执行 `TensorGraph`（含空批/0D/静态/1D 压实/ND 动态分支的 `eval_cond_region`），用于验证优化 Pass、AD 与降级本身没有引入语义偏差。
2. **Tier-2 解释器（`InterpreterKernel` / `eval_kernel_ir`）**：逐 `KernelStage` 解释执行 `KernelIR`（其中 `_scalar_eval.py` 甚至专门让整数 `DIV` 按向零截断执行，以精确匹配 LLVM `sdiv` 语义！）。

它在系统中承担三大职责：`backend="interpreter"` 显式调试模式、当 LLVM 后端遇到纯 Python `@custom_op`（`c_fwd_addr == 0`）时的自动安全兜底，以及 `ParametricQP` 预计算常量 `P`/`A` 块。

---

## 6.2 统一 C ABI、错误码与 64 字节对齐工作区

源码位置：`src/pdgc/compiler/runtime/abi.py`、`src/pdgc/compiler/runtime/llvm/kernel_emit.py`、`llvm/_ir_kit.py`

### 1. 固定 5 参主入口 & 7 参并行范围入口

无论原函数有多少参数、是否嵌套 `pg.scan`，`emit_kernel_into_module` 生成的 C ABI 签名永远统一：

```c
// 标准主入口
int32_t kernel(
    int64_t* sym_dims,   // [noalias] 本次调用的动态维度值数组
    uint8_t** inputs,    // [noalias] 输入 NumPy 数据指针数组（零拷贝）
    uint8_t** outputs,   // [noalias] 输出 NumPy 数据指针数组
    uint8_t* ws,         // [noalias] 64 字节对齐临时工作区首地址
    int64_t ws_bytes     // 工作区总字节数（用于越界守卫）
);

// 并行范围入口（仅当 has_range_entry(kernel_ir) 为真时额外发射）
int32_t kernel_range(
    int64_t* sym_dims, uint8_t** inputs, uint8_t** outputs,
    uint8_t* ws, int64_t ws_bytes,
    int64_t start, int64_t end   // 沿第 0 循环轴的半开分片 [start, end)
);
```

关键工程细节：

- `args[0..3]` 全部加 LLVM **`noalias`** 属性，放开 LLVM 的别名分析与寄存器提升；
- 被嵌入到 `ScanStage` 循环体或融合求解器内部时传 **`internal=True`**（`linkage="internal"`），使 LLVM `-O3` 将整个 Oracle 核函数直接内联进外层热循环；
- **`has_range_entry(kernel_ir)` 精确条件**：
    1. 整个核恰好只有 **1 个 stage**；
    2. 若存在 `workspaces`，**全部**必须标有 `per_thread_scratch=True`（例如 `LU_SOLVE` 局部草稿区）；
    3. 该唯一 stage 要么是 `BatchLoop`（`parallelizable=True`、非累加 `DirectStore` 且 `0 in dim_map`、无规约/散射/稀疏/CSC/跨步写/opaque），要么是 `SmallLinalgStage`（`not use_blas` 且 `0 in output_dim_map`——BLAS 内部已有自己的分块/线程，不叠加外层分块）。
- **前置安全校验**：函数入口立即校验每个 `sym_dim >= 0`、范围区间合法、`total_ws <= ws_bytes`，并对 `KernelIR.gather_bounds()` 汇总的全部输入索引数组做一次前置越界扫描（`emit_bounds_check`：`idx + min_offset < 0 || idx + max_offset_exclusive > limit`），**循环内部零越界分支**。
- **`KernelStatus(IntEnum)` 映射**（`LLVMKernel.call` 立刻翻译回 Python 异常）：
    - `0` (`OK`) → 正常返回；
    - `1` (`ERR_BOUNDS`) → `PDGCBoundsError`；
    - `2` (`ERR_NUMERIC`) → `PDGCError`（如非正定 Cholesky、奇异 LU）；
    - `3` (`ERR_WORKSPACE`) → `PDGCCompileError`。

### 2. 64 字节对齐池化工作区（`WorkspacePlan` & `WorkspacePool`）

热路径上严禁在机器码里 `malloc`/`free`，也不能每次调用都 `np.empty`：

- **`WorkspacePlan(buffers, align_bytes=64)`**（`abi.py`）：根据 `dim_values` 计算每块缓冲区的字节大小，并将每个起始偏移与总大小都按 `(cursor + 63) & ~63` 向上对齐到 64 字节缓存行/AVX-512 边界。在 LLVM 侧则由 `WorkspaceLayoutBuilder` + `emit_dim_expr`（`_ir_kit.py`）发射完全一致的动态偏移计算 IR！
- **`WorkspacePool(align_bytes=64)`**：通过 `threading.local()` 为每个线程持有一块可复用 `np.uint8` 后备内存；申请 `needed = max(int(nbytes), 1)` 时分配 `needed + 64`，用 `pad = (-addr) % 64` 切片出严格 64 字节对齐的视图；只要后续需求不超过已有容量，**零堆分配复用**。
- **`B == 0` 零批安全**：输出数组分配在 `LLVMKernel.call`（`np.empty`）中自然产出 `0` 字节数组；所有 `zero_init=True` 的工作区在 LLVM 中发射 `llvm.memset` 前均守卫 `nbytes > 0`，杜绝空指针未定义行为。

---

## 6.3 OrcJIT / LLJIT 引擎、Pass 管线与两级编译缓存

源码位置：`src/pdgc/compiler/runtime/llvm/engine.py`、`llvm/_disk_cache.py`、`compiler/runtime/cache.py`

### 1. OrcJIT / LLJIT 编译链路（`LLVMJITEngine`）

注意：`PDGC` 使用的是现代 `llvmlite` 的 **OrcJIT / LLJIT**（`llvm.create_lljit_compiler(tm)` + `llvm.JITLibraryBuilder()`），而非老旧的 MCJIT！完整编译流水线如下：

```mermaid
flowchart LR
    IR["LLVM IR 字符串\n(llvmlite.ir.Module)"] --> DC{"命中 DiskObjectCache?"}
    DC -- "命中 (.o 字节)" --> LinkObj["JITLibraryBuilder\n.add_object_img(obj)"]
    DC -- "未命中" --> Parse["parse_assembly + verify"]
    Parse --> Opt["New PassManager (opt=3)\npto.loop_vectorization = False"]
    Opt --> Save{"elapsed >= 0.1s\n且开启磁盘缓存?"}
    Save -- "是" --> EmitO["tm.emit_object -> 原子落盘 .o"]
    Save -- "否" --> LinkIR["JITLibraryBuilder\n.add_ir(llmod)"]
    EmitO --> LinkIR
    LinkObj --> Sym["add_current_process()\n+ import_symbol(pdgc_blas/lapack_*)"]
    LinkIR --> Sym
    Sym --> Res["export_symbol -> ctypes.CFUNCTYPE 函数指针"]
```

**一个极容易忽略的关键细节**：在 `engine.py` 配置 LLVM New PassManager 时，明确设置了 **`pto.loop_vectorization = False`**！
为什么？因为 `PDGC` 自己在 `_batch_loop_simd.py` 与 `_linalg_emit.py` 中生成精确遵守 IEEE-754 语义的显式向量 IR；关闭 LLVM 自动循环向量化既避免重复/冲突向量化导致代码膨胀，又大幅加快冷编译速度，同时绝不开启任何 `-ffast-math` 标志。

### 2. 两级编译缓存

1. **内存多态 LRU 缓存（`ShapePolyCache`，`cache.py`）**：
    - `threading.RLock()` + `OrderedDict`，上限取 `cache_max_entries`（默认 `128`），精确统计 `CacheStats(hits, misses, compiles, evictions)`。
    - **静态参数防碰撞指纹 `freeze_static_value`**：对 NumPy 数组直接按原始字节算 **16 字节 BLAKE2b 摘要**（绝不用 `repr()`，避免大数组 `...` 省略号引发致命哈希碰撞）；对只读 C 连续数组还通过 `_ReadonlyDigestCache`（带 `weakref.finalize` 自动清理、上限 1024 项）缓存摘要，热路径免重复扫描字节。
2. **可选磁盘持久化 `.o` 缓存（`DiskObjectCache`，`_disk_cache.py`）**：
    - 由 `PDGC_COMPILATION_CACHE_DIR` 启用（默认 `None` 关闭）。
    - SHA-256 键完整覆盖 `{"abi": 2, "llvmlite", "triple", "cpu", "features", "opt", "simd"}` + `\x00` + 原始 IR 文本，换平台、升版本或切配置绝对安全不串味。
    - 仅当编译耗时 $\ge$ `persistent_cache_min_compile_time_secs`（默认 `0.1` s）时通过 `tm.emit_object(llmod)` 导出目标文件，用 `tempfile.mkstemp` + `flush()` + `os.replace` **原子落盘**（多进程并发安全）。下次进程启动命中时直接 `add_object_img` 链接，彻底跳过 LLVM 优化与代码生成（如 SE(2) LM 冷编译 ~420 ms 降至 ~52 ms）。

---

## 6.4 显式 IEEE-754 SIMD、标量/稀疏/扫描代码生成与无 GIL 并行

### 1. 显式 SIMD 向量化（`_simd_emit.py`、`_batch_loop_simd.py`）

- **宿主机宽度探测 `detect_simd_width(dtype, module=None)`**：
    - 若 `is_nvptx_module(module)`、非浮点 dtype 或 `enable_simd=False`，直接返回 `1`；
    - 否则探测宿主 CPU 特性：`avx512f` → **8×f64 / 16×f32**；`avx2`/`avx` → **4×f64 / 8×f32**；`neon`/`sse2`/`aarch64`/`arm64` → **2×f64 / 4×f32**；其余 → `1`。
- **资格门禁 `check_simd_batch_loop`**：要求无嵌套 `ScalarCondRegion`、无散射/稀疏/CSC/跨步写、所有输出同为浮点、最内循环轴步幅为 `1`、且循环体内每个 `ScalarOp` 在 `op_registry.py` 中都标有 `simd_vectorizable=True`（共 23 种）。
- **发射策略**：主循环按 `width` 步进做非对齐向量读写（`align=itemsize`）；自动识别“单消费者 `MUL` 喂给 `ADD` 或 `SUM` 规约”融合成 `llvm.fmuladd.v*`（一次舍入、精度更高）；规约使用 `llvm.vector.reduce.{fadd,fmaximum,fminimum}.v*`；余数元素 `[vec_end, inner_end)` 干净落入标量尾循环。

### 2. 标量、稀疏与扫描发射（`scalar_emit.py`、`_batch_loop_sparse.py`、`_scan_emit.py`）

- **`scalar_emit.py`**：`bool` 寄存器为 `i1`、内存存取为 `i8`；所有浮点比较遵守有序 IEEE-754（仅 `NE` 用无序 `une`，确保 `NaN != NaN` 为真）；`SIGN` 显式传播 `NaN`；暴露 **`nvptx_math_emitter`** 钩子（默认指向第 7 章 `emit_nvptx_math_call`），让 CPU 与 CUDA 共享同一套标量图发射逻辑！`_emit_opaque_call` 对标量黑盒走快路径、对张量黑盒在栈上构造 `i8**` 指针表调用 `c_fwd_addr`。
- **`_batch_loop_sparse.py`**：生成 `GatherLoad`/`GatherWindowLoad`、`ScatterAdd`/`ScatterAddWindow`、`SparseBlockAccum`（按 `(r * n_cols + c) * (bh * bw)` 寻址）与 `CSCSparseAccum`（经 `scatter_map_buf` 寻址）。
- **`_scan_emit.py`**：将 `body_kernel` 以 `internal=True` 发射进同一个 LLVM Module（命名 `__scan_{fn.name}_{tag}`），外层用 `emit_counted_loop(0, t_len, 1)` 步进（`reverse=True` 时下标取 `t_len - 1 - step_iv`），每步按字节步长推进 `xs`/`y` 指针并用守卫 `nbytes > 0` 的 `llvm.memcpy` 在 carry 输出与 `carry_tmp_bufs` 间 ping-pong 拷贝——`T == 0` 时零次迭代自然跳过。

### 3. 跨平台无 GIL 多线程（`parallel.py`）

- Python 通过 `ctypes.CFUNCTYPE` 调用原生函数时**自动释放 GIL**（Linux/macOS/Windows 全平台原生支持，零 OpenMP 动态库依赖）。
- `dispatch_range_chunks(total_len, simd_align, worker_fn)`：
    1. `total_len <= 0` 直接调用一次 `worker_fn(0, 0)`；
    2. 调用 `RuntimeConfig.effective_threads(total_len)`（默认 `parallel_min_batch=256`，线程上限 `min(cpu_count, 8)`）；
    3. 仅当有效线程数 `> 1` 时，按 `simd_align` 对齐切分互不重叠的 `[start, end)` 区间（避免伪共享与破坏 SIMD 边界），**第 0 块在调用线程原地执行**，其余 `chunks[1:]` 派发给全局持久化线程池 `_RangeExecutorPool`（每个工作线程持有自己的 `WorkspacePool`），同步汇总首个非零错误码。

---

## 6.5 两级分层稠密线代与零依赖 `cython_blas` / `cython_lapack`

源码位置：`llvm/_blas_symbols.py`、`llvm/_linalg_emit.py`、`llvm/_linalg_factor_emit.py`

在机器人学里，矩阵尺寸跨度极大：3×3/6×6 的姿态雅可比不能调 BLAS（函数调用开销比计算本身还大），而 48×48 或 200×200 的稠密矩阵手写三重循环又远不如 OpenBLAS/MKL。`PDGC` 用一套**零系统依赖的两级策略**优雅覆盖全尺寸范围：

### 1. 零系统依赖接入 SciPy 内置 BLAS/LAPACK（`_blas_symbols.py`）

既然 `scipy>=1.11` 已经是必装的纯 PyPI 依赖，SciPy 内部早就自带了跨平台编译好的 OpenBLAS/LAPACK！`_BlasSymbolRegistry` 通过 Python C API `PyCapsule_GetName` / `PyCapsule_GetPointer` 直接从：

- `scipy.linalg.cython_blas.__pyx_capi__` 提取 `dgemm`、`sgemm`、`dtrsm`、`strsm` 函数指针；
- `scipy.linalg.cython_lapack.__pyx_capi__` 提取 `dpotrf`、`spotrf`、`dpotrs`、`spotrs`、`dgetrf`、`sgetrf`、`dgetrs`、`sgetrs` 函数指针；

统一命名为 `pdgc_blas_{d,s}gemm`、`pdgc_blas_{d,s}trsm`、`pdgc_lapack_{d,s}potrf/potrs/getrf/getrs`。`LLVMJITEngine` 编译模块前用正则 `required_blas_symbols(ir_text)` 扫描所需符号，通过 **`jb.import_symbol(sym_name, sym_addr)`** 直接绑定进 LLJIT 模块——不需要装任何系统开发库，也没有 Python 回调开销！

### 2. 分派阈值与两级代码生成

| 算子 | 内联 LLVM 路径（中小矩阵 / 全部 NVPTX） | BLAS / LAPACK 路径（大矩阵，CPU 专用） |
| --- | --- | --- |
| **`MATMUL`** | **寄存器分块 SIMD 微内核**（`_linalg_emit.py`）：`!trans_b` 时以 `mr = min(m, 4)` 行 × `2*vw`/`1*vw` 列条带在寄存器内累加（利用 FMA 消除写回）；`n == 1` 或 `trans_b` 走 SIMD 点积；`trans_a && trans_b` 用 `nr = min(n, 4)` 分块。（注：采用简洁 2 级策略，不做额外的 KC/MC/NC 三级打包缓存分块，更大矩阵直接交给下一级 BLAS！） | 当 `min(m, k, n) >= blas_min_dim (24)` 且 `m*k*n >= blas_min_flops (32768)` 且 `max <= 2^31 - 1` 时，利用行优先/列优先转置等价性（$C^\top = B^\top A^\top$）直接调 `pdgc_blas_{d,s}gemm` |
| **`CHOLESKY`** | SIMD 左视 Cholesky（`_linalg_factor_emit.py`），任意对角元 $\le 0$ 或非有限立刻返回 `ERR_NUMERIC` | 当 `n >= lapack_min_n (48)` 时调 `pdgc_lapack_{d,s}potrf(uplo='U')`（利用列主序转置对应行主序下三角 `L`），校验 `info == 0` 且对角全正 |
| **`TRSM`** | 内联 SIMD 前代/回代（`emit_trsm_inline`） | 当 `n >= 48` 时调 `pdgc_blas_{d,s}trsm(side='R')` |
| **`LU_SOLVE`** | 局部列主元消元（在 `per_thread_scratch` `ws_lu_a` 上原地操作）+ `emit_trsm_inline` | 当 `n >= 48` 时调 `pdgc_lapack_{d,s}getrf` + `getrs`（多右端列 `k_cols > 1` 经 `ws_lu_rhs` 转置），校验 `info == 0` 且主元全非零 |

> 注意：`is_nvptx_module(module)` 为真时，第 7 章的 CUDA 后端会自动屏蔽所有 BLAS/LAPACK 调用，无缝退回纯 LLVM IR 内联路径！

---

## 6.6 本章源码精读清单 & 思考题

建议按顺序精读以下 6 个文件：

1. `src/pdgc/compiler/runtime/abi.py`
2. `src/pdgc/compiler/runtime/llvm/engine.py` 与 `_disk_cache.py`
3. `src/pdgc/compiler/runtime/llvm/kernel_emit.py`
4. `src/pdgc/compiler/runtime/llvm/_batch_loop_simd.py`
5. `src/pdgc/compiler/runtime/llvm/_blas_symbols.py`
6. `src/pdgc/compiler/runtime/llvm/_linalg_emit.py`

**思考题**：

1. **为什么 `LLVMJITEngine` 已经开了 `opt=3`，却还要在 `PassBuilder` 里显式关闭 `pto.loop_vectorization = False`？**
    - *提示*：`PDGC` 在 `_batch_loop_simd.py`、`_linalg_emit.py` 和 `_solver_common.py` 中自己构造显式 IEEE-754 向量 IR，关闭 LLVM 自动向量化能避免二次向量化冲突、缩短 JIT 编译耗时并守住无 `-ffast-math` 数值契约。
2. **`emit_cholesky_lapack` 为什么要给 Fortran 列优先的 `dpotrf` 传 `uplo='U'`，而不是 `'L'`？**
    - *提示*：C 行优先存储的对称矩阵 $A$，按列优先视角看等价于 $A^\top = A$；`dpotrf('U')` 算出的列优先上三角 $U$ 满足 $U^\top U = A$，而 $U$ 在内存里的字节排布按行优先视角读出来正好就是下三角 $L = U^\top$ 满足 $L L^\top = A$——零转置开销！
3. **为什么 `has_range_entry` 在 `SmallLinalgStage.use_blas == True` 时返回 `False`？**
    - *提示*：OpenBLAS/MKL 内部本身可能维护线程池，在外部再用 `_RangeExecutorPool` 并发调用 BLAS 容易导致线程超订和缓存抖动。

---

下一章：[第 7 章：零工具链 CUDA（NVPTX64）GPU 后端与单核融合求解器](07_zero_toolkit_cuda_backend.md)
