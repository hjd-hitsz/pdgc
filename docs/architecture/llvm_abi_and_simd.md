# LLVM ABI, SIMD, Multithreading & Caching (`v0.1.0`)

This document captures the runtime ABI and execution invariants in `src/vectro/compiler/runtime/` and `src/vectro/config.py`.

## 1. Uniform C ABI & `KernelStatus`

Every compiled `KernelIR` function emitted by `emit_kernel_into_module` (`src/vectro/compiler/runtime/llvm/kernel_emit.py`) exposes a fixed C signature:

```c
int32_t kernel(
    int64_t* sym_dims,
    uint8_t** inputs,
    uint8_t** outputs,
    uint8_t* ws,
    int64_t ws_bytes
);
```

- Pointer arguments `0..3` carry LLVM `noalias`.
- Internal helper calls inside fused solver modules pass `internal=True` (`internal` linkage) so LLVM `-O3` inlines oracle loops directly into the solver module.
- **Range-entry ABI (parallel batch execution)**: `emit_kernel_module` emits `{name}_range` (`emit_kernel_range_into_module` in `kernel_emit.py`) whenever `has_range_entry(kernel_ir)` holds — i.e., a single-stage workspace-free `BatchLoop` (`parallelizable == True`, no reductions/scatters/sparse/CSC/opaque ops, `0 in st.dim_map`) or `SmallLinalgStage` (`loop_dims` non-empty and `0 in output_dim_map`). The range ABI appends `(..., int64_t start, int64_t end) -> int32_t` so worker threads evaluate disjoint slices of axis 0 without synchronization. Batched native solvers (`BatchedNewton`, `BatchedBFGS`) expose analogous `*_range` entries.

### Return Status Mapping (`KernelStatus` in `abi.py` -> `LLVMKernel.call` in `engine.py`)

| Code | Enum | Meaning | Python Exception |
| --- | --- | --- | --- |
| `0` | `OK` | Execution succeeded | Returns output tuple |
| `1` | `ERR_BOUNDS` | Negative `sym_dim` or gather/scatter/CSC index out of range | `VectroBoundsError` |
| `2` | `ERR_NUMERIC` | Numeric failure (e.g. singular/non-SPD small linalg) | `VectroError` |
| `3` | `ERR_WORKSPACE` | `ws_bytes` smaller than resolved 64-byte-aligned total | `VectroCompileError` |

Bounds checks come from `KernelIR.gather_bounds()`: input index buffers are verified before the first stage; workspace/derived index buffers are verified immediately before the first consuming `BatchLoop`.

## 2. 64-Byte Aligned Workspace Management

- `WorkspacePlan` (`src/vectro/compiler/runtime/abi.py`) resolves concrete workspace byte sizes from `dim_values`, rounding every buffer offset and the total footprint up to a 64-byte cache-line / AVX-512 alignment boundary (`(cursor + 63) & ~63`).
- `WorkspacePool` maintains one reusable `np.uint8` backing array per thread via `threading.local()`, padded so `view.ctypes.data % 64 == 0` and reused across calls without repeated allocations.
- Inside LLVM IR, `ws_zero_list` buffers are zeroed via `llvm.memset` guarded by `nbytes > 0` so `B == 0` kernels remain safe.

## 3. Explicit SIMD Intrinsics & IEEE-754 Discipline

- **Feature toggle**: `RuntimeConfig` exposes `enable_simd` (env `VECTRO_ENABLE_SIMD`, default `True`).
- **Target auto-width**: `LLVMJITEngine` (`engine.py`) compiles with `lljit` against `llvm.get_host_cpu_name()` at `opt=3`. `detect_simd_width` (`src/vectro/compiler/runtime/llvm/_simd_emit.py`) queries `llvm.get_host_cpu_features()` to pick lane width (`avx512f` -> 8×f64 / 16×f32, `avx2`/`avx` -> 4×f64 / 8×f32, `neon`/`sse2` -> 2×f64 / 4×f32, otherwise `1`), returning `1` whenever `enable_simd=False` or for non-float dtypes.
- **Explicit vector IR & strict IEEE-754**: `-ffast-math` / unsafe FP math flags are never enabled. For eligible 1D stride-1 floating-point `BatchLoop` stages using `ScalarOpSpec.simd_vectorizable == True` ops, `emit_batch_loop` (`_batch_loop_emit.py`) dispatches `check_simd_batch_loop` + `emit_simd_batch_loop` (`_batch_loop_simd.py`), fusing `MUL+ADD` / `MUL+SUM` into `llvm.fmuladd.v*`, emitting explicit vector intrinsics (`llvm.sqrt.v*`, `llvm.fabs.v*`, `llvm.floor.v*`, `llvm.ceil.v*`, `llvm.maximum.v*`, `llvm.minimum.v*`, `llvm.vector.reduce.{fadd,fmaximum,fminimum}.v*`), and handling tail elements in the scalar loop. Small `MATMUL` (`_linalg_emit.py`) and fused solver vector primitives (`_solver_common.py`, e.g., `emit_vec_dot`) also emit explicit vector intrinsics via `_simd_emit.py`. Scalar lowering in `scalar_emit.py` uses IEEE-preserving LLVM intrinsics (`llvm.fabs`, `llvm.floor`, `llvm.ceil`, `llvm.sqrt`, `llvm.exp`, `llvm.log`, `llvm.sin`, `llvm.cos`, `llvm.pow`, `llvm.maximum`, `llvm.minimum`) and exact libm symbols (`f64`/`f32` variants from `op_registry.py`).

## 4. Cross-Platform GIL-Free Multithreading

- **Auto GIL release**: compiled kernels and native solvers are invoked through `ctypes.CFUNCTYPE` (`engine.py`, `_native_*runners.py`), which releases Python's GIL across native execution on Linux, macOS, and Windows.
- **Persistent thread pool**: `src/vectro/compiler/runtime/parallel.py` (`_RangeExecutorPool`, `partition_aligned_ranges`, `dispatch_range_chunks`, `shutdown_parallel_pool`) dispatches SIMD-aligned disjoint `[start, end)` chunks across worker threads with per-thread `WorkspacePool` storage and zero Python callbacks inside native execution. Used by `LLVMKernel.call` (`engine.py`) for range-enabled kernels and by `build_native_batched_newton_runner` (`_native_runners.py`) / `build_native_batched_bfgs_runner` (`_native_extra_runners.py`) for batched native solvers.
- **Configuration (`src/vectro/config.py`)**:

| Config Key | Env Var | Default |
| --- | --- | --- |
| `num_threads` | `VECTRO_NUM_THREADS` > `OMP_NUM_THREADS` | `max(1, min(os.cpu_count() or 1, 8))` |
| `parallel_min_batch` | `VECTRO_PARALLEL_MIN_BATCH` | `256` |
| `enable_simd` | `VECTRO_ENABLE_SIMD` | `True` |
| `cache_max_entries` | `VECTRO_CACHE_MAX_ENTRIES` | `128` |
| `compilation_cache_dir` | `VECTRO_COMPILATION_CACHE_DIR` | `None` (opt-in) |
| `persistent_cache_min_compile_time_secs` | `VECTRO_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` | `0.1` |

- Runtime APIs: `vt.get_num_threads()`, `vt.set_num_threads(n)`, thread-local scoped override `with vt.thread_limits(n):` (stack-based per thread), and `RuntimeConfig.effective_threads(batch_len)` (returns `1` whenever `batch_len < parallel_min_batch` or `limit <= 1`).

## 5. Two-Level Compilation Caching

### In-Memory Bounded LRU (`ShapePolyCache` in `src/vectro/compiler/runtime/cache.py`)

- Thread-safe via `threading.RLock()` backed by `collections.OrderedDict`.
- Bounded by `max_entries` (explicit override or `RuntimeConfig.get("cache_max_entries")`), evicting least-recently-used entries and tracking `CacheStats(hits, misses, compiles, evictions)`.
- Static arguments are fingerprinted with `freeze_static_value`: arrays hash raw bytes using 16-byte BLAKE2b digests (never `repr()`, avoiding truncation collisions). Read-only C-contiguous arrays reuse digests via `_ReadonlyDigestCache` with `weakref.finalize` cleanup.
- Shape polymorphism keys on static inner shapes, dtypes, PyTree structure, and symbolic topology so changing dynamic batch lengths (`B`, `P`, `T`, `E`, `V`) achieves `compiles == 1`.

### Opt-In Persistent Disk Cache (`DiskObjectCache` in `src/vectro/compiler/runtime/llvm/_disk_cache.py`)

- Controlled by `VECTRO_COMPILATION_CACHE_DIR` (disabled by default when `None`) and wired into `LLVMJITEngine.load_or_compile_module` (`engine.py`).
- Keyed by SHA-256 over JSON metadata (`llvmlite.__version__`, target triple, host CPU name, sorted active CPU features, `opt_level`, `enable_simd`) plus the LLVM IR text.
- On a miss whose compile latency meets or exceeds `VECTRO_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` (default `0.1` s), emits native object bytes via `tm.emit_object(llmod)` and writes `<key>.o` atomically (`tempfile.mkstemp` + `os.replace`). On a hit, links directly via `JITLibraryBuilder().add_object_img(cached_obj)`, bypassing LLVM optimization and codegen passes.
