# PDGC

**PDGC: Partially Dynamic Graph Compilation for Real-Time Robotic Computation and Optimization**

> **Project Status**: `v0.1.0` foundational implementation phase. Core APIs, solver emitters, and sparse linear backends remain under active research iteration.

`PDGC` (`pdgc`) is a lightweight, cross-platform Python compiler and optimization solver library built on `llvmlite`, `NumPy`, and `SciPy`. Its core abstraction is *partially dynamic graph compilation*: outer batch, horizon, and graph-topology dimensions (`B`, `T`, `E`, `V`, `N`) remain runtime `SymDim`s (including `B == 0`), while inner physical and local block dimensions (`2/3/4/6/6x6` up to `32x32+`) are statically specialized into LLVM kernels. It targets real-time robotic computation and optimization for motion planning, optimal control, nonlinear least squares, and factor-graph optimization — combining idiomatic NumPy ergonomics with structured symbolic efficiency, without static-shape recompilation walls or per-iteration Python callback bottlenecks.

## Why PDGC?

- **100% Native NumPy Auto-Modeling & AD**: Pass plain NumPy functions directly to `@pg.jit`, `pg.vmap`, `pg.scan`, `pg.grad`, `pg.value_and_grad` (`has_aux=True`), `pg.hvp`, `pg.hessian`, `pg.jacrev`, `pg.jacfwd`, or generic solvers (`pg.LBFGS`, `pg.LBFGSB`, `pg.BFGS`, `pg.BatchedBFGS`, `pg.DenseNewton`, `pg.BatchedNewton`, `pg.NewtonCG`, `pg.TrustRegionNewtonCG`, `pg.GaussNewton`, `pg.LevenbergMarquardt`, `pg.AugmentedLagrangian`, `pg.SQP`) with direct option kwargs (`max_iter`, `tol`, `gtol`, `xtol`, `ftol`, `backend`).
- **Partially Dynamic Graph Compilation & Shape-Polymorphic JIT**: Separates dynamic outer batch/horizon/topology axes (`S`, `N`, `T`, `B`, `E`, `V`) from static inner physical/local dimensions (`2/3/4/6/6x6` up to `32x32+`). Compile once via `llvmlite`; run `pg.jit`, `pg.vmap`, and `pg.scan` across `B / T = 0, 1, 64, 2048` with zero recompilation and zero-cost empty-channel skipping.
- **Single-Module Native Solver Fusion**: 11 primary solvers fuse Oracle evaluation, AD (including reverse-scan BPTT), linear algebra (including in-module LLVM QDLDL for sparse normal equations), and solver outer loops into a single `llvmlite` LLVM module (`execution_mode="native_fused"`, `ffi_calls=1` single-threaded, `python_callbacks=0`).
- **GIL-Free Multithreading & Explicit SIMD**: Compiled kernels execute through `ctypes.CFUNCTYPE` (releasing Python's GIL), emit vector intrinsics when `enable_simd=True` without `-ffast-math`, and dispatch disjoint batch chunks across a persistent worker pool.
- **Branch-Safe, Loop-Fused & Custom-AD Ready**: Short-circuiting `pg.cond` (zero `0.0 * NaN` gradient leakage), dynamic-horizon `pg.scan` (inlined LLVM loops + BPTT + automatic closure capture), `pg.stop_gradient`, pure-NumPy `@pg.custom_vjp` / `@pg.custom_jvp`, C/Python `@pg.custom_op`, and KKT implicit differentiation.
- **Pure PyPI Cross-Platform Install**: Depends only on `numpy>=1.24`, `scipy>=1.11`, and `llvmlite>=0.42` — no local C/C++ compiler, Eigen, SuiteSparse, or system LLVM required.

## Quickstart

```python
import numpy as np
import pdgc as pg


def obstacle_cost(cp, span_base, u, obs_xy, margin):
    stencil = cp[span_base[:, None] + np.arange(4, dtype=np.int32)]
    om = 1.0 - u
    w = np.stack(
        [
            om**3 / 6.0,
            (3.0 * u**3 - 6.0 * u**2 + 4.0) / 6.0,
            (-3.0 * u**3 + 3.0 * u**2 + 3.0 * u + 1.0) / 6.0,
            u**3 / 6.0,
        ],
        axis=-1,
    )
    pos = np.sum(w[..., None] * stencil, axis=-2)
    diff = obs_xy - pos
    dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
    viol = np.maximum(margin - dist, 0.0)
    return np.sum(0.5 * viol * viol)


val_and_grad = pg.jit(pg.value_and_grad(obstacle_cost, argnums=0))
solver = pg.LBFGS(obstacle_cost, argnums=0, max_iter=200, tol=1e-6)
```

## Solver Execution Modes

Every `SolverResult` reports honest runtime telemetry (`execution_mode`, `ffi_calls`, `python_callbacks`, `compile_count`):

| Execution Mode    | Solvers / Trigger                                                                                                                                                                                                              | FFI & Callback Profile                                                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `native_fused`    | **11 primary solvers**: `LBFGS`, `LBFGSB`, `BFGS`, `BatchedBFGS`, `DenseNewton`, `BatchedNewton`, `NewtonCG`, `TrustRegionNewtonCG`, `GaussNewton`, `LevenbergMarquardt`, `AugmentedLagrangian` (`lbfgs`/`lbfgsb`/`newton_cg`) | Single LLVM module loop; `ffi_calls=1` (single-threaded), `python_callbacks=0` (`ffi_calls=0` on `B=0` short-circuit; `>1` for parallel range chunks) |
| `compiled_oracle` | `SQP` (Python QP subsolver calling compiled oracles), `backend="interpreter"`, or unsupported multi-leaf dynamic constraints                                                                                                   | Python outer loop invoking compiled kernels; `ffi_calls > 1`, `python_callbacks=0`                                                                    |
| `python_fallback` | Programs containing Python `@pg.custom_op` callbacks (`c_fwd_addr == 0`)                                                                                                                                                       | Python callbacks inside solve loop; `python_callbacks > 0`                                                                                            |

## Runtime Configuration & Controls

All runtime controls live in `pdgc.config` (`pg.get_config()`, `pg.update_config(key, value)`, `pg.reset_config()`):

- **Thread limits**: `pg.get_num_threads()`, `pg.set_num_threads(n)`, thread-local scoped override `with pg.thread_limits(n):`. Default resolves `PDGC_NUM_THREADS` > `OMP_NUM_THREADS` > `max(1, min(os.cpu_count() or 1, 8))`.
- **Parallel threshold**: `parallel_min_batch` (env `PDGC_PARALLEL_MIN_BATCH`, default `256`).
- **SIMD toggle**: `enable_simd` (env `PDGC_ENABLE_SIMD`, default `True`).
- **In-memory LRU cache**: `cache_max_entries` (env `PDGC_CACHE_MAX_ENTRIES`, default `128`).
- **Persistent disk `.o` cache** (opt-in): `compilation_cache_dir` (env `PDGC_COMPILATION_CACHE_DIR`, default `None`) and `persistent_cache_min_compile_time_secs` (env `PDGC_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`, default `0.1`).

```python
import pdgc as pg

pg.update_config("compilation_cache_dir", "/tmp/pdgc_cache")
pg.update_config("persistent_cache_min_compile_time_secs", 0.0)
with pg.thread_limits(4):
    res = solver.run(x0, *args)
```

## Benchmarks (`v0.1.0`)

Reproduce all numbers below with:

```bash
uv run python benchmarks/run_benchmarks.py --suite all --repeats 7
```

Environment: Linux x86_64, 13th Gen Intel Core i9-13900K (32 logical CPUs), `g++ 11.4.0`, Python `3.10.19`, NumPy `2.2.6`, SciPy `1.15.3`, `llvmlite 0.50.0` (`warmup=2`, `repeats=7`, anti-DCE checksums verified).

### Robotics Formulations (Warm Single-FFI `native_fused` vs SciPy)

| Problem                       | Solver          |    Cold Compile |     Warm Median (IQR) |                  SciPy Baseline |   Speedup |
| ----------------------------- | --------------- | --------------: | --------------------: | ------------------------------: | --------: |
| Quintic B-spline `B=32`       | `ALM(lbfgsb)`   |      `739.5 ms` |   `555.8 us (6.1 us)` |                SLSQP `60.04 ms` |  `108.0x` |
| Quintic B-spline `B=128`      | `ALM(lbfgsb)`   | reused (`re=0`) | `4.113 ms (0.008 ms)` |                SLSQP `70.79 ms` |   `17.2x` |
| Quintic B-spline `B=32`       | `LBFGSB`        |      `433.5 ms` |   `470.5 us (5.0 us)` |            L-BFGS-B `287.59 ms` |  `611.3x` |
| SE(2) SLAM `V=25, E=40`       | `LM(sparse)`    |      `305.5 ms` |  `162.2 us (11.7 us)` | `least_squares(trf)` `28.01 ms` |  `172.7x` |
| SE(2) SLAM `V=25, E=40`       | `GN(sparse)`    |      `295.8 ms` |   `156.4 us (4.8 us)` | `least_squares(trf)` `28.01 ms` |  `179.1x` |
| SE(2) SLAM `V=25, E=40`       | `LM(cg)`        |      `297.8 ms` |   `232.4 us (8.0 us)` | `least_squares(trf)` `28.01 ms` |  `120.5x` |
| SE(2) SLAM `V=25, E=40`       | `LBFGS`         |      `294.7 ms` |   `776.6 us (4.8 us)` |            L-BFGS-B `877.63 ms` | `1130.1x` |
| SE(2) SLAM `V=25, E=40`       | `NewtonCG`      |      `385.1 ms` |   `684.0 us (6.0 us)` |            L-BFGS-B `877.63 ms` | `1283.1x` |
| RK4 Bicycle MPC `T=25`        | `ALM(lbfgsb)`   |      `690.1 ms` | `2.875 ms (0.142 ms)` |               SLSQP `187.33 ms` |   `65.2x` |
| Batched 4-DOF IK `B=512` (1T) | `BatchedNewton` |      `436.6 ms` | `6.575 ms (0.008 ms)` |          SciPy loop `1961.8 ms` |  `298.4x` |
| Batched 4-DOF IK `B=512` (1T) | `BatchedBFGS`   |      `256.5 ms` | `1.447 ms (0.007 ms)` |          SciPy loop `1961.8 ms` | `1355.6x` |

All rows above executed with `execution_mode="native_fused"`, `ffi_calls=1`, `python_callbacks=0`, and zero recompilation across dynamic batch/graph sizes (zero-batch `B=0` short-circuits in `~69–201 us`).

### Large-Scale Sparse SE(2) Scalability (`compile_count=1` across all 4 sizes)

| Poses `V` (`N=3V`, `E`)   | `GN(sparse)` | `LM(sparse)` |    `LM(cg)` | SciPy `spsolve` GN |  SciPy `trf` |
| ------------------------- | -----------: | -----------: | ----------: | -----------------: | -----------: |
| `V=25` (`75`, `25`)       |   `149.9 us` |   `164.5 us` |  `312.4 us` |         `1.717 ms` |   `19.52 ms` |
| `V=200` (`600`, `238`)    |   `2.178 ms` |   `3.581 ms` |  `4.272 ms` |        `16.629 ms` | `1063.69 ms` |
| `V=500` (`1500`, `595`)   |   `6.937 ms` |  `12.364 ms` | `22.521 ms` |        `21.232 ms` |      skipped |
| `V=1000` (`3000`, `1188`) |  `25.006 ms` |  `43.508 ms` | `91.967 ms` |        `41.306 ms` |      skipped |

### SIMD Ablation, GIL-Free Multithreading & Disk `.o` Cache

- **SIMD ablation** (`enable_simd=False` vs `True`, parity `< 5e-15`):
  - Elementwise FMA+`sqrt` (`N=262144`): `714.5 us` → `325.7 us` (**2.19x**).
  - Batched `4×4` `MATMUL` (`B=16384`): `214.7 us` → `187.4 us` (**1.15x**).
- **Multithreading scaling** (`1T / 2T / 4T / 8T`, exact `0.0` parity vs `1T`):
  - `BatchedNewton B=2048`: `35.57 ms` → `17.36 ms (2.05x)` → `7.78 ms (4.57x)` → `5.83 ms (6.10x)`.
  - `BatchedBFGS B=2048`: `5.19 ms` → `3.11 ms (1.67x)` → `1.88 ms (2.76x)` → `1.93 ms (2.70x)`.
  - `BatchedNewton B=512`: `6.23 ms` → `4.99 ms (1.25x)` → `1.62 ms (3.84x)` → `1.85 ms (3.37x)`.
  - `BatchedBFGS B=512`: `1.44 ms` → `1.52 ms (0.95x)` → `1.06 ms (1.36x)` → `0.88 ms (1.63x)`.
  - `jit` elementwise kernel: at `B=16384` (`57.4 us` single-threaded), pool dispatch overhead dominates (`0.34x–0.60x`); at `B=524288`, `1.344 ms` → `793 us (1.69x)` → `639 us (2.10x)` → `559 us (2.40x)`.
- **Persistent disk `.o` cache** (`SE(2) LM(sparse)`): cold compile `419.90 ms` (1 `.o`, `25,952` bytes) vs fresh-engine disk load `51.94 ms` (**8.08x** speedup).

### Native C++17 Reference (`g++ -O3 -march=native`)

| Workload                                    | `PDGC` Warm (`native_fused`, `ffi=1`) |                  Hand-written C++17 | Ratio (`pg / cpp`) | Checksum (`pg / cpp`) |
| ------------------------------------------- | --------------------------------------: | ----------------------------------: | -----------------: | --------------------: |
| Rosenbrock `N=500` `LBFGS` (`backtracking`) |     `11.781 ms (IQR 0.386 ms, 2525 it)` | `14.504 ms (IQR 0.353 ms, 2531 it)` |        **`0.81x`** | `500.0000 / 500.0000` |
| Batched 4-DOF IK `B=512` `Newton` (1T)      |               `6.229 ms (IQR 0.008 ms)` |           `1.150 ms (IQR 0.004 ms)` |            `5.41x` | `661.6551 / 661.6552` |

`PDGC` outperforms the idiomatic C++17 L-BFGS loop on Rosenbrock `N=500` (`0.81x` runtime), while on `BatchedNewton B=512` the hand-written C++ reference exits converged samples individually whereas `PDGC` executes a lockstep batched iteration across all `B` lanes (and scales down to `1.62 ms` at 4 threads).

## Installation

```bash
uv sync --group dev
uv run pytest -v
```

## Architecture

`PDGC` is organized in five strictly layered packages (`testing -> solvers -> frontend -> compiler -> typing`):

- `pdgc.typing`: `SymDim`, `HybridShape`, `DimExpr`, strict dtypes (`numpy>=1.24`), and `PyTree` / `FlatLayout`.
- `pdgc.compiler`: Immutable two-level IR (`TensorGraph` / `KernelIR`), unified `vjp`/`jvp`/`hvp`/implicit AD, structure-aware passes, NumPy reference interpreter, and `llvmlite` LLVM backend.
- `pdgc.frontend`: NumPy NEP-18 graph builder, usage-guided hybrid-dimension tracer, `cond`, `scan`, `vmap`, `stop_gradient`, `@custom_vjp`, `@custom_jvp`, `@custom_op`, and functional AD/JIT wrappers.
- `pdgc.solvers`: Modular line search, pluggable linear solvers (dense, CG, sparse QDLDL), unconstrained/box (`LBFGS`, `LBFGSB`, `BFGS`, `BatchedBFGS`, `DenseNewton`, `BatchedNewton`, `NewtonCG`, `TrustRegionNewtonCG`), nonlinear least squares (`GaussNewton`, `LevenbergMarquardt`), and constrained (`AugmentedLagrangian`, `SQP`) solvers.
- `pdgc.testing`: Finite-difference gradcheck and interpreter/LLVM parity utilities.

Detailed design notes & Chinese implementation tutorials:

- **Online Docs (GitHub Pages)**: [https://hjd-hitsz.github.io/pdgc/](https://hjd-hitsz.github.io/pdgc/)
  - Local preview: `uvx --with mkdocs-material --with jieba mkdocs serve`
- English architecture invariants:
  - [IR & Layering Invariants](docs/architecture/ir_invariants.md)
  - [LLVM ABI, SIMD, Multithreading & Caching](docs/architecture/llvm_abi_and_simd.md)
  - [Sparse QDLDL, Structured QP & Native Solver Fusion](docs/architecture/sparse_qdldl_and_solvers.md)
- 中文完整实现教程（11 章全景体系）：
  - [《PDGC 核心实现完全教程》总览与学习路线](docs/zh-CN/README.md)

## License

MIT License — see [LICENSE](LICENSE).
