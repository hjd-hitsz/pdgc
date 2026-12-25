# Sparse QDLDL & Native Solver Fusion (`v0.1.0`)

`vectro` eliminates per-iteration Python/FFI overhead by fusing compiled oracle evaluation, automatic differentiation, linear algebra, and solver outer loops inside a single LLVM module whenever possible.

## 1. Single-Module Fusion & Honest `SolverResult` Telemetry

`SolverResult` (`src/vectro/solvers/base.py`) and `NativeSolveOutput` (`src/vectro/solvers/protocol.py`) expose explicit execution telemetry:

| Field | Semantics |
| --- | --- |
| `execution_mode` | `"native_fused"` (single LLVM module loop), `"compiled_oracle"` (Python solver loop calling compiled kernels), or `"python_fallback"` (Python `custom_op` / interpreter execution) |
| `ffi_calls` | Number of Python -> native solver/kernel FFI boundary crossings (`1` for native fused runs) |
| `python_callbacks` | Number of Python callbacks invoked during solving (`0` for native fused runs) |
| `compile_count` | Number of cache misses / compilations performed for this solver instance |

```mermaid
flowchart LR
    Req["OracleCompileRequest"] --> Bridge["DefaultOracleCompiler"]
    Bridge --> HasPy{"backend == 'llvm' and<br/>no Python custom_op?"}
    HasPy -- "No" --> Interp["InterpreterKernel /<br/>compiled_oracle fallback"]
    HasPy -- "Yes + native emitter" --> Fuse["emit_kernel_into_module(internal=True)<br/>+ solver loop emitter"]
    Fuse --> Native["execution_mode = 'native_fused'<br/>ffi_calls = 1, python_callbacks = 0"]
    HasPy -- "Yes, oracle-only" --> Oracle["execution_mode = 'compiled_oracle'"]
```

## 2. Dynamic-Batch Block Sparsity & `CSCSparseAccum`

For factor-graph and trajectory-optimization problems with dynamic vertex count `V` and edge/factor count `E`:

1. **Sparsity discovery**: indirect accesses (`GATHER`, `GATHER_WINDOW`) and scatter patterns (`SCATTER_ADD`, `SCATTER_ADD_WINDOW`, `SCATTER_ADD_2D`) expose block connectivity between local residuals/objectives and state blocks.
2. **Local block Jacobians / Hessians**: each dynamic edge computes its small static-shape local block Jacobian $J_e$ or Hessian block $H_e$ inside a fused `BatchLoop` without materializing a dense global $N \times N$ matrix.
3. **1D upper-triangular CSC assembly (`CSCSparseAccum`)**: defined in `src/vectro/compiler/ir/kernel_ir.py` (`buf_name`, `scatter_map_buf`, `map_dim_map`, `block_nnz`, `dtype`, `node_ids`). Each edge scatters its local upper-triangular nonzeros directly into the flat CSC `data` array in $O(\text{nnz})$ using a precomputed `scatter_map_buf`. `KernelIR.gather_bounds()` validates every map entry against the 1D output buffer dimension before execution, raising `VectroBoundsError` on violation.

## 3. RCM Ordering & In-Module LLVM QDLDL Architecture

The sparse direct solver architecture avoids external C/C++ SuiteSparse dependencies by pairing SciPy symbolic preprocessing with LLVM numeric kernels:

1. **Bandwidth ordering**: compute fill-reducing permutation via `scipy.sparse.csgraph.reverse_cuthill_mckee` on the symmetric sparsity pattern (re-run only when graph topology changes, not on numeric value updates).
2. **QDLDL symbolic factorization**: compute elimination tree (`etree`), per-column nonzero counts (`Lnz`), and CSC factor pointers/indices (`Lp`, `Li`) once per sparsity pattern.
3. **In-module LLVM QDLDL numeric solve**: emit numeric $L D L^\top$ factorization and forward/backward triangular solves directly inside the solver LLVM module over 64-byte aligned workspace slices.
4. **Non-SPD pivot rejection**: during factorization, any diagonal pivot $D_k \le 0$ (or non-finite value) aborts the current trial step cleanly so damped Levenberg-Marquardt / Gauss-Newton increases damping $\lambda$ and retries without leaving the LLVM module.

> **Base-commit note (`f8a96b4`)**: `SparseLinearSolver` (`src/vectro/solvers/linear/sparse.py`) currently provides the Python/SciPy `splu` + diagonal regularization path. The `CSCSparseAccum` IR node, bounds-checking, and `SolverResult` telemetry contracts are frozen in base; native LLVM QDLDL numeric emission lands in the sparse-solver worktree.

## 4. Solver Fusion Matrix (12 Exported Solvers)

All 12 concrete solvers exported from `src/vectro/solvers/__init__.py` call `run_native_if_available(...)`. On base commit `f8a96b4`, `DefaultOracleCompiler` (`src/vectro/solvers/_compiler_bridge.py`, `_bridge_constrained.py`) attaches native runners as follows:

| Solver | Module | Required Oracles | `f8a96b4` LLVM Path | Native Module Emitter |
| --- | --- | --- | --- | --- |
| `LBFGS` | `unconstrained/lbfgs.py` | `f`, `fg` | `native_fused` | `_solver_lbfgs.py` (Strong Wolfe / Armijo) |
| `LBFGSB` | `unconstrained/lbfgsb.py` | `f`, `fg` | `native_fused` | `_solver_lbfgs.py` (`has_bounds=True`, projected) |
| `NewtonCG` | `unconstrained/newton_cg.py` | `f`, `fg`, `hvp` | `native_fused` | `_solver_newton_cg.py` |
| `BatchedNewton` | `unconstrained/newton.py` | `f`, `fg`, `hvp` | `native_fused` (1D `SymDim` batch) | `_solver_batched_newton.py` |
| `AugmentedLagrangian` | `constrained/alm.py` | `f`, `fg`, `eq`, `ineq`, `alm_fg` | `native_fused` (`inner_solver` in `lbfgs`/`lbfgsb`) | `_solver_alm.py` |
| `BFGS` | `unconstrained/bfgs.py` | `f`, `fg` | `compiled_oracle` | — (target for dense native fusion) |
| `BatchedBFGS` | `unconstrained/batched_bfgs.py` | `f`, `fg` | `compiled_oracle` | — |
| `DenseNewton` | `unconstrained/newton.py` | `f`, `fg`, `hvp` | `compiled_oracle` | — |
| `TrustRegionNewtonCG` | `unconstrained/trust_region_newton.py` | `f`, `fg`, `hvp` | `compiled_oracle` | — |
| `GaussNewton` | `least_squares/gauss_newton.py` | `r`, `gn`/`rj`/`jvp`/`vjp` | `compiled_oracle` | — (target for sparse QDLDL fusion) |
| `LevenbergMarquardt` | `least_squares/lm.py` | `r`, `gn`/`rj`/`jvp`/`vjp` | `compiled_oracle` | — (target for sparse QDLDL fusion) |
| `SQP` | `constrained/sqp.py` | `f`, `fg`, `eq`, `ineq` | `compiled_oracle` (`DefaultQPSubsolver`) | — |

### Automatic Fallback Rules

- **`custom_op` with `c_fwd_addr == 0`**: `has_python_custom_op(kir)` forces `InterpreterKernel` and disables `native_runner` (`python_callbacks > 0`).
- **`backend="interpreter"`**: skips LLVM emission and runs all oracles in the NumPy interpreter.
- **Unpackable / multi-leaf dynamic constraints**: `build_alm_kernels_ir` returns `None`, falling back to `compiled_oracle` for `AugmentedLagrangian`.
- **Symbolic dim mismatch**: `NewtonCG` requires `set(hvp_ir.sym_dims) <= set(fg_ir.sym_dims)`; `AugmentedLagrangian` requires `set(con_ir.sym_dims) <= set(alm_fg_ir.sym_dims)`.
- **Zero-size / zero-batch (`x.size == 0` or `batch == 0`)**: native runners short-circuit cleanly with `SolverStatus.CONVERGED` and `0` iterations.
