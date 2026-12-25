# Sparse QDLDL & Native Solver Fusion (`v0.1.0`)

`vectro` eliminates per-iteration Python/FFI overhead by fusing compiled oracle evaluation, automatic differentiation, linear algebra, and solver outer loops inside a single LLVM module whenever possible.

## 1. Single-Module Fusion & Honest `SolverResult` Telemetry

`SolverResult` (`src/vectro/solvers/base.py`) and `NativeSolveOutput` (`src/vectro/solvers/protocol.py`) expose explicit execution telemetry:

| Field | Semantics |
| --- | --- |
| `execution_mode` | `"native_fused"` (single LLVM module loop), `"compiled_oracle"` (Python solver loop calling compiled kernels), or `"python_fallback"` (Python `custom_op` / interpreter execution) |
| `ffi_calls` | Number of Python -> native solver/kernel FFI boundary crossings (`1` for single-threaded native fused runs; `0` on `B == 0`/empty short-circuit; `> 1` for parallel range chunks in batched solvers) |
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

1. **Sparsity discovery (`discover_sparse_gn_structure` in `src/vectro/compiler/passes/sparse_pattern.py`)**: traces residual graphs with a single dynamic vertex-batched decision variable `V` (`x_shape = (V, d_x)`) and indirect accesses (`direct`, `GATHER`, `GATHER_WINDOW`) to produce a `SparseGNPlan` (`src/vectro/compiler/passes/_sparse_symbolic.py`) describing per-term local block connectivity.
2. **Local block Jacobians & normal-equation kernels (`build_sparse_gn_kernel_ir`, `build_sparse_cost_kernel_ir`)**: each dynamic residual term differentiates only with respect to its local gathered variable blocks (`jacrev_graph` or `jacfwd_graph`) and accumulates cost, gradient (`DirectStore`/`ScatterAdd`/`ScatterAddWindow`), and local upper-triangular $J_e^\top J_e$ entries inside a fused `BatchLoop` without materializing a dense global $N \times N$ matrix.
3. **1D upper-triangular CSC assembly (`CSCSparseAccum`)**: defined in `src/vectro/compiler/ir/kernel_ir.py` (`buf_name`, `scatter_map_buf`, `map_dim_map`, `block_nnz`, `dtype`, `node_ids`). Each edge scatters its local upper-triangular nonzeros directly into the flat CSC `H_data` array in $O(\text{nnz})$ using a precomputed `scatter_map_buf`. `KernelIR.gather_bounds()` validates every map entry against the 1D output buffer dimension before execution, raising `VectroBoundsError` on violation.

## 3. RCM Ordering & In-Module LLVM QDLDL Architecture

The sparse direct and iterative linear-solver paths avoid external C/C++ SuiteSparse dependencies by pairing SciPy symbolic preprocessing with in-module LLVM numeric kernels:

1. **Bandwidth ordering & symbolic cache (`analyze_sparse_pattern` in `_sparse_symbolic.py`)**: computes a fill-reducing vertex permutation via `scipy.sparse.csgraph.reverse_cuthill_mckee` on the block adjacency graph and maps local upper-triangular entries into per-term `scatter_maps`. `build_native_lm_sparse_runner` (`src/vectro/solvers/_native_lm_runner.py`) caches `SymbolicSparseFactor` instances per topology key (`ShapePolyCache(max_entries=16)`), re-running symbolic analysis only when graph topology changes.
2. **QDLDL symbolic factorization (`qdldl_symbolic` in `_sparse_symbolic.py`)**: computes elimination tree (`etree`), per-column nonzero counts (`Lnz`), and CSC factor pointers/indices (`Lp`, `Li`) once per sparsity pattern.
3. **In-module LLVM QDLDL & sparse PCG (`_sparse_ldl_emit.py`, `_solver_lm_pcg.py`, `_solver_lm.py`)**: `emit_lm_sparse_module` fuses the sparse Gauss-Newton oracle (`__oracle_sparse_gn`), cost oracle (`__oracle_sparse_c`), numeric $L D L^\top$ factorization & triangular solve (`emit_qdldl_factor_fn`, `emit_qdldl_solve_fn`), symmetric CSC SpMV + Jacobi-preconditioned CG (`emit_csc_sym_spmv_fn`, `emit_csc_sym_pcg_fn`), and the outer LM/GN loop inside a single LLVM module over 64-byte aligned workspace slices.
4. **Non-SPD pivot rejection**: during QDLDL factorization, any diagonal pivot $D_k \le \varepsilon$ (or non-finite value) aborts the trial step cleanly inside the LLVM module so damped Levenberg-Marquardt / Gauss-Newton increases damping $\lambda$ and retries without returning to Python.
5. **Fallback Python sparse solver**: `SparseLinearSolver` (`src/vectro/solvers/linear/sparse.py`) provides the SciPy `splu` + diagonal regularization path used when running in `compiled_oracle` / `python_fallback` mode (e.g., bounded least squares, `backend="interpreter"`, or residuals outside `discover_sparse_gn_structure`).

## 4. Solver Fusion Matrix (12 Exported Solvers)

All 12 concrete solvers exported from `src/vectro/solvers/__init__.py` call `run_native_if_available(...)`. `DefaultOracleCompiler` (`src/vectro/solvers/_compiler_bridge.py`, `_bridge_constrained.py`) attaches native fused runners to 11 primary solvers as follows:

| Solver | Module | Required Oracles | Default LLVM Path | Native Module Emitter |
| --- | --- | --- | --- | --- |
| `LBFGS` | `unconstrained/lbfgs.py` | `f`, `fg` | `native_fused` | `_solver_lbfgs.py` (`emit_lbfgs_module`, Strong Wolfe / Armijo, `has_bounds` supported) |
| `LBFGSB` | `unconstrained/lbfgsb.py` | `f`, `fg` | `native_fused` | `_solver_lbfgs.py` (`emit_lbfgs_module(..., has_bounds=True)`) |
| `BFGS` | `unconstrained/bfgs.py` | `f`, `fg` | `native_fused` | `_solver_bfgs.py` (`emit_bfgs_module`, Strong Wolfe / Armijo, `has_bounds` supported) |
| `BatchedBFGS` | `unconstrained/batched_bfgs.py` | `f`, `fg` | `native_fused` (1D `SymDim` batch, unconstrained, parallel `*_range`) | `_solver_bfgs.py` (`emit_batched_bfgs_module`) |
| `DenseNewton` | `unconstrained/newton.py` | `f`, `fg`, `hvp` (native compiles `fgh`) | `native_fused` (static decision vars, unconstrained) | `_solver_dense_newton.py` (`emit_dense_newton_module`, Cholesky + regularization) |
| `BatchedNewton` | `unconstrained/newton.py` | `f`, `fg`, `hvp` (native compiles batched `fgh`) | `native_fused` (1D `SymDim` batch, unconstrained, parallel `*_range`) | `_solver_batched_newton.py` (`emit_batched_newton_module`) |
| `NewtonCG` | `unconstrained/newton_cg.py` | `f`, `fg`, `hvp` | `native_fused` (unconstrained) | `_solver_newton_cg.py` (`emit_newton_cg_module`) |
| `TrustRegionNewtonCG` | `unconstrained/trust_region_newton.py` | `f`, `fg`, `hvp` | `native_fused` (unconstrained) | `_solver_tr_ncg.py` (`emit_trust_region_newton_cg_module`, Steihaug-Toint CG) |
| `GaussNewton` | `least_squares/gauss_newton.py` | `r`, `rj`, `gn` (or `r`, `jvp`, `vjp` for `cg`) | `native_fused` (unconstrained; sparse QDLDL/PCG or single-static-block dense) | `_solver_lm.py` (`emit_lm_sparse_module`, `solver_mode=1`) / `_solver_lm_pcg.py` (`emit_lm_dense_module`) |
| `LevenbergMarquardt` | `least_squares/lm.py` | `r`, `rj`, `gn` (or `r`, `jvp`, `vjp` for `cg`) | `native_fused` (unconstrained; sparse QDLDL/PCG or single-static-block dense) | `_solver_lm.py` (`emit_lm_sparse_module`, `solver_mode=0`) / `_solver_lm_pcg.py` (`emit_lm_dense_module`) |
| `AugmentedLagrangian` | `constrained/alm.py` | `f`, `fg`, `eq`, `ineq`, `alm_fg` (+ `alm_hvp` for `newton_cg`) | `native_fused` (`lbfgs`/`lbfgsb`, or unconstrained `newton_cg`) | `_solver_alm.py` (`emit_alm_module`, composing `_solver_lbfgs.py` or `_solver_newton_cg.py`) |
| `SQP` | `constrained/sqp.py` | `f`, `fg`, `eq`, `ineq` | `compiled_oracle` (`DefaultQPSubsolver`) | — |

### Automatic Fallback Rules

- **`custom_op` with `c_fwd_addr == 0`**: `has_python_custom_op(kir)` forces `InterpreterKernel` and disables `native_runner` (`python_callbacks > 0`).
- **`backend="interpreter"`**: skips LLVM emission and runs all oracles in the NumPy interpreter.
- **Unsupported solver options / custom callbacks**: bounds on solvers without native bound projection (`DenseNewton`, `BatchedNewton`, `BatchedBFGS`, `NewtonCG`, `TrustRegionNewtonCG`, `GaussNewton`, `LevenbergMarquardt`, `AugmentedLagrangian(inner_solver="newton_cg")`), `inner_solver="trust_region"` in `AugmentedLagrangian`, or user-supplied Python `grad_fun`/`jac_fun`/`linear_solver` fall back to `compiled_oracle` / `python_fallback`.
- **Structural eligibility**: `DenseNewton` requires static decision variables; `BatchedBFGS`/`BatchedNewton` require a single 1D `SymDim`-batched decision leaf with scalar inner objective; native `GaussNewton`/`LevenbergMarquardt` require either `discover_sparse_gn_structure` eligibility or a single static decision leaf with a single residual output; `AugmentedLagrangian` falls back to `compiled_oracle` when `build_alm_kernels_ir` returns `None` (e.g., multi-leaf dynamic constraints).
- **Symbolic dim mismatch**: `NewtonCG` / `TrustRegionNewtonCG` require `set(hvp_ir.sym_dims) <= set(fg_ir.sym_dims)`; `AugmentedLagrangian` requires `set(con_ir.sym_dims) <= set(alm_fg_ir.sym_dims)` (and `set(alm_hvp_ir.sym_dims) <= set(alm_fg_ir.sym_dims)` for `newton_cg`); sparse `GaussNewton` / `LevenbergMarquardt` require `set(sp_cost_ir.sym_dims) <= set(sp_gn_ir.sym_dims)`.
- **Zero-size / zero-batch (`x.size == 0`, `batch == 0`, or `fac.n == 0`)**: native runners short-circuit cleanly with `SolverStatus.CONVERGED` and `0` iterations.
