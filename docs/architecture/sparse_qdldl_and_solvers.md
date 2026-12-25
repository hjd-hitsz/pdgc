# Sparse QDLDL, Structured QP & Native Solver Fusion (`v0.1.0`)

`PDGC` eliminates per-iteration Python/FFI overhead by fusing compiled oracle evaluation, automatic differentiation, linear algebra, and solver outer loops inside a single LLVM module whenever possible.

## 1. Single-Module Fusion & Honest `SolverResult` Telemetry

`SolverResult` (`src/pdgc/solvers/base.py`), `NativeSolveOutput` (`src/pdgc/solvers/protocol.py`), `QPResult`, and `BatchedQPResult` (`src/pdgc/solvers/qp/types.py`) expose explicit execution telemetry:

| Field | Semantics |
| --- | --- |
| `execution_mode` | `"native_fused"` (single LLVM module loop), `"compiled_oracle"` (Python solver loop calling compiled kernels), or `"python_fallback"` (Python `custom_op` / interpreter execution) |
| `ffi_calls` | Number of Python -> native solver/kernel FFI boundary crossings (`1` for single-threaded native fused runs; `0` on `B == 0`/empty short-circuit; `> 1` for parallel range chunks in batched solvers) |
| `python_callbacks` | Number of Python callbacks invoked during solving (`0` for native fused runs) |
| `compile_count` | Number of cache misses / compilations performed for this solver instance |

```mermaid
flowchart LR
    Req["OracleCompileRequest"] --> Bridge["DefaultOracleCompiler"]
    Bridge --> HasPy{"backend == 'llvm' and no Python custom_op?"}
    HasPy -- "No" --> Interp["InterpreterKernel / compiled_oracle fallback"]
    HasPy -- "Yes + native emitter" --> Fuse["emit_kernel_into_module(internal=True) + solver loop emitter"]
    Fuse --> Native["execution_mode = 'native_fused', ffi_calls = 1, python_callbacks = 0"]
    HasPy -- "Yes, oracle-only" --> Oracle["execution_mode = 'compiled_oracle'"]
```

## 2. Dynamic-Batch Block Sparsity & `CSCSparseAccum`

For factor-graph and trajectory-optimization problems with dynamic vertex count `V` and edge/factor count `E`:

1. **Sparsity discovery (`discover_sparse_gn_structure` in `src/pdgc/compiler/passes/sparse_pattern.py`)**: traces residual graphs with a single dynamic vertex-batched decision variable `V` (`x_shape = (V, d_x)`) and indirect accesses (`direct`, `GATHER`, `GATHER_WINDOW`) to produce a `SparseGNPlan` (`src/pdgc/compiler/passes/_sparse_symbolic.py`) describing per-term local block connectivity.
2. **Local block Jacobians & normal-equation kernels (`build_sparse_gn_kernel_ir`, `build_sparse_cost_kernel_ir`)**: each dynamic residual term differentiates only with respect to its local gathered variable blocks (`jacrev_graph` or `jacfwd_graph`) and accumulates cost, gradient (`DirectStore`/`ScatterAdd`/`ScatterAddWindow`), and local upper-triangular $J_e^\top J_e$ entries inside a fused `BatchLoop` without materializing a dense global $N \times N$ matrix.
3. **1D upper-triangular CSC assembly (`CSCSparseAccum`)**: defined in `src/pdgc/compiler/ir/kernel_ir.py` (`buf_name`, `scatter_map_buf`, `map_dim_map`, `block_nnz`, `dtype`, `node_ids`). Each edge scatters its local upper-triangular nonzeros directly into the flat CSC `H_data` array in $O(\text{nnz})$ using a precomputed `scatter_map_buf`. `KernelIR.gather_bounds()` validates every map entry against the 1D output buffer dimension before execution, raising `PDGCBoundsError` on violation.

## 3. SQD-QDLDL, Block-SQD-$LDL^\top$ & Zero-Symbolic Banded/Chain Elimination

The sparse direct and iterative linear-solver paths avoid external C/C++ SuiteSparse dependencies by pairing SciPy symbolic preprocessing (where needed) with in-module LLVM numeric kernels:

1. **Bandwidth ordering & symbolic cache (`analyze_sparse_pattern` in `_sparse_symbolic.py`, `analyze_block_sparse_pattern` in `_block_symbolic.py`)**: computes a fill-reducing vertex permutation via `scipy.sparse.csgraph.reverse_cuthill_mckee` on the block adjacency graph and maps local upper-triangular entries into per-term `scatter_maps`. `build_native_lm_sparse_runner` (`src/pdgc/solvers/_native_lm_runner.py`), `build_native_sqp_sparse_runner` (`src/pdgc/solvers/_native_sqp_runner.py`), and `_NativeQPRegistry` (`src/pdgc/solvers/qp/_qp_registry.py`) cache symbolic factors per topology key (`ShapePolyCache`), re-running symbolic analysis only when graph topology changes.
2. **Scalar QDLDL & SQD-QDLDL (`_sparse_ldl_emit.py`, `_sparse_symbolic.py`, `_solver_qp_sparse_sym.py`)**: `qdldl_symbolic` / `build_sparse_kkt_symbolic` compute elimination tree (`etree`), per-column nonzero counts (`Lnz`), and CSC factor pointers/indices (`Lp`, `Li`) once per sparsity pattern. Inside LLVM:
   - `emit_qdldl_factor_fn` performs SPD $L D L^\top$ factorization for damped Gauss-Newton / LM, aborting the trial step cleanly inside LLVM on any non-positive or non-finite pivot $D_k \le \varepsilon$ so $\lambda$ increases without returning to Python.
   - `emit_sqd_qdldl_factor_fn` extends QDLDL to **symmetric quasi-definite (SQD)** saddle-point KKT systems using per-column sign indicators (`col_signs`), per-column diagonal shifts (`diag_shift_p`), and pivot magnitude regularization (`eps_reg`).
   - `emit_qdldl_solve_fn` handles triangular forward/diagonal/back substitution; `emit_csc_sym_spmv_fn` and `emit_csc_sym_pcg_fn` (`_solver_lm_pcg.py`) provide symmetric CSC SpMV and Jacobi-preconditioned CG in the same module.
3. **JIT Block-SQD-$LDL^\top$ (`_block_ldl_emit.py`, `_block_sqd_factor_emit.py`)**: `emit_block_sqd_ldl_factor_fn`, `emit_block_sqd_ldl_solve_fn`, and `emit_block_sqd_ldl_module` factor block-CSC matrices of fixed block size `d` using dense signed $L D L^\top$ kernels (`_dense_ldlt_emit.py`) on diagonal blocks, paired with `BlockSymbolicFactor` from `compiler/passes/_block_symbolic.py`.
4. **Zero-Symbolic Banded Block-$LDL^\top$ (`_banded_ldl_emit.py`, re-exported via `_block_ldl_emit.py`)**: `emit_banded_block_ldl_factor_fn`, `emit_banded_block_ldl_solve_fn`, and `emit_banded_block_ldl_module` operate directly on `(V, b+1, d, d)` lower-band block tensors with zero symbolic preprocessing or elimination-tree traversal.
5. **Zero-Symbolic Generalized Riccati (`_chain_riccati_emit.py`, `_chain_riccati_bwd_emit.py`)**: `emit_chain_riccati_solve_fn` and `emit_chain_riccati_module` solve sequential stage-coupled KKT chains with horizon `T` (dynamic), state/control block sizes `(d_z, d_w)`, optional fixed initial state `fix_z0`, and primal/dual regularizations `(sigma, delta)` in $O(T(d_z + d_w)^3)$ without symbolic factorization.
6. **Fallback Python sparse solver**: `SparseLinearSolver` (`src/pdgc/solvers/linear/sparse.py`) provides the SciPy `splu` + diagonal regularization path used when running in `compiled_oracle` / `python_fallback` mode (e.g., bounded least squares, `backend="interpreter"`, or residuals outside `discover_sparse_gn_structure`).

## 4. Quadratic Programming Family (`src/pdgc/solvers/qp/`)

`PDGC` exports a dedicated, LLVM-fused QP family (`QP`, `ParametricQP`, `BatchedQP`, `QPOptions`, `QPProblem`, `QPWarmStart`, `QPResult`, `BatchedQPResult`, `QPStatus`, `ParametricQPPlan`) from both `pdgc.solvers` and top-level `pdgc`:

| Entry Point | Module | Execution Path & Capabilities |
| --- | --- | --- |
| `QP` | `qp/solver.py` | Matrix-mode dense/sparse `HS-SSN-ALM` (`QPOptions` defaults: `max_outer=50`, `max_inner=40`, `eps_abs=1e-8`, `eps_rel=1e-8`, `sigma_init=1e-6`, `rho_init=1.0`, `delta_init=1e-4`, `ruiz_iters=10`, `solve_mode="ssn"`, `linear_solver="auto"`, `backend="llvm"`). Includes Ruiz equilibration (`emit_ruiz_equilibrate_fn` / `emit_ruiz_equil_sparse_fn`), `QPWarmStart`, in-place `update(q=, l=, u=, lx=, ux=, P_data=, A_data=, P=, A=)`, sparse cached-factor `solve_mode="admm_polish"` (`emit_qp_admm_warmup_fn` in `_solver_qp_sparse_admm.py`), `retain_kkt=True` (populating `QPResult.kkt_cache`), and static structured equality solvers `solve_banded_eq`, `solve_block_sparse_eq`, `solve_chain_eq` (`_structured_eq.py`). |
| `ParametricQP` | `qp/parametric.py` | Declarative graph-compiled QP (`ParametricQPPlan`). Traces objective/constraints/bounds and dispatches via `discover_sparse_qp_structure` (`compiler/passes/qp_structure.py`, `normal_fold_max_dim=16`) into 4 `native_fused` LLVM emitters (`_solver_qp_fused*.py`): `dense_fused` (hoists constant `P`/`A` blocks via `p_is_const`/`a_is_const`), `banded_fused` (active normal-equation accumulation via `emit_banded_active_kkt` in `_solver_qp_fused_banded_ops.py` + zero-symbolic banded block-$LDL^\top$), `sparse_fused` (adaptive normal-vs-saddle partitioning into `local_terms` vs `saddle_terms` + `SQD-QDLDL` via `SparseFusedSymbolic`), and `chain_fused` (sequential pair `((Tp1, d_z), (T, d_w))` + zero-symbolic generalized Riccati). |
| `BatchedQP` | `qp/batched.py` | Dense `solve_mode="ssn"` solver over `B` independent `(n, m)` QPs with dynamic batch size (`emit_batched_qp_module` / `emit_batched_qp_entries` in `_solver_qp_dense.py` & `_solver_qp_batched.py`), executing GIL-free multi-threaded `*_range` chunks via `dispatch_range_chunks`. |

## 5. Zero-Refactorization Implicit KKT Differentiation

`implicit_vjp_graphs` (`src/pdgc/compiler/autodiff/implicit.py`) forms the adjoint optimality equations for implicit differentiation, and `QP.solve(..., retain_kkt=True)` preserves the forward active KKT factorization in `QPResult.kkt_cache` (`(L, dinv)` for dense or `(sym, lx_out, dinv_out)` for sparse). The differentiable frontend ops `pg.qp_solve` and `pg.qp_solve_sparse` (`src/pdgc/frontend/ops/qp_diff.py`) build on this retained factor so backward passes avoid re-factorizing the active KKT matrix, reusing triangular solves (e.g., via preconditioned GMRES).

## 6. Solver Fusion Matrix (12 Exported General/Nonlinear Solvers)

All 12 general/nonlinear solvers exported from `src/pdgc/solvers/__init__.py` call `run_native_if_available(...)`, and all **12** now support single-module `native_fused` execution (`ffi_calls = 1`, `python_callbacks = 0`) through `DefaultOracleCompiler` (`src/pdgc/solvers/_compiler_bridge.py`, `_bridge_constrained.py`):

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
| `SQP` | `constrained/sqp.py` | `f`, `fg`, `eq`, `ineq` (or `residual_fun`) | `native_fused` (dense static or sparse block-structured; inlined LLVM QP + in-LLVM elastic feasibility restoration) | `_solver_sqp.py` (`emit_sqp_dense_module` / `emit_sqp_sparse_module` in `_solver_sqp_dense.py`, `_solver_sqp_sparse.py`, `_solver_sqp_ops.py`, `_solver_sqp_ls.py`) |

### Automatic Fallback Rules

- **`custom_op` with `c_fwd_addr == 0`**: `has_python_custom_op(kir)` forces `InterpreterKernel` and disables `native_runner` (`python_callbacks > 0`).
- **`backend="interpreter"`**: skips LLVM emission and runs all oracles in the NumPy interpreter.
- **Unsupported solver options / custom callbacks**: bounds on solvers without native bound projection (`DenseNewton`, `BatchedNewton`, `BatchedBFGS`, `NewtonCG`, `TrustRegionNewtonCG`, `GaussNewton`, `LevenbergMarquardt`, `AugmentedLagrangian(inner_solver="newton_cg")`), `inner_solver="trust_region"` in `AugmentedLagrangian`, or user-supplied Python `grad_fun`/`value_and_grad_fun`/`jac_fun`/`eq_jac_fun`/`ineq_jac_fun`/`hess_fun`/`linear_solver`/`qp_subsolver`/`oracle_compiler` fall back to `compiled_oracle` / `python_fallback`. (For `SQP`, the fallback `DefaultQPSubsolver` in `constrained/qp.py` still calls the LLVM-fused `run_dense_qp` kernel.)
- **Structural eligibility**: `DenseNewton` requires static decision variables; `BatchedBFGS`/`BatchedNewton` require a single 1D `SymDim`-batched decision leaf with scalar inner objective; native `GaussNewton`/`LevenbergMarquardt` require either `discover_sparse_gn_structure` eligibility or a single static decision leaf with a single residual output; `AugmentedLagrangian` falls back to `compiled_oracle` when `build_alm_kernels_ir` returns `None` (e.g., multi-leaf dynamic constraints); `SQP` requires static decision variables (dense path) or a single dynamic vertex-batched decision array matching `discover_sparse_gn_structure` + `discover_sparse_sqp_constraints` (sparse path, via `residual_fun` or `extract_sparse_sos_residuals`).
- **Symbolic dim mismatch**: `NewtonCG` / `TrustRegionNewtonCG` require `set(hvp_ir.sym_dims) <= set(fg_ir.sym_dims)`; `AugmentedLagrangian` requires `set(con_ir.sym_dims) <= set(alm_fg_ir.sym_dims)` (and `set(alm_hvp_ir.sym_dims) <= set(alm_fg_ir.sym_dims)` for `newton_cg`); sparse `GaussNewton` / `LevenbergMarquardt` require `set(sp_cost_ir.sym_dims) <= set(sp_gn_ir.sym_dims)`; `SQP` requires all oracle/constraint symbolic dims to be covered by the known module `sym_dims` (plus `h_len_sym` and `a_len_sym` in the sparse path).
- **Zero-size / zero-batch (`x.size == 0`, `batch == 0`, or `fac.n == 0` / `topo.n == 0`)**: native runners short-circuit cleanly with `CONVERGED` and `0` iterations (`ffi_calls = 0`).
