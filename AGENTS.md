# Repository Guidelines

## Scope & Design Principles

`pdgc` (`PDGC`: Partially Dynamic Graph Compilation for Real-Time Robotic Computation and Optimization) is a standalone, general-purpose, Python-first JIT compiler and optimization solver library for robotics motion planning, optimal control, nonlinear least squares, and factor-graph optimization.

- **Python-First & Cross-Platform Open Source**: Runtime core depends ONLY on cross-platform PyPI packages: Python 3.10+, `numpy>=1.24`, `scipy>=1.11`, and `llvmlite>=0.42`. Never bind to machine-local system toolchains (`llvm-dev`, `gcc`/`clang`, `Eigen`, `SuiteSparse`, `pybind11`) or NumPy 2.0-only APIs (`np.lib.array_utils`, unguarded `np.matrix_transpose`, unguarded `np.astype`, internal `np.clip(..., min=, max=)`).
- **Partially Dynamic Graph Compilation & Structure-Aware JIT**: Compile NumPy programs with dynamic outer batch/horizon/topology dimensions (`SymDim`, including `B == 0`) and arbitrary static inner dimensions (unrolling small physical/local axes while adaptively splitting large static axes into SIMD `BatchLoop`s, MR×NR register-tiled LLVM microkernels, and zero-dependency `cython_blas`/`cython_lapack` LLJIT calls for large dense linear algebra). Cache compiled LLVM kernels by static inner shape and symbolic topology so changing dynamic dimensions never triggers recompilation. Fuse Oracle evaluation/differentiation and solver hot loops inside a single LLVM Module to eliminate per-iteration Python callback latency.
- **Strict Domain-Agnosticism in Core (`src/pdgc/`)**: Core typing, compiler, frontend, and generic solvers must NEVER hardcode robotics sub-domain abstractions (no Lie groups, URDFs, splines, catenaries, or task-specific models in core). Domain formulations belong strictly under `examples/` and `benchmarks/`.
- **Fail-Fast & NEP-18 Hygiene**: Never return `NotImplemented` from `__array_ufunc__` or `__array_function__` for unsupported operations; raise explicit `PDGCUnsupportedOpError`. Enforce strict `np.dtype` matching across `{float64, float32, int64, int32, bool_}` with zero silent float-to-int truncation.

## Layered Architecture (Strict Top-Down Unidirectional Dependencies)

Never flatten unrelated modules directly under `src/pdgc/`. Maintain the 5-layer hierarchy (`testing -> solvers -> frontend -> compiler -> typing`; root holds only `__init__.py`, `config.py`, and `exceptions.py`):

- `src/pdgc/typing/`: Layer 0 — `dtypes.py`, `shapes.py`, `pytree.py` (zero internal dependencies, `numpy>=1.24` safe).
- `src/pdgc/compiler/`: Layer 1 — partially dynamic graph compilation infrastructure:
  - `compiler/ir/`: Immutable typed `tensor_ir.py`, `kernel_ir.py` (including `CSCSparseAccum`), and single-source-of-truth `op_registry.py`.
  - `compiler/autodiff/`: Unified `vjp.py`, `jvp.py`, on-demand `transforms.py`, and `implicit.py`.
  - `compiler/passes/`: `pipeline.py`, `simplify.py`, `cse_dce.py`, `vmap_lift.py`, `_axis_plan.py`, `cluster.py`, `lower.py`, `sparse_pattern.py`, `_sparse_retract.py`, `_block_symbolic.py`, and `qp_structure.py`.
  - `compiler/runtime/`: `abi.py`, `cache.py`, `parallel.py`, `interpreter.py`, `llvm/` (`engine.py`, `_blas_symbols.py`, `_simd_emit.py`, `_disk_cache.py`, `_sparse_ldl_emit.py`, `_block_ldl_emit.py`, `_banded_ldl_emit.py`, `_chain_riccati_emit.py`, `_solver_lm_block.py`, `_solver_qp_*.py`, `_solver_sqp*.py`, `scalar_emit.py`, `kernel_emit.py`, `solver_emit.py`), and `cuda/` (zero-toolkit `nvptx64` GPU backend via `llvmlite` + `ctypes` `libcuda`: `driver.py`, `device_array.py`, `engine.py`, `math_emit.py`, `kernel_emit.py`, `kernel.py`, `solver_emit.py`).
- `src/pdgc/frontend/`: Layer 2 — NumPy auto-modeling frontend:
  - `graph_builder.py`, `ops/` (`elementwise.py`, `indexing.py`, `linalg.py`, `control_flow.py`, `scan.py`, `vmap.py`, `custom.py`, `custom_ad.py`, `qp_diff.py` for `qp_solve` / `qp_solve_sparse`), `tracer/` (`dim_inference.py`, `trace.py`), and `api.py`.
- `src/pdgc/solvers/`: Layer 3 — domain-agnostic optimization solver library:
  - `base.py`, `protocol.py`, `line_search/` (`backtracking.py`, `wolfe.py`, `trust_region.py`), `linear/` (`base.py`, `cg.py`, `dense.py`, `sparse.py`), `unconstrained/` (`lbfgs.py`, `bfgs.py`, `newton.py`, `newton_cg.py`, `trust_region_newton.py`, `batched_bfgs.py`), `least_squares/` (`gauss_newton.py`, `lm.py`), `constrained/` (`alm.py`, `sqp.py`, `qp.py`), and `qp/` (`types.py`, `solver.py`, `parametric.py`, `batched.py`).
- `src/pdgc/testing/`: Layer 4 — `gradcheck.py` and `parity.py`.
- `docs/architecture/`, `docs/zh-CN/`, `tests/`, `examples/`, `benchmarks/`: English architecture invariant specs, comprehensive 11-chapter Chinese implementation tutorials, modular tests mirroring package layers plus property fuzzing, robotics formulations, and statistical anti-DCE benchmarks.

## Build, Lint & Test

Use Python 3.10+ and `uv`:

- `uv sync --group dev`: Install core and development dependencies.
- `uv run ruff check src/ tests/`: Lint and import checks.
- `uv run basedpyright src/ tests/`: Static type checks.
- `uv run pytest -v`: Run full test suite (`-W error::RuntimeWarning` enforced via `pyproject.toml`).

## Coding Style & Git

- 4-space indentation, 100-char line limit, split files naturally by algorithmic responsibility (aim under 200–400 lines per module), top-level imports only, zero module-level constants, clean algorithmic flow, strict fail-fast, no fragmented trivial helpers, zero AI docstrings/comments.
- Use Conventional Commits with concise messages (`feat(...)`, `fix(...)`, `docs(...)`, `chore(...)`).
