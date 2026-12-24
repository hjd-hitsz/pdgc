# Repository Guidelines

## Scope & Design Principles

`vectro` is a standalone, general-purpose, lightweight Python-to-C++17 batched automatic differentiation and code-generation library for robotics motion planning, optimal control, and nonlinear optimization.

- **Strict Domain-Agnosticism in Core (`src/vectro/`)**: Core IR, AD passes, frontend tracer, and C++17 emitters must NEVER hardcode project-specific or sub-domain abstractions (no Lie groups, URDFs, splines, ALM/PHR, catenaries, or specific solvers in core). Optional domain helpers belong strictly under `src/vectro/contrib/`, `examples/`, or `benchmarks/`.
- **Minimal Dependencies**: Runtime core depends ONLY on Python 3.10+ and NumPy. Generated C++17 headers must have zero external dependencies (`<algorithm>`, `<cmath>`, `<cstddef>`, `<cstdint>`, `<cstring>` only); Eigen and `pybind11` adapters are strictly opt-in.
- **Fail-Fast & NEP-18 Hygiene**: Never return `NotImplemented` from `__array_ufunc__` or `__array_function__` for unsupported operations (prevents silent `dtype=object` fallbacks); raise explicit `VectroUnsupportedOpError`. Enforce strict dtype matching (no silent float-to-int truncation or mixed `F32`/`F64` without explicit `vt.cast`).
- **Compiler & Numerical Hygiene**: All generated C++17 code must compile cleanly for both `double` and `float` under `-std=c++17 -O3 -march=native -fno-math-errno -Wall -Wextra -Wconversion -Werror`. Never enable `-ffast-math`. Keep `B == 0` with `nullptr` strictly UB-free.

## Layout

- `src/vectro/`: Core library package (types, NEP-18 array tracer, decorators, two-level IR, VJP/JVP AD engine, compiler passes, C++17/Eigen/C-ABI/`pybind11`/CMake emitters, verification harness).
- `src/vectro/contrib/`: Optional domain recipes outside core (`lie`, `splines`, `integrators`, `losses`).
- `tests/`: Automated Python + compiled C++17 unit, finite-difference, and adversarial edge-case tests.
- `examples/` & `benchmarks/`: End-to-end robotics examples and anti-DCE benchmarks.
- `docs/`: Architecture & design specifications.

## Build, Lint & Test

Use Python 3.10+ and `uv`:

- `uv sync --group dev`: Install development dependencies.
- `uv run ruff check src/ tests/`: Lint and import checks.
- `uv run basedpyright src/ tests/`: Static type checks.
- `uv run pytest`: Run test suite (`-W error::RuntimeWarning` enforced via `pyproject.toml`).

## Coding Style & Git

- 4-space indentation, 100-char line limit, clean algorithmic flow, fail-fast without defensive bloat, no fragmented trivial helpers, no redundant AI docstrings/comments.
- Use Conventional Commits with concise messages (`feat(...)`, `fix(...)`, `docs(...)`, `chore(...)`).
