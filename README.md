# vectro

**Vectorized Trajectory Optimization via Dynamic-Batch Automatic Differentiation and Zero-Dependency C++17 Code Generation**

`vectro` is a lightweight, pure-Python/NumPy batched automatic differentiation and C++17 code-generation library built for robotics motion planning, optimal control, nonlinear least squares, and factor-graph optimization.

Write your math **once** in idiomatic NumPy inside Python decorators (`@vt.jit`, `@vt.value_and_grad`, `@vt.value_and_jacrev`, `@vt.custom_op`) — debug eagerly in Python, JIT-compile to native C++17 in ~0.17 s for SciPy prototyping, or export standalone zero-dependency templated C++17 headers (with optional zero-copy Eigen adapters, CMake targets, and `pybind11` bindings) for sub-millisecond production solvers (`LBFGSpp`, `HPIPM`, `Fatrop`, `OSQP`, `Clarabel`, `IPOPT`, `Ceres`).

## Why vectro?

- **100% Native NumPy Authoring**: Write `np.cos`, `np.sqrt`, `np.stack`, `np.sum`, `np.linalg.norm`, `@`, `poses[edge_i]`, and `cp[span_base[:, None] + np.arange(4)]` directly — no CasADi-style symbolic boilerplate or dual NumPy/symbolic implementations.
- **Dynamic Batch Axes, Zero Recompilation**: Leading batch dimensions (`B`, `(P, T)`) are runtime `int64_t` arguments. Compile once; call with `B = 0, 16, 128, 4096` without static-shape recompiles or `.map(n)` caches.
- **Fused Stencil Gather / Compute / Scatter-Add**: Single-loop register-resident forward + backward / Gauss-Newton execution with zero intermediate `(B, width, D)` buffers.
- **Complete Composable AD**: `forward`, `vjp`, `jvp`, `value_and_grad`, batched local `jacrev` & `jacfwd`, matrix-free `hvp`, small local `hessian`, and fused `gauss_newton` — all built on two core AD engines (`vjp` + `jvp`).
- **Branch-Safe & Implicit-Ready**: Pure-SSA short-circuiting `vt.cond` (zero `0.0 * NaN` leakage) and `@vt.custom_op` (`@op.vjp` + `@op.jvp`) for implicit root-finders, contact mechanics, or external C++ libraries.
- **Zero-Dependency C++17 Output**: Standalone `template <typename Scalar = double>` `.hpp` headers (`<algorithm>`, `<cmath>`, `<cstddef>`, `<cstdint>` only) with compile-time structural sparsity metadata, optional zero-copy Eigen adapters, and strict `-Wall -Wextra -Wconversion -Werror` hygiene.

## Quickstart Preview

```python
import numpy as np
import vectro as vt
from vectro import F64, I32


def bicycle_rhs(x, u, wheelbase):
    px, py, th, v = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    accel, steer = u[..., 0], u[..., 1]
    return np.stack([v * np.cos(th), v * np.sin(th), (v / wheelbase) * np.tan(steer), accel], axis=-1)


# 1) Zero-annotation lazy JIT: infers dynamic batch B on first call, reuses .so for any B
@vt.value_and_jacrev(argnums=(0, 1, 2, 3))
def rk4_defect(x_k, x_next, u_k, dt, wheelbase):
    k1 = bicycle_rhs(x_k, u_k, wheelbase)
    k2 = bicycle_rhs(x_k + 0.5 * dt[..., None] * k1, u_k, wheelbase)
    k3 = bicycle_rhs(x_k + 0.5 * dt[..., None] * k2, u_k, wheelbase)
    k4 = bicycle_rhs(x_k + dt[..., None] * k3, u_k, wheelbase)
    return x_next - (x_k + (dt[..., None] / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))


# 2) PEP 484 shape annotations for multi-table stencils & headless AOT C++17 export
@vt.jit
def rk4_bicycle_lin(X: F64["N, 4"], U: F64["T, 2"], dt: F64["T"], k_idx: I32["T"], wheelbase: float):
    pair = X[k_idx[:, None] + np.arange(2)]
    r, (J_xk, J_xnext, J_uk, J_dt) = rk4_defect(pair[..., 0, :], pair[..., 1, :], U, dt, wheelbase)
    return r, J_xk, J_xnext, J_uk, J_dt


# Debug in unmodified Python/NumPy, verify against central FD, or export zero-dep C++17:
# rk4_bicycle_lin.py_func(...)
# rk4_bicycle_lin.verify(...)
# rk4_bicycle_lin.export("generated/rk4_bicycle", namespace="ocp_kernels", eigen=True, cmake=True)
```

## Installation (Development)

```bash
uv sync --group dev
uv run pytest
```

## Roadmap

- **M0**: Core types, PEP 484 shape annotations, NEP-18 NumPy tracer (`__array_ufunc__` / `__array_function__`), small static linear algebra, IR dataclasses, and reference `eval_numpy`.
- **M1**: Unified `vjp`/`jvp` AD engine, composable transforms (`value_and_grad`, `jacrev`/`jacfwd`, `hvp`, `hessian`), Kahn convex loop clustering, `Cond` fusion, scoped CSE, and slot-precise DCE.
- **M2**: Templated C++17 header emitter, 64B-aligned workspace ABI, atomic SHA-256 C-ABI JIT, and `verify()`.
- **M3**: Opt-in zero-copy Eigen adapters, strict `pybind11` + `.pyi` bindings, CMake export, and `vectro-gen` CLI.
- **M4**: `vectro.contrib` (`lie`, `splines`, `integrators`, `losses`) and reproducible robotics benchmarks.
- **M5**: Adversarial numerical hardening, GCC/Clang CI matrix, and PyPI release.

## License

MIT License — see [LICENSE](LICENSE).
