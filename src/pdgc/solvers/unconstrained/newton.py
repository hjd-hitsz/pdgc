from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..line_search.backtracking import armijo_backtracking, batched_armijo_backtracking
from ..line_search.wolfe import strong_wolfe_line_search
from ..linear.dense import DenseLinearSolver
from .batched_oracle import BatchedOracle
from .newton_cg import NewtonCG
from .oracle import (
    OracleCompiler,
    ScalarOracle,
    SolverPlan,
    build_solver_plan,
    extract_runtime_inputs,
    normalize_dynamic_axes,
    pack_bounds,
    run_native_if_available,
)
from .trust_region_newton import TrustRegionNewtonCG


class DenseNewton(Solver):
    def __init__(
        self,
        fun: Callable[..., Any],
        *,
        options: SolverOptions | None = None,
        max_iter: int | None = None,
        tol: float | None = None,
        gtol: float | None = None,
        xtol: float | None = None,
        ftol: float | None = None,
        backend: str | None = None,
        grad_fun: Callable[..., Any] | None = None,
        value_and_grad_fun: Callable[..., Any] | None = None,
        hess_fun: Callable[..., Any] | None = None,
        hvp_fun: Callable[..., Any] | None = None,
        line_search: str = "backtracking",
        c1: float = 1e-4,
        c2: float = 0.9,
        init_reg: float = 1e-8,
        bounds: tuple[Any, Any] | None = None,
        oracle_compiler: OracleCompiler | None = None,
        argnums: int | Sequence[int] = 0,
        dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None = None,
        static_argnums: Sequence[int] = (),
        static_argnames: Sequence[str] = (),
    ) -> None:
        super().__init__(
            fun,
            options=options,
            max_iter=max_iter,
            tol=tol,
            gtol=gtol,
            xtol=xtol,
            ftol=ftol,
            backend=backend,
            argnums=argnums,
            dynamic_axes=normalize_dynamic_axes(dynamic_axes),
            static_argnums=static_argnums,
            static_argnames=static_argnames,
        )
        if line_search not in ("wolfe", "backtracking"):
            raise ValueError(f"Unsupported line_search: {line_search!r}")
        self.grad_fun = grad_fun
        self.value_and_grad_fun = value_and_grad_fun
        self.hess_fun = hess_fun
        self.hvp_fun = hvp_fun
        self.line_search = line_search
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.init_reg = float(init_reg)
        self.bounds = bounds
        self.oracle_compiler = oracle_compiler
        self._linear_solver = DenseLinearSolver(mode="cholesky", init_reg=init_reg)

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = (
            self.oracle_compiler is None
            and self.grad_fun is None
            and self.value_and_grad_fun is None
            and self.hess_fun is None
            and self.hvp_fun is None
        )
        return build_solver_plan(
            solver_name="dense_newton",
            fun=self.fun,
            init_params=init_params,
            args=args,
            options=self.options,
            cache=self.cache,
            dynamic_axes=self.dynamic_axes,
            static_argnums=self.static_argnums,
            static_argnames=self.static_argnames,
            required_oracles=("f", "fg", "hvp"),
            oracle_compiler=self.oracle_compiler,
            has_bounds=self.bounds is not None,
            extra_key=(self.line_search,),
            use_default_compiler=use_default,
            solver_config={"init_reg": self.init_reg},
            compile_lock=self._compile_lock,
        )

    def run(self, init_params: Any, *args: Any) -> SolverResult:
        plan = self.compile(init_params, *args)
        x, extra_arrays, dim_values = extract_runtime_inputs(plan, init_params, args)
        bounds_flat = pack_bounds(self.bounds, plan.flat_layout, dim_values)
        native = run_native_if_available(
            plan, x, extra_arrays, dim_values, bounds_flat, self.options, self.cache.stats.compiles
        )
        if native is not None:
            return native

        oracle = ScalarOracle(
            plan,
            self.fun,
            args,
            extra_arrays,
            dim_values,
            argnums=self.argnums,
            grad_fun=self.grad_fun,
            value_and_grad_fun=self.value_and_grad_fun,
            hvp_fun=self.hvp_fun,
            hess_fun=self.hess_fun,
        )
        if bounds_flat is not None:
            x = np.minimum(np.maximum(x, bounds_flat[0]), bounds_flat[1])

        if x.size == 0:
            val = oracle.f(x)
            mode = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                plan.flat_layout.unpack(x, dim_values), val, 0.0, 0.0, 0, oracle.nfev,
                SolverStatus.CONVERGED, True, self.cache.stats.compiles,
                oracle.python_callbacks, oracle.ffi_calls, mode,
            )

        gtol = min(self.options.tol, self.options.gtol)
        f_val, grad = oracle.fg(x)
        status = SolverStatus.MAX_ITER
        iters = 0

        for k in range(self.options.max_iter):
            if bounds_flat is not None:
                pg = x - np.minimum(np.maximum(x - grad, bounds_flat[0]), bounds_flat[1])
                grad_norm = float(np.max(np.abs(pg)))
            else:
                grad_norm = float(np.max(np.abs(grad)))
            if grad_norm <= gtol:
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            hess = oracle.hess(x)
            lin = self._linear_solver.solve(hess, -grad)
            p = lin.solution if lin.converged else -grad
            if bounds_flat is not None:
                lb, ub = bounds_flat
                blocked = ((x <= lb) & (grad > 0.0)) | ((x >= ub) & (grad < 0.0))
                p = np.where(blocked, 0.0, p)
                if float(np.dot(grad, p)) >= 0.0:
                    p = np.minimum(np.maximum(x - grad, lb), ub) - x
                ls = armijo_backtracking(
                    oracle.f, x, f_val, grad, p, bounds=bounds_flat, c1=self.c1
                )
            else:
                if float(np.dot(grad, p)) >= 0.0:
                    p = -grad
                if self.line_search == "wolfe":
                    ls = strong_wolfe_line_search(
                        oracle.fg, x, f_val, grad, p, alpha_init=1.0, c1=self.c1, c2=self.c2
                    )
                    if not ls.success:
                        ls = armijo_backtracking(oracle.f, x, f_val, grad, p, c1=self.c1)
                else:
                    ls = armijo_backtracking(oracle.f, x, f_val, grad, p, c1=self.c1)

            if not ls.success:
                status = SolverStatus.LINE_SEARCH_FAILED
                break

            x_new, f_new = ls.x, ls.value
            g_new = ls.grad if ls.grad is not None else oracle.fg(x_new)[1]
            if not np.isfinite(f_new) or not np.all(np.isfinite(g_new)):
                status = SolverStatus.NUMERIC_ERROR
                break

            x_step = float(np.max(np.abs(x_new - x)))
            f_drop = abs(f_val - f_new)
            x, f_val, grad = x_new, f_new, g_new
            if x_step <= self.options.xtol and f_drop <= self.options.ftol * max(1.0, abs(f_val)):
                status = SolverStatus.CONVERGED
                break

        if bounds_flat is not None:
            pg = x - np.minimum(np.maximum(x - grad, bounds_flat[0]), bounds_flat[1])
            grad_norm = float(np.max(np.abs(pg)))
        else:
            grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= gtol:
            status = SolverStatus.CONVERGED
        mode = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            plan.flat_layout.unpack(x, dim_values), float(f_val), grad_norm, 0.0, iters,
            oracle.nfev, status, status == SolverStatus.CONVERGED, self.cache.stats.compiles,
            oracle.python_callbacks, oracle.ffi_calls, mode,
        )


class BatchedNewton(Solver):
    def __init__(
        self,
        fun: Callable[..., Any],
        *,
        options: SolverOptions | None = None,
        max_iter: int | None = None,
        tol: float | None = None,
        gtol: float | None = None,
        xtol: float | None = None,
        ftol: float | None = None,
        backend: str | None = None,
        grad_fun: Callable[..., Any] | None = None,
        hess_fun: Callable[..., Any] | None = None,
        c1: float = 1e-4,
        init_reg: float = 1e-8,
        bounds: tuple[Any, Any] | None = None,
        oracle_compiler: OracleCompiler | None = None,
        argnums: int | Sequence[int] = 0,
        dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None = None,
        static_argnums: Sequence[int] = (),
        static_argnames: Sequence[str] = (),
    ) -> None:
        super().__init__(
            fun,
            options=options,
            max_iter=max_iter,
            tol=tol,
            gtol=gtol,
            xtol=xtol,
            ftol=ftol,
            backend=backend,
            argnums=argnums,
            dynamic_axes=normalize_dynamic_axes(dynamic_axes),
            static_argnums=static_argnums,
            static_argnames=static_argnames,
        )
        self.grad_fun = grad_fun
        self.hess_fun = hess_fun
        self.c1 = float(c1)
        self.bounds = bounds
        self.oracle_compiler = oracle_compiler
        self.init_reg = float(init_reg)
        self._linear_solver = DenseLinearSolver(mode="cholesky", init_reg=init_reg)

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = (
            self.oracle_compiler is None and self.grad_fun is None and self.hess_fun is None
        )
        return build_solver_plan(
            solver_name="batched_newton",
            fun=self.fun,
            init_params=init_params,
            args=args,
            options=self.options,
            cache=self.cache,
            dynamic_axes=self.dynamic_axes,
            static_argnums=self.static_argnums,
            static_argnames=self.static_argnames,
            required_oracles=("f", "fg", "hvp"),
            oracle_compiler=self.oracle_compiler,
            has_bounds=self.bounds is not None,
            batch_axis_zero=True,
            use_default_compiler=use_default,
            solver_config={"init_reg": self.init_reg},
            compile_lock=self._compile_lock,
        )

    def run(self, init_params: Any, *args: Any) -> SolverResult:
        plan = self.compile(init_params, *args)
        x0_flat, extra_arrays, dim_values = extract_runtime_inputs(plan, init_params, args)
        bounds_flat = pack_bounds(self.bounds, plan.flat_layout, dim_values)
        native = run_native_if_available(
            plan,
            x0_flat,
            extra_arrays,
            dim_values,
            bounds_flat,
            self.options,
            self.cache.stats.compiles,
        )
        if native is not None:
            return native

        oracle = BatchedOracle(
            plan,
            self.fun,
            args,
            extra_arrays,
            dim_values,
            argnums=self.argnums,
            grad_fun=self.grad_fun,
            hess_fun=self.hess_fun,
        )
        if oracle.batch_size == 0 or oracle.local_dim == 0:
            mode = "python_fallback" if plan.bundle is None else "compiled_oracle"
            return SolverResult(
                plan.flat_layout.unpack(x0_flat, dim_values), 0.0, 0.0, 0.0, 0, 0,
                SolverStatus.CONVERGED, True, self.cache.stats.compiles, 0, 0, mode,
            )

        x = oracle.pack_batch(init_params)
        bounds_b = oracle.pack_bounds_batch(bounds_flat)
        if bounds_b is not None:
            x = np.minimum(np.maximum(x, bounds_b[0]), bounds_b[1])

        gtol = min(self.options.tol, self.options.gtol)
        f_vec, grad = oracle.fg_batch(x)
        status = SolverStatus.MAX_ITER
        iters = 0

        for k in range(self.options.max_iter):
            if bounds_b is not None:
                pg = x - np.minimum(np.maximum(x - grad, bounds_b[0]), bounds_b[1])
                g_norms = np.max(np.abs(pg), axis=1)
            else:
                g_norms = np.max(np.abs(grad), axis=1)
            active = g_norms > gtol
            if not np.any(active):
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            hess_b = oracle.hess_batch(x)
            p = self._linear_solver.solve_batched(hess_b, -grad).solution
            if bounds_b is not None:
                lb_b, ub_b = bounds_b
                blocked = ((x <= lb_b) & (grad > 0.0)) | ((x >= ub_b) & (grad < 0.0))
                p = np.where(blocked, 0.0, p)
            bad = active & (np.sum(grad * p, axis=1) >= 0.0)
            if np.any(bad):
                p[bad] = -grad[bad]

            _, x_new, f_new, _, accepted = batched_armijo_backtracking(
                oracle.f_batch, x, f_vec, grad, p, active, bounds=bounds_b, c1=self.c1
            )
            if not np.any(accepted):
                status = SolverStatus.LINE_SEARCH_FAILED
                break

            _, g_new = oracle.fg_batch(x_new)
            if not np.all(np.isfinite(f_new)) or not np.all(np.isfinite(g_new)):
                status = SolverStatus.NUMERIC_ERROR
                break

            x = np.where(accepted[:, None], x_new, x)
            f_vec = np.where(accepted, f_new, f_vec)
            grad = np.where(accepted[:, None], g_new, grad)

        if bounds_b is not None:
            pg = x - np.minimum(np.maximum(x - grad, bounds_b[0]), bounds_b[1])
            grad_norm = float(np.max(np.abs(pg)))
        else:
            grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= gtol:
            status = SolverStatus.CONVERGED
        mode = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            oracle.unpack_batch(x), float(np.sum(f_vec)), grad_norm, 0.0, iters,
            oracle.nfev, status, status == SolverStatus.CONVERGED, self.cache.stats.compiles,
            oracle.python_callbacks, oracle.ffi_calls, mode,
        )


__all__ = [
    "DenseNewton",
    "BatchedNewton",
    "NewtonCG",
    "TrustRegionNewtonCG",
]
