from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..line_search.backtracking import armijo_backtracking
from ..line_search.wolfe import strong_wolfe_line_search
from .batched_bfgs import BatchedBFGS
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


class BFGS(Solver):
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
        line_search: str = "wolfe",
        c1: float = 1e-4,
        c2: float = 0.9,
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
        self.line_search = line_search
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.bounds = bounds
        self.oracle_compiler = oracle_compiler

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = (
            self.oracle_compiler is None
            and self.grad_fun is None
            and self.value_and_grad_fun is None
        )
        return build_solver_plan(
            solver_name="bfgs",
            fun=self.fun,
            init_params=init_params,
            args=args,
            options=self.options,
            cache=self.cache,
            dynamic_axes=self.dynamic_axes,
            static_argnums=self.static_argnums,
            static_argnames=self.static_argnames,
            required_oracles=("f", "fg"),
            oracle_compiler=self.oracle_compiler,
            has_bounds=self.bounds is not None,
            extra_key=(self.line_search,),
            use_default_compiler=use_default,
            solver_config={"line_search": self.line_search},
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
        )
        if bounds_flat is not None:
            x = np.minimum(np.maximum(x, bounds_flat[0]), bounds_flat[1])

        n = x.size
        if n == 0:
            val = oracle.f(x)
            mode = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                params=plan.flat_layout.unpack(x, dim_values),
                value=val,
                grad_norm=0.0,
                constraint_violation=0.0,
                num_iters=0,
                num_fev=oracle.nfev,
                status=SolverStatus.CONVERGED,
                converged=True,
                compile_count=self.cache.stats.compiles,
                python_callbacks=oracle.python_callbacks,
                ffi_calls=oracle.ffi_calls,
                execution_mode=mode,
            )

        gtol = min(self.options.tol, self.options.gtol)
        f_val, grad = oracle.fg(x)
        if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
            mode = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                params=plan.flat_layout.unpack(x, dim_values),
                value=f_val,
                grad_norm=float("inf"),
                constraint_violation=0.0,
                num_iters=0,
                num_fev=oracle.nfev,
                status=SolverStatus.NUMERIC_ERROR,
                converged=False,
                compile_count=self.cache.stats.compiles,
                python_callbacks=oracle.python_callbacks,
                ffi_calls=oracle.ffi_calls,
                execution_mode=mode,
            )

        h_inv = np.eye(n, dtype=x.dtype)
        first_update = True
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

            p = -(h_inv @ grad)
            if bounds_flat is not None:
                lb, ub = bounds_flat
                blocked = ((x <= lb) & (grad > 0.0)) | ((x >= ub) & (grad < 0.0))
                p = np.where(blocked, 0.0, p)
                if float(np.dot(grad, p)) >= 0.0:
                    h_inv = np.eye(n, dtype=x.dtype)
                    p = np.minimum(np.maximum(x - grad, lb), ub) - x
                ls = armijo_backtracking(
                    oracle.f, x, f_val, grad, p, bounds=bounds_flat, c1=self.c1
                )
            else:
                if float(np.dot(grad, p)) >= 0.0:
                    h_inv = np.eye(n, dtype=x.dtype)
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
                h_inv = np.eye(n, dtype=x.dtype)
                ls = armijo_backtracking(
                    oracle.f, x, f_val, grad, -grad, bounds=bounds_flat, c1=self.c1
                )
                if not ls.success:
                    status = SolverStatus.LINE_SEARCH_FAILED
                    break

            x_new = ls.x
            f_new = ls.value
            g_new = ls.grad if ls.grad is not None else oracle.fg(x_new)[1]
            if not np.isfinite(f_new) or not np.all(np.isfinite(g_new)):
                status = SolverStatus.NUMERIC_ERROR
                break

            s_vec = x_new - x
            y_vec = g_new - grad
            sy = float(np.dot(s_vec, y_vec))
            s_norm = float(np.linalg.norm(s_vec))
            y_norm = float(np.linalg.norm(y_vec))
            if sy > 1e-12 * s_norm * y_norm:
                if first_update:
                    yy = float(np.dot(y_vec, y_vec))
                    if yy > 0.0:
                        h_inv = (sy / yy) * np.eye(n, dtype=x.dtype)
                    first_update = False
                rho = 1.0 / sy
                v = h_inv @ y_vec
                yv = float(np.dot(y_vec, v))
                h_inv = (
                    h_inv
                    + rho * (1.0 + rho * yv) * np.outer(s_vec, s_vec)
                    - rho * (np.outer(s_vec, v) + np.outer(v, s_vec))
                )

            f_drop = abs(f_val - f_new)
            x_step = float(np.max(np.abs(s_vec)))
            x = x_new
            f_val = f_new
            grad = g_new

            if bounds_flat is not None:
                grad_norm = float(
                    np.max(
                        np.abs(
                            x - np.minimum(np.maximum(x - grad, bounds_flat[0]), bounds_flat[1])
                        )
                    )
                )
            else:
                grad_norm = float(np.max(np.abs(grad)))
            if grad_norm <= gtol:
                status = SolverStatus.CONVERGED
                break
            if x_step <= self.options.xtol and f_drop <= self.options.ftol * max(1.0, abs(f_val)):
                status = SolverStatus.CONVERGED
                break

        if bounds_flat is not None:
            grad_norm = float(
                np.max(
                    np.abs(x - np.minimum(np.maximum(x - grad, bounds_flat[0]), bounds_flat[1]))
                )
            )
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
            params=plan.flat_layout.unpack(x, dim_values),
            value=float(f_val),
            grad_norm=grad_norm,
            constraint_violation=0.0,
            num_iters=iters,
            num_fev=oracle.nfev,
            status=status,
            converged=status == SolverStatus.CONVERGED,
            compile_count=self.cache.stats.compiles,
            python_callbacks=oracle.python_callbacks,
            ffi_calls=oracle.ffi_calls,
            execution_mode=mode,
        )


__all__ = ["BFGS", "BatchedBFGS"]
