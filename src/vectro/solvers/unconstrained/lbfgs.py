from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..line_search.backtracking import armijo_backtracking
from ..line_search.wolfe import strong_wolfe_line_search
from .lbfgsb import LBFGSB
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


class LBFGS(Solver):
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
        history_size: int = 10,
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
        if history_size < 1:
            raise ValueError("history_size must be >= 1")
        if line_search not in ("wolfe", "backtracking"):
            raise ValueError(f"Unsupported line_search: {line_search!r}")
        self.grad_fun = grad_fun
        self.value_and_grad_fun = value_and_grad_fun
        self.history_size = int(history_size)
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
            solver_name="lbfgs",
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
            extra_key=(self.history_size, self.line_search),
            use_default_compiler=use_default,
            solver_config={"history_size": self.history_size, "line_search": self.line_search},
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

        if bounds_flat is not None:
            delegate = LBFGSB(
                self.fun,
                bounds=self.bounds,
                options=self.options,
                grad_fun=self.grad_fun,
                value_and_grad_fun=self.value_and_grad_fun,
                history_size=self.history_size,
                c1=self.c1,
                c2=self.c2,
                oracle_compiler=self.oracle_compiler,
                argnums=self.argnums,
                dynamic_axes=self.dynamic_axes,
                static_argnums=self.static_argnums,
                static_argnames=self.static_argnames,
            )
            res = delegate.run(init_params, *args)
            return SolverResult(
                params=res.params,
                value=res.value,
                grad_norm=res.grad_norm,
                constraint_violation=res.constraint_violation,
                num_iters=res.num_iters,
                num_fev=res.num_fev,
                status=res.status,
                converged=res.converged,
                compile_count=self.cache.stats.compiles,
                python_callbacks=res.python_callbacks,
                ffi_calls=res.ffi_calls,
                execution_mode=res.execution_mode,
            )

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
        if x.size == 0:
            val = oracle.f(x)
            exec_mode = (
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
                execution_mode=exec_mode,
            )

        gtol = min(self.options.tol, self.options.gtol)
        f_val, grad = oracle.fg(x)
        if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
            exec_mode = (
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
                execution_mode=exec_mode,
            )

        s_hist: deque[np.ndarray] = deque(maxlen=self.history_size)
        y_hist: deque[np.ndarray] = deque(maxlen=self.history_size)
        rho_hist: deque[float] = deque(maxlen=self.history_size)
        status = SolverStatus.MAX_ITER
        iters = 0

        for k in range(self.options.max_iter):
            if float(np.max(np.abs(grad))) <= gtol:
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            q = grad.copy()
            m = len(s_hist)
            alphas = [0.0] * m
            for i in range(m - 1, -1, -1):
                a_i = rho_hist[i] * float(np.dot(s_hist[i], q))
                alphas[i] = a_i
                q = q - a_i * y_hist[i]
            if m > 0:
                yy = float(np.dot(y_hist[-1], y_hist[-1]))
                sy = float(np.dot(s_hist[-1], y_hist[-1]))
                r = (sy / yy) * q if yy > 0.0 else q
            else:
                r = q
            for i in range(m):
                beta = rho_hist[i] * float(np.dot(y_hist[i], r))
                r = r + s_hist[i] * (alphas[i] - beta)
            p = -r
            if float(np.dot(grad, p)) >= 0.0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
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
                if len(s_hist) > 0:
                    s_hist.clear()
                    y_hist.clear()
                    rho_hist.clear()
                    ls = armijo_backtracking(oracle.f, x, f_val, grad, -grad, c1=self.c1)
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
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                rho_hist.append(1.0 / sy)

            f_drop = abs(f_val - f_new)
            x_step = float(np.max(np.abs(s_vec)))
            x = x_new
            f_val = f_new
            grad = g_new

            if float(np.max(np.abs(grad))) <= gtol:
                status = SolverStatus.CONVERGED
                break
            if x_step <= self.options.xtol and f_drop <= self.options.ftol * max(1.0, abs(f_val)):
                status = SolverStatus.CONVERGED
                break

        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= gtol:
            status = SolverStatus.CONVERGED
        exec_mode = (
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
            execution_mode=exec_mode,
        )


__all__ = ["LBFGS", "LBFGSB"]
