from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..line_search.trust_region import steihaug_toint_cg, update_trust_region_radius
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


class TrustRegionNewtonCG(Solver):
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
        hvp_fun: Callable[..., Any] | None = None,
        hess_fun: Callable[..., Any] | None = None,
        init_radius: float = 1.0,
        max_radius: float = 1e3,
        min_radius: float = 1e-12,
        eta: float = 1e-4,
        cg_max_iter: int | None = None,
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
        self.value_and_grad_fun = value_and_grad_fun
        self.hvp_fun = hvp_fun
        self.hess_fun = hess_fun
        self.init_radius = float(init_radius)
        self.max_radius = float(max_radius)
        self.min_radius = float(min_radius)
        self.eta = float(eta)
        self.cg_max_iter = cg_max_iter
        self.bounds = bounds
        self.oracle_compiler = oracle_compiler

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = (
            self.oracle_compiler is None
            and self.grad_fun is None
            and self.value_and_grad_fun is None
            and self.hvp_fun is None
            and self.hess_fun is None
        )
        return build_solver_plan(
            solver_name="trust_region_newton_cg",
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
            use_default_compiler=use_default,
            solver_config={
                "init_radius": self.init_radius,
                "max_radius": self.max_radius,
                "min_radius": self.min_radius,
                "eta": self.eta,
                "cg_max_iter": self.cg_max_iter,
            },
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
        radius = self.init_radius
        status = SolverStatus.MAX_ITER
        iters = 0

        for k in range(self.options.max_iter):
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
            iters = k + 1

            tr = steihaug_toint_cg(
                grad,
                lambda v: oracle.hvp(x, v),
                radius,
                max_iter=self.cg_max_iter,
            )
            p = tr.step
            if bounds_flat is not None:
                x_trial = np.minimum(np.maximum(x + p, bounds_flat[0]), bounds_flat[1])
                eff = x_trial - x
                hp = oracle.hvp(x, eff)
                pred_red = -float(np.dot(grad, eff) + 0.5 * np.dot(eff, hp))
            else:
                x_trial = x + p
                pred_red = tr.pred_reduction

            f_trial = oracle.f(x_trial)
            actual_red = f_val - f_trial
            _, radius, accept = update_trust_region_radius(
                radius,
                actual_red,
                pred_red,
                tr.hit_boundary,
                max_radius=self.max_radius,
                min_radius=self.min_radius,
                eta=self.eta,
            )
            if accept:
                x_step = float(np.max(np.abs(x_trial - x)))
                x = x_trial
                f_val, grad = oracle.fg(x)
                if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
                    status = SolverStatus.NUMERIC_ERROR
                    break
                if x_step <= self.options.xtol and abs(actual_red) <= self.options.ftol * max(
                    1.0, abs(f_val)
                ):
                    status = SolverStatus.CONVERGED
                    break
            elif radius <= self.min_radius:
                status = SolverStatus.LINE_SEARCH_FAILED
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


__all__ = ["TrustRegionNewtonCG"]
