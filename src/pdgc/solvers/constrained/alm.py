from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..unconstrained.lbfgs import LBFGS, LBFGSB
from ..unconstrained.newton_cg import NewtonCG
from ..unconstrained.oracle import (
    OracleCompiler,
    SolverPlan,
    build_solver_plan,
    extract_runtime_inputs,
    normalize_dynamic_axes,
    pack_bounds,
    run_native_if_available,
)
from ..unconstrained.trust_region_newton import TrustRegionNewtonCG
from .constraint_oracle import ConstraintOracle


class AugmentedLagrangian(Solver):
    def __init__(
        self,
        fun: Callable[..., Any],
        *,
        eq_fun: Callable[..., Any] | None = None,
        ineq_fun: Callable[..., Any] | None = None,
        bounds: tuple[Any, Any] | None = None,
        options: SolverOptions | None = None,
        max_iter: int | None = None,
        tol: float | None = None,
        gtol: float | None = None,
        xtol: float | None = None,
        ftol: float | None = None,
        backend: str | None = None,
        grad_fun: Callable[..., Any] | None = None,
        value_and_grad_fun: Callable[..., Any] | None = None,
        eq_jac_fun: Callable[..., Any] | None = None,
        ineq_jac_fun: Callable[..., Any] | None = None,
        inner_solver: str = "lbfgs",
        inner_max_iter: int = 100,
        init_rho: float = 1.0,
        rho_scale: float = 5.0,
        max_rho: float = 1e8,
        violation_ratio: float = 0.5,
        constraint_tol: float | None = None,
        lam_bound: float = 1e10,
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
        if inner_solver not in ("lbfgs", "lbfgsb", "newton_cg", "trust_region"):
            raise ValueError(f"Unsupported inner_solver: {inner_solver!r}")
        self.eq_fun = eq_fun
        self.ineq_fun = ineq_fun
        self.bounds = bounds
        self.grad_fun = grad_fun
        self.value_and_grad_fun = value_and_grad_fun
        self.eq_jac_fun = eq_jac_fun
        self.ineq_jac_fun = ineq_jac_fun
        self.inner_solver = inner_solver
        self.inner_max_iter = int(inner_max_iter)
        self.init_rho = float(init_rho)
        self.rho_scale = float(rho_scale)
        self.max_rho = float(max_rho)
        self.violation_ratio = float(violation_ratio)
        self.constraint_tol = constraint_tol
        self.lam_bound = float(lam_bound)
        self.oracle_compiler = oracle_compiler

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = (
            self.oracle_compiler is None
            and self.grad_fun is None
            and self.value_and_grad_fun is None
            and self.eq_jac_fun is None
            and self.ineq_jac_fun is None
        )
        return build_solver_plan(
            solver_name="augmented_lagrangian",
            fun=self.fun,
            init_params=init_params,
            args=args,
            options=self.options,
            cache=self.cache,
            dynamic_axes=self.dynamic_axes,
            static_argnums=self.static_argnums,
            static_argnames=self.static_argnames,
            required_oracles=("f", "fg", "eq", "ineq", "alm_fg"),
            oracle_compiler=self.oracle_compiler,
            has_bounds=self.bounds is not None,
            eq_fun=self.eq_fun,
            ineq_fun=self.ineq_fun,
            extra_key=(self.inner_solver,),
            use_default_compiler=use_default,
            solver_config={
                "inner_solver": self.inner_solver,
                "inner_max_iter": self.inner_max_iter,
                "init_rho": self.init_rho,
                "rho_scale": self.rho_scale,
                "max_rho": self.max_rho,
                "constraint_tol": self.constraint_tol,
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

        oracle = ConstraintOracle(
            plan,
            self.fun,
            args,
            extra_arrays,
            dim_values,
            argnums=self.argnums,
            grad_fun=self.grad_fun,
            value_and_grad_fun=self.value_and_grad_fun,
            eq_fun=self.eq_fun,
            ineq_fun=self.ineq_fun,
            eq_jac_fun=self.eq_jac_fun,
            ineq_jac_fun=self.ineq_jac_fun,
        )
        if bounds_flat is not None:
            x = np.minimum(np.maximum(x, bounds_flat[0]), bounds_flat[1])

        dt = plan.flat_layout.dtype
        gtol = min(self.options.tol, self.options.gtol)
        ctol = float(self.options.tol if self.constraint_tol is None else self.constraint_tol)

        h_init = oracle.eq(x)
        c_init = oracle.ineq(x)
        m_eq = h_init.size
        m_ineq = c_init.size
        lam_eq = np.zeros(m_eq, dtype=dt)
        lam_ineq = np.zeros(m_ineq, dtype=dt)
        rho = self.init_rho

        if x.size == 0:
            f_val = oracle.f(x)
            eq_v = float(np.max(np.abs(h_init))) if m_eq > 0 else 0.0
            in_v = float(np.max(np.maximum(c_init, 0.0))) if m_ineq > 0 else 0.0
            viol = max(eq_v, in_v)
            conv = viol <= ctol
            em = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                params=plan.flat_layout.unpack(x, dim_values),
                value=float(f_val),
                grad_norm=0.0,
                constraint_violation=viol,
                num_iters=0,
                num_fev=oracle.nfev,
                status=SolverStatus.CONVERGED if conv else SolverStatus.INFEASIBLE,
                converged=conv,
                compile_count=self.cache.stats.compiles,
                python_callbacks=oracle.python_callbacks,
                ffi_calls=oracle.ffi_calls,
                execution_mode=em,
            )

        inner_kind = (
            "lbfgsb"
            if (self.inner_solver == "lbfgs" and bounds_flat is not None)
            else self.inner_solver
        )
        prev_scaled_viol = float("inf")
        inner_tol = max(gtol, min(1e-2, gtol * 1e3))
        status = SolverStatus.MAX_ITER
        iters = 0
        grad_norm = float("inf")
        constraint_viol = float("inf")

        for k in range(self.options.max_iter):
            iters = k + 1
            cur_lam_eq = lam_eq.copy()
            cur_lam_ineq = lam_ineq.copy()
            cur_rho = rho

            def sub_f(
                x_v: np.ndarray,
                le: np.ndarray = cur_lam_eq,
                li: np.ndarray = cur_lam_ineq,
                r_val: float = cur_rho,
            ) -> float:
                v = oracle.f(x_v)
                if le.size > 0:
                    hv = oracle.eq(x_v)
                    v += float(np.dot(le, hv)) + 0.5 * r_val * float(np.dot(hv, hv))
                if li.size > 0:
                    cv = oracle.ineq(x_v)
                    sh = np.maximum(0.0, li + r_val * cv)
                    v += (0.5 / r_val) * float(np.dot(sh, sh) - np.dot(li, li))
                return v

            def sub_fg(
                x_v: np.ndarray,
                le: np.ndarray = cur_lam_eq,
                li: np.ndarray = cur_lam_ineq,
                r_val: float = cur_rho,
            ) -> tuple[float, np.ndarray]:
                return oracle.alm_fg(x_v, le, li, r_val)

            if m_eq == 0 and m_ineq == 0:
                sub_tol = gtol
            else:
                sub_tol = max(gtol, inner_tol)

            inner_opts = SolverOptions(
                max_iter=self.inner_max_iter,
                tol=sub_tol,
                gtol=sub_tol,
                xtol=self.options.xtol,
                ftol=self.options.ftol,
                backend="python",
            )
            if inner_kind == "lbfgs":
                sub_solver: Solver = LBFGS(sub_f, value_and_grad_fun=sub_fg, options=inner_opts)
            elif inner_kind == "lbfgsb":
                sub_solver = LBFGSB(
                    sub_f, value_and_grad_fun=sub_fg, bounds=bounds_flat, options=inner_opts
                )
            elif inner_kind == "newton_cg":
                sub_solver = NewtonCG(
                    sub_f, value_and_grad_fun=sub_fg, bounds=bounds_flat, options=inner_opts
                )
            else:
                sub_solver = TrustRegionNewtonCG(
                    sub_f, value_and_grad_fun=sub_fg, bounds=bounds_flat, options=inner_opts
                )

            sub_res = sub_solver.run(x)
            x = np.asarray(sub_res.params, dtype=dt).reshape(-1)
            if bounds_flat is not None:
                x = np.minimum(np.maximum(x, bounds_flat[0]), bounds_flat[1])

            if m_eq == 0 and m_ineq == 0:
                grad_norm = sub_res.grad_norm
                constraint_viol = 0.0
                status = sub_res.status
                break

            h_val = oracle.eq(x) if m_eq > 0 else np.empty(0, dtype=dt)
            c_val = oracle.ineq(x) if m_ineq > 0 else np.empty(0, dtype=dt)
            eq_viol = float(np.max(np.abs(h_val))) if m_eq > 0 else 0.0
            ineq_viol = float(np.max(np.maximum(c_val, 0.0))) if m_ineq > 0 else 0.0
            constraint_viol = max(eq_viol, ineq_viol)
            comp_scaled = (
                float(np.max(np.abs(np.maximum(c_val, -lam_ineq / rho)))) if m_ineq > 0 else 0.0
            )
            scaled_viol = max(eq_viol, comp_scaled)

            if m_eq > 0:
                lam_eq = np.minimum(
                    np.maximum(lam_eq + rho * h_val, -self.lam_bound), self.lam_bound
                )
            if m_ineq > 0:
                lam_ineq = np.minimum(np.maximum(lam_ineq + rho * c_val, 0.0), self.lam_bound)

            _, lag_grad = oracle.alm_fg(x, lam_eq, lam_ineq, rho)
            if bounds_flat is not None:
                grad_norm = float(
                    np.max(
                        np.abs(
                            x
                            - np.minimum(np.maximum(x - lag_grad, bounds_flat[0]), bounds_flat[1])
                        )
                    )
                )
            else:
                grad_norm = float(np.max(np.abs(lag_grad)))

            comp_err = float(np.max(np.abs(lam_ineq * c_val))) if m_ineq > 0 else 0.0
            if (
                constraint_viol <= ctol
                and grad_norm <= gtol
                and comp_err <= max(ctol, gtol) * 10.0
            ):
                status = SolverStatus.CONVERGED
                break

            if (
                k > 0
                and scaled_viol > ctol
                and scaled_viol > self.violation_ratio * prev_scaled_viol
            ):
                rho = min(rho * self.rho_scale, self.max_rho)
            prev_scaled_viol = scaled_viol
            inner_tol = max(gtol, inner_tol * 0.25)

        f_val = oracle.f(x)
        em = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            params=plan.flat_layout.unpack(x, dim_values),
            value=float(f_val),
            grad_norm=float(grad_norm),
            constraint_violation=float(constraint_viol),
            num_iters=iters,
            num_fev=oracle.nfev,
            status=status,
            converged=status == SolverStatus.CONVERGED,
            compile_count=self.cache.stats.compiles,
            python_callbacks=oracle.python_callbacks,
            ffi_calls=oracle.ffi_calls,
            execution_mode=em,
        )


__all__ = ["AugmentedLagrangian"]
