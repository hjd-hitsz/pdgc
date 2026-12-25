from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Any

import numpy as np

from ...typing.pytree import tree_flatten
from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..unconstrained.oracle import (
    OracleCompiler,
    SolverPlan,
    build_solver_plan,
    extract_runtime_inputs,
    normalize_dynamic_axes,
    pack_bounds,
    run_native_if_available,
)
from .constraint_oracle import ConstraintOracle
from .qp import DefaultQPSubsolver, QPResult, QPSubproblem, QPSubsolver


class SQP(Solver):
    def __init__(
        self,
        fun: Callable[..., Any] | None = None,
        *,
        residual_fun: Callable[..., Any] | None = None,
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
        hess_fun: Callable[..., Any] | None = None,
        qp_subsolver: QPSubsolver | None = None,
        qp_max_outer: int = 50,
        qp_max_inner: int = 40,
        qp_tol: float | None = None,
        constraint_tol: float | None = None,
        merit_eta: float = 1e-4,
        merit_tau: float = 0.5,
        merit_rho: float = 0.5,
        max_ls_iter: int = 25,
        oracle_compiler: OracleCompiler | None = None,
        argnums: int | Sequence[int] = 0,
        dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None = None,
        static_argnums: Sequence[int] = (),
        static_argnames: Sequence[str] = (),
    ) -> None:
        if fun is None and residual_fun is None:
            raise ValueError("SQP requires 'fun' or 'residual_fun'")
        if fun is None:
            assert residual_fun is not None
            res_cb = residual_fun

            @wraps(res_cb)
            def _res_obj(p: Any, *a: Any) -> Any:
                leaves, _ = tree_flatten(res_cb(p, *a))
                total: Any = 0.0
                for lf in leaves:
                    arr = np.asarray(lf) if not hasattr(lf, "__array_ufunc__") else lf
                    total = total + 0.5 * np.sum(arr * arr)
                return total

            obj_fn: Callable[..., Any] = _res_obj
        else:
            obj_fn = fun
        super().__init__(
            obj_fn, options=options, max_iter=max_iter, tol=tol, gtol=gtol, xtol=xtol, ftol=ftol,
            backend=backend, argnums=argnums, dynamic_axes=normalize_dynamic_axes(dynamic_axes),
            static_argnums=static_argnums, static_argnames=static_argnames,
        )
        self.residual_fun = residual_fun
        self.eq_fun = eq_fun
        self.ineq_fun = ineq_fun
        self.bounds = bounds
        self.grad_fun = grad_fun
        self.value_and_grad_fun = value_and_grad_fun
        self.eq_jac_fun = eq_jac_fun
        self.ineq_jac_fun = ineq_jac_fun
        self.hess_fun = hess_fun
        self._custom_qp_subsolver = qp_subsolver is not None
        self.qp_subsolver: QPSubsolver = (
            DefaultQPSubsolver() if qp_subsolver is None else qp_subsolver
        )
        self.qp_max_outer = int(qp_max_outer)
        self.qp_max_inner = int(qp_max_inner)
        self.qp_tol = qp_tol
        self.constraint_tol = constraint_tol
        self.merit_eta = float(merit_eta)
        self.merit_tau = float(merit_tau)
        self.merit_rho = float(merit_rho)
        self.max_ls_iter = int(max_ls_iter)
        self.oracle_compiler = oracle_compiler

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = (
            self.oracle_compiler is None
            and self.argnums == 0
            and self.grad_fun is None
            and self.value_and_grad_fun is None
            and self.eq_jac_fun is None
            and self.ineq_jac_fun is None
            and self.hess_fun is None
        )
        return build_solver_plan(
            solver_name="sqp", fun=self.fun, init_params=init_params, args=args,
            options=self.options, cache=self.cache, dynamic_axes=self.dynamic_axes,
            static_argnums=self.static_argnums, static_argnames=self.static_argnames,
            required_oracles=("f", "fg", "eq", "ineq"), oracle_compiler=self.oracle_compiler,
            has_bounds=self.bounds is not None, eq_fun=self.eq_fun, ineq_fun=self.ineq_fun,
            extra_key=(self._custom_qp_subsolver, self.residual_fun is not None),
            use_default_compiler=use_default,
            solver_config={
                "residual_fun": self.residual_fun,
                "has_custom_qp_subsolver": self._custom_qp_subsolver,
                "constraint_tol": self.constraint_tol, "merit_eta": self.merit_eta,
                "merit_tau": self.merit_tau, "merit_rho": self.merit_rho,
                "max_ls_iter": self.max_ls_iter, "qp_max_outer": self.qp_max_outer,
                "qp_max_inner": self.qp_max_inner, "qp_tol": self.qp_tol,
            },
            compile_lock=self._compile_lock,
        )

    def run(self, init_params: Any, *args: Any) -> SolverResult:
        plan = self.compile(init_params, *args)
        x: np.ndarray
        x, extra_arrays, dim_values = extract_runtime_inputs(plan, init_params, args)
        bounds_flat = pack_bounds(self.bounds, plan.flat_layout, dim_values)
        native = run_native_if_available(
            plan, x, extra_arrays, dim_values, bounds_flat, self.options, self.cache.stats.compiles
        )
        if native is not None:
            return native

        oracle = ConstraintOracle(
            plan, self.fun, args, extra_arrays, dim_values, argnums=self.argnums,
            grad_fun=self.grad_fun, value_and_grad_fun=self.value_and_grad_fun,
            hess_fun=self.hess_fun, eq_fun=self.eq_fun, ineq_fun=self.ineq_fun,
            eq_jac_fun=self.eq_jac_fun, ineq_jac_fun=self.ineq_jac_fun,
        )
        if bounds_flat is not None:
            x = np.minimum(np.maximum(x, bounds_flat[0]), bounds_flat[1])

        n = x.size
        dt = plan.flat_layout.dtype
        gtol = min(self.options.tol, self.options.gtol)
        ctol = float(self.options.tol if self.constraint_tol is None else self.constraint_tol)

        f_val, grad = oracle.fg(x)
        h_val, j_eq = oracle.eq_and_jac(x)
        c_val, j_ineq = oracle.ineq_and_jac(x)
        m_eq = h_val.size
        m_ineq = c_val.size

        if n == 0:
            eq_v = float(np.max(np.abs(h_val))) if m_eq > 0 else 0.0
            in_v = float(np.max(np.maximum(c_val, 0.0))) if m_ineq > 0 else 0.0
            viol = max(eq_v, in_v)
            conv = viol <= ctol
            em = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                plan.flat_layout.unpack(x, dim_values), float(f_val), 0.0, viol, 0, oracle.nfev,
                SolverStatus.CONVERGED if conv else SolverStatus.INFEASIBLE, conv,
                self.cache.stats.compiles, oracle.python_callbacks, oracle.ffi_calls, em,
            )

        b_mat: np.ndarray = np.eye(n, dtype=dt)
        lam_eq: np.ndarray = np.zeros(m_eq, dtype=dt)
        lam_ineq: np.ndarray = np.zeros(m_ineq, dtype=dt)
        mu_merit = 1.0
        status = SolverStatus.MAX_ITER
        iters = 0
        grad_norm = float("inf")
        constraint_viol = float("inf")
        lag_grad: np.ndarray

        for k in range(self.options.max_iter):
            eq_viol = float(np.max(np.abs(h_val))) if m_eq > 0 else 0.0
            ineq_viol = float(np.max(np.maximum(c_val, 0.0))) if m_ineq > 0 else 0.0
            constraint_viol = max(eq_viol, ineq_viol)

            lag_grad = grad.copy()
            if m_eq > 0:
                lag_grad = lag_grad + j_eq.T @ lam_eq
            if m_ineq > 0:
                lag_grad = lag_grad + j_ineq.T @ lam_ineq
            if bounds_flat is not None:
                px = np.minimum(np.maximum(x - lag_grad, bounds_flat[0]), bounds_flat[1])
                grad_norm = float(np.max(np.abs(x - px)))
            else:
                grad_norm = float(np.max(np.abs(lag_grad)))
            comp_err = float(np.max(np.abs(lam_ineq * c_val))) if m_ineq > 0 else 0.0
            if k > 0 and constraint_viol <= ctol and grad_norm <= gtol and comp_err <= max(
                ctol, gtol
            ) * 10.0:
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            h_qp = oracle.obj.hess(x) if self.hess_fun is not None else b_mat
            lb_p = None if bounds_flat is None else (bounds_flat[0] - x)
            ub_p = None if bounds_flat is None else (bounds_flat[1] - x)
            qp_res = self.qp_subsolver.solve(
                QPSubproblem(
                    H=h_qp,
                    g=grad,
                    A_eq=j_eq,
                    b_eq=h_val,
                    A_ineq=j_ineq,
                    b_ineq=c_val,
                    lb=lb_p,
                    ub=ub_p,
                )
            )
            p = np.asarray(qp_res.step, dtype=dt).reshape(n)
            lam_eq_qp = np.asarray(qp_res.lam_eq, dtype=dt).reshape(m_eq)
            lam_ineq_qp = np.asarray(qp_res.lam_ineq, dtype=dt).reshape(m_ineq)
            if not np.all(np.isfinite(p)):
                status = SolverStatus.NUMERIC_ERROR
                break

            step_inf = float(np.max(np.abs(p)))
            if step_inf <= self.options.xtol and constraint_viol <= ctol:
                lam_eq = lam_eq_qp
                lam_ineq = lam_ineq_qp
                lag_grad = grad.copy()
                if m_eq > 0:
                    lag_grad = lag_grad + j_eq.T @ lam_eq
                if m_ineq > 0:
                    lag_grad = lag_grad + j_ineq.T @ lam_ineq
                if bounds_flat is not None:
                    px = np.minimum(np.maximum(x - lag_grad, bounds_flat[0]), bounds_flat[1])
                    grad_norm = float(np.max(np.abs(x - px)))
                else:
                    grad_norm = float(np.max(np.abs(lag_grad)))
                status = SolverStatus.CONVERGED
                break

            l1_viol = (
                (float(np.sum(np.abs(h_val))) if m_eq > 0 else 0.0)
                + (float(np.sum(np.maximum(c_val, 0.0))) if m_ineq > 0 else 0.0)
            )
            l1_lin = (
                (float(np.sum(np.abs(h_val + j_eq @ p))) if m_eq > 0 else 0.0)
                + (float(np.sum(np.maximum(c_val + j_ineq @ p, 0.0))) if m_ineq > 0 else 0.0)
            )
            max_mult = max(
                float(np.max(np.abs(lam_eq_qp))) if m_eq > 0 else 0.0,
                float(np.max(np.abs(lam_ineq_qp))) if m_ineq > 0 else 0.0,
            )
            gp = float(np.dot(grad, p))
            p_b_p = float(p @ (h_qp @ p))
            mu_merit = max(mu_merit, max_mult + 1.0)
            if l1_viol > l1_lin:
                req = (gp + 0.5 * max(p_b_p, 0.0)) / ((1.0 - self.merit_rho) * (l1_viol - l1_lin))
                mu_merit = max(mu_merit, req + 1.0)

            merit0 = f_val + mu_merit * l1_viol
            d_merit = gp + mu_merit * (l1_lin - l1_viol)

            alpha = 1.0
            ls_ok = False
            x_new: np.ndarray = x
            for _ in range(self.max_ls_iter):
                x_try: np.ndarray = x + alpha * p
                if bounds_flat is not None:
                    x_try = np.minimum(np.maximum(x_try, bounds_flat[0]), bounds_flat[1])
                f_try = oracle.f(x_try)
                h_try = oracle.eq(x_try) if m_eq > 0 else h_val
                c_try = oracle.ineq(x_try) if m_ineq > 0 else c_val
                l1_try = (
                    (float(np.sum(np.abs(h_try))) if m_eq > 0 else 0.0)
                    + (float(np.sum(np.maximum(c_try, 0.0))) if m_ineq > 0 else 0.0)
                )
                merit_try = f_try + mu_merit * l1_try
                if np.isfinite(merit_try) and (
                    (d_merit < 0.0 and merit_try <= merit0 + self.merit_eta * alpha * d_merit)
                    or merit_try < merit0
                ):
                    x_new = x_try
                    ls_ok = True
                    break
                alpha *= self.merit_tau

            if not ls_ok:
                b_mat = np.eye(n, dtype=dt)
                status = SolverStatus.LINE_SEARCH_FAILED
                break

            s_vec = x_new - x
            lam_eq = lam_eq_qp
            lam_ineq = lam_ineq_qp

            old_lag_grad: np.ndarray = grad.copy()
            if m_eq > 0:
                old_lag_grad = old_lag_grad + j_eq.T @ lam_eq
            if m_ineq > 0:
                old_lag_grad = old_lag_grad + j_ineq.T @ lam_ineq

            f_val, grad = oracle.fg(x_new)
            h_val, j_eq = oracle.eq_and_jac(x_new)
            c_val, j_ineq = oracle.ineq_and_jac(x_new)
            if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
                status = SolverStatus.NUMERIC_ERROR
                break

            new_lag_grad: np.ndarray = grad.copy()
            if m_eq > 0:
                new_lag_grad = new_lag_grad + j_eq.T @ lam_eq
            if m_ineq > 0:
                new_lag_grad = new_lag_grad + j_ineq.T @ lam_ineq

            if self.hess_fun is None:
                y_vec = new_lag_grad - old_lag_grad
                bs = b_mat @ s_vec
                sbs = float(np.dot(s_vec, bs))
                sy = float(np.dot(s_vec, y_vec))
                if sbs > 1e-14:
                    theta = 1.0 if sy >= 0.2 * sbs else (0.8 * sbs) / (sbs - sy)
                    r_vec = theta * y_vec + (1.0 - theta) * bs
                    sr = float(np.dot(s_vec, r_vec))
                    if sr > 1e-14:
                        b_mat = b_mat - np.outer(bs, bs) / sbs + np.outer(r_vec, r_vec) / sr
                        b_mat = 0.5 * (b_mat + b_mat.T)

            x = x_new

        eq_viol = float(np.max(np.abs(h_val))) if m_eq > 0 else 0.0
        ineq_viol = float(np.max(np.maximum(c_val, 0.0))) if m_ineq > 0 else 0.0
        constraint_viol = max(eq_viol, ineq_viol)
        lag_grad = grad.copy()
        if m_eq > 0:
            lag_grad = lag_grad + j_eq.T @ lam_eq
        if m_ineq > 0:
            lag_grad = lag_grad + j_ineq.T @ lam_ineq
        if bounds_flat is not None:
            px = np.minimum(np.maximum(x - lag_grad, bounds_flat[0]), bounds_flat[1])
            grad_norm = float(np.max(np.abs(x - px)))
        else:
            grad_norm = float(np.max(np.abs(lag_grad)))
        comp_err = float(np.max(np.abs(lam_ineq * c_val))) if m_ineq > 0 else 0.0
        if constraint_viol <= ctol and grad_norm <= gtol and comp_err <= max(ctol, gtol) * 10.0:
            status = SolverStatus.CONVERGED

        em = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            plan.flat_layout.unpack(x, dim_values), float(f_val), float(grad_norm),
            float(constraint_viol), iters, oracle.nfev, status, status == SolverStatus.CONVERGED,
            self.cache.stats.compiles, oracle.python_callbacks, oracle.ffi_calls, em,
        )


__all__ = [
    "QPSubproblem",
    "QPResult",
    "QPSubsolver",
    "DefaultQPSubsolver",
    "SQP",
]
