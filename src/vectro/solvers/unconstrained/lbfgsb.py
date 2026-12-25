from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..line_search.backtracking import armijo_backtracking
from ..line_search.wolfe import strong_wolfe_line_search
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


def _compute_lbfgsb_direction(
    x: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    s_hist: deque[np.ndarray],
    y_hist: deque[np.ndarray],
    theta: float,
) -> np.ndarray:
    n = x.size
    k = len(s_hist)
    if k == 0:
        w_mat = np.empty((n, 0), dtype=x.dtype)
        m_inv = np.empty((0, 0), dtype=x.dtype)
        m_mat = np.empty((0, 0), dtype=x.dtype)
    else:
        s_mat = np.column_stack(list(s_hist))
        y_mat = np.column_stack(list(y_hist))
        sy = s_mat.T @ y_mat
        diag_sy = np.diag(np.diag(sy))
        lower_sy = np.tril(sy, k=-1)
        ss = s_mat.T @ s_mat
        w_mat = np.hstack([y_mat, theta * s_mat])
        m_inv = np.block([[-diag_sy, lower_sy.T], [lower_sy, theta * ss]])
        try:
            m_mat = np.linalg.inv(m_inv)
        except np.linalg.LinAlgError:
            w_mat = np.empty((n, 0), dtype=x.dtype)
            m_inv = np.empty((0, 0), dtype=x.dtype)
            m_mat = np.empty((0, 0), dtype=x.dtype)

    t_break = np.full(n, np.inf, dtype=x.dtype)
    neg_g = (g < 0.0) & np.isfinite(ub)
    pos_g = (g > 0.0) & np.isfinite(lb)
    t_break[neg_g] = (x[neg_g] - ub[neg_g]) / g[neg_g]
    t_break[pos_g] = (x[pos_g] - lb[pos_g]) / g[pos_g]
    t_break = np.maximum(t_break, 0.0)

    d = np.where(t_break > 0.0, -g, 0.0)
    xc = x.copy()
    p_vec = w_mat.T @ d if w_mat.shape[1] > 0 else np.empty(0, dtype=x.dtype)
    c_vec = np.zeros_like(p_vec)
    fp = -float(np.dot(d, d))
    fpp = -theta * fp - (float(p_vec @ (m_mat @ p_vec)) if w_mat.shape[1] > 0 else 0.0)

    order = np.argsort(t_break, kind="mergesort")
    t_prev = 0.0
    cursor = 0
    while cursor < n:
        idx = int(order[cursor])
        t_curr = float(t_break[idx])
        if t_curr == 0.0:
            cursor += 1
            continue
        dt_step = -fp / fpp if (fpp > 0.0 and np.isfinite(fpp)) else np.inf
        if fp >= 0.0 or (np.isfinite(dt_step) and dt_step >= 0.0 and t_prev + dt_step < t_curr):
            t_star = t_prev + max(0.0, dt_step) if fp < 0.0 else t_prev
            xc = np.minimum(np.maximum(x - t_star * g, lb), ub)
            break
        if not np.isfinite(t_curr):
            t_star = t_prev + max(0.0, dt_step) if (fp < 0.0 and np.isfinite(dt_step)) else t_prev
            xc = np.minimum(np.maximum(x - t_star * g, lb), ub)
            break

        delta_t = t_curr - t_prev
        if w_mat.shape[1] > 0:
            c_vec = c_vec + delta_t * p_vec
        fp = fp + delta_t * fpp
        t_prev = t_curr

        while cursor < n and float(t_break[int(order[cursor])]) == t_curr:
            b_idx = int(order[cursor])
            gb = float(g[b_idx])
            xb = float(x[b_idx])
            zb = float(ub[b_idx]) if gb < 0.0 else float(lb[b_idx])
            xc[b_idx] = zb
            delta_b = zb - xb
            fp += gb * gb + theta * gb * delta_b
            fpp -= theta * gb * gb
            if w_mat.shape[1] > 0:
                wb = w_mat[b_idx]
                mc = m_mat @ c_vec
                mp = m_mat @ p_vec
                mw = m_mat @ wb
                fp -= gb * float(np.dot(wb, mc))
                fpp -= 2.0 * gb * float(np.dot(wb, mp)) + gb * gb * float(np.dot(wb, mw))
                p_vec = p_vec + gb * wb
            d[b_idx] = 0.0
            cursor += 1
        fpp = max(fpp, 1e-16 * max(1.0, abs(fp)))
    else:
        xc = np.minimum(np.maximum(x - t_prev * g, lb), ub)

    free_mask = (xc > lb) & (xc < ub)
    if not np.any(free_mask):
        return xc - x

    dx_c = xc - x
    if w_mat.shape[1] > 0:
        r_full = g + theta * dx_c - w_mat @ (m_mat @ (w_mat.T @ dx_c))
    else:
        r_full = g + theta * dx_c
    r_free = r_full[free_mask]

    inv_theta = 1.0 / theta
    if w_mat.shape[1] > 0:
        w_free = w_mat[free_mask]
        rhs_sub = w_free.T @ (-r_free)
        mid = m_inv - inv_theta * (w_free.T @ w_free)
        try:
            sol = np.linalg.solve(mid, rhs_sub)
            d_free = inv_theta * (-r_free) + (inv_theta * inv_theta) * (w_free @ sol)
        except np.linalg.LinAlgError:
            d_free = -inv_theta * r_free
    else:
        d_free = -inv_theta * r_free

    alpha_star = 1.0
    xc_f, lb_f, ub_f = xc[free_mask], lb[free_mask], ub[free_mask]
    neg_d = (d_free < 0.0) & np.isfinite(lb_f)
    pos_d = (d_free > 0.0) & np.isfinite(ub_f)
    if np.any(neg_d):
        alpha_star = min(alpha_star, float(np.min((lb_f[neg_d] - xc_f[neg_d]) / d_free[neg_d])))
    if np.any(pos_d):
        alpha_star = min(alpha_star, float(np.min((ub_f[pos_d] - xc_f[pos_d]) / d_free[pos_d])))
    alpha_star = max(0.0, alpha_star)

    x_bar = xc.copy()
    x_bar[free_mask] = np.minimum(np.maximum(xc_f + alpha_star * d_free, lb_f), ub_f)
    direction = x_bar - x
    if float(np.dot(g, direction)) < 0.0:
        return direction
    cauchy_dir = xc - x
    if float(np.dot(g, cauchy_dir)) < 0.0:
        return cauchy_dir
    return np.minimum(np.maximum(x - g, lb), ub) - x


def _max_feasible_step(
    x: np.ndarray, p: np.ndarray, lb: np.ndarray, ub: np.ndarray, cap: float = 50.0
) -> float:
    alpha_max = float(cap)
    pos = (p > 0.0) & np.isfinite(ub)
    neg = (p < 0.0) & np.isfinite(lb)
    if np.any(pos):
        alpha_max = min(alpha_max, float(np.min((ub[pos] - x[pos]) / p[pos])))
    if np.any(neg):
        alpha_max = min(alpha_max, float(np.min((lb[neg] - x[neg]) / p[neg])))
    return max(0.0, alpha_max)


class LBFGSB(Solver):
    def __init__(
        self,
        fun: Callable[..., Any],
        *,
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
        history_size: int = 10,
        c1: float = 1e-4,
        c2: float = 0.9,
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
        self.bounds = bounds
        self.grad_fun = grad_fun
        self.value_and_grad_fun = value_and_grad_fun
        self.history_size = int(history_size)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.oracle_compiler = oracle_compiler

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = (
            self.oracle_compiler is None
            and self.grad_fun is None
            and self.value_and_grad_fun is None
        )
        return build_solver_plan(
            solver_name="lbfgsb",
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
            extra_key=(self.history_size,),
            use_default_compiler=use_default,
            solver_config={"history_size": self.history_size},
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
            plan, self.fun, args, extra_arrays, dim_values, argnums=self.argnums,
            grad_fun=self.grad_fun, value_and_grad_fun=self.value_and_grad_fun,
        )
        n, dt = x.size, plan.flat_layout.dtype
        lb = np.full(n, -np.inf, dtype=dt) if bounds_flat is None else bounds_flat[0]
        ub = np.full(n, np.inf, dtype=dt) if bounds_flat is None else bounds_flat[1]
        x = np.minimum(np.maximum(x, lb), ub)

        if n == 0:
            val = oracle.f(x)
            py_fb = oracle.python_callbacks > 0 or plan.bundle is None
            mode = "python_fallback" if py_fb else "compiled_oracle"
            return SolverResult(
                plan.flat_layout.unpack(x, dim_values), val, 0.0, 0.0, 0, oracle.nfev,
                SolverStatus.CONVERGED, True, self.cache.stats.compiles,
                oracle.python_callbacks, oracle.ffi_calls, mode,
            )

        gtol = min(self.options.tol, self.options.gtol)
        f_val, grad = oracle.fg(x)
        if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
            py_fb = oracle.python_callbacks > 0 or plan.bundle is None
            mode = "python_fallback" if py_fb else "compiled_oracle"
            return SolverResult(
                plan.flat_layout.unpack(x, dim_values), f_val, float("inf"), 0.0, 0, oracle.nfev,
                SolverStatus.NUMERIC_ERROR, False, self.cache.stats.compiles,
                oracle.python_callbacks, oracle.ffi_calls, mode,
            )

        s_hist: deque[np.ndarray] = deque(maxlen=self.history_size)
        y_hist: deque[np.ndarray] = deque(maxlen=self.history_size)
        theta = 1.0
        status = SolverStatus.MAX_ITER
        iters = 0

        for k in range(self.options.max_iter):
            pg_norm = float(np.max(np.abs(x - np.minimum(np.maximum(x - grad, lb), ub))))
            if pg_norm <= gtol:
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            p = _compute_lbfgsb_direction(x, grad, lb, ub, s_hist, y_hist, theta)
            alpha_max = _max_feasible_step(x, p, lb, ub, cap=50.0)
            if alpha_max > 0.0:
                ls = strong_wolfe_line_search(
                    oracle.fg,
                    x,
                    f_val,
                    grad,
                    p,
                    alpha_init=min(1.0, alpha_max),
                    c1=self.c1,
                    c2=self.c2,
                    alpha_max=alpha_max,
                )
            else:
                ls = armijo_backtracking(
                    oracle.f, x, f_val, grad, -grad, bounds=(lb, ub), c1=self.c1
                )

            if not ls.success:
                ls = armijo_backtracking(oracle.f, x, f_val, grad, p, bounds=(lb, ub), c1=self.c1)
            if not ls.success:
                s_hist.clear()
                y_hist.clear()
                theta = 1.0
                ls = armijo_backtracking(
                    oracle.f, x, f_val, grad, -grad, bounds=(lb, ub), c1=self.c1
                )
                if not ls.success:
                    status = SolverStatus.LINE_SEARCH_FAILED
                    break

            x_new = np.minimum(np.maximum(ls.x, lb), ub)
            f_new = ls.value
            g_new = ls.grad if ls.grad is not None else oracle.fg(x_new)[1]
            if not np.isfinite(f_new) or not np.all(np.isfinite(g_new)):
                status = SolverStatus.NUMERIC_ERROR
                break

            s_vec = x_new - x
            y_vec = g_new - grad
            sy = float(np.dot(s_vec, y_vec))
            yy = float(np.dot(y_vec, y_vec))
            if sy > 1e-12 * yy and yy > 0.0:
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                theta = yy / sy

            f_drop = abs(f_val - f_new)
            x_step = float(np.max(np.abs(s_vec)))
            x = x_new
            f_val = f_new
            grad = g_new

            pg_new = float(np.max(np.abs(x - np.minimum(np.maximum(x - grad, lb), ub))))
            if pg_new <= gtol:
                status = SolverStatus.CONVERGED
                break
            if x_step <= self.options.xtol and f_drop <= self.options.ftol * max(1.0, abs(f_val)):
                status = SolverStatus.CONVERGED
                break

        pg_norm = float(np.max(np.abs(x - np.minimum(np.maximum(x - grad, lb), ub))))
        if pg_norm <= gtol:
            status = SolverStatus.CONVERGED
        mode = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            plan.flat_layout.unpack(x, dim_values), float(f_val), pg_norm, 0.0, iters,
            oracle.nfev, status, status == SolverStatus.CONVERGED, self.cache.stats.compiles,
            oracle.python_callbacks, oracle.ffi_calls, mode,
        )


__all__ = ["LBFGSB"]
