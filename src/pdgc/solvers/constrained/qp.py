from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy import linalg as sp_linalg


@dataclass(frozen=True)
class QPSubproblem:
    H: np.ndarray
    g: np.ndarray
    A_eq: np.ndarray
    b_eq: np.ndarray
    A_ineq: np.ndarray
    b_ineq: np.ndarray
    lb: np.ndarray | None = None
    ub: np.ndarray | None = None


@dataclass(frozen=True)
class QPResult:
    step: np.ndarray
    lam_eq: np.ndarray
    lam_ineq: np.ndarray
    converged: bool


@runtime_checkable
class QPSubsolver(Protocol):
    def solve(self, problem: QPSubproblem) -> QPResult: ...


class DefaultQPSubsolver:
    def __init__(
        self,
        *,
        dual_reg: float = 1e-11,
        tol: float = 1e-10,
        max_iter: int = 200,
    ) -> None:
        self.dual_reg = float(dual_reg)
        self.tol = float(tol)
        self.max_iter = int(max_iter)

    def _factor_spd(self, mat: np.ndarray) -> tuple[np.ndarray, bool]:
        n = mat.shape[0]
        sym = 0.5 * (mat + mat.T)
        try:
            c, lower = sp_linalg.cho_factor(sym, lower=True, check_finite=False)
            return np.asarray(c), bool(lower)
        except (np.linalg.LinAlgError, ValueError):
            pass
        diag = np.diag(sym)
        scale = max(1.0, float(np.max(np.abs(diag))))
        reg = max(1e-8 * scale, -float(np.min(diag)) + 1e-8 * scale)
        eye = np.eye(n, dtype=mat.dtype)
        for _ in range(12):
            try:
                c, lower = sp_linalg.cho_factor(sym + reg * eye, lower=True, check_finite=False)
                return np.asarray(c), bool(lower)
            except (np.linalg.LinAlgError, ValueError):
                reg *= 10.0
        c, lower = sp_linalg.cho_factor(eye, lower=True, check_finite=False)
        return np.asarray(c), bool(lower)

    def solve(self, problem: QPSubproblem) -> QPResult:
        g = np.asarray(problem.g)
        dt = g.dtype
        n = g.size
        m_eq = problem.b_eq.size
        m_ineq = problem.b_ineq.size

        if n == 0:
            return QPResult(
                np.empty(0, dtype=dt),
                np.zeros(m_eq, dtype=dt),
                np.zeros(m_ineq, dtype=dt),
                True,
            )

        h_fac = self._factor_spd(np.asarray(problem.H, dtype=dt))
        h_inv_g = np.asarray(sp_linalg.cho_solve(h_fac, g, check_finite=False), dtype=dt)

        ineq_rows: list[np.ndarray] = []
        ineq_rhs: list[np.ndarray] = []
        if m_ineq > 0:
            ineq_rows.append(np.asarray(problem.A_ineq, dtype=dt).reshape(m_ineq, n))
            ineq_rhs.append(np.asarray(problem.b_ineq, dtype=dt).reshape(m_ineq))

        if problem.lb is not None:
            lb_arr = np.asarray(problem.lb, dtype=dt).reshape(n)
            fin_lb = np.flatnonzero(np.isfinite(lb_arr))
            if fin_lb.size > 0:
                a_lb = np.zeros((fin_lb.size, n), dtype=dt)
                a_lb[np.arange(fin_lb.size), fin_lb] = -1.0
                ineq_rows.append(a_lb)
                ineq_rhs.append(lb_arr[fin_lb])

        if problem.ub is not None:
            ub_arr = np.asarray(problem.ub, dtype=dt).reshape(n)
            fin_ub = np.flatnonzero(np.isfinite(ub_arr))
            if fin_ub.size > 0:
                a_ub = np.zeros((fin_ub.size, n), dtype=dt)
                a_ub[np.arange(fin_ub.size), fin_ub] = 1.0
                ineq_rows.append(a_ub)
                ineq_rhs.append(-ub_arr[fin_ub])

        if ineq_rows:
            c_mat = np.vstack(ineq_rows)
            d_vec = np.concatenate(ineq_rhs)
        else:
            c_mat = np.empty((0, n), dtype=dt)
            d_vec = np.empty(0, dtype=dt)
        m_c = d_vec.size

        if m_eq == 0 and m_c == 0:
            return QPResult(-h_inv_g, np.empty(0, dtype=dt), np.empty(0, dtype=dt), True)

        if m_c == 0:
            a_eq = np.asarray(problem.A_eq, dtype=dt).reshape(m_eq, n)
            b_eq = np.asarray(problem.b_eq, dtype=dt).reshape(m_eq)
            h_inv_at = np.asarray(sp_linalg.cho_solve(h_fac, a_eq.T, check_finite=False), dtype=dt)
            schur = a_eq @ h_inv_at
            rhs_eq = b_eq - a_eq @ h_inv_g
            s_fac = self._factor_spd(schur + self.dual_reg * np.eye(m_eq, dtype=dt))
            lam_eq = np.asarray(sp_linalg.cho_solve(s_fac, rhs_eq, check_finite=False), dtype=dt)
            step = -h_inv_g - h_inv_at @ lam_eq
            return QPResult(step, lam_eq, np.empty(0, dtype=dt), True)

        if m_eq > 0:
            a_eq = np.asarray(problem.A_eq, dtype=dt).reshape(m_eq, n)
            b_eq = np.asarray(problem.b_eq, dtype=dt).reshape(m_eq)
            m_mat = np.vstack([a_eq, c_mat])
            r_vec = np.concatenate([b_eq, d_vec])
        else:
            m_mat = c_mat
            r_vec = d_vec

        m_tot = r_vec.size
        h_inv_mt = np.asarray(sp_linalg.cho_solve(h_fac, m_mat.T, check_finite=False), dtype=dt)
        q_mat = m_mat @ h_inv_mt
        q_mat = 0.5 * (q_mat + q_mat.T)
        scale_q = max(1.0, float(np.max(np.abs(np.diag(q_mat)))))
        q_mat = q_mat + (self.dual_reg * scale_q) * np.eye(m_tot, dtype=dt)
        q_vec = m_mat @ h_inv_g - r_vec

        lb_z = np.full(m_tot, -np.inf, dtype=dt)
        lb_z[m_eq:] = 0.0
        z = np.zeros(m_tot, dtype=dt)
        stop_tol = self.tol * max(1.0, float(np.max(np.abs(q_vec))))
        limit = max(self.max_iter, 5 * m_tot)
        converged = False

        for _ in range(limit):
            grad_z = q_mat @ z + q_vec
            pg = z - np.maximum(lb_z, z - grad_z)
            if float(np.max(np.abs(pg))) <= stop_tol:
                converged = True
                break
            free = (z > lb_z) | (grad_z < 0.0)
            if not np.any(free):
                converged = True
                break
            idx_f = np.flatnonzero(free)
            q_ff = q_mat[np.ix_(idx_f, idx_f)]
            g_f = grad_z[idx_f]
            q_fac = self._factor_spd(q_ff)
            d_f = -np.asarray(sp_linalg.cho_solve(q_fac, g_f, check_finite=False), dtype=dt)

            alpha = 1.0
            z_f = z[idx_f]
            lb_f = lb_z[idx_f]
            neg = (d_f < 0.0) & np.isfinite(lb_f)
            if np.any(neg):
                alpha = min(alpha, float(np.min((lb_f[neg] - z_f[neg]) / d_f[neg])))
            if alpha > 0.0:
                z[idx_f] = np.maximum(lb_f, z_f + alpha * d_f)
            else:
                denom = float(g_f @ (q_ff @ g_f))
                step_c = float(np.dot(g_f, g_f)) / denom if denom > 0.0 else 1.0
                z[idx_f] = np.maximum(lb_f, z_f - step_c * g_f)

        step = -h_inv_g - h_inv_mt @ z
        lam_eq = z[:m_eq].copy()
        lam_ineq = z[m_eq : m_eq + m_ineq].copy()
        return QPResult(step, lam_eq, lam_ineq, converged)


__all__ = [
    "QPSubproblem",
    "QPResult",
    "QPSubsolver",
    "DefaultQPSubsolver",
]
