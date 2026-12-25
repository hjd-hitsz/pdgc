from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..qp._native_qp_runner import run_dense_qp
from ..qp.types import QPOptions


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

    def solve(self, problem: QPSubproblem) -> QPResult:
        g_raw = np.asarray(problem.g)
        dt = (
            g_raw.dtype
            if g_raw.dtype in (np.dtype(np.float64), np.dtype(np.float32))
            else np.dtype(np.float64)
        )
        g = np.ascontiguousarray(g_raw, dtype=dt).reshape(-1)
        n = g.size
        m_eq = int(problem.b_eq.size)
        m_ineq = int(problem.b_ineq.size)
        if n == 0:
            return QPResult(
                np.empty(0, dtype=dt),
                np.zeros(m_eq, dtype=dt),
                np.zeros(m_ineq, dtype=dt),
                True,
            )

        h_arr = np.asarray(problem.H, dtype=dt).reshape(n, n)
        h_sym = np.ascontiguousarray(0.5 * (h_arr + h_arr.T), dtype=dt)
        a_parts: list[np.ndarray] = []
        l_parts: list[np.ndarray] = []
        u_parts: list[np.ndarray] = []
        if m_eq > 0:
            a_eq = np.asarray(problem.A_eq, dtype=dt).reshape(m_eq, n)
            neg_beq = -np.asarray(problem.b_eq, dtype=dt).reshape(m_eq)
            a_parts.append(a_eq)
            l_parts.append(neg_beq)
            u_parts.append(neg_beq)
        if m_ineq > 0:
            a_ineq = np.asarray(problem.A_ineq, dtype=dt).reshape(m_ineq, n)
            neg_bin = -np.asarray(problem.b_ineq, dtype=dt).reshape(m_ineq)
            a_parts.append(a_ineq)
            l_parts.append(np.full(m_ineq, -np.inf, dtype=dt))
            u_parts.append(neg_bin)
        if a_parts:
            a_mat = np.ascontiguousarray(np.vstack(a_parts), dtype=dt)
            l_vec = np.ascontiguousarray(np.concatenate(l_parts), dtype=dt)
            u_vec = np.ascontiguousarray(np.concatenate(u_parts), dtype=dt)
        else:
            a_mat = np.empty((0, n), dtype=dt)
            l_vec = np.empty(0, dtype=dt)
            u_vec = np.empty(0, dtype=dt)

        lx = (
            np.full(n, -np.inf, dtype=dt)
            if problem.lb is None
            else np.ascontiguousarray(problem.lb, dtype=dt).reshape(n)
        )
        ux = (
            np.full(n, np.inf, dtype=dt)
            if problem.ub is None
            else np.ascontiguousarray(problem.ub, dtype=dt).reshape(n)
        )
        is_f32 = dt == np.dtype(np.float32)
        reg = max(self.dual_reg, 1e-5 if is_f32 else 1e-9)
        eps = max(self.tol, 1e-4 if is_f32 else self.tol)
        opts = QPOptions(
            max_outer=max(self.max_iter, 80),
            max_inner=40,
            eps_abs=eps,
            eps_rel=eps,
            sigma_init=reg,
            rho_init=1.0,
            delta_init=reg,
            ruiz_iters=10,
            solve_mode="ssn",
            linear_solver="dense",
            backend="llvm",
        )
        res = run_dense_qp(h_sym, g, a_mat, l_vec, u_vec, lx, ux, opts)
        return QPResult(
            step=res.x,
            lam_eq=res.y[:m_eq].copy(),
            lam_ineq=res.y[m_eq : m_eq + m_ineq].copy(),
            converged=res.converged,
        )


__all__ = [
    "QPSubproblem",
    "QPResult",
    "QPSubsolver",
    "DefaultQPSubsolver",
]
