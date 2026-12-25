from __future__ import annotations

from typing import Any

import numpy as np

from ._native_qp_runner import run_batched_qp
from .solver import _build_qp_options
from .types import BatchedQPResult, QPOptions, QPWarmStart


class BatchedQP:
    def __init__(
        self,
        n: int,
        m: int,
        *,
        dtype: Any = np.float64,
        options: QPOptions | None = None,
        max_outer: int | None = None,
        max_inner: int | None = None,
        eps_abs: float | None = None,
        eps_rel: float | None = None,
        sigma_init: float | None = None,
        rho_init: float | None = None,
        delta_init: float | None = None,
        ruiz_iters: int | None = None,
        solve_mode: str | None = None,
        linear_solver: str | None = None,
        backend: str | None = None,
    ) -> None:
        ni, mi = int(n), int(m)
        if ni < 0 or mi < 0:
            raise ValueError(f"BatchedQP dimensions must be non-negative, got n={ni}, m={mi}")
        dt = np.dtype(dtype)
        if dt not in (np.dtype(np.float64), np.dtype(np.float32)):
            raise ValueError(f"BatchedQP dtype must be float64 or float32, got {dt}")
        opts = _build_qp_options(
            options,
            max_outer=max_outer, max_inner=max_inner,
            eps_abs=eps_abs, eps_rel=eps_rel,
            sigma_init=sigma_init, rho_init=rho_init, delta_init=delta_init,
            ruiz_iters=ruiz_iters, solve_mode=solve_mode,
            linear_solver=linear_solver, backend=backend,
        )
        if opts.solve_mode != "ssn":
            raise ValueError(f"BatchedQP supports solve_mode='ssn', got {opts.solve_mode!r}")
        if opts.linear_solver not in ("auto", "dense"):
            raise ValueError(
                f"BatchedQP supports linear_solver 'auto' or 'dense', got {opts.linear_solver!r}"
            )
        self.n = ni
        self.m = mi
        self.dtype = dt
        self.options = opts
        self._compile_count = 0

    def solve(
        self,
        P: np.ndarray,
        q: np.ndarray,
        A: np.ndarray | None = None,
        l: np.ndarray | None = None,
        u: np.ndarray | None = None,
        lx: np.ndarray | None = None,
        ux: np.ndarray | None = None,
        *,
        warm_start: QPWarmStart | None = None,
    ) -> BatchedQPResult:
        n, m, dt = self.n, self.m, self.dtype
        p_arr = np.ascontiguousarray(P, dtype=dt)
        q_arr = np.ascontiguousarray(q, dtype=dt)
        if q_arr.ndim != 2 or q_arr.shape[1] != n:
            raise ValueError(f"Expected q shape (B, {n}), got {q_arr.shape}")
        batch_size = int(q_arr.shape[0])
        if p_arr.shape != (batch_size, n, n):
            raise ValueError(f"Expected P shape ({batch_size}, {n}, {n}), got {p_arr.shape}")
        if m == 0:
            a_arr = np.empty((batch_size, 0, n), dtype=dt) if A is None else np.ascontiguousarray(
                A, dtype=dt
            )
            l_arr = np.empty((batch_size, 0), dtype=dt) if l is None else np.ascontiguousarray(
                l, dtype=dt
            )
            u_arr = np.empty((batch_size, 0), dtype=dt) if u is None else np.ascontiguousarray(
                u, dtype=dt
            )
        else:
            if A is None or l is None or u is None:
                raise ValueError("A, l, and u are required when m > 0")
            a_arr = np.ascontiguousarray(A, dtype=dt)
            l_arr = np.ascontiguousarray(l, dtype=dt)
            u_arr = np.ascontiguousarray(u, dtype=dt)
        if a_arr.shape != (batch_size, m, n):
            raise ValueError(f"Expected A shape ({batch_size}, {m}, {n}), got {a_arr.shape}")
        if l_arr.shape != (batch_size, m) or u_arr.shape != (batch_size, m):
            raise ValueError(f"Expected l/u shape ({batch_size}, {m})")
        lx_arr = (
            np.full((batch_size, n), -np.inf, dtype=dt)
            if lx is None
            else np.ascontiguousarray(lx, dtype=dt)
        )
        ux_arr = (
            np.full((batch_size, n), np.inf, dtype=dt)
            if ux is None
            else np.ascontiguousarray(ux, dtype=dt)
        )
        if lx_arr.shape != (batch_size, n) or ux_arr.shape != (batch_size, n):
            raise ValueError(f"Expected lx/ux shape ({batch_size}, {n})")

        res, compiled = run_batched_qp(
            n, m, p_arr, q_arr, a_arr, l_arr, u_arr, lx_arr, ux_arr,
            self.options, warm_start=warm_start, compile_count=max(self._compile_count, 1),
        )
        if compiled:
            self._compile_count = 1
        return res


__all__ = ["BatchedQP"]
