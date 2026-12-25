from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LineSearchResult:
    alpha: float
    x: np.ndarray
    value: float
    grad: np.ndarray | None
    nfev: int
    success: bool


def armijo_backtracking(
    f_fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    f0: float,
    g0: np.ndarray,
    p: np.ndarray,
    *,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    alpha_init: float = 1.0,
    c1: float = 1e-4,
    tau: float = 0.5,
    max_iter: int = 30,
    min_alpha: float = 1e-16,
) -> LineSearchResult:
    alpha = float(alpha_init)
    nfev = 0
    if bounds is None:
        dg0 = float(np.dot(g0, p))
        if not np.isfinite(dg0) or dg0 >= 0.0:
            return LineSearchResult(0.0, x.copy(), f0, None, 0, False)
        for _ in range(max_iter):
            x_trial = x + alpha * p
            f_trial = float(f_fn(x_trial))
            nfev += 1
            if np.isfinite(f_trial) and f_trial <= f0 + c1 * alpha * dg0:
                return LineSearchResult(alpha, x_trial, f_trial, None, nfev, True)
            alpha *= tau
            if alpha < min_alpha:
                break
        return LineSearchResult(0.0, x.copy(), f0, None, nfev, False)

    lb, ub = bounds
    for _ in range(max_iter):
        x_trial = np.minimum(np.maximum(x + alpha * p, lb), ub)
        step = x_trial - x
        dg_step = float(np.dot(g0, step))
        f_trial = float(f_fn(x_trial))
        nfev += 1
        if np.isfinite(f_trial) and np.isfinite(dg_step):
            if dg_step < 0.0 and f_trial <= f0 + c1 * dg_step:
                return LineSearchResult(alpha, x_trial, f_trial, None, nfev, True)
            if f_trial < f0:
                return LineSearchResult(alpha, x_trial, f_trial, None, nfev, True)
        alpha *= tau
        if alpha < min_alpha:
            break
    return LineSearchResult(0.0, x.copy(), f0, None, nfev, False)


def batched_armijo_backtracking(
    f_batch_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    f0: np.ndarray,
    g0: np.ndarray,
    p: np.ndarray,
    active: np.ndarray,
    *,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    alpha_init: float = 1.0,
    c1: float = 1e-4,
    tau: float = 0.5,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    batch = x.shape[0]
    if batch == 0 or not np.any(active):
        return (
            np.zeros(batch, dtype=x.dtype),
            x.copy(),
            f0.copy(),
            0,
            np.zeros(batch, dtype=np.bool_),
        )

    alpha = np.full(batch, alpha_init, dtype=x.dtype)
    x_best = x.copy()
    f_best = f0.copy()
    accepted = np.zeros(batch, dtype=np.bool_)
    pending = active.copy()
    nfev = 0

    for _ in range(max_iter):
        if not np.any(pending):
            break
        x_trial = x + alpha[:, None] * p
        if bounds is not None:
            x_trial = np.minimum(np.maximum(x_trial, bounds[0]), bounds[1])
            step = x_trial - x
            dg = np.sum(g0 * step, axis=1)
        else:
            dg = alpha * np.sum(g0 * p, axis=1)
        f_trial = np.asarray(f_batch_fn(x_trial), dtype=x.dtype)
        nfev += 1
        ok = (
            pending
            & np.isfinite(f_trial)
            & np.isfinite(dg)
            & (dg < 0.0)
            & (f_trial <= f0 + c1 * dg)
        )
        if np.any(ok):
            x_best[ok] = x_trial[ok]
            f_best[ok] = f_trial[ok]
            accepted[ok] = True
            pending[ok] = False
        if np.any(pending):
            alpha[pending] *= tau

    alpha_out = np.where(accepted, alpha, np.zeros_like(alpha))
    return alpha_out, x_best, f_best, nfev, accepted


__all__ = [
    "LineSearchResult",
    "armijo_backtracking",
    "batched_armijo_backtracking",
]
