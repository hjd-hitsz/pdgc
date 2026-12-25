from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .backtracking import LineSearchResult


def strong_wolfe_line_search(
    fg_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x: np.ndarray,
    f0: float,
    g0: np.ndarray,
    p: np.ndarray,
    *,
    alpha_init: float = 1.0,
    c1: float = 1e-4,
    c2: float = 0.9,
    alpha_max: float = 50.0,
    max_iter: int = 20,
    max_zoom: int = 20,
) -> LineSearchResult:
    dg0 = float(np.dot(g0, p))
    if not np.isfinite(dg0) or dg0 >= 0.0 or alpha_max <= 0.0:
        return LineSearchResult(0.0, x.copy(), f0, g0.copy(), 0, False)

    nfev = 0

    def zoom(
        a_lo: float,
        f_lo: float,
        dg_lo: float,
        g_lo: np.ndarray,
        a_hi: float,
        f_hi: float,
    ) -> LineSearchResult:
        nonlocal nfev
        lo_a, lo_f, lo_dg, lo_g = a_lo, f_lo, dg_lo, g_lo
        hi_a, hi_f = a_hi, f_hi
        for _ in range(max_zoom):
            span = abs(hi_a - lo_a)
            if span <= 1e-15 * max(1.0, abs(lo_a), abs(hi_a)):
                x_lo = x + lo_a * p
                ok = lo_a > 0.0 and np.isfinite(lo_f) and lo_f <= f0 + c1 * lo_a * dg0
                return LineSearchResult(lo_a, x_lo, lo_f, lo_g, nfev, ok)

            if np.isfinite(hi_f) and np.isfinite(lo_f) and np.isfinite(lo_dg):
                d = hi_a - lo_a
                denom = 2.0 * (hi_f - lo_f - lo_dg * d)
                if denom != 0.0 and np.isfinite(denom):
                    a_quad = lo_a - (lo_dg * d * d) / denom
                    margin = 0.1 * span
                    lo_b = min(lo_a, hi_a) + margin
                    hi_b = max(lo_a, hi_a) - margin
                    a_j = a_quad if lo_b <= a_quad <= hi_b else 0.5 * (lo_a + hi_a)
                else:
                    a_j = 0.5 * (lo_a + hi_a)
            else:
                a_j = 0.5 * (lo_a + hi_a)

            x_j = x + a_j * p
            f_j, g_j = fg_fn(x_j)
            f_j = float(f_j)
            nfev += 1
            if not np.isfinite(f_j) or not np.all(np.isfinite(g_j)):
                hi_a = a_j
                hi_f = np.inf
                continue

            if f_j > f0 + c1 * a_j * dg0 or f_j >= lo_f:
                hi_a = a_j
                hi_f = f_j
            else:
                dg_j = float(np.dot(g_j, p))
                if abs(dg_j) <= -c2 * dg0:
                    return LineSearchResult(a_j, x_j, f_j, g_j, nfev, True)
                if dg_j * (hi_a - lo_a) >= 0.0:
                    hi_a = lo_a
                    hi_f = lo_f
                lo_a = a_j
                lo_f = f_j
                lo_dg = dg_j
                lo_g = g_j

        x_lo = x + lo_a * p
        ok = lo_a > 0.0 and np.isfinite(lo_f) and lo_f <= f0 + c1 * lo_a * dg0
        return LineSearchResult(lo_a, x_lo, lo_f, lo_g, nfev, ok)

    a_prev = 0.0
    f_prev = f0
    dg_prev = dg0
    g_prev = g0
    alpha = min(float(alpha_init), float(alpha_max))

    for i in range(max_iter):
        x_i = x + alpha * p
        f_i, g_i = fg_fn(x_i)
        f_i = float(f_i)
        nfev += 1

        if not np.isfinite(f_i) or not np.all(np.isfinite(g_i)):
            return zoom(a_prev, f_prev, dg_prev, g_prev, alpha, np.inf)

        if f_i > f0 + c1 * alpha * dg0 or (i > 0 and f_i >= f_prev):
            return zoom(a_prev, f_prev, dg_prev, g_prev, alpha, f_i)

        dg_i = float(np.dot(g_i, p))
        if abs(dg_i) <= -c2 * dg0:
            return LineSearchResult(alpha, x_i, f_i, g_i, nfev, True)

        if dg_i >= 0.0:
            return zoom(alpha, f_i, dg_i, g_i, a_prev, f_prev)

        if alpha >= alpha_max:
            return LineSearchResult(alpha, x_i, f_i, g_i, nfev, True)

        a_prev = alpha
        f_prev = f_i
        dg_prev = dg_i
        g_prev = g_i
        alpha = min(2.0 * alpha, float(alpha_max))

    x_prev = x + a_prev * p
    ok = a_prev > 0.0 and np.isfinite(f_prev) and f_prev <= f0 + c1 * a_prev * dg0
    return LineSearchResult(a_prev, x_prev, f_prev, g_prev, nfev, ok)


__all__ = ["strong_wolfe_line_search"]
