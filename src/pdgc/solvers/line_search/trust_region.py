from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrustRegionStepResult:
    step: np.ndarray
    pred_reduction: float
    hit_boundary: bool
    negative_curvature: bool
    cg_iters: int


def steihaug_toint_cg(
    grad: np.ndarray,
    hvp_fn: Callable[[np.ndarray], np.ndarray],
    radius: float,
    *,
    tol: float | None = None,
    max_iter: int | None = None,
    precond_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> TrustRegionStepResult:
    n = grad.size
    z = np.zeros_like(grad)
    if n == 0 or radius <= 0.0:
        return TrustRegionStepResult(z, 0.0, False, False, 0)

    r = grad.copy()
    r_norm0 = float(np.linalg.norm(r))
    stop_tol = float(min(0.5, np.sqrt(r_norm0)) * r_norm0) if tol is None else float(tol)
    if r_norm0 <= stop_tol or r_norm0 == 0.0:
        return TrustRegionStepResult(z, 0.0, False, False, 0)

    limit = max(1, 2 * n) if max_iter is None else int(max_iter)
    y = precond_fn(r) if precond_fn is not None else r
    d = -y
    hz = np.zeros_like(grad)
    ry = float(np.dot(r, y))
    radius_sq = float(radius * radius)

    for j in range(limit):
        hd = np.asarray(hvp_fn(d), dtype=grad.dtype)
        curv = float(np.dot(d, hd))
        if curv <= 0.0:
            dd = float(np.dot(d, d))
            zd = float(np.dot(z, d))
            zz = float(np.dot(z, z))
            disc = max(zd * zd - dd * (zz - radius_sq), 0.0)
            tau = (-zd + float(np.sqrt(disc))) / dd if dd > 0.0 else 0.0
            p = z + tau * d
            hp = hz + tau * hd
            pred = -float(np.dot(grad, p) + 0.5 * np.dot(p, hp))
            return TrustRegionStepResult(p, pred, True, True, j + 1)

        alpha = ry / curv
        z_next = z + alpha * d
        if float(np.dot(z_next, z_next)) >= radius_sq:
            dd = float(np.dot(d, d))
            zd = float(np.dot(z, d))
            zz = float(np.dot(z, z))
            disc = max(zd * zd - dd * (zz - radius_sq), 0.0)
            tau = (-zd + float(np.sqrt(disc))) / dd if dd > 0.0 else 0.0
            p = z + tau * d
            hp = hz + tau * hd
            pred = -float(np.dot(grad, p) + 0.5 * np.dot(p, hp))
            return TrustRegionStepResult(p, pred, True, False, j + 1)

        z = z_next
        hz = hz + alpha * hd
        r = r + alpha * hd
        if float(np.linalg.norm(r)) <= stop_tol:
            pred = -float(np.dot(grad, z) + 0.5 * np.dot(z, hz))
            return TrustRegionStepResult(z, pred, False, False, j + 1)

        y_next = precond_fn(r) if precond_fn is not None else r
        ry_next = float(np.dot(r, y_next))
        beta = ry_next / ry if ry > 0.0 else 0.0
        d = -y_next + beta * d
        ry = ry_next

    pred = -float(np.dot(grad, z) + 0.5 * np.dot(z, hz))
    return TrustRegionStepResult(z, pred, False, False, limit)


def update_trust_region_radius(
    radius: float,
    actual_reduction: float,
    pred_reduction: float,
    hit_boundary: bool,
    *,
    max_radius: float = 1e4,
    min_radius: float = 1e-12,
    eta: float = 1e-4,
) -> tuple[float, float, bool]:
    if not np.isfinite(actual_reduction) or pred_reduction <= 0.0:
        return 0.0, max(0.25 * radius, min_radius), False
    rho = actual_reduction / pred_reduction
    if rho < 0.25:
        new_radius = max(0.25 * radius, min_radius)
    elif rho > 0.75 and hit_boundary:
        new_radius = min(2.0 * radius, max_radius)
    else:
        new_radius = radius
    return rho, new_radius, rho > eta


__all__ = [
    "TrustRegionStepResult",
    "steihaug_toint_cg",
    "update_trust_region_radius",
]
