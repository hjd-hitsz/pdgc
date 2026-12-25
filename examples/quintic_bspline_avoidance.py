from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import vectro as vt


@dataclass(frozen=True)
class BSplineScenario:
    cp_init: np.ndarray
    cp_lb: np.ndarray
    cp_ub: np.ndarray
    start_pos: np.ndarray
    goal_pos: np.ndarray
    span_base: np.ndarray
    basis_weights: np.ndarray
    obs_center: np.ndarray
    obs_cos_sin: np.ndarray
    obs_half: np.ndarray
    clearance: float
    anchor_weight: float
    smooth_weight: float
    penalty_weight: float


def quintic_bspline_matrices() -> tuple[np.ndarray, np.ndarray]:
    basis = (
        np.array(
            [
                [1.0, 26.0, 66.0, 26.0, 1.0, 0.0],
                [-5.0, -50.0, 0.0, 50.0, 5.0, 0.0],
                [10.0, 20.0, -60.0, 20.0, 10.0, 0.0],
                [-10.0, 20.0, 0.0, -20.0, 10.0, 0.0],
                [5.0, -20.0, 30.0, -20.0, 5.0, 0.0],
                [-1.0, 5.0, -10.0, 10.0, -5.0, 1.0],
            ],
            dtype=np.float64,
        )
        / 120.0
    )
    d2_coeff = np.zeros((4, 6), dtype=np.float64)
    d3_coeff = np.zeros((3, 6), dtype=np.float64)
    for col in range(6):
        d2_coeff[0, col] = 2.0 * basis[2, col]
        d2_coeff[1, col] = 6.0 * basis[3, col]
        d2_coeff[2, col] = 12.0 * basis[4, col]
        d2_coeff[3, col] = 20.0 * basis[5, col]
        d3_coeff[0, col] = 6.0 * basis[3, col]
        d3_coeff[1, col] = 24.0 * basis[4, col]
        d3_coeff[2, col] = 60.0 * basis[5, col]
    powers_d2 = np.fromfunction(lambda i, j: 1.0 / (i + j + 1.0), (4, 4), dtype=np.float64)
    powers_d3 = np.fromfunction(lambda i, j: 1.0 / (i + j + 1.0), (3, 3), dtype=np.float64)
    gram_q = d3_coeff.T @ powers_d3 @ d3_coeff + 0.15 * (d2_coeff.T @ powers_d2 @ d2_coeff)
    return basis, gram_q


def build_bspline_scenario(num_samples: int, num_cp: int = 12) -> BSplineScenario:
    if num_cp < 6:
        raise ValueError("num_cp must be >= 6")
    t_cp = np.linspace(0.0, 1.0, num_cp)
    cp_init = np.stack([10.0 * t_cp, 1.6 * np.sin(np.pi * t_cp)], axis=1).astype(np.float64)
    cp_lb = np.tile(np.array([-2.0, -5.0], dtype=np.float64), (num_cp, 1))
    cp_ub = np.tile(np.array([12.0, 5.0], dtype=np.float64), (num_cp, 1))
    basis, _ = quintic_bspline_matrices()
    num_spans = num_cp - 5
    if num_samples == 0:
        span_base = np.empty((0,), dtype=np.int32)
        basis_weights = np.empty((0, 6), dtype=np.float64)
        obs_center = np.empty((0, 2), dtype=np.float64)
        obs_cos_sin = np.empty((0, 2), dtype=np.float64)
        obs_half = np.empty((0, 2), dtype=np.float64)
    else:
        s_grid = np.linspace(0.0, float(num_spans) - 1e-6, num_samples)
        span_base = np.floor(s_grid).astype(np.int32)
        u = s_grid - np.floor(s_grid)
        u_pow = np.stack([np.ones_like(u), u, u**2, u**3, u**4, u**5], axis=1)
        basis_weights = np.ascontiguousarray(u_pow @ basis, dtype=np.float64)
        centers = np.array([[3.4, 0.35], [6.6, -0.15]], dtype=np.float64)
        angles = np.array([0.35, -0.42], dtype=np.float64)
        halves = np.array([[0.85, 0.55], [0.9, 0.5]], dtype=np.float64)
        pick = np.arange(num_samples) % 2
        obs_center = centers[pick]
        obs_cos_sin = np.stack([np.cos(angles[pick]), np.sin(angles[pick])], axis=1)
        obs_half = halves[pick]
    return BSplineScenario(
        cp_init=cp_init,
        cp_lb=cp_lb,
        cp_ub=cp_ub,
        start_pos=np.array([0.0, 0.0], dtype=np.float64),
        goal_pos=np.array([10.0, 0.0], dtype=np.float64),
        span_base=span_base,
        basis_weights=basis_weights,
        obs_center=obs_center,
        obs_cos_sin=obs_cos_sin,
        obs_half=obs_half,
        clearance=0.45,
        anchor_weight=80.0,
        smooth_weight=2.0,
        penalty_weight=60.0,
    )


def _oriented_rect_sdf(
    pts: Any,
    obs_center: Any,
    obs_cos_sin: Any,
    obs_half: Any,
) -> Any:
    rel = pts - obs_center
    cos_t = obs_cos_sin[:, 0]
    sin_t = obs_cos_sin[:, 1]
    lx = rel[:, 0] * cos_t + rel[:, 1] * sin_t
    ly = -rel[:, 0] * sin_t + rel[:, 1] * cos_t
    qx = np.abs(lx) - obs_half[:, 0]
    qy = np.abs(ly) - obs_half[:, 1]
    outside = (qx > 0.0) | (qy > 0.0)
    return vt.cond(
        outside,
        lambda a, b: np.sqrt(np.maximum(a, 0.0) ** 2 + np.maximum(b, 0.0) ** 2),
        lambda a, b: np.maximum(a, b),
        qx,
        qy,
    )


def bspline_smooth_objective(
    cp: Any,
    span_base: Any,
    basis_weights: Any,
    obs_center: Any,
    obs_cos_sin: Any,
    obs_half: Any,
    start_pos: Any,
    goal_pos: Any,
    smooth_weight: float = 2.0,
    anchor_weight: float = 80.0,
) -> Any:
    _, gram_q = quintic_bspline_matrices()
    win = cp[span_base[:, None] + np.arange(6, dtype=np.int32)]
    q_win = np.matmul(gram_q, win)
    jerk = 0.5 * smooth_weight * np.sum(win * q_win)
    end_err = 0.5 * anchor_weight * (
        np.sum((cp[0] - start_pos) ** 2) + np.sum((cp[-1] - goal_pos) ** 2)
    )
    return jerk + end_err


def bspline_clearance_ineq(
    cp: Any,
    span_base: Any,
    basis_weights: Any,
    obs_center: Any,
    obs_cos_sin: Any,
    obs_half: Any,
    start_pos: Any,
    goal_pos: Any,
    clearance: float = 0.45,
) -> Any:
    win = cp[span_base[:, None] + np.arange(6, dtype=np.int32)]
    pts = np.sum(win * basis_weights[:, :, None], axis=1)
    sdf = _oriented_rect_sdf(pts, obs_center, obs_cos_sin, obs_half)
    return clearance - sdf


def bspline_penalty_objective(
    cp: Any,
    span_base: Any,
    basis_weights: Any,
    obs_center: Any,
    obs_cos_sin: Any,
    obs_half: Any,
    start_pos: Any,
    goal_pos: Any,
    smooth_weight: float = 2.0,
    anchor_weight: float = 80.0,
    clearance: float = 0.45,
    penalty_weight: float = 60.0,
) -> Any:
    base_cost = bspline_smooth_objective(
        cp,
        span_base,
        basis_weights,
        obs_center,
        obs_cos_sin,
        obs_half,
        start_pos,
        goal_pos,
        smooth_weight=smooth_weight,
        anchor_weight=anchor_weight,
    )
    viol = np.maximum(
        bspline_clearance_ineq(
            cp,
            span_base,
            basis_weights,
            obs_center,
            obs_cos_sin,
            obs_half,
            start_pos,
            goal_pos,
            clearance=clearance,
        ),
        0.0,
    )
    return base_cost + 0.5 * penalty_weight * np.sum(viol * viol)


def make_bspline_alm_solver(
    scenario: BSplineScenario,
    *,
    max_iter: int = 35,
    inner_max_iter: int = 120,
    tol: float = 1e-4,
    backend: str = "llvm",
) -> vt.AugmentedLagrangian:
    def obj(
        cp: Any,
        span_base: Any,
        basis_weights: Any,
        obs_center: Any,
        obs_cos_sin: Any,
        obs_half: Any,
        start_pos: Any,
        goal_pos: Any,
    ) -> Any:
        return bspline_smooth_objective(
            cp,
            span_base,
            basis_weights,
            obs_center,
            obs_cos_sin,
            obs_half,
            start_pos,
            goal_pos,
            smooth_weight=scenario.smooth_weight,
            anchor_weight=scenario.anchor_weight,
        )

    def ineq(
        cp: Any,
        span_base: Any,
        basis_weights: Any,
        obs_center: Any,
        obs_cos_sin: Any,
        obs_half: Any,
        start_pos: Any,
        goal_pos: Any,
    ) -> Any:
        return bspline_clearance_ineq(
            cp,
            span_base,
            basis_weights,
            obs_center,
            obs_cos_sin,
            obs_half,
            start_pos,
            goal_pos,
            clearance=scenario.clearance,
        )

    dyn = {1: {0: "B"}, 2: {0: "B"}, 3: {0: "B"}, 4: {0: "B"}, 5: {0: "B"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.AugmentedLagrangian(
        obj,
        ineq_fun=ineq,
        bounds=(scenario.cp_lb, scenario.cp_ub),
        inner_solver="lbfgsb",
        inner_max_iter=inner_max_iter,
        init_rho=2.0,
        rho_scale=4.0,
        constraint_tol=tol,
        dynamic_axes=dyn,
        options=opts,
    )


def make_bspline_lbfgsb_solver(
    scenario: BSplineScenario,
    *,
    max_iter: int = 350,
    tol: float = 1e-6,
    backend: str = "llvm",
) -> vt.LBFGSB:
    def obj(
        cp: Any,
        span_base: Any,
        basis_weights: Any,
        obs_center: Any,
        obs_cos_sin: Any,
        obs_half: Any,
        start_pos: Any,
        goal_pos: Any,
    ) -> Any:
        return bspline_penalty_objective(
            cp,
            span_base,
            basis_weights,
            obs_center,
            obs_cos_sin,
            obs_half,
            start_pos,
            goal_pos,
            smooth_weight=scenario.smooth_weight,
            anchor_weight=scenario.anchor_weight,
            clearance=scenario.clearance,
            penalty_weight=scenario.penalty_weight,
        )

    dyn = {1: {0: "B"}, 2: {0: "B"}, 3: {0: "B"}, 4: {0: "B"}, 5: {0: "B"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.LBFGSB(
        obj,
        bounds=(scenario.cp_lb, scenario.cp_ub),
        history_size=12,
        dynamic_axes=dyn,
        options=opts,
    )


def solve_bspline_scenario(
    solver: vt.AugmentedLagrangian | vt.LBFGSB,
    scenario: BSplineScenario,
) -> vt.SolverResult:
    return solver.run(
        scenario.cp_init,
        scenario.span_base,
        scenario.basis_weights,
        scenario.obs_center,
        scenario.obs_cos_sin,
        scenario.obs_half,
        scenario.start_pos,
        scenario.goal_pos,
    )


__all__ = [
    "BSplineScenario",
    "quintic_bspline_matrices",
    "build_bspline_scenario",
    "bspline_smooth_objective",
    "bspline_clearance_ineq",
    "bspline_penalty_objective",
    "make_bspline_alm_solver",
    "make_bspline_lbfgsb_solver",
    "solve_bspline_scenario",
]
