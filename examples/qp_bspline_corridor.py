from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import pdgc as pg
from examples.quintic_bspline_avoidance import (
    BSplineScenario,
    bspline_clearance_ineq,
    bspline_smooth_objective,
    build_bspline_scenario,
    quintic_bspline_matrices,
)


@dataclass(frozen=True)
class BSplineCorridorScenario:
    cp_init: np.ndarray
    cp_ref: np.ndarray
    cp_lb: np.ndarray
    cp_ub: np.ndarray
    span_base: np.ndarray
    corridor_idx: np.ndarray
    corridor_weights: np.ndarray
    corridor_normal: np.ndarray
    corridor_offset: np.ndarray
    start_pos: np.ndarray
    goal_pos: np.ndarray
    smooth_weight: float
    anchor_weight: float
    reg_weight: float


def build_bspline_corridor_scenario(
    num_constraints: int,
    num_cp: int = 16,
    *,
    corridor_half_width: float = 0.65,
    seed: int = 7,
) -> BSplineCorridorScenario:
    if num_cp < 6:
        raise ValueError("num_cp must be >= 6")
    if num_constraints < 0:
        raise ValueError("num_constraints must be >= 0")

    rng = np.random.default_rng(seed)
    t_cp = np.linspace(0.0, 1.0, num_cp)
    cp_ref = np.stack([10.0 * t_cp, 1.2 * np.sin(np.pi * t_cp)], axis=1).astype(np.float64)
    cp_init = cp_ref.copy()
    cp_lb = np.tile(np.array([-2.0, -5.0], dtype=np.float64), (num_cp, 1))
    cp_ub = np.tile(np.array([12.0, 5.0], dtype=np.float64), (num_cp, 1))
    basis, _ = quintic_bspline_matrices()
    num_spans = num_cp - 5
    span_base = np.arange(num_spans, dtype=np.int32)

    if num_constraints == 0:
        corridor_idx = np.empty((0,), dtype=np.int32)
        corridor_weights = np.empty((0, 6), dtype=np.float64)
        corridor_normal = np.empty((0, 2), dtype=np.float64)
        corridor_offset = np.empty((0,), dtype=np.float64)
    else:
        s_grid = np.linspace(0.0, float(num_spans) - 1e-6, num_constraints)
        corridor_idx = np.floor(s_grid).astype(np.int32)
        u = s_grid - np.floor(s_grid)
        u_pow = np.stack([np.ones_like(u), u, u**2, u**3, u**4, u**5], axis=1)
        corridor_weights = np.ascontiguousarray(u_pow @ basis, dtype=np.float64)

        win_ref = cp_ref[corridor_idx[:, None] + np.arange(6, dtype=np.int32)]
        pts_ref = np.sum(win_ref * corridor_weights[:, :, None], axis=1)
        angles = rng.uniform(0.0, 2.0 * np.pi, size=num_constraints)
        corridor_normal = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float64)
        bias = np.where(np.arange(num_constraints) % 5 == 0, 0.2, corridor_half_width)
        corridor_offset = (
            np.sum(corridor_normal * pts_ref, axis=1) + bias.astype(np.float64)
        ).astype(np.float64)

    return BSplineCorridorScenario(
        cp_init=cp_init,
        cp_ref=cp_ref,
        cp_lb=cp_lb,
        cp_ub=cp_ub,
        span_base=span_base,
        corridor_idx=corridor_idx,
        corridor_weights=corridor_weights,
        corridor_normal=corridor_normal,
        corridor_offset=corridor_offset,
        start_pos=np.array([0.0, 0.0], dtype=np.float64),
        goal_pos=np.array([10.0, 0.0], dtype=np.float64),
        smooth_weight=4.0,
        anchor_weight=80.0,
        reg_weight=0.25,
    )


def bspline_corridor_objective(
    cp: Any,
    span_base: Any,
    cp_ref: Any,
    corridor_idx: Any,
    corridor_weights: Any,
    corridor_normal: Any,
    corridor_offset: Any,
    start_pos: Any,
    goal_pos: Any,
    smooth_weight: float = 4.0,
    anchor_weight: float = 80.0,
    reg_weight: float = 0.25,
) -> Any:
    _, gram_q = quintic_bspline_matrices()
    win = cp[span_base[:, None] + np.arange(6, dtype=np.int32)]
    q_win = np.matmul(gram_q, win)
    jerk = 0.5 * smooth_weight * np.sum(win * q_win)
    reg = 0.5 * reg_weight * np.sum((cp - cp_ref) ** 2)
    end_err = 0.5 * anchor_weight * (
        np.sum((cp[0] - start_pos) ** 2) + np.sum((cp[-1] - goal_pos) ** 2)
    )
    return jerk + reg + end_err


def bspline_corridor_ineq(
    cp: Any,
    span_base: Any,
    cp_ref: Any,
    corridor_idx: Any,
    corridor_weights: Any,
    corridor_normal: Any,
    corridor_offset: Any,
    start_pos: Any,
    goal_pos: Any,
) -> Any:
    win = cp[corridor_idx[:, None] + np.arange(6, dtype=np.int32)]
    pts = np.sum(win * corridor_weights[:, :, None], axis=1)
    return np.sum(corridor_normal * pts, axis=1) - corridor_offset


def make_bspline_corridor_qp(
    *,
    smooth_weight: float = 4.0,
    anchor_weight: float = 80.0,
    reg_weight: float = 0.25,
    eps_abs: float = 1e-8,
    eps_rel: float = 1e-8,
    max_outer: int = 80,
    max_inner: int = 50,
) -> pg.ParametricQP:
    def obj(
        cp: Any,
        span_base: Any,
        cp_ref: Any,
        corridor_idx: Any,
        corridor_weights: Any,
        corridor_normal: Any,
        corridor_offset: Any,
        start_pos: Any,
        goal_pos: Any,
    ) -> Any:
        return bspline_corridor_objective(
            cp,
            span_base,
            cp_ref,
            corridor_idx,
            corridor_weights,
            corridor_normal,
            corridor_offset,
            start_pos,
            goal_pos,
            smooth_weight=smooth_weight,
            anchor_weight=anchor_weight,
            reg_weight=reg_weight,
        )

    dyn = {
        0: {0: "V"},
        1: {0: "K"},
        2: {0: "V"},
        3: {0: "M"},
        4: {0: "M"},
        5: {0: "M"},
        6: {0: "M"},
    }
    return pg.ParametricQP(
        obj,
        ineq_fun=bspline_corridor_ineq,
        bounds=(
            lambda *_r: np.array([-2.0, -5.0], dtype=np.float64),
            lambda *_r: np.array([12.0, 5.0], dtype=np.float64),
        ),
        dynamic_axes=dyn,
        eps_abs=eps_abs,
        eps_rel=eps_rel,
        max_outer=max_outer,
        max_inner=max_inner,
    )


def solve_bspline_corridor_qp(
    solver: pg.ParametricQP,
    scenario: BSplineCorridorScenario,
    *,
    warm_start: pg.QPWarmStart | None = None,
) -> pg.QPResult:
    return solver.run(
        scenario.cp_init,
        scenario.span_base,
        scenario.cp_ref,
        scenario.corridor_idx,
        scenario.corridor_weights,
        scenario.corridor_normal,
        scenario.corridor_offset,
        scenario.start_pos,
        scenario.goal_pos,
        warm_start=warm_start,
    )


def assemble_corridor_dense_qp(
    scenario: BSplineCorridorScenario,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_cp = int(scenario.cp_init.shape[0])
    n = num_cp * 2
    _, gram_q = quintic_bspline_matrices()
    p_mat = scenario.reg_weight * np.eye(n, dtype=np.float64)
    for base in scenario.span_base:
        b = int(base)
        for r in range(6):
            for c in range(6):
                val = scenario.smooth_weight * gram_q[r, c]
                p_mat[2 * (b + r), 2 * (b + c)] += val
                p_mat[2 * (b + r) + 1, 2 * (b + c) + 1] += val
    p_mat[0, 0] += scenario.anchor_weight
    p_mat[1, 1] += scenario.anchor_weight
    p_mat[n - 2, n - 2] += scenario.anchor_weight
    p_mat[n - 1, n - 1] += scenario.anchor_weight

    q_vec = -scenario.reg_weight * scenario.cp_ref.reshape(-1).copy()
    q_vec[0:2] -= scenario.anchor_weight * scenario.start_pos
    q_vec[n - 2 : n] -= scenario.anchor_weight * scenario.goal_pos

    m = int(scenario.corridor_idx.shape[0])
    a_mat = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        b = int(scenario.corridor_idx[i])
        nx, ny = float(scenario.corridor_normal[i, 0]), float(scenario.corridor_normal[i, 1])
        for k in range(6):
            wk = float(scenario.corridor_weights[i, k])
            a_mat[i, 2 * (b + k)] = wk * nx
            a_mat[i, 2 * (b + k) + 1] = wk * ny
    l_vec = np.full(m, -np.inf, dtype=np.float64)
    u_vec = scenario.corridor_offset.copy()
    lx = scenario.cp_lb.reshape(-1).copy()
    ux = scenario.cp_ub.reshape(-1).copy()
    return p_mat, q_vec, a_mat, l_vec, u_vec, lx, ux


def make_bspline_corridor_sqp_solver(
    scenario: BSplineScenario | None = None,
    *,
    max_iter: int = 80,
    tol: float = 1e-5,
    backend: str = "llvm",
) -> pg.SQP:
    sc = build_bspline_scenario(32) if scenario is None else scenario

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
            smooth_weight=sc.smooth_weight,
            anchor_weight=sc.anchor_weight,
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
            clearance=sc.clearance,
        )

    dyn = {0: {0: "V"}, 1: {0: "B"}, 2: {0: "B"}, 3: {0: "B"}, 4: {0: "B"}, 5: {0: "B"}}
    opts = pg.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return pg.SQP(
        obj,
        ineq_fun=ineq,
        bounds=(
            np.array([-2.0, -5.0], dtype=np.float64),
            np.array([12.0, 5.0], dtype=np.float64),
        ),
        constraint_tol=tol,
        dynamic_axes=dyn,
        options=opts,
    )


__all__ = [
    "BSplineCorridorScenario",
    "build_bspline_corridor_scenario",
    "bspline_corridor_objective",
    "bspline_corridor_ineq",
    "make_bspline_corridor_qp",
    "solve_bspline_corridor_qp",
    "assemble_corridor_dense_qp",
    "make_bspline_corridor_sqp_solver",
]
