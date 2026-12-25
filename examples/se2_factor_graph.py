from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import vectro as vt


@dataclass(frozen=True)
class SE2GraphScenario:
    truth_poses: np.ndarray
    init_poses: np.ndarray
    edge_i: np.ndarray
    edge_j: np.ndarray
    meas: np.ndarray
    edge_weight: np.ndarray
    anchor_pose: np.ndarray
    anchor_weight: np.ndarray
    huber_delta: float


def _wrap_angle(theta: Any) -> Any:
    return np.arctan2(np.sin(theta), np.cos(theta))


def build_se2_scenario(
    num_vertices: int,
    num_edges: int,
    *,
    seed: int = 42,
    huber_delta: float = 0.5,
) -> SE2GraphScenario:
    if num_vertices < 2:
        raise ValueError("num_vertices must be >= 2")
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, num_vertices, endpoint=False)
    radius = 4.0
    truth = np.stack([radius * np.cos(t), radius * np.sin(t), t + 0.5 * np.pi], axis=1)
    truth[:, 2] = _wrap_angle(truth[:, 2])
    noise_init = rng.normal(scale=np.array([0.15, 0.15, 0.08]), size=truth.shape)
    init_poses = truth + noise_init
    init_poses[0] = truth[0]
    init_poses[:, 2] = _wrap_angle(init_poses[:, 2])

    pairs: list[tuple[int, int]] = []
    if num_edges > 0:
        for idx in range(min(num_edges, num_vertices - 1)):
            pairs.append((idx, idx + 1))
        if num_edges >= num_vertices:
            pairs.append((num_vertices - 1, 0))
        extra_needed = num_edges - len(pairs)
        stride = 2
        offset = 0
        while extra_needed > 0:
            i = offset % num_vertices
            j = (i + stride) % num_vertices
            if i != j and (i, j) not in pairs and (j, i) not in pairs:
                pairs.append((i, j))
                extra_needed -= 1
            offset += 1
            if offset >= num_vertices:
                offset = 0
                stride += 1
        edge_i = np.array([p[0] for p in pairs], dtype=np.int32)
        edge_j = np.array([p[1] for p in pairs], dtype=np.int32)
        dx = truth[edge_j, 0] - truth[edge_i, 0]
        dy = truth[edge_j, 1] - truth[edge_i, 1]
        c = np.cos(truth[edge_i, 2])
        s = np.sin(truth[edge_i, 2])
        meas = np.stack(
            [c * dx + s * dy, -s * dx + c * dy, _wrap_angle(truth[edge_j, 2] - truth[edge_i, 2])],
            axis=1,
        ).astype(np.float64)
        edge_weight = np.tile(np.array([2.0, 2.0, 4.0], dtype=np.float64), (num_edges, 1))
    else:
        edge_i = np.empty((0,), dtype=np.int32)
        edge_j = np.empty((0,), dtype=np.int32)
        meas = np.empty((0, 3), dtype=np.float64)
        edge_weight = np.empty((0, 3), dtype=np.float64)

    return SE2GraphScenario(
        truth_poses=truth.astype(np.float64),
        init_poses=init_poses.astype(np.float64),
        edge_i=edge_i,
        edge_j=edge_j,
        meas=meas,
        edge_weight=edge_weight,
        anchor_pose=truth[0].astype(np.float64),
        anchor_weight=np.array([10.0, 10.0, 10.0], dtype=np.float64),
        huber_delta=huber_delta,
    )


def _se2_edge_residuals(
    poses: Any,
    edge_i: Any,
    edge_j: Any,
    meas: Any,
    edge_weight: Any,
    huber_delta: float,
) -> Any:
    pi = poses[edge_i]
    pj = poses[edge_j]
    dx = pj[:, 0] - pi[:, 0]
    dy = pj[:, 1] - pi[:, 1]
    c = np.cos(pi[:, 2])
    s = np.sin(pi[:, 2])
    pred_x = c * dx + s * dy
    pred_y = -s * dx + c * dy
    err_th = _wrap_angle(pj[:, 2] - pi[:, 2] - meas[:, 2])
    raw = np.stack(
        [
            (pred_x - meas[:, 0]) * edge_weight[:, 0],
            (pred_y - meas[:, 1]) * edge_weight[:, 1],
            err_th * edge_weight[:, 2],
        ],
        axis=1,
    )
    r2 = np.sum(raw * raw, axis=1)
    delta_sq = huber_delta * huber_delta
    scale = vt.cond(
        r2 <= delta_sq,
        lambda z: np.ones_like(z),
        lambda z: np.sqrt(2.0 * huber_delta * (np.sqrt(z) - 0.5 * huber_delta) / z),
        r2,
    )
    return raw * scale[:, None]


def se2_residual_fn(
    poses: Any,
    edge_i: Any,
    edge_j: Any,
    meas: Any,
    edge_weight: Any,
    anchor_pose: Any,
    anchor_weight: Any,
    huber_delta: float = 0.5,
) -> tuple[Any, Any]:
    edge_res = _se2_edge_residuals(poses, edge_i, edge_j, meas, edge_weight, huber_delta)
    anchor_res = (poses[0] - anchor_pose) * anchor_weight
    return (anchor_res, edge_res)


def se2_cost_fn(
    poses: Any,
    edge_i: Any,
    edge_j: Any,
    meas: Any,
    edge_weight: Any,
    anchor_pose: Any,
    anchor_weight: Any,
    huber_delta: float = 0.5,
) -> Any:
    anchor_res, edge_res = se2_residual_fn(
        poses, edge_i, edge_j, meas, edge_weight, anchor_pose, anchor_weight, huber_delta
    )
    return 0.5 * (np.sum(anchor_res * anchor_res) + np.sum(edge_res * edge_res))


def make_se2_lm_solver(
    *,
    linear_solver: str = "cg",
    max_iter: int = 80,
    tol: float = 1e-6,
    backend: str = "llvm",
) -> vt.LevenbergMarquardt:
    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}, 4: {0: "E"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.LevenbergMarquardt(
        se2_residual_fn,
        linear_solver=linear_solver,
        dynamic_axes=dyn,
        static_argnames=("huber_delta",),
        options=opts,
    )


def make_se2_lbfgs_solver(
    *,
    max_iter: int = 400,
    tol: float = 1e-6,
    backend: str = "llvm",
) -> vt.LBFGS:
    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}, 4: {0: "E"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.LBFGS(
        se2_cost_fn,
        history_size=12,
        dynamic_axes=dyn,
        static_argnames=("huber_delta",),
        options=opts,
    )


def make_se2_newton_cg_solver(
    *,
    max_iter: int = 80,
    tol: float = 1e-6,
    backend: str = "llvm",
) -> vt.NewtonCG:
    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}, 4: {0: "E"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend=backend)
    return vt.NewtonCG(
        se2_cost_fn,
        dynamic_axes=dyn,
        static_argnames=("huber_delta",),
        options=opts,
    )


def solve_se2_scenario(
    solver: vt.LevenbergMarquardt | vt.LBFGS | vt.NewtonCG,
    scenario: SE2GraphScenario,
) -> vt.SolverResult:
    return solver.run(
        scenario.init_poses,
        scenario.edge_i,
        scenario.edge_j,
        scenario.meas,
        scenario.edge_weight,
        scenario.anchor_pose,
        scenario.anchor_weight,
    )


__all__ = [
    "SE2GraphScenario",
    "build_se2_scenario",
    "se2_residual_fn",
    "se2_cost_fn",
    "make_se2_lm_solver",
    "make_se2_lbfgs_solver",
    "make_se2_newton_cg_solver",
    "solve_se2_scenario",
]
