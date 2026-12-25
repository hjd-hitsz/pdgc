from __future__ import annotations

from typing import Any

import numpy as np
from scipy import optimize as sp_opt
from scipy import sparse as sp_sparse
from scipy.sparse import linalg as sp_linalg

import vectro as vt

from .se2_factor_graph import SE2GraphScenario, _wrap_angle, se2_residual_fn


def build_large_se2_pose_graph(
    num_poses: int,
    loop_stride: int = 25,
    seed: int = 2026,
    *,
    huber_delta: float = 0.5,
) -> SE2GraphScenario:
    if num_poses < 3:
        raise ValueError("num_poses must be >= 3")
    if loop_stride < 2:
        raise ValueError("loop_stride must be >= 2")
    rng = np.random.default_rng(seed + num_poses)
    t = np.linspace(0.0, 2.0 * np.pi, num_poses, endpoint=False)
    radius = max(4.0, 0.08 * float(num_poses))
    truth = np.stack([radius * np.cos(t), radius * np.sin(t), t + 0.5 * np.pi], axis=1)
    truth[:, 2] = _wrap_angle(truth[:, 2])
    init_poses = truth + rng.normal(scale=np.array([0.1, 0.1, 0.05]), size=truth.shape)
    init_poses[0] = truth[0]
    init_poses[:, 2] = _wrap_angle(init_poses[:, 2])

    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    for i in range(num_poses):
        j = (i + 1) % num_poses
        key = (min(i, j), max(i, j))
        if key not in seen:
            seen.add(key)
            pairs.append((i, j))

    strides = [loop_stride]
    if num_poses > 2 * loop_stride + 2:
        strides.append(2 * loop_stride)
    for stride in strides:
        if stride >= num_poses:
            continue
        step = max(3, stride // 3)
        for i in range(0, num_poses, step):
            j = (i + stride) % num_poses
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key not in seen:
                seen.add(key)
                pairs.append((i, j))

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
    edge_weight = np.tile(np.array([2.0, 2.0, 4.0], dtype=np.float64), (len(pairs), 1))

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


def make_large_se2_solver(
    solver_kind: str = "lm_sparse",
    *,
    max_iter: int = 80,
    tol: float = 1e-9,
    cg_tol: float = 1e-6,
    cg_max_iter: int | None = None,
    backend: str = "llvm",
) -> vt.LevenbergMarquardt | vt.GaussNewton:
    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}, 4: {0: "E"}}
    opts = vt.SolverOptions(
        max_iter=max_iter, tol=tol, gtol=tol, xtol=0.0, ftol=0.0, backend=backend
    )
    if solver_kind == "lm_sparse":
        return vt.LevenbergMarquardt(
            se2_residual_fn,
            linear_solver="sparse",
            dynamic_axes=dyn,
            static_argnames=("huber_delta",),
            options=opts,
        )
    if solver_kind == "gn_sparse":
        return vt.GaussNewton(
            se2_residual_fn,
            linear_solver="sparse",
            dynamic_axes=dyn,
            static_argnames=("huber_delta",),
            options=opts,
        )
    if solver_kind == "lm_cg":
        return vt.LevenbergMarquardt(
            se2_residual_fn,
            linear_solver="cg",
            cg_tol=cg_tol,
            cg_max_iter=cg_max_iter,
            dynamic_axes=dyn,
            static_argnames=("huber_delta",),
            options=opts,
        )
    raise ValueError(f"Unsupported solver_kind: {solver_kind!r}")


def _se2_eval_res_and_jac(
    poses: np.ndarray,
    sc: SE2GraphScenario,
) -> tuple[np.ndarray, sp_sparse.csc_matrix]:
    v_cnt = poses.shape[0]
    e_cnt = sc.edge_i.size
    n_vars = 3 * v_cnt
    anchor_res = (poses[0] - sc.anchor_pose) * sc.anchor_weight

    pi = poses[sc.edge_i]
    pj = poses[sc.edge_j]
    dx = pj[:, 0] - pi[:, 0]
    dy = pj[:, 1] - pi[:, 1]
    c = np.cos(pi[:, 2])
    s = np.sin(pi[:, 2])
    pred_x = c * dx + s * dy
    pred_y = -s * dx + c * dy
    err_th = _wrap_angle(pj[:, 2] - pi[:, 2] - sc.meas[:, 2])
    wx = sc.edge_weight[:, 0]
    wy = sc.edge_weight[:, 1]
    wth = sc.edge_weight[:, 2]
    raw = np.stack(
        [(pred_x - sc.meas[:, 0]) * wx, (pred_y - sc.meas[:, 1]) * wy, err_th * wth], axis=1
    )
    r2 = np.sum(raw * raw, axis=1)
    delta = sc.huber_delta
    delta_sq = delta * delta
    over = r2 > delta_sq
    scale = np.ones(e_cnt, dtype=np.float64)
    dscale_dr2 = np.zeros(e_cnt, dtype=np.float64)
    if np.any(over):
        z = r2[over]
        rz = np.sqrt(z)
        h = 2.0 * delta * (rz - 0.5 * delta)
        scale[over] = np.sqrt(h / z)
        dh_dz = delta / rz
        dscale_dr2[over] = 0.5 / scale[over] * (dh_dz * z - h) / (z * z)

    edge_res = raw * scale[:, None]
    r_vec = np.concatenate([anchor_res, edge_res.reshape(-1)])

    ji = np.zeros((e_cnt, 3, 3), dtype=np.float64)
    jj = np.zeros((e_cnt, 3, 3), dtype=np.float64)
    ji[:, 0, 0] = -c * wx
    ji[:, 0, 1] = -s * wx
    ji[:, 0, 2] = (-s * dx + c * dy) * wx
    ji[:, 1, 0] = s * wy
    ji[:, 1, 1] = -c * wy
    ji[:, 1, 2] = (-c * dx - s * dy) * wy
    ji[:, 2, 2] = -wth
    jj[:, 0, 0] = c * wx
    jj[:, 0, 1] = s * wx
    jj[:, 1, 0] = -s * wy
    jj[:, 1, 1] = c * wy
    jj[:, 2, 2] = wth

    if np.any(over):
        alpha = (2.0 * dscale_dr2)[:, None, None]
        raw_outer = raw[:, :, None]
        ji = ji * scale[:, None, None] + alpha * raw_outer * np.einsum("ek,ekc->ec", raw, ji)[
            :, None, :
        ]
        jj = jj * scale[:, None, None] + alpha * raw_outer * np.einsum("ek,ekc->ec", raw, jj)[
            :, None, :
        ]

    edge_rows = 3 + (np.arange(e_cnt, dtype=np.int32)[:, None] * 3 + np.arange(3)[None, :])
    cols_i = sc.edge_i[:, None] * 3 + np.arange(3)[None, :]
    cols_j = sc.edge_j[:, None] * 3 + np.arange(3)[None, :]
    rows_anc = np.array([0, 1, 2], dtype=np.int32)
    cols_anc = np.array([0, 1, 2], dtype=np.int32)

    rows = np.concatenate(
        [
            rows_anc,
            np.repeat(edge_rows, 3, axis=1).ravel(),
            np.repeat(edge_rows, 3, axis=1).ravel(),
        ]
    )
    cols = np.concatenate(
        [
            cols_anc,
            np.tile(cols_i, (1, 3)).ravel(),
            np.tile(cols_j, (1, 3)).ravel(),
        ]
    )
    data = np.concatenate([sc.anchor_weight, ji.ravel(), jj.ravel()])
    jac = sp_sparse.csc_matrix((data, (rows, cols)), shape=(3 + 3 * e_cnt, n_vars))
    return r_vec, jac


def solve_large_se2_scipy_gn(
    scenario: SE2GraphScenario,
    *,
    max_iter: int = 50,
    tol: float = 1e-8,
    damping: float = 1e-8,
) -> tuple[np.ndarray, float, int, bool]:
    poses = scenario.init_poses.copy()
    n_vars = poses.size
    eye = sp_sparse.eye(n_vars, format="csc", dtype=np.float64)
    converged = False
    iters = 0
    cost = 0.0
    for k in range(max_iter):
        r_vec, jac = _se2_eval_res_and_jac(poses, scenario)
        cost = 0.5 * float(np.dot(r_vec, r_vec))
        grad = np.asarray(jac.T @ r_vec, dtype=np.float64)
        if float(np.max(np.abs(grad))) <= tol:
            converged = True
            break
        iters = k + 1
        jtj = (jac.T @ jac + damping * eye).tocsc()
        step = np.asarray(sp_linalg.spsolve(jtj, -grad), dtype=np.float64)
        g_dot_p = float(np.dot(grad, step))
        alpha = 1.0
        accepted = False
        for _ in range(12):
            cand = poses + (alpha * step).reshape(poses.shape)
            a_res, e_res = se2_residual_fn(
                cand,
                scenario.edge_i,
                scenario.edge_j,
                scenario.meas,
                scenario.edge_weight,
                scenario.anchor_pose,
                scenario.anchor_weight,
                huber_delta=scenario.huber_delta,
            )
            r_cand = np.concatenate([np.asarray(a_res).ravel(), np.asarray(e_res).ravel()])
            c_cand = 0.5 * float(np.dot(r_cand, r_cand))
            if c_cand <= cost + 1e-4 * alpha * g_dot_p:
                poses = cand
                cost = c_cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return poses, cost, iters, converged


def solve_large_se2_scipy_trf(
    scenario: SE2GraphScenario,
) -> Any:
    sh = scenario.init_poses.shape

    def sp_res_fn(z: np.ndarray) -> np.ndarray:
        a_res, e_res = se2_residual_fn(
            z.reshape(sh),
            scenario.edge_i,
            scenario.edge_j,
            scenario.meas,
            scenario.edge_weight,
            scenario.anchor_pose,
            scenario.anchor_weight,
            huber_delta=scenario.huber_delta,
        )
        return np.concatenate([np.asarray(a_res).ravel(), np.asarray(e_res).ravel()])

    return sp_opt.least_squares(sp_res_fn, scenario.init_poses.reshape(-1), method="trf")


def solve_large_se2_scenario(
    solver: vt.LevenbergMarquardt | vt.GaussNewton,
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
    "build_large_se2_pose_graph",
    "make_large_se2_solver",
    "solve_large_se2_scenario",
    "solve_large_se2_scipy_gn",
    "solve_large_se2_scipy_trf",
]
