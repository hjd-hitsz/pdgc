from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize as sp_opt
from scipy import sparse as sp_sparse

from vectro.solvers.base import SolverOptions
from vectro.solvers.least_squares import GaussNewton, LevenbergMarquardt


def _exp_model_res(params: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    return params[0] * np.exp(-params[1] * t) + params[2] - y


def _exp_model_jac(params: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    e = np.exp(-params[1] * t)
    return np.column_stack([e, -params[0] * t * e, np.ones_like(t)])


@pytest.mark.parametrize("linear_mode", ["dense", "sparse", "cg"])
def test_curve_fitting_gn_and_lm_match_scipy(linear_mode: str) -> None:
    t = np.linspace(0.0, 4.0, 40)
    truth = np.array([2.5, 1.3, 0.5])
    rng = np.random.default_rng(11)
    y = truth[0] * np.exp(-truth[1] * t) + truth[2] + 0.01 * rng.normal(size=t.size)
    x0 = np.array([1.0, 0.5, 0.0])

    ref = sp_opt.least_squares(_exp_model_res, x0, args=(t, y))
    opts = SolverOptions(max_iter=100, tol=1e-8, gtol=1e-8)

    gn = GaussNewton(
        _exp_model_res, jac_fun=_exp_model_jac, linear_solver=linear_mode, options=opts
    ).run(x0, t, y)
    assert gn.converged
    assert np.allclose(gn.params, ref.x, atol=1e-5)

    lm = LevenbergMarquardt(
        _exp_model_res, jac_fun=_exp_model_jac, linear_solver=linear_mode, options=opts
    ).run(x0, t, y)
    assert lm.converged
    assert np.allclose(lm.params, ref.x, atol=1e-5)


def test_lm_matrix_free_jvp_vjp_and_bounds_pytree() -> None:
    t = np.linspace(0.0, 3.0, 30)
    y = 2.0 * np.exp(-0.8 * t) + 0.3

    def res_tree(p: dict[str, np.ndarray], tt: np.ndarray, yy: np.ndarray) -> np.ndarray:
        return p["amp"][0] * np.exp(-p["rate"][0] * tt) + p["bias"][0] - yy

    def jvp_tree(
        p: dict[str, np.ndarray], v: dict[str, np.ndarray], tt: np.ndarray, yy: np.ndarray
    ) -> np.ndarray:
        e = np.exp(-p["rate"][0] * tt)
        return v["amp"][0] * e - p["amp"][0] * tt * e * v["rate"][0] + v["bias"][0]

    def vjp_tree(
        p: dict[str, np.ndarray], u: np.ndarray, tt: np.ndarray, yy: np.ndarray
    ) -> dict[str, np.ndarray]:
        e = np.exp(-p["rate"][0] * tt)
        return {
            "amp": np.array([float(np.dot(e, u))]),
            "bias": np.array([float(np.sum(u))]),
            "rate": np.array([float(np.dot(-p["amp"][0] * tt * e, u))]),
        }

    init = {"amp": np.array([0.8]), "rate": np.array([0.2]), "bias": np.array([0.0])}
    lm = LevenbergMarquardt(
        res_tree,
        jvp_fun=jvp_tree,
        vjp_fun=vjp_tree,
        linear_solver="cg",
        options=SolverOptions(max_iter=100, tol=1e-8, gtol=1e-8),
    ).run(init, t, y)
    assert lm.converged
    assert np.isclose(lm.params["amp"][0], 2.0, atol=1e-5)
    assert np.isclose(lm.params["rate"][0], 0.8, atol=1e-5)
    assert np.isclose(lm.params["bias"][0], 0.3, atol=1e-5)

    bounds = ({"amp": 0.0, "rate": 0.0, "bias": 0.5}, {"amp": 1.8, "rate": 2.0, "bias": 1.0})
    lm_b = LevenbergMarquardt(
        res_tree,
        bounds=bounds,
        linear_solver="dense",
        options=SolverOptions(max_iter=120, tol=1e-6, gtol=1e-6),
    ).run(init, t, y)
    assert lm_b.converged
    assert lm_b.params["amp"][0] <= 1.8 + 1e-9
    assert lm_b.params["bias"][0] >= 0.5 - 1e-9


def _pose_graph_residuals(
    poses: np.ndarray,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
    meas: np.ndarray,
    loop_i: np.ndarray,
    loop_j: np.ndarray,
    loop_meas: np.ndarray,
) -> dict[str, np.ndarray]:
    prior = 10.0 * (poses[0] - np.array([0.0, 0.0, 0.0]))

    def edge_block(ii: np.ndarray, jj: np.ndarray, z: np.ndarray) -> np.ndarray:
        if ii.size == 0:
            return np.empty((0, 3), dtype=poses.dtype)
        pi = poses[ii]
        pj = poses[jj]
        c = np.cos(pi[:, 2])
        s = np.sin(pi[:, 2])
        dx = pj[:, 0] - pi[:, 0]
        dy = pj[:, 1] - pi[:, 1]
        rx = c * dx + s * dy - z[:, 0]
        ry = -s * dx + c * dy - z[:, 1]
        dth = pj[:, 2] - pi[:, 2] - z[:, 2]
        rth = np.arctan2(np.sin(dth), np.cos(dth))
        return np.column_stack([rx, ry, rth])

    return {
        "prior": prior,
        "odom": edge_block(edge_i, edge_j, meas),
        "loop": edge_block(loop_i, loop_j, loop_meas),
    }


def _pose_graph_sparse_jac(
    poses: np.ndarray,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
    meas: np.ndarray,
    loop_i: np.ndarray,
    loop_j: np.ndarray,
    loop_meas: np.ndarray,
) -> sp_sparse.csc_matrix:
    n_poses = poses.shape[0]
    n_vars = 3 * n_poses
    n_odom = edge_i.size
    n_loop = loop_i.size
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    def add_block(
        row0: int, ii: np.ndarray, jj: np.ndarray, z: np.ndarray
    ) -> int:
        r_cur = row0
        for k in range(ii.size):
            i = int(ii[k])
            j = int(jj[k])
            xi, yi, ti = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])
            xj, yj = float(poses[j, 0]), float(poses[j, 1])
            c, s = float(np.cos(ti)), float(np.sin(ti))
            dx, dy = xj - xi, yj - yi
            ji = [
                (-c, -s, -s * dx + c * dy),
                (s, -c, -c * dx - s * dy),
                (0.0, 0.0, -1.0),
            ]
            jj_m = [
                (c, s, 0.0),
                (-s, c, 0.0),
                (0.0, 0.0, 1.0),
            ]
            for dr in range(3):
                for dc in range(3):
                    vi = ji[dr][dc]
                    if vi != 0.0:
                        rows.append(r_cur + dr)
                        cols.append(3 * i + dc)
                        vals.append(vi)
                    vj = jj_m[dr][dc]
                    if vj != 0.0:
                        rows.append(r_cur + dr)
                        cols.append(3 * j + dc)
                        vals.append(vj)
            r_cur += 3
        return r_cur

    row_cursor = 0
    row_cursor = add_block(row_cursor, loop_i, loop_j, loop_meas)
    row_cursor = add_block(row_cursor, edge_i, edge_j, meas)
    for d in range(3):
        rows.append(row_cursor + d)
        cols.append(d)
        vals.append(10.0)
    row_cursor += 3
    total_rows = 3 + 3 * n_odom + 3 * n_loop
    return sp_sparse.csc_matrix((vals, (rows, cols)), shape=(total_rows, n_vars))


def test_2d_pose_graph_multi_block_sparse_dense_cg_and_empty_edges() -> None:
    n_poses = 8
    angles = np.linspace(0.0, 2.0 * np.pi, n_poses, endpoint=False)
    radius = 5.0
    truth = np.column_stack([radius * np.cos(angles) - radius, radius * np.sin(angles), angles])

    def rel_pose(p_i: np.ndarray, p_j: np.ndarray) -> np.ndarray:
        c, s = float(np.cos(p_i[2])), float(np.sin(p_i[2]))
        dx, dy = float(p_j[0] - p_i[0]), float(p_j[1] - p_i[1])
        dth = float(p_j[2] - p_i[2])
        return np.array(
            [c * dx + s * dy, -s * dx + c * dy, float(np.arctan2(np.sin(dth), np.cos(dth)))]
        )

    odom_i = np.arange(n_poses - 1, dtype=np.int32)
    odom_j = np.arange(1, n_poses, dtype=np.int32)
    odom_z = np.vstack([rel_pose(truth[i], truth[j]) for i, j in zip(odom_i, odom_j)])

    loop_i = np.array([n_poses - 1, 0], dtype=np.int32)
    loop_j = np.array([0, 4], dtype=np.int32)
    loop_z = np.vstack([rel_pose(truth[i], truth[j]) for i, j in zip(loop_i, loop_j)])

    rng = np.random.default_rng(99)
    init = truth + 0.15 * rng.normal(size=truth.shape)
    init[0] = np.array([0.0, 0.0, 0.0])

    dyn = {
        0: {0: "N"},
        1: {0: "Eo"},
        2: {0: "Eo"},
        3: {0: "Eo"},
        4: {0: "El"},
        5: {0: "El"},
        6: {0: "El"},
    }
    opts = SolverOptions(max_iter=80, tol=1e-8, gtol=1e-8)

    lm_sparse = LevenbergMarquardt(
        _pose_graph_residuals,
        jac_fun=_pose_graph_sparse_jac,
        linear_solver="sparse",
        dynamic_axes=dyn,
        options=opts,
    )
    res_sp = lm_sparse.run(init, odom_i, odom_j, odom_z, loop_i, loop_j, loop_z)
    assert res_sp.converged
    assert res_sp.value < 1e-12
    assert np.allclose(res_sp.params[:, :2], truth[:, :2], atol=1e-4)

    empty_i = np.empty(0, dtype=np.int32)
    empty_z = np.empty((0, 3), dtype=np.float64)
    res_no_loop = lm_sparse.run(init, odom_i, odom_j, odom_z, empty_i, empty_i, empty_z)
    assert res_no_loop.converged
    assert res_no_loop.value < 1e-12
    assert res_no_loop.compile_count == 1
    assert lm_sparse.cache.stats.hits == 1

    gn_cg = GaussNewton(
        _pose_graph_residuals,
        jac_fun=_pose_graph_sparse_jac,
        linear_solver="cg",
        dynamic_axes=dyn,
        options=opts,
    ).run(init, odom_i, odom_j, odom_z, loop_i, loop_j, loop_z)
    assert gn_cg.converged
    assert gn_cg.value < 1e-10

    def flat_ref(x_flat: np.ndarray) -> np.ndarray:
        blocks = _pose_graph_residuals(
            x_flat.reshape(n_poses, 3), odom_i, odom_j, odom_z, loop_i, loop_j, loop_z
        )
        return np.concatenate(
            [blocks["loop"].reshape(-1), blocks["odom"].reshape(-1), blocks["prior"]]
        )

    ref = sp_opt.least_squares(flat_ref, init.reshape(-1))
    assert np.allclose(res_sp.params.reshape(-1), ref.x, atol=1e-4)


def test_all_empty_residuals_zero_edges() -> None:
    def empty_res(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
        return np.empty((edges.shape[0], 2), dtype=x.dtype)

    x0 = np.array([1.0, 2.0])
    edges0 = np.empty((0, 2), dtype=np.float64)
    opts_py = SolverOptions(backend="python")
    for solver in (
        GaussNewton(empty_res, dynamic_axes={1: {0: "E"}}, options=opts_py),
        LevenbergMarquardt(empty_res, dynamic_axes={1: {0: "E"}}, options=opts_py),
    ):
        res = solver.run(x0, edges0)
        assert res.converged
        assert res.value == 0.0
        assert res.num_iters == 0
        assert np.allclose(res.params, x0)
