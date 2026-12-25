from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize as sp_opt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.batched_local_ik import (
    batched_ik_objective,
    build_batched_ik_scenario,
    forward_kinematics_4d,
    make_batched_bfgs_ik_solver,
    make_batched_newton_ik_solver,
    solve_batched_ik_scenario,
)
from examples.quintic_bspline_avoidance import (
    bspline_clearance_ineq,
    bspline_penalty_objective,
    bspline_smooth_objective,
    build_bspline_scenario,
    make_bspline_alm_solver,
    make_bspline_lbfgsb_solver,
    solve_bspline_scenario,
)
from examples.rk4_nonlinear_mpc import (
    build_mpc_scenario,
    make_mpc_alm_solver,
    mpc_eq_constraints,
    mpc_objective,
    solve_mpc_scenario,
)
from examples.se2_factor_graph import (
    build_se2_scenario,
    make_se2_lbfgs_solver,
    make_se2_lm_solver,
    make_se2_newton_cg_solver,
    se2_cost_fn,
    se2_residual_fn,
    solve_se2_scenario,
)


def test_quintic_bspline_avoidance_zero_recomp_and_scipy_parity() -> None:
    s32 = build_bspline_scenario(32)
    s128 = build_bspline_scenario(128)
    s0 = build_bspline_scenario(0)

    alm = make_bspline_alm_solver(s32)
    for sc in (s32, s128, s0):
        res = solve_bspline_scenario(alm, sc)
        assert res.converged
        assert res.compile_count == 1
        assert res.python_callbacks == 0
        assert np.all(res.params >= sc.cp_lb - 1e-10)
        assert np.all(res.params <= sc.cp_ub + 1e-10)
        assert res.constraint_violation <= 1e-4
        assert np.all(np.isfinite(res.params))
    assert alm.cache.stats.compiles == 1

    res32 = solve_bspline_scenario(alm, s32)
    cp_shape = s32.cp_init.shape
    ref_slsqp = sp_opt.minimize(
        lambda z: float(
            bspline_smooth_objective(
                z.reshape(cp_shape),
                s32.span_base,
                s32.basis_weights,
                s32.obs_center,
                s32.obs_cos_sin,
                s32.obs_half,
                s32.start_pos,
                s32.goal_pos,
                smooth_weight=s32.smooth_weight,
                anchor_weight=s32.anchor_weight,
            )
        ),
        s32.cp_init.reshape(-1),
        method="SLSQP",
        bounds=list(zip(s32.cp_lb.reshape(-1), s32.cp_ub.reshape(-1))),
        constraints=[
            {
                "type": "ineq",
                "fun": lambda z: -np.asarray(
                    bspline_clearance_ineq(
                        z.reshape(cp_shape),
                        s32.span_base,
                        s32.basis_weights,
                        s32.obs_center,
                        s32.obs_cos_sin,
                        s32.obs_half,
                        s32.start_pos,
                        s32.goal_pos,
                        clearance=s32.clearance,
                    ),
                    dtype=np.float64,
                ),
            }
        ],
        options={"ftol": 1e-8, "maxiter": 300},
    )
    assert ref_slsqp.success
    assert abs(res32.value - float(ref_slsqp.fun)) < 1e-3

    lbfgsb = make_bspline_lbfgsb_solver(s32)
    for sc in (s32, s128, s0):
        res = solve_bspline_scenario(lbfgsb, sc)
        assert res.converged
        assert res.compile_count == 1
        assert res.python_callbacks == 0
        assert np.all(res.params >= sc.cp_lb - 1e-10)
        assert np.all(res.params <= sc.cp_ub + 1e-10)
    assert lbfgsb.cache.stats.compiles == 1

    res_lb32 = solve_bspline_scenario(lbfgsb, s32)
    ref_lb = sp_opt.minimize(
        lambda z: float(
            bspline_penalty_objective(
                z.reshape(cp_shape),
                s32.span_base,
                s32.basis_weights,
                s32.obs_center,
                s32.obs_cos_sin,
                s32.obs_half,
                s32.start_pos,
                s32.goal_pos,
                smooth_weight=s32.smooth_weight,
                anchor_weight=s32.anchor_weight,
                clearance=s32.clearance,
                penalty_weight=s32.penalty_weight,
            )
        ),
        s32.cp_init.reshape(-1),
        method="L-BFGS-B",
        bounds=list(zip(s32.cp_lb.reshape(-1), s32.cp_ub.reshape(-1))),
        options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 350},
    )
    assert ref_lb.success
    assert abs(res_lb32.value - float(ref_lb.fun)) < 1e-5


@pytest.mark.parametrize("linear_solver", ["cg", "dense", "sparse"])
def test_se2_factor_graph_lm_zero_recomp_and_accuracy(linear_solver: str) -> None:
    g1 = build_se2_scenario(12, 18)
    g2 = build_se2_scenario(25, 40)
    g0 = build_se2_scenario(12, 0)

    lm = make_se2_lm_solver(linear_solver=linear_solver)
    for sc in (g1, g2, g0):
        res = solve_se2_scenario(lm, sc)
        assert res.converged
        assert res.compile_count == 1
        assert res.python_callbacks == 0
        assert res.params.shape == sc.init_poses.shape
        if sc.edge_i.size > 0:
            assert np.allclose(res.params[:, :2], sc.truth_poses[:, :2], atol=1e-3)
            ang_diff = np.arctan2(
                np.sin(res.params[:, 2] - sc.truth_poses[:, 2]),
                np.cos(res.params[:, 2] - sc.truth_poses[:, 2]),
            )
            assert np.max(np.abs(ang_diff)) < 1e-3
    assert lm.cache.stats.compiles == 1

    res_g2 = solve_se2_scenario(lm, g2)
    sh = g2.init_poses.shape
    ref = sp_opt.least_squares(
        lambda z: np.concatenate(
            [
                np.asarray(pair[0]).reshape(-1),
                np.asarray(pair[1]).reshape(-1),
            ]
        )
        if (
            pair := se2_residual_fn(
                z.reshape(sh),
                g2.edge_i,
                g2.edge_j,
                g2.meas,
                g2.edge_weight,
                g2.anchor_pose,
                g2.anchor_weight,
                huber_delta=g2.huber_delta,
            )
        )
        else np.empty(0),
        g2.init_poses.reshape(-1),
        method="trf",
    )
    assert ref.success
    assert np.allclose(res_g2.params.reshape(-1), ref.x, atol=1e-3)


def test_se2_factor_graph_lbfgs_and_newton_cg_parity() -> None:
    g1 = build_se2_scenario(12, 18)
    g2 = build_se2_scenario(25, 40)
    g0 = build_se2_scenario(12, 0)

    lbfgs = make_se2_lbfgs_solver()
    ncg = make_se2_newton_cg_solver()
    for solver in (lbfgs, ncg):
        for sc in (g1, g2, g0):
            res = solve_se2_scenario(solver, sc)
            assert res.converged
            assert res.compile_count == 1
            assert res.python_callbacks == 0
            if sc.edge_i.size > 0:
                assert np.allclose(res.params[:, :2], sc.truth_poses[:, :2], atol=1e-3)
        assert solver.cache.stats.compiles == 1

    sh = g2.init_poses.shape
    ref = sp_opt.minimize(
        lambda z: float(
            se2_cost_fn(
                z.reshape(sh),
                g2.edge_i,
                g2.edge_j,
                g2.meas,
                g2.edge_weight,
                g2.anchor_pose,
                g2.anchor_weight,
                huber_delta=g2.huber_delta,
            )
        ),
        g2.init_poses.reshape(-1),
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 400, "maxfun": 40000},
    )
    assert ref.success
    assert abs(solve_se2_scenario(ncg, g2).value - float(ref.fun)) < 1e-6


def test_rk4_nonlinear_mpc_zero_recomp_and_scipy_slsqp_parity() -> None:
    m10 = build_mpc_scenario(10)
    m25 = build_mpc_scenario(25)

    ms_lb = make_mpc_alm_solver(m10, inner_solver="lbfgsb")
    for sc in (m10, m25):
        res = solve_mpc_scenario(ms_lb, sc)
        assert res.converged
        assert res.compile_count == 1
        assert res.python_callbacks == 0
        assert res.constraint_violation <= 1e-4
        assert np.all(res.params["U"] >= sc.lb_vars["U"] - 1e-10)
        assert np.all(res.params["U"] <= sc.ub_vars["U"] + 1e-10)
        assert np.allclose(res.params["X"][0], sc.x_init, atol=1e-4)
        assert np.linalg.norm(res.params["X"][-1, :2] - sc.x_goal[:2]) < 1.0
    assert ms_lb.cache.stats.compiles == 1

    res10 = solve_mpc_scenario(ms_lb, m10)
    n_x = 10 * 4
    z0 = np.concatenate([m10.init_vars["X"].ravel(), m10.init_vars["U"].ravel()])
    lb = np.concatenate(
        [np.tile(m10.lb_vars["X"], (10, 1)).ravel(), np.tile(m10.lb_vars["U"], (9, 1)).ravel()]
    )
    ub = np.concatenate(
        [np.tile(m10.ub_vars["X"], (10, 1)).ravel(), np.tile(m10.ub_vars["U"], (9, 1)).ravel()]
    )
    ref = sp_opt.minimize(
        lambda z: float(
            mpc_objective(
                {"X": z[:n_x].reshape(10, 4), "U": z[n_x:].reshape(9, 2)},
                m10.idx_curr,
                m10.idx_next,
                m10.x_init,
                m10.x_goal,
                m10.dt,
                m10.wheelbase,
            )
        ),
        z0,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[
            {
                "type": "eq",
                "fun": lambda z: np.asarray(
                    mpc_eq_constraints(
                        {"X": z[:n_x].reshape(10, 4), "U": z[n_x:].reshape(9, 2)},
                        m10.idx_curr,
                        m10.idx_next,
                        m10.x_init,
                        m10.x_goal,
                        m10.dt,
                        m10.wheelbase,
                    ),
                    dtype=np.float64,
                ).ravel(),
            }
        ],
        options={"ftol": 1e-8, "maxiter": 250},
    )
    assert ref.success
    assert abs(res10.value - float(ref.fun)) < 1e-3

    ms_ncg = make_mpc_alm_solver(
        m10, inner_solver="newton_cg", max_iter=25, inner_max_iter=30, tol=1e-3
    )
    r_ncg_25 = solve_mpc_scenario(ms_ncg, m25)
    assert r_ncg_25.converged
    assert r_ncg_25.compile_count == 1
    assert r_ncg_25.python_callbacks == 0
    assert r_ncg_25.constraint_violation <= 1e-3
    r_ncg_10 = solve_mpc_scenario(ms_ncg, m10)
    assert r_ncg_10.compile_count == 1
    assert r_ncg_10.python_callbacks == 0
    assert r_ncg_10.constraint_violation <= 1e-3
    assert ms_ncg.cache.stats.compiles == 1


def test_batched_local_ik_zero_recomp_and_scipy_parity() -> None:
    bn = make_batched_newton_ik_solver()
    bb = make_batched_bfgs_ik_solver()

    for batch in (0, 1, 64, 512):
        sc = build_batched_ik_scenario(batch)
        rn = solve_batched_ik_scenario(bn, sc)
        rb = solve_batched_ik_scenario(bb, sc)
        assert rn.converged
        assert rb.converged
        assert rn.compile_count == 1
        assert rb.compile_count == 1
        assert rn.python_callbacks == 0
        assert rb.python_callbacks == 0
        assert rn.params.shape == (batch, 4)
        assert rb.params.shape == (batch, 4)
        if batch > 0:
            fk_n = np.asarray(forward_kinematics_4d(rn.params, sc.link_lengths))
            pos_err = np.linalg.norm(fk_n[:, :2] - sc.target_pose[:, :2], axis=1)
            assert np.max(pos_err) < 0.05
            assert abs(rn.value - rb.value) / max(1.0, rb.value) < 0.02
    assert bn.cache.stats.compiles == 1
    assert bb.cache.stats.compiles == 1

    s64 = build_batched_ik_scenario(64)
    rn64 = solve_batched_ik_scenario(bn, s64)
    sp_total = 0.0
    for idx in range(64):
        tgt_i = s64.target_pose[idx : idx + 1]
        qn_i = s64.q_nom[idx : idx + 1]
        ref = sp_opt.minimize(
            lambda q, t=tgt_i, qn=qn_i: float(
                batched_ik_objective(q[None, :], t, qn, s64.link_lengths)[0]
            ),
            s64.q_init[idx],
            method="L-BFGS-B",
            options={"gtol": 1e-6, "ftol": 1e-12, "maxiter": 120},
        )
        assert ref.success
        sp_total += float(ref.fun)
    assert abs(rn64.value - sp_total) / max(1.0, sp_total) < 0.02
