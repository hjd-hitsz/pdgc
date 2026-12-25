from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pdgc as pg
from examples.qp_batched_filter import (
    build_batched_cbf_scenario,
    make_batched_cbf_solver,
    solve_batched_cbf_scenario,
)
from examples.qp_bspline_corridor import (
    assemble_corridor_dense_qp,
    bspline_corridor_ineq,
    build_bspline_corridor_scenario,
    make_bspline_corridor_qp,
    make_bspline_corridor_sqp_solver,
    solve_bspline_corridor_qp,
)
from examples.qp_chain_mpc import (
    assemble_chain_mpc_sparse_qp,
    build_chain_mpc_scenario,
    chain_mpc_eq,
    chain_mpc_ineq,
    make_chain_mpc_qp,
    make_mpc_sqp_solver,
    solve_chain_mpc_qp,
)
from examples.quintic_bspline_avoidance import build_bspline_scenario
from examples.rk4_nonlinear_mpc import build_mpc_scenario


def test_qp_bspline_corridor_banded_fused_and_parity() -> None:
    solver = make_bspline_corridor_qp()
    s32 = build_bspline_corridor_scenario(32, num_cp=12)
    plan = solver.compile(
        s32.cp_init, s32.span_base, s32.cp_ref, s32.corridor_idx, s32.corridor_weights,
        s32.corridor_normal, s32.corridor_offset, s32.start_pos, s32.goal_pos,
    )
    assert plan.structure_kind == "banded_fused"
    assert plan.half_bandwidth == 5
    assert plan.kkt_dim({"V": 12, "M": 0}) == 24
    assert plan.kkt_dim({"V": 12, "M": 512}) == 24
    assert plan.kkt_dim({"V": 20, "M": 0}) == 40
    assert plan.kkt_dim({"V": 20, "M": 128}) == 40

    for num_cp, m_n in ((12, 0), (12, 32), (12, 128), (12, 512), (20, 64)):
        sc = build_bspline_corridor_scenario(m_n, num_cp=num_cp)
        res = solve_bspline_corridor_qp(solver, sc)
        assert res.converged and res.status == pg.QPStatus.CONVERGED
        assert res.compile_count == 1
        assert res.ffi_calls == 1
        assert res.python_callbacks == 0
        assert res.execution_mode == "native_fused"
        assert res.x.shape == (num_cp, 2)
        assert np.all(res.x >= sc.cp_lb - 1e-6)
        assert np.all(res.x <= sc.cp_ub + 1e-6)
        if m_n > 0:
            viol = np.asarray(
                bspline_corridor_ineq(
                    res.x, sc.span_base, sc.cp_ref, sc.corridor_idx, sc.corridor_weights,
                    sc.corridor_normal, sc.corridor_offset, sc.start_pos, sc.goal_pos,
                )
            )
            assert float(np.max(viol)) <= 1e-6
    assert solver.cache.stats.compiles == 1

    r32 = solve_bspline_corridor_qp(solver, s32)
    p_d, q_d, a_d, l_d, u_d, lx_d, ux_d = assemble_corridor_dense_qp(s32)
    ref = pg.QP(p_d, q_d, a_d, l_d, u_d, lx_d, ux_d, linear_solver="dense").solve()
    assert ref.converged
    assert np.allclose(r32.x.reshape(-1), ref.x, atol=1e-5)


def test_qp_bspline_corridor_sqp_builder() -> None:
    sc = build_bspline_scenario(16, num_cp=10)
    sqp = make_bspline_corridor_sqp_solver(sc, max_iter=60, tol=1e-4)
    res = sqp.run(
        sc.cp_init, sc.span_base, sc.basis_weights, sc.obs_center,
        sc.obs_cos_sin, sc.obs_half, sc.start_pos, sc.goal_pos,
    )
    assert res.converged
    assert res.compile_count == 1
    assert res.constraint_violation <= 1e-4
    assert res.params.shape == sc.cp_init.shape


def test_qp_chain_mpc_fused_riccati_and_parity() -> None:
    solver = make_chain_mpc_qp()
    s10 = build_chain_mpc_scenario(10)
    plan = solver.compile(
        s10.init_vars, s10.idx_t, s10.f_mat, s10.g_mat, s10.c_vec,
        s10.x_init, s10.x_ref, s10.stage_c, s10.stage_d, s10.stage_b,
    )
    assert plan.structure_kind == "chain_fused"
    assert plan.kkt_dim({"T": 10}) == 11 * 4 + 10 * 2 + 11 * 4

    for h_n in (10, 25, 50):
        sc = build_chain_mpc_scenario(h_n)
        res = solve_chain_mpc_qp(solver, sc)
        assert res.converged and res.status == pg.QPStatus.CONVERGED
        assert res.compile_count == 1
        assert res.ffi_calls == 1
        assert res.python_callbacks == 0
        assert res.execution_mode == "native_fused"
        dyn_res, init_res = chain_mpc_eq(
            res.x, sc.idx_t, sc.f_mat, sc.g_mat, sc.c_vec,
            sc.x_init, sc.x_ref, sc.stage_c, sc.stage_d, sc.stage_b,
        )
        assert float(np.max(np.abs(dyn_res))) <= 1e-6
        assert float(np.max(np.abs(init_res))) <= 1e-6
        in_res = chain_mpc_ineq(
            res.x, sc.idx_t, sc.f_mat, sc.g_mat, sc.c_vec,
            sc.x_init, sc.x_ref, sc.stage_c, sc.stage_d, sc.stage_b,
        )
        assert float(np.max(in_res)) <= 1e-6
        assert np.all(res.x["X"] >= sc.lb_x - 1e-6) and np.all(res.x["X"] <= sc.ub_x + 1e-6)
        assert np.all(res.x["U"] >= sc.lb_u - 1e-6) and np.all(res.x["U"] <= sc.ub_u + 1e-6)
    assert solver.cache.stats.compiles == 1

    r10 = solve_chain_mpc_qp(solver, s10)
    p_s, q_s, a_s, l_s, u_s, lx_s, ux_s = assemble_chain_mpc_sparse_qp(s10)
    ref = pg.QP(p_s, q_s, a_s, l_s, u_s, lx_s, ux_s, linear_solver="qdldl").solve()
    assert ref.converged
    x_flat = np.concatenate([r10.x["X"].reshape(-1), r10.x["U"].reshape(-1)])
    assert np.allclose(x_flat, ref.x, atol=1e-5)


def test_qp_chain_mpc_sqp_builder() -> None:
    sc = build_mpc_scenario(8)
    sqp = make_mpc_sqp_solver(sc, max_iter=40, tol=1e-3)
    res = sqp.run(sc.init_vars, sc.idx_curr, sc.idx_next, sc.x_init, sc.x_goal)
    assert res.converged
    assert res.compile_count == 1
    assert res.constraint_violation <= 1e-3


def test_qp_batched_cbf_filter_dynamic_batch_and_parity() -> None:
    solver = make_batched_cbf_solver()
    for batch_size in (0, 16, 256, 1024):
        sc = build_batched_cbf_scenario(batch_size)
        res = solve_batched_cbf_scenario(solver, sc)
        assert res.python_callbacks == 0
        assert res.execution_mode == "native_fused"
        assert res.x.shape == (batch_size, 4)
        if batch_size == 0:
            assert res.compile_count == 0
            assert res.ffi_calls == 0
            assert res.statuses == ()
        else:
            assert res.compile_count == 1
            assert bool(np.all(res.converged))
            ax = np.einsum("bmj,bj->bm", sc.A, res.x)
            assert float(np.max(ax - sc.u)) <= 1e-6
            assert np.all(res.x >= sc.lx - 1e-6)
            assert np.all(res.x <= sc.ux + 1e-6)

    s16 = build_batched_cbf_scenario(16)
    r16 = solve_batched_cbf_scenario(solver, s16)
    ref0 = pg.QP(s16.P[0], s16.q[0], s16.A[0], s16.l[0], s16.u[0], s16.lx[0], s16.ux[0]).solve()
    assert ref0.converged
    assert np.allclose(r16.x[0], ref0.x, atol=1e-6)


def test_bench_qp_quick_smoke() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env_code = (
        "import json, benchmarks.bench_qp as b; "
        "opt = b.detect_optional_qp_solvers(); "
        "data, chk = b.run_qp_suite(repeats=1, quick=True); "
        "print('SMOKE_JSON:' + json.dumps({'opt': opt, 'keys': sorted(data), 'chk': chk}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", env_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("SMOKE_JSON:")]
    assert len(marker) == 1
    assert "parametric_bspline" in marker[0]
    assert "parametric_chain" in marker[0]
    assert "batched_cbf" in marker[0]
    assert "sqp_vs_alm_slsqp" in marker[0]
    assert "matrix_qp" in marker[0]
