from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import sparse as sp_sparse
from scipy.optimize import linprog, minimize

from pdgc.compiler.passes._sparse_symbolic import analyze_block_sparse_pattern
from pdgc.config import RuntimeConfig, thread_limits
from pdgc.solvers.constrained.qp import DefaultQPSubsolver, QPSubproblem
from pdgc.solvers.qp._native_qp_runner import _NativeQPRegistry
from pdgc.solvers.qp.batched import BatchedQP
from pdgc.solvers.qp.solver import QP
from pdgc.solvers.qp.types import QPOptions, QPProblem, QPStatus, QPWarmStart


def _kkt_res(
    P: np.ndarray, q: np.ndarray, A: np.ndarray,
    l: np.ndarray, u: np.ndarray, lx: np.ndarray, ux: np.ndarray,
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
) -> tuple[float, float]:
    ax = A @ x if A.shape[0] > 0 else np.empty(0, dtype=x.dtype)
    pr_a = float(np.max(np.abs(ax - np.clip(ax, l, u)))) if ax.size > 0 else 0.0
    pr_x = float(np.max(np.abs(x - np.clip(x, lx, ux)))) if x.size > 0 else 0.0
    grad = P @ x + q + z
    if A.shape[0] > 0:
        grad = grad + A.T @ y
    dr = float(np.max(np.abs(grad))) if grad.size > 0 else 0.0
    return max(pr_a, pr_x), dr


def _rand_spd_and_feas(
    seed: int, n: int, m_eq: int, m_in: int, dt: np.dtype
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    b_m = rng.standard_normal((n, n))
    P = (b_m.T @ b_m / max(n, 1) + 0.5 * np.eye(n)).astype(dt)
    q = rng.standard_normal(n).astype(dt)
    m = m_eq + m_in
    A = rng.standard_normal((m, n)).astype(dt)
    xf = rng.uniform(-0.5, 0.5, size=n)
    axf = A @ xf
    l, u = np.full(m, -np.inf, dtype=dt), np.full(m, np.inf, dtype=dt)
    l[:m_eq] = u[:m_eq] = axf[:m_eq]
    if m_in > 0:
        u[m_eq:] = axf[m_eq:] + 0.25
        if m_in > 1:
            l[m_eq + 1 :] = axf[m_eq + 1 :] - 0.2
    lx, ux = np.full(n, -1.0, dtype=dt), np.full(n, 1.0, dtype=dt)
    return P, q, A, l, u, lx, ux


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_qp_dense_accuracy_caching_kkt_and_edge_cases(dtype: type[np.floating[Any]]) -> None:
    dt = np.dtype(dtype)
    eps = 1e-9 if dt == np.float64 else 1e-4
    tol = 1e-7 if dt == np.float64 else 3e-3
    sd = 1e-6 if dt == np.float64 else 1e-4

    P1, q1, A1, l1, u1, lx1, ux1 = _rand_spd_and_feas(11, 6, 2, 3, dt)
    r1 = QP(
        P1, q1, A1, l1, u1, lx1, ux1,
        eps_abs=eps, eps_rel=eps, sigma_init=sd, delta_init=sd,
    ).solve(retain_kkt=True)
    c_after_1 = _NativeQPRegistry._dense_cache.stats.compiles
    assert r1.converged and r1.status == QPStatus.CONVERGED
    assert r1.execution_mode == "native_fused" and r1.ffi_calls == 1 and r1.python_callbacks == 0
    assert r1.compile_count == 1 and r1.kkt_cache is not None
    l_out, dinv_out = r1.kkt_cache
    assert l_out.shape == (8, 8) and dinv_out.shape == (8,)
    assert np.all(dinv_out[:6] > 0) and np.all(dinv_out[6:] < 0)
    pr, dr = _kkt_res(P1, q1, A1, l1, u1, lx1, ux1, r1.x, r1.y, r1.z)
    assert pr < tol and dr < tol and r1.active_in[0] == 2 and r1.active_in[1] == 2

    P2, q2, A2, l2, u2, lx2, ux2 = _rand_spd_and_feas(29, 14, 3, 5, dt)
    prob2 = QPProblem(P=P2, q=q2, A=A2, l=l2, u=u2, lx=lx2, ux=ux2)
    r2 = QP(
        prob2, options=QPOptions(eps_abs=eps, eps_rel=eps, sigma_init=sd, delta_init=sd)
    ).solve()
    assert _NativeQPRegistry._dense_cache.stats.compiles == c_after_1
    assert r2.converged and r2.compile_count == 1 and r2.kkt_cache is None
    pr2, dr2 = _kkt_res(P2, q2, A2, l2, u2, lx2, ux2, r2.x, r2.y, r2.z)
    assert pr2 < tol and dr2 < tol

    if dt == np.float64:
        cons: list[dict[str, Any]] = [
            {"type": "eq", "fun": lambda xv: A1[:2] @ xv - l1[:2], "jac": lambda xv: A1[:2]}
        ]
        for i in range(2, 5):
            cons.append({
                "type": "ineq", "fun": lambda xv, idx=i: u1[idx] - A1[idx] @ xv,
                "jac": lambda xv, idx=i: -A1[idx],
            })
            if np.isfinite(l1[i]):
                cons.append({
                    "type": "ineq", "fun": lambda xv, idx=i: A1[idx] @ xv - l1[idx],
                    "jac": lambda xv, idx=i: A1[idx],
                })
        bnds = [(float(lx1[j]), float(ux1[j])) for j in range(6)]
        ref = minimize(
            lambda xv: 0.5 * float(xv @ (P1 @ xv)) + float(q1 @ xv), np.zeros(6),
            jac=lambda xv: P1 @ xv + q1, bounds=bnds, constraints=cons, method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 400},
        )
        assert ref.success and np.allclose(r1.x, ref.x, atol=1e-5)

        rw = QP(P1, q1, A1, l1, u1, lx1, ux1, eps_abs=1e-8, eps_rel=1e-8).solve(
            warm_start=QPWarmStart(x=r1.x, y=r1.y, z=r1.z)
        )
        assert rw.converged and rw.num_outer_iters == 0 and rw.num_inner_iters == 0

        q_lp = np.array([1.0, 2.0, -3.0])
        a_lp = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]])
        r_lp = QP(
            np.zeros((3, 3)), q_lp, a_lp, np.array([1.0, -np.inf]), np.array([4.0, 1.0]),
            np.zeros(3), np.full(3, 2.0), eps_abs=1e-9, eps_rel=1e-9,
        ).solve()
        ref_lp = linprog(
            q_lp, A_ub=np.vstack([a_lp, -a_lp[:1]]), b_ub=np.array([4.0, 1.0, -1.0]),
            bounds=[(0.0, 2.0)] * 3, method="highs",
        )
        assert r_lp.converged and ref_lp.success and np.allclose(r_lp.x, ref_lp.x, atol=1e-6)

        r_m0 = QP(
            np.diag([2.0, 4.0]), np.array([-4.0, -4.0]), lx=np.zeros(2), ux=[1.0, 0.5]
        ).solve()
        assert r_m0.converged and np.allclose(r_m0.x, [1.0, 0.5], atol=1e-8)
        r_n0_ok = QP(
            np.empty((0, 0)), np.empty(0), np.empty((2, 0)), np.array([-1.0, 0.0]), [1.0, 0.0]
        ).solve()
        assert r_n0_ok.converged and r_n0_ok.ffi_calls == 0 and r_n0_ok.active_in[1] == 2
        r_n0_inf = QP(
            np.empty((0, 0)), np.empty(0), np.empty((1, 0)), np.array([1.0]), [2.0]
        ).solve()
        assert r_n0_inf.status == QPStatus.PRIMAL_INFEASIBLE
        r_pi = QP(
            np.eye(2), np.zeros(2), np.array([[1.0, 0.0], [1.0, 0.0]]),
            np.array([2.0, -np.inf]), np.array([np.inf, 1.0]),
        ).solve()
        r_di = QP(np.zeros((2, 2)), np.array([-1.0, 0.0]), lx=np.array([0.0, -np.inf])).solve()
        r_be = QP(np.eye(2), np.zeros(2), np.array([[1.0, 0.0]]), [2.0], [1.0]).solve()
        assert r_pi.status == QPStatus.PRIMAL_INFEASIBLE
        assert r_di.status == QPStatus.DUAL_INFEASIBLE and r_be.status == QPStatus.BOUNDS_ERROR


def test_qp_sparse_formats_update_admm_cache_and_sym_reuse() -> None:
    rng = np.random.default_rng(77)
    n, m = 24, 10
    rm = sp_sparse.csc_matrix(np.where(rng.random((n, n)) < 0.2, rng.standard_normal((n, n)), 0.0))
    p_mat = sp_sparse.csc_matrix(rm.T @ rm + sp_sparse.eye(n))
    a_mat = sp_sparse.csc_matrix(
        np.where(rng.random((m, n)) < 0.25, rng.standard_normal((m, n)), 0.0)
    )
    q1, q2 = rng.standard_normal(n), rng.standard_normal(n)
    l_v, u_v = np.full(m, -0.8), np.full(m, 0.8)
    l_v[0] = u_v[0] = 0.1
    lx_v, ux_v = np.full(n, -1.5), np.full(n, 1.5)

    for fmt in (sp_sparse.csc_matrix, sp_sparse.csr_matrix, sp_sparse.coo_matrix):
        r_f = QP(fmt(p_mat), q1, fmt(a_mat), l_v, u_v, lx_v, ux_v).solve(retain_kkt=True)
        assert r_f.converged and r_f.execution_mode == "native_fused" and r_f.ffi_calls == 1
        assert r_f.kkt_cache is not None and len(r_f.kkt_cache) == 3
        pr, dr = _kkt_res(
            p_mat.toarray(), q1, a_mat.toarray(), l_v, u_v, lx_v, ux_v, r_f.x, r_f.y, r_f.z
        )
        assert pr < 1e-7 and dr < 1e-7

    c_before = _NativeQPRegistry._sparse_cache.stats.compiles
    qp_ad = QP(
        p_mat, q1, a_mat, l_v, u_v, lx_v, ux_v,
        solve_mode="admm_polish", eps_abs=1e-9, eps_rel=1e-9,
    )
    ra1 = qp_ad.solve()
    assert _NativeQPRegistry._sparse_cache.stats.compiles == c_before
    assert ra1.converged and qp_ad._factor_valid == 1
    sym_orig = qp_ad._sym_kkt
    assert sym_orig is not None

    qp_ad.update(q=q2, l=l_v, u=u_v, lx=lx_v, ux=ux_v)
    assert qp_ad._factor_valid == 1
    ra2 = qp_ad.solve()
    ref2 = QP(p_mat, q2, a_mat, l_v, u_v, lx_v, ux_v, eps_abs=1e-9, eps_rel=1e-9).solve()
    assert ra2.converged and np.allclose(ra2.x, ref2.x, atol=1e-7) and qp_ad._sym_kkt is sym_orig

    assert qp_ad._p_csc is not None and qp_ad._a_csc is not None
    p_data_new = qp_ad._p_csc.data * 1.5
    a_data_new = qp_ad._a_csc.data * 0.9
    qp_ad.update(P_data=p_data_new, A_data=a_data_new)
    assert qp_ad._factor_valid == 0 and qp_ad._sym_kkt is sym_orig
    ra3 = qp_ad.solve()
    assert ra3.converged and qp_ad._factor_valid == 1 and qp_ad._sym_kkt is sym_orig

    p_new = sp_sparse.csc_matrix(p_mat + 0.3 * sp_sparse.eye(n) + sp_sparse.diags(
        np.ones(n - 1), offsets=1, format="csc"
    ) * 0.05)
    p_new = sp_sparse.csc_matrix(0.5 * (p_new + p_new.T))
    qp_ad.update(P=p_new)
    assert qp_ad._factor_valid == 0
    ra4 = qp_ad.solve()
    assert ra4.converged and qp_ad._sym_kkt is not sym_orig
    pr4, dr4 = _kkt_res(
        p_new.toarray(), q2, qp_ad._a_csc.toarray(), l_v, u_v, lx_v, ux_v, ra4.x, ra4.y, ra4.z
    )
    assert pr4 < 1e-7 and dr4 < 1e-7

    ra_dense_auto = QP(
        p_mat.toarray(), q1, a_mat.toarray(), l_v, u_v, lx_v, ux_v, solve_mode="admm_polish"
    ).solve()
    assert ra_dense_auto.converged and np.allclose(ra_dense_auto.x, ra1.x, atol=1e-6)


def test_qp_structured_banded_block_sparse_and_chain_eq() -> None:
    d, b = 3, 1
    c_b0 = _NativeQPRegistry._banded_cache.stats.compiles
    for v_cnt in (0, 1, 6, 18):
        if v_cnt == 0:
            r0 = QP.solve_banded_eq(np.empty((0, b + 1, d, d)), np.empty(0))
            assert r0.converged and r0.ffi_calls == 0
            continue
        rng = np.random.default_rng(100 + v_cnt)
        signs = np.array([1 if k % 2 == 0 else -1 for k in range(v_cnt)], dtype=np.int8)
        band = np.zeros((v_cnt, b + 1, d, d))
        dense = np.zeros((v_cnt * d, v_cnt * d))
        for k in range(v_cnt):
            mk = rng.standard_normal((d, d))
            band[k, 0] = (mk @ mk.T + 8.0 * np.eye(d)) * float(signs[k])
            dense[k * d : (k + 1) * d, k * d : (k + 1) * d] = band[k, 0]
            if k + 1 < v_cnt:
                blk = 0.25 * rng.standard_normal((d, d))
                band[k, 1] = blk
                r0_i, c0_i = (k + 1) * d, k * d
                dense[r0_i : r0_i + d, c0_i : c0_i + d] = blk
                dense[c0_i : c0_i + d, r0_i : r0_i + d] = blk.T
        rhs = rng.standard_normal(v_cnt * d)
        res = QP.solve_banded_eq(band, rhs, signs=signs)
        assert res.converged and res.compile_count == 1 and res.ffi_calls == 1
        assert np.allclose(res.x, np.linalg.solve(dense, rhs), atol=1e-10)
    assert _NativeQPRegistry._banded_cache.stats.compiles - c_b0 == 1

    c_s0 = _NativeQPRegistry._block_sqd_cache.stats.compiles
    for v_cnt in (0, 6, 14):
        if v_cnt == 0:
            f0 = analyze_block_sparse_pattern(0, d, [], use_rcm=True)
            rs0 = QP.solve_block_sparse_eq(f0, np.empty((0, d, d)), np.empty(0))
            assert rs0.converged and rs0.ffi_calls == 0
            continue
        rng = np.random.default_rng(200 + v_cnt)
        rr = np.arange(v_cnt - 1, dtype=np.int64)
        cc = np.arange(1, v_cnt, dtype=np.int64)
        fac = analyze_block_sparse_pattern(v_cnt, d, [(rr, cc)], use_rcm=True)
        dense = np.zeros((v_cnt * d, v_cnt * d))
        orig_sgn = np.array([1 if k < v_cnt // 2 else -1 for k in range(v_cnt)], dtype=np.int8)
        for k in range(v_cnt):
            mk = rng.standard_normal((d, d))
            dense[k * d : (k + 1) * d, k * d : (k + 1) * d] = (
                (mk @ mk.T + 10.0 * np.eye(d)) * float(orig_sgn[k])
            )
            if k + 1 < v_cnt:
                blk = 0.2 * rng.standard_normal((d, d))
                dense[k * d : (k + 1) * d, (k + 1) * d : (k + 2) * d] = blk
                dense[(k + 1) * d : (k + 2) * d, k * d : (k + 1) * d] = blk.T
        bax = np.zeros((fac.bnnz, d, d))
        for col in range(v_cnt):
            oc = int(fac.bperm[col])
            for p in range(int(fac.BAp[col]), int(fac.BAp[col + 1])):
                orow = int(fac.bperm[int(fac.BAi[p])])
                bax[p] = dense[orow * d : (orow + 1) * d, oc * d : (oc + 1) * d]
        rhs = rng.standard_normal(v_cnt * d)
        res = QP.solve_block_sparse_eq(fac, bax, rhs, signs=orig_sgn[fac.bperm])
        assert res.converged and res.compile_count == 1 and res.ffi_calls == 1
        assert np.allclose(res.x, np.linalg.solve(dense, rhs), atol=1e-10)
    assert _NativeQPRegistry._block_sqd_cache.stats.compiles - c_s0 == 1

    dz, dw = 3, 2
    c_c0 = _NativeQPRegistry._chain_cache.stats.compiles
    for t_n in (0, 1, 5, 16):
        rng = np.random.default_rng(300 + t_n)
        qa = rng.standard_normal((t_n + 1, dz, dz))
        Q = np.einsum("tij,tkj->tik", qa, qa) + 2.0 * np.eye(dz)
        ra = rng.standard_normal((t_n, dw, dw))
        R = (
            np.einsum("tij,tkj->tik", ra, ra) + 2.0 * np.eye(dw)
            if t_n > 0
            else np.empty((0, dw, dw))
        )
        S = 0.1 * rng.standard_normal((t_n, dw, dz))
        qv, rv = rng.standard_normal((t_n + 1, dz)), rng.standard_normal((t_n, dw))
        F = (
            0.3 * rng.standard_normal((t_n, dz, dz)) + 0.5 * np.eye(dz)
            if t_n > 0
            else np.empty((0, dz, dz))
        )
        G = 0.4 * rng.standard_normal((t_n, dz, dw))
        cv, z0 = rng.standard_normal((t_n, dz)), rng.standard_normal(dz)
        rc = QP.solve_chain_eq(Q, S, R, qv, rv, F, G, cv, z_init=z0, fix_z0=True)
        assert rc.converged and rc.compile_count == 1 and rc.ffi_calls == 1
        z_sol, w_sol = rc.x
        assert z_sol.shape == (t_n + 1, dz) and w_sol.shape == (t_n, dw)
        assert np.allclose(z_sol[0], z0, atol=1e-10)
        for t in range(t_n):
            assert np.allclose(z_sol[t + 1], F[t] @ z_sol[t] + G[t] @ w_sol[t] + cv[t], atol=1e-10)
    assert _NativeQPRegistry._chain_cache.stats.compiles - c_c0 == 1


def test_batched_qp_dynamic_batch_parallel_and_edge_cases() -> None:
    n, m = 5, 3
    bqp = BatchedQP(n, m, eps_abs=1e-8, eps_rel=1e-8, sigma_init=1e-6, delta_init=1e-6)
    e = np.empty
    r0 = bqp.solve(e((0, n, n)), e((0, n)), e((0, m, n)), e((0, m)), e((0, m)))
    assert r0.ffi_calls == 0 and r0.statuses == () and r0.x.shape == (0, n)

    c_b0 = _NativeQPRegistry._batched_cache.stats.compiles
    rng = np.random.default_rng(55)
    res_by_b: dict[int, Any] = {}
    for b_sz in (1, 16, 512):
        P_b = np.zeros((b_sz, n, n))
        q_b = rng.standard_normal((b_sz, n))
        A_b = rng.standard_normal((b_sz, m, n))
        l_b, u_b = np.full((b_sz, m), -np.inf), np.full((b_sz, m), np.inf)
        lx_b, ux_b = np.full((b_sz, n), -1.0), np.full((b_sz, n), 1.0)
        for bi in range(b_sz):
            mm = rng.standard_normal((n, n))
            P_b[bi] = mm.T @ mm + 0.5 * np.eye(n)
            axf = A_b[bi] @ rng.uniform(-0.3, 0.3, size=n)
            l_b[bi, 0] = u_b[bi, 0] = axf[0]
            u_b[bi, 1:] = axf[1:] + 0.25
        if b_sz == 16:
            A_b[3, 1], l_b[3, 1], u_b[3, 1] = A_b[3, 0], u_b[3, 0] + 1.0, np.inf
        res = bqp.solve(P_b, q_b, A_b, l_b, u_b, lx_b, ux_b)
        res_by_b[b_sz] = (res, P_b, q_b, A_b, l_b, u_b, lx_b, ux_b)
        assert res.compile_count == 1 and res.execution_mode == "native_fused"
        assert res.python_callbacks == 0
        if b_sz == 16:
            assert res.statuses[3] == QPStatus.PRIMAL_INFEASIBLE and not res.converged[3]
            assert int(np.sum(res.converged)) == 15
        else:
            assert bool(np.all(res.converged))
    assert _NativeQPRegistry._batched_cache.stats.compiles - c_b0 == 1

    r16_s, P16, q16, A16, l16, u16, lx16, ux16 = res_by_b[16]
    assert r16_s.ffi_calls == 1
    old_min = int(RuntimeConfig.get("parallel_min_batch"))
    try:
        RuntimeConfig.update("parallel_min_batch", 1)
        with thread_limits(4):
            r16_p = bqp.solve(P16, q16, A16, l16, u16, lx16, ux16)
    finally:
        RuntimeConfig.update("parallel_min_batch", old_min)
    assert r16_p.ffi_calls > 1
    assert np.array_equal(r16_p.converged, r16_s.converged)
    assert np.allclose(r16_p.x, r16_s.x, atol=1e-12)

    bqp_m0 = BatchedQP(3, 0)
    rm0 = bqp_m0.solve(np.broadcast_to(np.eye(3), (4, 3, 3)), np.ones((4, 3)))
    assert bool(np.all(rm0.converged)) and np.allclose(rm0.x, -1.0, atol=1e-7)

    bqp_n0 = BatchedQP(0, 1)
    rn0 = bqp_n0.solve(
        np.empty((2, 0, 0)), np.empty((2, 0)), np.empty((2, 1, 0)),
        np.array([[-1.0], [1.0]]), np.array([[1.0], [2.0]]),
    )
    assert rn0.ffi_calls == 0 and rn0.statuses == (QPStatus.CONVERGED, QPStatus.PRIMAL_INFEASIBLE)


def test_qp_validation_and_default_subsolver_parity() -> None:
    with pytest.raises(ValueError):
        QP(np.eye(2), np.zeros(2), options=QPOptions(), max_outer=10)
    with pytest.raises(ValueError):
        QP(np.eye(2), np.zeros(2), backend="interpreter")
    with pytest.raises(ValueError):
        QP(np.eye(2), np.zeros(2), linear_solver="dense", solve_mode="admm_polish")
    with pytest.raises(ValueError):
        QP(np.eye(2), np.zeros(2), linear_solver="pcg")
    with pytest.raises(ValueError):
        QP(np.eye(2), np.zeros(2)).update(P_data=np.ones(2))
    with pytest.raises(ValueError):
        QP.solve_chain_eq(
            np.zeros((1, 2, 2)), np.empty((0, 1, 2)), np.empty((0, 1, 1)),
            np.zeros((1, 2)), np.empty((0, 1)), np.empty((0, 2, 2)),
            np.empty((0, 2, 1)), np.empty((0, 2)), fix_z0=True,
        )
    with pytest.raises(ValueError):
        BatchedQP(2, 1).solve(np.zeros((2, 2, 2)), np.zeros((2, 2)))

    sub = DefaultQPSubsolver()
    H = np.zeros((3, 3))
    g = np.array([-1.0, -2.0, 0.5])
    Ae, be = np.array([[1.0, 1.0, 1.0]]), np.array([-1.0])
    Ai, bi = np.array([[1.0, 0.0, 0.0]]), np.array([-0.6])
    res = sub.solve(
        QPSubproblem(H=H, g=g, A_eq=Ae, b_eq=be, A_ineq=Ai, b_ineq=bi, lb=np.zeros(3))
    )
    assert res.converged and res.lam_eq.shape == (1,) and res.lam_ineq.shape == (1,)
    assert np.allclose(Ae @ res.step + be, 0.0, atol=1e-7)
    assert np.all(Ai @ res.step + bi <= 1e-7) and np.all(res.step >= -1e-7)
    ref_lp = linprog(g, A_eq=Ae, b_eq=-be, A_ub=Ai, b_ub=-bi, bounds=(0.0, None), method="highs")
    assert ref_lp.success and np.allclose(res.step, ref_lp.x, atol=1e-6)
