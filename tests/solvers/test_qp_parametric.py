from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pdgc.exceptions import PDGCBoundsError, PDGCCompileError
from pdgc.solvers.qp.parametric import ParametricQP
from pdgc.solvers.qp.types import QPOptions, QPStatus, QPWarmStart


def _assert_kkt(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, px: np.ndarray, q: np.ndarray,
    ax: np.ndarray, aty: np.ndarray, l: np.ndarray, u: np.ndarray,
    lx: np.ndarray, ux: np.ndarray, tol: float = 1e-6,
) -> None:
    if ax.size > 0:
        assert np.max(np.abs(ax - np.clip(ax, l, u))) <= tol
        assert np.max(np.abs(ax - np.clip(ax + y, l, u))) <= tol
    if x.size > 0:
        assert np.max(np.abs(x - np.clip(x, lx, ux))) <= tol
        assert np.max(np.abs(x - np.clip(x + z, lx, ux))) <= tol
        assert np.max(np.abs(px + q + aty + z)) <= tol


def test_dense_fused_pytree_dynamic_m_hoisting_and_warm_start() -> None:
    rng = np.random.default_rng(7)
    p_mat = rng.normal(size=(7, 7))
    p_mat = p_mat.T @ p_mat + 1.5 * np.eye(7)
    a_eq = np.array([[1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    def obj(x: dict[str, np.ndarray], q_v: np.ndarray, *_r: np.ndarray) -> np.ndarray:
        flat = np.concatenate([x["u"], x["v"]])
        return 0.5 * np.sum(flat * (p_mat @ flat)) + np.sum(q_v * flat) + 3.25

    solver = ParametricQP(
        obj,
        eq_fun=lambda x, _q, be, *_r: a_eq @ np.concatenate([x["u"], x["v"]]) - be,
        ineq_fun=lambda x, _q, _be, ai, bi, *_r: ai @ np.concatenate([x["u"], x["v"]]) - bi,
        ineq_bounds=(lambda _q, _be, _a, _b, lo, _hi: lo, lambda _q, _be, _a, _b, _lo, hi: hi),
        bounds=(
            {"u": np.full(4, -2.0), "v": np.full(3, -1.5)},
            {"u": np.full(4, 2.0), "v": np.full(3, 1.5)},
        ),
        dynamic_axes={3: {0: "M"}, 4: {0: "M"}, 5: {0: "M"}, 6: {0: "M"}},
        eps_abs=1e-9, eps_rel=1e-9,
    )
    x0 = {"u": np.zeros(4), "v": np.zeros(3)}
    q0, be0 = rng.normal(size=7), np.array([0.4])
    plan = solver.compile(
        x0, q0, be0, rng.normal(size=(12, 7)), np.zeros(12), np.full(12, -3.0), np.full(12, 0.8)
    )
    assert plan.structure_kind == "dense_fused" and plan.p_is_const is True
    assert plan.kkt_dim({"M": 12}) == plan.kkt_dim({"M": 0}) == plan.kkt_dim({"M": 25})

    lx, ux = np.array([-2.0] * 4 + [-1.5] * 3), np.array([2.0] * 4 + [1.5] * 3)
    for m_cur in (12, 0, 25):
        ai, bi = rng.normal(size=(m_cur, 7)), rng.normal(scale=0.1, size=m_cur)
        lo, hi = np.full(m_cur, -2.5), np.full(m_cur, 1.2)
        res = solver.run(x0, q0, be0, ai, bi, lo, hi)
        assert res.converged and res.status == QPStatus.CONVERGED
        assert res.compile_count == 1 and res.ffi_calls == 1 and res.python_callbacks == 0
        assert res.execution_mode == "native_fused"
        xf, zf = np.concatenate([res.x["u"], res.x["v"]]), np.concatenate([res.z["u"], res.z["v"]])
        a_all = np.vstack([a_eq, ai]) if m_cur > 0 else a_eq
        _assert_kkt(
            xf, res.y, zf, p_mat @ xf, q0, a_all @ xf, a_all.T @ res.y,
            np.concatenate([be0, lo + bi]), np.concatenate([be0, hi + bi]), lx, ux,
        )
        assert abs(res.value - float(obj(res.x, q0))) <= 1e-7
        r_ws = solver.solve(
            x0, q0, be0, ai, bi, lo, hi, warm_start=QPWarmStart(res.x, res.y, res.z)
        )
        assert r_ws.converged and r_ws.num_outer_iters <= 1

    a_c = np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 1.0]])
    s_c = ParametricQP(
        lambda x, q, _r: 0.5 * np.sum(x * x) + np.sum(q * x),
        ineq_fun=lambda x, _q, rhs: a_c @ x - rhs,
        bounds=(lambda _q, _r: np.full(3, -1.0), lambda _q, _r: np.full(3, 1.0)),
    )
    p_c = s_c.compile(np.zeros(3), np.ones(3), np.ones(2))
    assert p_c.p_is_const and p_c.a_is_const
    r_c = s_c.run(np.zeros(3), np.array([2.0, -1.0, 0.5]), np.array([0.2, 0.3]))
    assert r_c.converged and r_c.compile_count == 1


def test_dense_fused_infeasibility_and_float32() -> None:
    s_pinf = ParametricQP(
        lambda x, _b: 0.5 * np.sum(x * x),
        ineq_fun=lambda x, b: np.stack([x[0] - b[0], -x[0] + b[1]]),
    )
    r_p = s_pinf.run(np.zeros(2), np.array([1.0, 3.0]))
    assert r_p.status == QPStatus.PRIMAL_INFEASIBLE and not r_p.converged

    r_d = ParametricQP(lambda x, q: np.sum(q * x)).run(np.zeros(2), np.array([1.0, -2.0]))
    assert r_d.status == QPStatus.DUAL_INFEASIBLE and not r_d.converged

    s32 = ParametricQP(
        lambda x, q, _a, _b: 0.5 * np.sum(x * x) + np.sum(q * x),
        ineq_fun=lambda x, _q, a, b: a @ x - b,
        dynamic_axes={2: {0: "M"}, 3: {0: "M"}}, eps_abs=1e-4, eps_rel=1e-4,
    )
    r32 = s32.run(
        np.zeros(3, dtype=np.float32), np.array([1.0, -2.0, 0.5], dtype=np.float32),
        np.array([[1.0, 1.0, 1.0]], dtype=np.float32), np.array([0.1], dtype=np.float32),
    )
    assert r32.converged and r32.x.dtype == np.float32 and r32.compile_count == 1


def test_banded_fused_zero_symbolic_and_m_invariance() -> None:
    rng = np.random.default_rng(19)
    win3 = np.arange(3, dtype=np.int32)

    def obj(
        x: np.ndarray, xr: np.ndarray, wi: np.ndarray,
        _ci: np.ndarray, _cn: np.ndarray, _cb: np.ndarray,
    ) -> np.ndarray:
        w = x[wi[:, None] + win3]
        d2 = w[:, 0, :] - 2.0 * w[:, 1, :] + w[:, 2, :]
        return 0.5 * np.sum((x - xr) ** 2) + 2.0 * np.sum(d2 * d2)

    def ineq(
        x: np.ndarray, _xr: np.ndarray, _wi: np.ndarray,
        ci: np.ndarray, cn: np.ndarray, cb: np.ndarray,
    ) -> np.ndarray:
        w = x[ci[:, None] + win3]
        return np.sum(cn * (0.25 * w[:, 0, :] + 0.5 * w[:, 1, :] + 0.25 * w[:, 2, :]), axis=1) + cb

    dyn = {0: {0: "V"}, 1: {0: "V"}, 2: {0: "K"}, 3: {0: "M"}, 4: {0: "M"}, 5: {0: "M"}}
    solver = ParametricQP(
        obj, ineq_fun=ineq,
        bounds=(lambda xr, *_r: np.full_like(xr, -3.0), lambda xr, *_r: np.full_like(xr, 3.0)),
        dynamic_axes=dyn, eps_abs=1e-9, eps_rel=1e-9,
    )

    def _make(v_n: int, m_n: int, dt: Any = np.float64) -> tuple[np.ndarray, ...]:
        xr = rng.normal(scale=0.8, size=(v_n, 2)).astype(dt)
        wi = np.arange(v_n - 2, dtype=np.int32)
        ci = rng.integers(0, v_n - 2, size=m_n, dtype=np.int32)
        cn = rng.normal(size=(m_n, 2))
        cn = (cn / (np.linalg.norm(cn, axis=1, keepdims=True) + 1e-8)).astype(dt)
        cb = rng.uniform(-0.8, -0.05, size=m_n).astype(dt)
        return np.zeros((v_n, 2), dtype=dt), xr, wi, ci, cn, cb

    c0 = _make(14, 10)
    plan = solver.compile(*c0)
    assert plan.structure_kind == "banded_fused" and plan.half_bandwidth == 2
    assert plan.n_local_ineq_terms == 1
    assert plan.kkt_dim({"V": 20, "M": 0}) == 40 and plan.kkt_dim({"V": 20, "M": 500}) == 40

    for v_n, m_n in ((14, 10), (14, 0), (22, 35), (10, 8)):
        args = _make(v_n, m_n)
        res = solver.run(*args)
        assert res.converged and res.status == QPStatus.CONVERGED
        assert res.compile_count == 1 and res.ffi_calls == 1 and res.python_callbacks == 0
        assert res.execution_mode == "native_fused" and res.x.shape == (v_n, 2)
        assert abs(res.value - float(obj(res.x, *args[1:]))) <= 1e-6

        _, xr, wi, ci, cn, cb = args
        n = v_n * 2
        p_d = np.eye(n)
        for k in wi:
            row = np.zeros((2, n))
            for d_i in range(2):
                row[d_i, [2 * k + d_i, 2 * (k + 1) + d_i, 2 * (k + 2) + d_i]] = [1.0, -2.0, 1.0]
            p_d += 4.0 * (row.T @ row)
        a_d = np.zeros((m_n, n))
        for e in range(m_n):
            k = int(ci[e])
            for off, wt in ((0, 0.25), (1, 0.5), (2, 0.25)):
                a_d[e, 2 * (k + off) : 2 * (k + off + 1)] = wt * cn[e]
        xf, zf = res.x.reshape(-1), res.z.reshape(-1)
        _assert_kkt(
            xf, res.y, zf, p_d @ xf, -xr.reshape(-1), a_d @ xf, a_d.T @ res.y,
            np.full(m_n, -np.inf), -cb, np.full(n, -3.0), np.full(n, 3.0),
        )

    r_ws1 = solver.run(*c0)
    r_ws2 = solver.run(*c0, warm_start=QPWarmStart(r_ws1.x, r_ws1.y, r_ws1.z))
    assert r_ws2.converged and r_ws2.num_outer_iters <= 1

    r32 = ParametricQP(obj, ineq_fun=ineq, dynamic_axes=dyn, eps_abs=1e-4, eps_rel=1e-4).run(
        *_make(10, 6, np.float32)
    )
    assert r32.converged and r32.x.dtype == np.float32

    s_inf = ParametricQP(
        lambda x, _b: 0.5 * np.sum(x * x), ineq_fun=lambda x, b: x[:, 0] + b,
        bounds=(0.0, 1.0), dynamic_axes={0: {0: "V"}, 1: {0: "V"}},
    )
    r_inf = s_inf.run(np.zeros((6, 2)), np.full(6, 2.0))
    assert r_inf.status == QPStatus.PRIMAL_INFEASIBLE and not r_inf.converged


def test_sparse_fused_adaptive_normal_vs_saddle_partitioning() -> None:
    rng = np.random.default_rng(31)

    def obj(x: np.ndarray, xr: np.ndarray, ei: np.ndarray, *_r: np.ndarray) -> np.ndarray:
        xe = x[ei]
        return 0.5 * np.sum((x - xr) ** 2) + 0.5 * np.sum((xe[:, 0, :] - xe[:, 1, :]) ** 2)

    dyn = {0: {0: "V"}, 1: {0: "V"}, 2: {0: "E"}, 5: {0: "M"}, 6: {0: "M"}}
    eq_f = lambda x, _xr, _ei, p0, p1, *_r: (x[0] - p0, x[-1] - p1)
    in_f = lambda x, _xr, _ei, _p0, _p1, ci, cw, cap: (
        np.sum(cw * (x[ci][:, 0, :] + x[ci][:, 1, :]), axis=1) - 0.5,
        np.sum(x, axis=0) - cap,
    )
    solver = ParametricQP(
        obj, eq_fun=eq_f, ineq_fun=in_f, dynamic_axes=dyn, normal_fold_max_dim=16,
        eps_abs=1e-8, eps_rel=1e-8,
    )
    solver_sad = ParametricQP(
        obj, eq_fun=eq_f, ineq_fun=in_f, dynamic_axes=dyn, normal_fold_max_dim=2,
        eps_abs=1e-8, eps_rel=1e-8,
    )

    def _make_sp(v_n: int, m_n: int) -> tuple[np.ndarray, ...]:
        xr = rng.normal(scale=0.5, size=(v_n, 2))
        e_idx = np.array(
            [[k, k + 1] for k in range(v_n - 1)] + [[0, v_n - 1], [2, 2]], dtype=np.int32
        )
        c_idx = rng.integers(1, v_n - 1, size=(m_n, 2), dtype=np.int32)
        return (
            np.zeros((v_n, 2)), xr, e_idx, np.array([0.1, -0.2]), np.array([0.3, 0.4]),
            c_idx, rng.normal(scale=0.6, size=(m_n, 2)), np.array([1.5, 1.5]),
        )

    s0 = _make_sp(10, 12)
    plan, plan_sad = solver.compile(*s0), solver_sad.compile(*s0)
    assert plan.structure_kind == "sparse_fused"
    assert plan.n_local_ineq_terms == 1 and plan.n_saddle_ineq_terms == 1
    assert plan.kkt_dim({"V": 10, "M": 0}) == 26 and plan.kkt_dim({"V": 10, "M": 500}) == 26
    assert plan_sad.n_local_ineq_terms == 0 and plan_sad.n_saddle_ineq_terms == 2
    assert plan_sad.kkt_dim({"V": 10, "M": 12}) == 38

    for v_n, m_n in ((10, 12), (10, 0), (14, 20)):
        args = _make_sp(v_n, m_n)
        res = solver.run(*args)
        assert res.converged and res.compile_count == 1
        assert res.ffi_calls == 1 and res.python_callbacks == 0
        assert abs(res.value - float(obj(res.x, *args[1:]))) <= 1e-6
        res_s = solver_sad.run(*args)
        assert res_s.converged and np.allclose(res.x, res_s.x, atol=1e-5)

        _, xr, e_idx, p0, p1, c_idx, c_w, cap = args
        n = v_n * 2
        p_d = np.eye(n)
        for u_i, v_i in e_idx:
            if u_i != v_i:
                for d_i in range(2):
                    idx_uv = [2 * u_i + d_i, 2 * v_i + d_i]
                    p_d[np.ix_(idx_uv, idx_uv)] += np.array([[1.0, -1.0], [-1.0, 1.0]])
        a_d = np.zeros((4 + m_n + 2, n))
        a_d[0, 0] = a_d[1, 1] = a_d[2, n - 2] = a_d[3, n - 1] = 1.0
        for e in range(m_n):
            u_i, v_i = int(c_idx[e, 0]), int(c_idx[e, 1])
            a_d[4 + e, 2 * u_i : 2 * u_i + 2] += c_w[e]
            a_d[4 + e, 2 * v_i : 2 * v_i + 2] += c_w[e]
        a_d[4 + m_n, 0::2] = 1.0
        a_d[5 + m_n, 1::2] = 1.0
        l_d = np.concatenate([p0, p1, np.full(m_n + 2, -np.inf)])
        u_d = np.concatenate([p0, p1, np.full(m_n, 0.5), cap])
        xf, zf = res.x.reshape(-1), res.z.reshape(-1)
        _assert_kkt(
            xf, res.y, zf, p_d @ xf, -xr.reshape(-1), a_d @ xf, a_d.T @ res.y,
            l_d, u_d, np.full(n, -np.inf), np.full(n, np.inf),
        )


def test_chain_fused_riccati_dynamic_horizon_dict_and_tuple() -> None:
    rng = np.random.default_rng(42)
    dz, dw = 3, 2
    win2 = np.arange(2, dtype=np.int32)

    def obj(
        x: dict[str, np.ndarray], idx_t: np.ndarray,
        _f: np.ndarray, _g: np.ndarray, _c: np.ndarray, _z0: np.ndarray,
        z_ref: np.ndarray, _cs: np.ndarray, _ds: np.ndarray,
    ) -> np.ndarray:
        z, w = x["z"], x["w"]
        cross = 0.2 * np.sum(w[:, 0] * z[idx_t][:, 0])
        return 0.5 * np.sum((z - z_ref) ** 2) + 0.5 * np.sum(w * w) + cross

    def eq(
        x: dict[str, np.ndarray], idx_t: np.ndarray,
        f_m: np.ndarray, g_m: np.ndarray, c_v: np.ndarray, z0: np.ndarray, *_r: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        z, w = x["z"], x["w"]
        zw = z[idx_t[:, None] + win2]
        fz = (f_m @ zw[:, 0, :][:, :, None])[:, :, 0]
        gw = (g_m @ w[:, :, None])[:, :, 0]
        return (zw[:, 1, :] - fz - gw - c_v, z[0] - z0)

    def ineq(
        x: dict[str, np.ndarray], idx_t: np.ndarray,
        _f: np.ndarray, _g: np.ndarray, _c: np.ndarray, _z0: np.ndarray,
        _zr: np.ndarray, c_st: np.ndarray, d_st: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        z, w = x["z"], x["w"]
        return (np.sum(c_st * z[idx_t], axis=1) + np.sum(d_st * w, axis=1) - 1.2, z[-1, 0] - 0.5)

    solver = ParametricQP(
        obj, eq_fun=eq, ineq_fun=ineq,
        bounds=({"z": -2.5, "w": -0.8}, {"z": 2.5, "w": 0.8}),
        dynamic_axes={
            0: {"z": {0: "Tp1"}, "w": {0: "T"}}, 1: {0: "T"}, 2: {0: "T"}, 3: {0: "T"},
            4: {0: "T"}, 6: {0: "Tp1"}, 7: {0: "T"}, 8: {0: "T"},
        },
        eps_abs=1e-8, eps_rel=1e-8,
    )

    def _make_chain(t_n: int, z0_0: float = 0.8) -> tuple[Any, ...]:
        f_m = np.broadcast_to(np.eye(dz) * 0.9, (t_n, dz, dz)).copy()
        if t_n > 0:
            f_m[:, 0, 1] = 0.2
        return (
            {"z": np.zeros((t_n + 1, dz)), "w": np.zeros((t_n, dw))},
            np.arange(t_n, dtype=np.int32), f_m, rng.normal(scale=0.3, size=(t_n, dz, dw)),
            rng.normal(scale=0.05, size=(t_n, dz)), np.array([z0_0, -0.4, 0.2]),
            rng.normal(scale=0.4, size=(t_n + 1, dz)), rng.normal(scale=0.5, size=(t_n, dz)),
            rng.normal(scale=0.5, size=(t_n, dw)),
        )

    p0 = solver.compile(*_make_chain(8))
    assert p0.structure_kind == "chain_fused" and p0.n_local_ineq_terms == 2
    assert p0.kkt_dim({"T": 20}) == 21 * dz + 20 * dw + 21 * dz

    for t_n, z0_0 in ((8, 0.8), (20, 0.8), (4, 0.8), (0, 0.3)):
        args = _make_chain(t_n, z0_0)
        res = solver.run(*args)
        assert res.converged and res.status == QPStatus.CONVERGED
        assert res.compile_count == 1 and res.ffi_calls == 1 and res.python_callbacks == 0
        assert res.execution_mode == "native_fused"
        z_opt, w_opt = res.x["z"], res.x["w"]
        assert z_opt.shape == (t_n + 1, dz) and w_opt.shape == (t_n, dw)
        assert abs(res.value - float(obj(res.x, *args[1:]))) <= 1e-6
        assert np.max(np.abs(z_opt[0] - args[5])) <= 1e-6
        if t_n > 0:
            dyn_r = (
                z_opt[1:]
                - (args[2] @ z_opt[:-1, :, None])[:, :, 0]
                - (args[3] @ w_opt[:, :, None])[:, :, 0]
                - args[4]
            )
            assert np.max(np.abs(dyn_r)) <= 1e-6
            st_v = np.sum(args[7] * z_opt[:-1], axis=1) + np.sum(args[8] * w_opt, axis=1) - 1.2
            assert np.max(st_v) <= 1e-6
        assert z_opt[-1, 0] <= 0.5 + 1e-6
        assert np.all(z_opt >= -2.5 - 1e-6) and np.all(z_opt <= 2.5 + 1e-6)
        assert np.all(w_opt >= -0.8 - 1e-6) and np.all(w_opt <= 0.8 + 1e-6)

    r_inf_ch = solver.run(*_make_chain(0, 0.8))
    assert r_inf_ch.status == QPStatus.PRIMAL_INFEASIBLE and not r_inf_ch.converged

    c_ws = _make_chain(10)
    r_w1 = solver.run(*c_ws)
    r_w2 = solver.run(*c_ws, warm_start=QPWarmStart(r_w1.x, r_w1.y, r_w1.z))
    assert r_w2.converged and r_w2.num_outer_iters <= 1

    s_tup = ParametricQP(
        lambda zw, _i, _f, _g, _c, zr: 0.5 * np.sum((zw[0] - zr) ** 2) + 0.5 * np.sum(zw[1] ** 2),
        eq_fun=lambda zw, i, f, g, c, _zr: (
            (f @ zw[0][i[:, None] + win2][:, 0, :][:, :, None])[:, :, 0]
            + (g @ zw[1][:, :, None])[:, :, 0] + c - zw[0][i[:, None] + win2][:, 1, :]
        ),
        dynamic_axes={
            0: ({0: "Tp1"}, {0: "T"}), 1: {0: "T"}, 2: {0: "T"},
            3: {0: "T"}, 4: {0: "T"}, 5: {0: "Tp1"},
        },
    )
    t_args = (
        (np.zeros((7, 2)), np.zeros((6, 1))), np.arange(6, dtype=np.int32),
        np.broadcast_to(np.eye(2), (6, 2, 2)).copy(), np.ones((6, 2, 1)),
        np.zeros((6, 2)), np.ones((7, 2)),
    )
    assert s_tup.compile(*t_args).structure_kind == "chain_fused"
    r_tup = s_tup.run(*t_args)
    assert r_tup.converged and r_tup.compile_count == 1


def test_fail_fast_validation_and_option_errors() -> None:
    with pytest.raises(PDGCCompileError):
        ParametricQP(lambda x: np.sum(x ** 3)).compile(np.ones(3))
    with pytest.raises(PDGCCompileError):
        ParametricQP(
            lambda x: 0.5 * np.sum(x * x), ineq_fun=lambda x: np.sum(x * x) - 1.0
        ).compile(np.ones(3))
    with pytest.raises(PDGCBoundsError):
        ParametricQP(
            lambda x: 0.5 * np.sum(x * x), bounds=(np.array([2.0, 0.0]), np.array([1.0, 1.0]))
        ).run(np.zeros(2))
    r_bad = ParametricQP(
        lambda x, lb, ub: 0.5 * np.sum(x * x), bounds=(lambda lb, _ub: lb, lambda _lb, ub: ub)
    ).run(np.zeros(2), np.array([2.0, 0.0]), np.array([1.0, 1.0]))
    assert r_bad.status == QPStatus.BOUNDS_ERROR and not r_bad.converged
    with pytest.raises(ValueError):
        ParametricQP(lambda x: 0.5 * np.sum(x * x), options=QPOptions(), max_outer=10)
