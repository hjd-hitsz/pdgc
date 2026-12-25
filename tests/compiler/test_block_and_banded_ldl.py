from __future__ import annotations

import ctypes

import numpy as np
import pytest
from scipy import sparse as sp_sparse
from scipy.sparse.linalg import splu

from pdgc.compiler.passes._sparse_symbolic import (
    BlockSymbolicFactor,
    SparseTermIndices,
    analyze_block_sparse_pattern,
    analyze_sparse_pattern,
    detect_banded_half_bandwidth,
)
from pdgc.compiler.runtime.abi import KernelStatus, WorkspacePool
from pdgc.compiler.runtime.llvm._block_ldl_emit import (
    banded_block_ldl_workspace_bytes,
    block_sqd_ldl_workspace_bytes,
    emit_banded_block_ldl_module,
    emit_block_sqd_ldl_module,
)
from pdgc.compiler.runtime.llvm._chain_riccati_emit import (
    chain_riccati_workspace_bytes,
    emit_chain_riccati_module,
)
from pdgc.compiler.runtime.llvm.engine import LLVMJITEngine
from pdgc.exceptions import PDGCBoundsError


def _assemble_block_csc(
    fac: BlockSymbolicFactor, blocks: dict[tuple[int, int], np.ndarray], dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray]:
    v_cnt, d = fac.num_blocks, fac.block_size
    dense = np.zeros((v_cnt * d, v_cnt * d), dtype=dtype)
    for (r, c), mat in blocks.items():
        dense[r * d : (r + 1) * d, c * d : (c + 1) * d] = mat
        if r != c:
            dense[c * d : (c + 1) * d, r * d : (r + 1) * d] = mat.T
    bax = np.zeros((max(fac.bnnz, 1), d, d), dtype=dtype)
    for col in range(v_cnt):
        oc = int(fac.bperm[col])
        for p in range(int(fac.BAp[col]), int(fac.BAp[col + 1])):
            orow = int(fac.bperm[int(fac.BAi[p])])
            bax[p] = dense[orow * d : (orow + 1) * d, oc * d : (oc + 1) * d]
    return dense, np.ascontiguousarray(bax)


def _dense_kkt_riccati(
    q_m: np.ndarray, s_m: np.ndarray, r_m: np.ndarray, q_v: np.ndarray, r_v: np.ndarray,
    f_m: np.ndarray, g_m: np.ndarray, c_v: np.ndarray, z_init: np.ndarray, nu_bar: np.ndarray,
    fix_z0: int, sigma: float, delta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_n, dz, dw = f_m.shape[0], q_m.shape[1], r_m.shape[1]
    nz, nw, n_nu = (t_n + 1) * dz, t_n * dw, (t_n + 1 if fix_z0 else t_n) * dz
    kkt = np.zeros((nz + nw + n_nu, nz + nw + n_nu), dtype=np.float64)
    rhs = np.zeros(nz + nw + n_nu, dtype=np.float64)
    for t in range(t_n + 1):
        sl = slice(t * dz, (t + 1) * dz)
        kkt[sl, sl], rhs[sl] = q_m[t] + sigma * np.eye(dz), -q_v[t]
    for t in range(t_n):
        sz, sw = slice(t * dz, (t + 1) * dz), slice(nz + t * dw, nz + (t + 1) * dw)
        kkt[sw, sw], kkt[sw, sz], kkt[sz, sw], rhs[sw] = (
            r_m[t] + sigma * np.eye(dw), s_m[t], s_m[t].T, -r_v[t]
        )
    off = nz + nw
    if fix_z0:
        sn0, sz0 = slice(off, off + dz), slice(0, dz)
        kkt[sn0, sz0] = kkt[sz0, sn0] = np.eye(dz)
        kkt[sn0, sn0], rhs[sn0] = -delta * np.eye(dz), z_init - delta * nu_bar[0]
        off += dz
    for t in range(t_n):
        sn = slice(off + t * dz, off + (t + 1) * dz)
        sz, sp = slice(t * dz, (t + 1) * dz), slice((t + 1) * dz, (t + 2) * dz)
        sw = slice(nz + t * dw, nz + (t + 1) * dw)
        kkt[sn, sp] = kkt[sp, sn] = np.eye(dz)
        kkt[sn, sz], kkt[sz, sn], kkt[sn, sw], kkt[sw, sn] = -f_m[t], -f_m[t].T, -g_m[t], -g_m[t].T
        kkt[sn, sn], rhs[sn] = -delta * np.eye(dz), c_v[t] - delta * nu_bar[t + 1]
    sol = np.linalg.solve(kkt, rhs)
    z_ref, w_ref = sol[:nz].reshape(t_n + 1, dz), sol[nz : nz + nw].reshape(t_n, dw)
    nu_ref = np.zeros((t_n + 1, dz), dtype=np.float64)
    nu_ref[0 if fix_z0 else 1 :] = sol[nz + nw :].reshape(n_nu // dz, dz)
    return z_ref, w_ref, nu_ref


def test_block_symbolic_and_banded_detection() -> None:
    v_cnt, d = 24, 6
    r0, c0 = np.arange(v_cnt - 1, dtype=np.int64), np.arange(1, v_cnt, dtype=np.int64)
    r1, c1 = np.array([0, 4, 9, 15], dtype=np.int64), np.array([6, 12, 18, 23], dtype=np.int64)
    all_r, all_c = np.concatenate([r0, r1]), np.concatenate([c0, c1])
    fac_seq = analyze_block_sparse_pattern(v_cnt, d, [(r0, c0), (r1, c1)], use_rcm=True)
    csc_in = sp_sparse.csc_matrix((np.ones(all_r.size), (all_r, all_c)), shape=(v_cnt, v_cnt))
    fac_csc = analyze_block_sparse_pattern(v_cnt, d, csc_in, use_rcm=True)
    assert fac_seq.num_blocks == v_cnt and fac_seq.block_size == d and fac_seq.Betree.size == v_cnt
    for fld in ("bperm", "BAp", "BAi", "BLp", "BLi"):
        assert np.array_equal(getattr(fac_seq, fld), getattr(fac_csc, fld))
    assert np.array_equal(fac_seq.bperm[fac_seq.binv_perm], np.arange(v_cnt))
    assert np.array_equal(fac_seq.BAi[fac_seq.Bdiag_pos], np.arange(v_cnt))
    scalar_fac = analyze_sparse_pattern(
        v_cnt, d, [SparseTermIndices(np.stack([all_r, all_c], axis=1))], use_rcm=True
    )
    assert fac_seq.Betree.size * d == scalar_fac.etree.size
    assert fac_seq.bnnz < scalar_fac.nnz // (d * d // 2)
    fac0 = analyze_block_sparse_pattern(0, d, [], use_rcm=True)
    assert fac0.num_blocks == 0 and fac0.bnnz == 0 and fac0.blnnz == 0 and fac0.BAp.tolist() == [0]
    assert detect_banded_half_bandwidth(v_cnt, [], []) == 0
    assert detect_banded_half_bandwidth(v_cnt, r0, c0) == 1
    assert detect_banded_half_bandwidth(v_cnt, all_r, all_c) == 9
    with pytest.raises(PDGCBoundsError):
        analyze_block_sparse_pattern(4, d, [(np.array([0]), np.array([4]))])
    with pytest.raises(PDGCBoundsError):
        detect_banded_half_bandwidth(4, np.array([0]), np.array([-1]))


def test_block_sqd_ldl_spd_sqd_reg_and_dynamic() -> None:
    vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    st = KernelStatus
    ok, num_e, ws_e = int(st.OK), int(st.ERR_NUMERIC), int(st.ERR_WORKSPACE)
    engine, pool = LLVMJITEngine(), WorkspacePool(64)
    specs = (
        (np.dtype(np.float64), 3, ctypes.c_double, 1e-11),
        (np.dtype(np.float32), 4, ctypes.c_float, 1e-4),
    )
    for dt, d, cf, tol in specs:
        compile_count = 0
        mod = emit_block_sqd_ldl_module(d, dt, entry_name="bsqd")
        addrs, _h = engine.compile_module(mod, ("bsqd", "bsqd_factor", "bsqd_solve"), opt_level=3)
        compile_count += 1
        fn_all = ctypes.CFUNCTYPE(
            i32, i64, i64, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, cf, cf, vp, i64
        )(addrs["bsqd"])
        fn_fac = ctypes.CFUNCTYPE(i32, i64, i64, vp, vp, vp, vp, vp, vp, vp, cf, cf, vp, i64)(
            addrs["bsqd_factor"]
        )
        fn_sol = ctypes.CFUNCTYPE(None, i64, i64, vp, vp, vp)(addrs["bsqd_solve"])

        for v_cnt, diag_only in ((0, False), (1, False), (5, True), (6, False), (35, False)):
            if v_cnt == 0:
                f0 = analyze_block_sparse_pattern(0, d, [], use_rcm=True)
                di, df, ds = np.zeros(1, np.int64), np.zeros(1, dt), np.ones(1, np.int8)
                ws0 = pool.acquire(block_sqd_ldl_workspace_bytes(0, d, 0, dt))
                assert int(fn_all(
                    0, 0, di.ctypes.data, f0.BAp.ctypes.data, di.ctypes.data, df.ctypes.data,
                    df.ctypes.data, ds.ctypes.data, di.ctypes.data, f0.BLp.ctypes.data,
                    df.ctypes.data, df.ctypes.data, 0.0, 0.0, ws0.ctypes.data, ws0.size,
                )) == ok
                continue
            rng = np.random.default_rng(100 + v_cnt + d + int(diag_only))
            half = max(v_cnt // 2, 1)
            orig_sign = np.array([1 if k < half else -1 for k in range(v_cnt)], dtype=np.int8)
            blocks: dict[tuple[int, int], np.ndarray] = {}
            r_list, c_list = [], []
            for k in range(v_cnt):
                mk = rng.standard_normal((d, d))
                sk = mk @ mk.T + (3.5 * d) * np.eye(d)
                blocks[(k, k)] = (sk if orig_sign[k] > 0 else -sk).astype(dt)
            if not diag_only:
                for step, scale in ((1, 0.25), (3, 0.2)):
                    for k in range(0, max(v_cnt - step, 0), 1 if step == 1 else 2):
                        r_list.append(k)
                        c_list.append(k + step)
                        blocks[(k, k + step)] = (scale * rng.standard_normal((d, d))).astype(dt)
            fac = analyze_block_sparse_pattern(
                v_cnt, d, [(np.array(r_list, np.int64), np.array(c_list, np.int64))],
                use_rcm=(v_cnt > 1),
            )
            dense, bax = _assemble_block_csc(fac, blocks, dt)
            orig_sh = (
                orig_sign[:, None] * rng.uniform(0.1, 0.6, size=(v_cnt, d))
            ).astype(dt).reshape(-1)
            p_sgn = np.ascontiguousarray(orig_sign[fac.bperm], dtype=np.int8)
            p_sh = np.ascontiguousarray(orig_sh.reshape(v_cnt, d)[fac.bperm].reshape(-1), dtype=dt)
            dense_sh = dense.astype(np.float64) + np.diag(orig_sh.astype(np.float64))
            rhs, x_out = rng.standard_normal(v_cnt * d).astype(dt), np.zeros(v_cnt * d, dtype=dt)
            ws_b = block_sqd_ldl_workspace_bytes(v_cnt, d, fac.blnnz, dt)
            ws = pool.acquire(ws_b)
            fh = (
                v_cnt, fac.blnnz, fac.BAp.ctypes.data, fac.BAi.ctypes.data, bax.ctypes.data,
                p_sh.ctypes.data, p_sgn.ctypes.data, fac.Betree.ctypes.data, fac.BLp.ctypes.data,
            )
            assert int(fn_all(
                v_cnt, fac.blnnz, fac.bperm.ctypes.data, *fh[2:], rhs.ctypes.data,
                x_out.ctypes.data, 0.0, 0.0, ws.ctypes.data, ws_b,
            )) == ok
            ref = splu(sp_sparse.csc_matrix(dense_sh)).solve(rhs.astype(np.float64))
            assert np.linalg.norm(x_out.astype(np.float64) - ref, np.inf) < tol
            assert int(fn_fac(*fh, 0.0, 0.0, ws.ctypes.data, ws_b)) == ok
            for _ in range(2):
                rhs2 = rng.standard_normal(v_cnt * d).astype(dt)
                xp = np.ascontiguousarray(rhs2.reshape(v_cnt, d)[fac.bperm].reshape(-1))
                fn_sol(v_cnt, fac.blnnz, fac.BLp.ctypes.data, xp.ctypes.data, ws.ctypes.data)
                x2 = np.empty((v_cnt, d), dtype=dt)
                x2[fac.bperm] = xp.reshape(v_cnt, d)
                ref2 = np.linalg.solve(dense_sh, rhs2.astype(np.float64))
                assert np.linalg.norm(x2.reshape(-1).astype(np.float64) - ref2, np.inf) < tol
            if v_cnt == 6 and dt == np.dtype(np.float64):
                assert int(fn_fac(*fh, 0.0, 0.0, ws.ctypes.data, ws_b - 64)) == ws_e
        assert compile_count == 1

    dt64 = np.dtype(np.float64)
    mod2 = emit_block_sqd_ldl_module(2, dt64, entry_name="bsqd_reg")
    addrs2, _h2 = engine.compile_module(mod2, ("bsqd_reg",), opt_level=3)
    fn2 = ctypes.CFUNCTYPE(
        i32, i64, i64, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.c_double, ctypes.c_double,
        vp, i64,
    )(addrs2["bsqd_reg"])
    fr = analyze_block_sparse_pattern(2, 2, [(np.array([0]), np.array([1]))], use_rcm=False)
    blks_r = {
        (0, 0): np.array([[4.0, 0.5], [0.5, 3.0]]),
        (0, 1): np.array([[1.0, 0.0], [1.0, 0.0]]),
        (1, 1): np.zeros((2, 2)),
    }
    dense_r, bax_r = _assemble_block_csc(fr, blks_r, dt64)
    bax_r[fr.Bdiag_pos[0], 1, 0] = np.nan
    bax_snap, z_sh = bax_r.copy(), np.zeros(4, dtype=dt64)
    sgn_bad, sgn_sqd = np.array([1, 1], np.int8), np.array([1, -1], np.int8)
    rhs_r, x_r = np.array([1.0, -2.0, 3.0, 0.5], dtype=dt64), np.zeros(4, dtype=dt64)
    ws_r = pool.acquire(block_sqd_ldl_workspace_bytes(2, 2, fr.blnnz, dt64))
    br = (
        2, fr.blnnz, fr.bperm.ctypes.data, fr.BAp.ctypes.data, fr.BAi.ctypes.data,
        bax_r.ctypes.data, z_sh.ctypes.data,
    )
    tr = (fr.Betree.ctypes.data, fr.BLp.ctypes.data, rhs_r.ctypes.data, x_r.ctypes.data)
    assert int(fn2(*br, sgn_bad.ctypes.data, *tr, 0.0, 0.0, ws_r.ctypes.data, ws_r.size)) == num_e
    assert np.array_equal(bax_r, bax_snap, equal_nan=True)
    assert int(fn2(*br, sgn_sqd.ctypes.data, *tr, 1e-12, 1e-6, ws_r.ctypes.data, ws_r.size)) == ok
    reg_mat = dense_r.copy()
    reg_mat[3, 3] -= 1e-6
    assert np.linalg.norm(reg_mat @ x_r - rhs_r, np.inf) < 1e-11


def test_banded_block_ldl_dynamic_sqd_and_zero_bw() -> None:
    vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    st = KernelStatus
    ok, num_e, ws_e = int(st.OK), int(st.ERR_NUMERIC), int(st.ERR_WORKSPACE)
    engine, pool = LLVMJITEngine(), WorkspacePool(64)
    configs = (
        (1, 0, np.dtype(np.float64), ctypes.c_double, 1e-11),
        (3, 1, np.dtype(np.float64), ctypes.c_double, 1e-11),
        (3, 2, np.dtype(np.float64), ctypes.c_double, 1e-11),
        (4, 3, np.dtype(np.float32), ctypes.c_float, 1e-4),
    )
    for d, b, dt, cf, tol in configs:
        compile_count = 0
        mod = emit_banded_block_ldl_module(d, b, dt, entry_name="band_ldl")
        addrs, _h = engine.compile_module(
            mod, ("band_ldl", "band_ldl_factor", "band_ldl_solve"), opt_level=3
        )
        compile_count += 1
        fn_all = ctypes.CFUNCTYPE(i32, i64, vp, vp, vp, vp, vp, cf, cf, vp, i64)(addrs["band_ldl"])
        fn_fac = ctypes.CFUNCTYPE(i32, i64, vp, vp, vp, cf, cf, vp, i64)(addrs["band_ldl_factor"])
        fn_sol = ctypes.CFUNCTYPE(None, i64, vp, vp)(addrs["band_ldl_solve"])
        for v_cnt in (0, 1, 2, 12, 40):
            ws_b = banded_block_ldl_workspace_bytes(v_cnt, d, b, dt)
            ws = pool.acquire(ws_b)
            if v_cnt == 0:
                df, ds = np.zeros(1, dt), np.ones(1, np.int8)
                assert int(fn_all(
                    0, df.ctypes.data, df.ctypes.data, ds.ctypes.data, df.ctypes.data,
                    df.ctypes.data, 0.0, 0.0, ws.ctypes.data, ws_b,
                )) == ok
                continue
            rng = np.random.default_rng(300 + 17 * v_cnt + 5 * d + b)
            signs = np.array([1 if (k % 3 != 2) else -1 for k in range(v_cnt)], dtype=np.int8)
            band = np.full((v_cnt, b + 1, d, d), np.nan, dtype=dt)
            dense = np.zeros((v_cnt * d, v_cnt * d), dtype=np.float64)
            for k in range(v_cnt):
                mk = rng.standard_normal((d, d))
                band[k, 0] = (
                    (mk @ mk.T + (4.0 * (b + 1) * d) * np.eye(d)) * float(signs[k])
                ).astype(dt)
                dense[k * d : (k + 1) * d, k * d : (k + 1) * d] = band[k, 0].astype(np.float64)
                for s in range(1, min(b, v_cnt - 1 - k) + 1):
                    blk = (0.25 * rng.standard_normal((d, d))).astype(dt)
                    band[k, s] = blk
                    r0, c0 = (k + s) * d, k * d
                    dense[r0 : r0 + d, c0 : c0 + d] = blk.astype(np.float64)
                    dense[c0 : c0 + d, r0 : r0 + d] = blk.astype(np.float64).T
            shift = (
                signs[:, None] * rng.uniform(0.05, 0.4, size=(v_cnt, d))
            ).astype(dt).reshape(-1)
            dense_sh = dense + np.diag(shift.astype(np.float64))
            rhs, x_out = rng.standard_normal(v_cnt * d).astype(dt), np.zeros(v_cnt * d, dtype=dt)
            assert int(fn_all(
                v_cnt, band.ctypes.data, shift.ctypes.data, signs.ctypes.data,
                rhs.ctypes.data, x_out.ctypes.data, 0.0, 0.0, ws.ctypes.data, ws_b,
            )) == ok
            ref = np.linalg.solve(dense_sh, rhs.astype(np.float64))
            assert np.linalg.norm(x_out.astype(np.float64) - ref, np.inf) < tol
            if v_cnt == 12 and d == 3 and b == 2:
                fa = (v_cnt, band.ctypes.data, shift.ctypes.data)
                assert int(fn_fac(*fa, signs.ctypes.data, 0.0, 0.0, ws.ctypes.data, ws_b)) == ok
                x2 = rng.standard_normal(v_cnt * d).astype(dt)
                rhs2 = x2.copy()
                fn_sol(v_cnt, x2.ctypes.data, ws.ctypes.data)
                ref2 = np.linalg.solve(dense_sh, rhs2.astype(np.float64))
                assert np.linalg.norm(x2.astype(np.float64) - ref2, np.inf) < tol
                bad_sgn, snap = np.ones(v_cnt, np.int8), band.copy()
                rc_bad = int(fn_fac(*fa, bad_sgn.ctypes.data, 0.0, 0.0, ws.ctypes.data, ws_b))
                rc_ws = int(fn_fac(*fa, signs.ctypes.data, 0.0, 0.0, ws.ctypes.data, ws_b - 64))
                assert rc_bad == num_e and rc_ws == ws_e
                assert np.array_equal(band, snap, equal_nan=True)
                sing, z_sh = band.copy(), np.zeros(v_cnt * d, dtype=dt)
                sing[2, 0] = sing[2, 1:] = sing[1, 1] = sing[0, 2] = 0.0
                sa = (v_cnt, sing.ctypes.data, z_sh.ctypes.data, signs.ctypes.data)
                assert int(fn_fac(*sa, 0.0, 0.0, ws.ctypes.data, ws_b)) == num_e
                assert int(fn_fac(*sa, 1e-12, 1e-6, ws.ctypes.data, ws_b)) == ok
                xr = rhs2.copy()
                fn_sol(v_cnt, xr.ctypes.data, ws.ctypes.data)
                assert np.allclose(xr[2 * d : 3 * d], -1e6 * rhs2[2 * d : 3 * d], rtol=1e-10)
        assert compile_count == 1


def test_chain_riccati_kkt_parity_and_dynamic_horizon() -> None:
    vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    st = KernelStatus
    ok, num_e, ws_e = int(st.OK), int(st.ERR_NUMERIC), int(st.ERR_WORKSPACE)
    engine, pool = LLVMJITEngine(), WorkspacePool(64)
    specs = (
        (4, 2, np.dtype(np.float64), ctypes.c_double, 1e-10, (0, 1, 5, 50)),
        (1, 1, np.dtype(np.float64), ctypes.c_double, 1e-10, (0, 1, 6)),
        (4, 2, np.dtype(np.float32), ctypes.c_float, 1e-4, (0, 1, 8)),
    )
    cases = ((1, 0.0, 0.0), (1, 0.15, 0.25), (0, 0.0, 0.0), (0, 0.1, 0.3))
    for dz, dw, dt, cf, tol, horizons in specs:
        compile_count = 0
        mod = emit_chain_riccati_module(dz, dw, dt, entry_name="riccati")
        addrs, _h = engine.compile_module(mod, ("riccati",), opt_level=3)
        compile_count += 1
        fn = ctypes.CFUNCTYPE(
            i32, i64, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32, cf, cf, vp, vp, vp, vp, i64
        )(addrs["riccati"])
        for t_n in horizons:
            rng = np.random.default_rng(700 + t_n * 13 + dt.itemsize + dz)
            tc = max(t_n, 1)
            q_a, r_a = rng.standard_normal((t_n + 1, dz, dz)), rng.standard_normal((tc, dw, dw))
            q_m = (np.einsum("tij,tkj->tik", q_a, q_a) + 2.0 * np.eye(dz)).astype(dt)
            r_m = (np.einsum("tij,tkj->tik", r_a, r_a) + 2.5 * np.eye(dw)).astype(dt)
            s_m = (0.15 * rng.standard_normal((tc, dw, dz))).astype(dt)
            q_v = rng.standard_normal((t_n + 1, dz)).astype(dt)
            r_v = rng.standard_normal((tc, dw)).astype(dt)
            f_m = (0.4 * rng.standard_normal((tc, dz, dz)) + 0.5 * np.eye(dz)).astype(dt)
            g_m = (0.5 * rng.standard_normal((tc, dz, dw))).astype(dt)
            c_v, z_init = (
                rng.standard_normal((tc, dz)).astype(dt), rng.standard_normal(dz).astype(dt)
            )
            nu_bar = rng.standard_normal((t_n + 1, dz)).astype(dt)
            ws_b = chain_riccati_workspace_bytes(t_n, dz, dw, dt)
            ws = pool.acquire(ws_b)
            z_out, w_out = np.zeros((t_n + 1, dz), dtype=dt), np.zeros((tc, dw), dtype=dt)
            nu_out = np.zeros((t_n + 1, dz), dtype=dt)
            mp = (
                q_v.ctypes.data, r_v.ctypes.data, f_m.ctypes.data, g_m.ctypes.data, c_v.ctypes.data
            )
            op = (z_out.ctypes.data, w_out.ctypes.data, nu_out.ctypes.data)
            for fix_z0, sigma, delta in cases:
                nb_a = np.full_like(nu_bar, np.nan) if delta == 0.0 else nu_bar
                zi_a = np.full_like(z_init, np.nan) if fix_z0 == 0 else z_init
                assert int(fn(
                    t_n, q_m.ctypes.data, s_m.ctypes.data, r_m.ctypes.data, *mp,
                    zi_a.ctypes.data, nb_a.ctypes.data, fix_z0, sigma, delta,
                    *op, ws.ctypes.data, ws_b,
                )) == ok
                z_ref, w_ref, nu_ref = _dense_kkt_riccati(
                    q_m.astype(np.float64), s_m[:t_n].astype(np.float64),
                    r_m[:t_n].astype(np.float64), q_v.astype(np.float64),
                    r_v[:t_n].astype(np.float64), f_m[:t_n].astype(np.float64),
                    g_m[:t_n].astype(np.float64), c_v[:t_n].astype(np.float64),
                    z_init.astype(np.float64), nu_bar.astype(np.float64), fix_z0, sigma, delta,
                )
                assert np.linalg.norm(z_out.astype(np.float64) - z_ref, np.inf) < tol
                if t_n > 0:
                    assert np.linalg.norm(w_out[:t_n].astype(np.float64) - w_ref, np.inf) < tol
                assert np.linalg.norm(nu_out.astype(np.float64) - nu_ref, np.inf) < tol
            if t_n == 5 and dz == 4 and dt == np.dtype(np.float64):
                qz, sz, r_bad = np.zeros_like(q_m), np.zeros_like(s_m), -r_m
                zn = (z_init.ctypes.data, nu_bar.ctypes.data)
                assert int(fn(
                    t_n, qz.ctypes.data, sz.ctypes.data, r_m.ctypes.data, *mp, *zn,
                    1, 0.0, 0.2, *op, ws.ctypes.data, ws_b,
                )) == ok
                z_rz, w_rz, nu_rz = _dense_kkt_riccati(
                    qz, sz[:t_n], r_m[:t_n], q_v, r_v[:t_n], f_m[:t_n], g_m[:t_n],
                    c_v[:t_n], z_init, nu_bar, 1, 0.0, 0.2,
                )
                assert np.linalg.norm(z_out - z_rz, np.inf) < tol
                assert np.linalg.norm(w_out[:t_n] - w_rz, np.inf) < tol
                assert np.linalg.norm(nu_out - nu_rz, np.inf) < tol
                rc_b = int(fn(
                    t_n, q_m.ctypes.data, s_m.ctypes.data, r_bad.ctypes.data, *mp, *zn,
                    1, 0.0, 0.0, *op, ws.ctypes.data, ws_b,
                ))
                rc_w = int(fn(
                    t_n, q_m.ctypes.data, s_m.ctypes.data, r_m.ctypes.data, *mp, *zn,
                    1, 0.0, 0.0, *op, ws.ctypes.data, ws_b - 64,
                ))
                assert rc_b == num_e and rc_w == ws_e
        assert compile_count == 1
