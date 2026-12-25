from __future__ import annotations

import ctypes
from typing import Any

import llvmlite.ir as ir
import numpy as np
from scipy import sparse as sp_sparse
from scipy.optimize import brentq, linprog, minimize

from pdgc.compiler.runtime.abi import WorkspacePool
from pdgc.compiler.runtime.llvm._solver_qp_sparse import (
    SparseKKTSymbolic,
    build_sparse_kkt_symbolic,
    emit_qp_sparse_module,
    qp_sparse_workspace_bytes,
)
from pdgc.compiler.runtime.llvm._sparse_ldl_emit import (
    emit_qdldl_solve_fn,
    emit_sqd_qdldl_factor_fn,
)
from pdgc.compiler.runtime.llvm._sparse_qp_ops import (
    emit_csc_spmv_fn,
    emit_csc_spmv_t_fn,
    emit_qp_1d_linesearch_fn,
    emit_ruiz_equil_sparse_fn,
)
from pdgc.compiler.runtime.llvm.engine import LLVMJITEngine, compile_module_function


def _ptr(arr: np.ndarray) -> int:
    return arr.ctypes.data if arr.size > 0 else 0


def _compile_sparse_qp(dtype: np.dtype, name: str) -> tuple[Any, Any]:
    mod = emit_qp_sparse_module(dtype, entry_name=name)
    addr, handle = compile_module_function(mod, name, opt_level=3)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    sig = ctypes.CFUNCTYPE(
        i32, i64, i64, i64, i64, i64, i64,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, i32,
        vp, i64, i32, i32, i32, i32, f64, f64, f64, f64, f64, vp,
    )
    return sig(addr), handle


def _rand_csc(rng: np.random.Generator, r: int, c: int, dens: float) -> sp_sparse.csc_matrix:
    mat = np.where(rng.random((r, c)) < dens, rng.standard_normal((r, c)), 0.0)
    return sp_sparse.csc_matrix(mat)


def _solve_sparse_qp(
    cfn: Any, p_csc: sp_sparse.csc_matrix, q: np.ndarray, a_csc: sp_sparse.csc_matrix,
    l: np.ndarray, u: np.ndarray, lx: np.ndarray, ux: np.ndarray, *,
    dtype: np.dtype = np.dtype(np.float64), sym: SparseKKTSymbolic | None = None,
    x0: np.ndarray | None = None, y0: np.ndarray | None = None, z0: np.ndarray | None = None,
    lx_cache: np.ndarray | None = None, dinv_cache: np.ndarray | None = None,
    factor_valid: int = 0, solve_mode: int = 0, max_outer: int = 60, max_inner: int = 25,
    ruiz_iters: int = 10, eps_abs: float = 1e-10, eps_rel: float = 1e-10,
    sigma_init: float = 1e-6, rho_init: float = 1.0, delta_init: float = 1e-6,
    ws_override_bytes: int | None = None,
) -> dict[str, Any]:
    n, m = q.size, l.size
    p_u = sp_sparse.csc_matrix(sp_sparse.triu(p_csc))
    p_u.sum_duplicates()
    p_u.sort_indices()
    a_c = sp_sparse.csc_matrix(a_csc)
    a_c.sum_duplicates()
    a_c.sort_indices()
    kkt = sym if sym is not None else build_sparse_kkt_symbolic(n, m, p_u, a_c, use_rcm=True)
    p_ap, p_ai = p_u.indptr.astype(np.int64), p_u.indices.astype(np.int64)
    p_ax = np.ascontiguousarray(p_u.data, dtype=dtype)
    a_ap, a_ai = a_c.indptr.astype(np.int64), a_c.indices.astype(np.int64)
    a_ax = np.ascontiguousarray(a_c.data, dtype=dtype)
    qa, la, ua = (np.ascontiguousarray(v, dtype=dtype) for v in (q, l, u))
    lxa, uxa = np.ascontiguousarray(lx, dtype=dtype), np.ascontiguousarray(ux, dtype=dtype)
    x = np.zeros(n, dtype) if x0 is None else np.ascontiguousarray(x0, dtype).copy()
    y = np.zeros(m, dtype) if y0 is None else np.ascontiguousarray(y0, dtype).copy()
    z = np.zeros(n, dtype) if z0 is None else np.ascontiguousarray(z0, dtype).copy()
    act_in, act_bx = np.zeros(max(m, 1), np.int8), np.zeros(max(n, 1), np.int8)
    lx_out, dinv_out = np.zeros(max(kkt.kkt_lnnz, 1), dtype), np.zeros(max(n + m, 1), dtype)
    lxc = np.zeros(max(kkt.kkt_lnnz, 1), dtype) if lx_cache is None else lx_cache
    dinvc = np.zeros(max(n + m, 1), dtype) if dinv_cache is None else dinv_cache
    ws_b = qp_sparse_workspace_bytes(n, m, p_ax.size, a_ax.size, kkt.kkt_nnz, kkt.kkt_lnnz, dtype)
    ws, stats = WorkspacePool(64).acquire(ws_b), np.zeros(6, dtype=np.float64)
    rc = int(cfn(
        n, m, p_ax.size, a_ax.size, kkt.kkt_nnz, kkt.kkt_lnnz,
        _ptr(p_ap), _ptr(p_ai), _ptr(p_ax), _ptr(qa),
        _ptr(a_ap), _ptr(a_ai), _ptr(a_ax), _ptr(la), _ptr(ua), _ptr(lxa), _ptr(uxa),
        _ptr(kkt.Ap), _ptr(kkt.Ai), _ptr(kkt.etree), _ptr(kkt.Lnz), _ptr(kkt.Lp), _ptr(kkt.Li),
        _ptr(kkt.perm), _ptr(kkt.col_signs), _ptr(kkt.p_to_kkt), _ptr(kkt.a_to_kkt),
        _ptr(kkt.a_row_idx), _ptr(x), _ptr(y), _ptr(z), _ptr(act_in), _ptr(act_bx),
        _ptr(lx_out), _ptr(dinv_out), _ptr(lxc), _ptr(dinvc), int(factor_valid),
        ws.ctypes.data, ws_b if ws_override_bytes is None else ws_override_bytes,
        int(solve_mode), int(max_outer), int(max_inner), int(ruiz_iters),
        float(eps_abs), float(eps_rel), float(sigma_init), float(rho_init), float(delta_init),
        stats.ctypes.data,
    ))
    return {
        "rc": rc, "x": x, "y": y, "z": z, "stats": stats, "sym": kkt,
        "active_in": act_in[:m].copy(), "active_box": act_bx[:n].copy(),
        "lx_out": lx_out, "dinv_out": dinv_out, "lx_cache": lxc, "dinv_cache": dinvc,
    }


def test_sqd_qdldl_factor_and_solve_exact_and_inertia_reg() -> None:
    vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    eng = LLVMJITEngine.default()
    for dtype, tol, eps_reg in (
        (np.dtype(np.float64), 1e-11, 1e-13), (np.dtype(np.float32), 2e-4, 1e-7)
    ):
        ct = ctypes.c_float if dtype == np.dtype(np.float32) else ctypes.c_double
        mod = ir.Module(name=f"test_sqd_{dtype.name}")
        emit_sqd_qdldl_factor_fn(mod, dtype, "sqd_fac", internal=False)
        emit_qdldl_solve_fn(mod, dtype, "sqd_sol", internal=False)
        addrs, _h = eng.compile_module(mod, ("sqd_fac", "sqd_sol"), opt_level=3)
        fac_fn = ctypes.CFUNCTYPE(
            i32, i64, vp, vp, vp, vp, vp, ct, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
        )(addrs["sqd_fac"])
        sol_fn = ctypes.CFUNCTYPE(None, i64, vp, vp, vp, vp, vp)(addrs["sqd_sol"])

        rng = np.random.default_rng(42)
        for n, m in ((12, 8), (80, 40)):
            p_raw = _rand_csc(rng, n, n, 0.15)
            p_mat = sp_sparse.csc_matrix(p_raw.T @ p_raw + 2.0 * sp_sparse.eye(n))
            p_u = sp_sparse.csc_matrix(sp_sparse.triu(p_mat))
            p_u.sum_duplicates()
            p_u.sort_indices()
            a_mat = _rand_csc(rng, m, n, 0.15)
            a_mat.sum_duplicates()
            a_mat.sort_indices()
            sym = build_sparse_kkt_symbolic(n, m, p_u, a_mat, use_rcm=True)
            n_tot = n + m
            kkt_ax = np.zeros(sym.kkt_nnz, dtype=dtype)
            kkt_ax[sym.p_to_kkt] = p_u.data.astype(dtype)
            kkt_ax[sym.a_to_kkt] = a_mat.data.astype(dtype)
            ax_orig = kkt_ax.copy()
            dshift = np.where(sym.perm < n, 0.5, -0.25).astype(dtype)
            lnz_c = max(sym.kkt_lnnz, 1)
            li, lx = np.zeros(lnz_c, np.int64), np.zeros(lnz_c, dtype)
            d, dinv, yw = np.zeros(n_tot, dtype), np.zeros(n_tot, dtype), np.zeros(n_tot, dtype)
            iw, lnx = np.zeros(n_tot, np.int64), np.zeros(n_tot, np.int64)
            bw = np.zeros(n_tot, np.int8)
            st = fac_fn(
                n_tot, sym.Ap.ctypes.data, sym.Ai.ctypes.data, kkt_ax.ctypes.data,
                dshift.ctypes.data, sym.col_signs.ctypes.data, eps_reg,
                sym.etree.ctypes.data, sym.Lnz.ctypes.data, sym.Lp.ctypes.data,
                li.ctypes.data, lx.ctypes.data, d.ctypes.data, dinv.ctypes.data,
                yw.ctypes.data, iw.ctypes.data, lnx.ctypes.data, bw.ctypes.data,
            )
            assert st == 0 and np.array_equal(kkt_ax, ax_orig)
            assert np.array_equal(li[: sym.kkt_lnnz], sym.Li) and np.all(d * sym.col_signs > 0.0)
            rhs = rng.standard_normal(n_tot).astype(dtype)
            xp = rhs[sym.perm].copy()
            sol_fn(
                n_tot, sym.Lp.ctypes.data, li.ctypes.data, lx.ctypes.data,
                dinv.ctypes.data, xp.ctypes.data,
            )
            x = np.empty(n_tot, dtype=dtype)
            x[sym.perm] = xp
            k_full = sp_sparse.bmat(
                [[p_mat + 0.5 * sp_sparse.eye(n), a_mat.T], [a_mat, -0.25 * sp_sparse.eye(m)]],
                format="csc",
            )
            assert np.linalg.norm(k_full @ x - rhs, np.inf) / np.linalg.norm(rhs, np.inf) < tol

        ap, ai = np.array([0, 1, 2], np.int64), np.array([0, 1], np.int64)
        ax_s, ds = np.array([-1e-4, 0.0], dtype), np.zeros(2, dtype)
        sgns = np.array([1, -1], np.int8)
        et, lnz, lp = np.array([-1, -1], np.int64), np.zeros(2, np.int64), np.zeros(3, np.int64)
        li0, lx0 = np.zeros(1, np.int64), np.zeros(1, dtype)
        d0, di0, yw0 = np.zeros(2, dtype), np.zeros(2, dtype), np.zeros(2, dtype)
        iw0, ln0, bw0 = np.zeros(2, np.int64), np.zeros(2, np.int64), np.zeros(2, np.int8)
        tail = (
            ds.ctypes.data, sgns.ctypes.data, 1e-6, et.ctypes.data, lnz.ctypes.data,
            lp.ctypes.data, li0.ctypes.data, lx0.ctypes.data, d0.ctypes.data, di0.ctypes.data,
            yw0.ctypes.data, iw0.ctypes.data, ln0.ctypes.data, bw0.ctypes.data,
        )
        assert fac_fn(2, ap.ctypes.data, ai.ctypes.data, ax_s.ctypes.data, *tail) == 0
        assert d0[0] >= 1e-4 * 0.99 and d0[1] <= -1e-6 * 0.99
        ax_nan = np.array([np.nan, 0.0], dtype=dtype)
        assert fac_fn(2, ap.ctypes.data, ai.ctypes.data, ax_nan.ctypes.data, *tail) == 1


def test_sparse_qp_ops_spmv_ruiz_and_1d_linesearch() -> None:
    f64 = np.dtype(np.float64)
    mod = ir.Module(name="test_qp_ops")
    emit_csc_spmv_fn(mod, f64, "spmv", internal=False)
    emit_csc_spmv_t_fn(mod, f64, "spmvt", internal=False)
    emit_ruiz_equil_sparse_fn(mod, f64, "ruiz", internal=False)
    emit_qp_1d_linesearch_fn(mod, f64, "ls1d", internal=False)
    syms = ("spmv", "spmvt", "ruiz", "ls1d")
    addrs, _h = LLVMJITEngine.default().compile_module(mod, syms, opt_level=3)
    vp, i64, i32, dbl = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    spmv = ctypes.CFUNCTYPE(None, i64, i64, vp, vp, vp, vp, vp)(addrs["spmv"])
    spmvt = ctypes.CFUNCTYPE(None, i64, i64, vp, vp, vp, vp, vp)(addrs["spmvt"])
    ruiz = ctypes.CFUNCTYPE(
        None, i64, i64, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i32
    )(addrs["ruiz"])
    ls1d = ctypes.CFUNCTYPE(
        dbl, i64, i64, dbl, dbl, dbl, dbl, dbl, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    )(addrs["ls1d"])

    rng = np.random.default_rng(7)
    a_mat = _rand_csc(rng, 15, 20, 0.25)
    ap, ai, ax = a_mat.indptr.astype(np.int64), a_mat.indices.astype(np.int64), a_mat.data.copy()
    x, y = rng.standard_normal(20), np.zeros(15)
    spmv(15, 20, ap.ctypes.data, ai.ctypes.data, ax.ctypes.data, x.ctypes.data, y.ctypes.data)
    assert np.allclose(y, a_mat @ x, atol=1e-13)
    u, v = rng.standard_normal(15), np.zeros(20)
    spmvt(15, 20, ap.ctypes.data, ai.ctypes.data, ax.ctypes.data, u.ctypes.data, v.ctypes.data)
    assert np.allclose(v, a_mat.T @ u, atol=1e-13)

    p_ill = sp_sparse.csc_matrix(np.diag([1.0, 1e8, 1e-4, 1e4]))
    a_ill = sp_sparse.csc_matrix(np.array([[1e-3, 1e3, 0.0, 2.0], [0.0, 1.0, 1e-4, 1e2]]))
    p_ap_i, p_ai_i = p_ill.indptr.astype(np.int64), p_ill.indices.astype(np.int64)
    a_ap_i, a_ai_i = a_ill.indptr.astype(np.int64), a_ill.indices.astype(np.int64)
    q0 = np.array([1.0, -1e5, 2e-2, 50.0])
    l0, u0 = np.array([-np.inf, -5.0]), np.array([10.0, np.inf])
    lx0, ux0 = np.array([-1.0, -np.inf, 0.0, -2.0]), np.array([np.inf, 3.0, 10.0, 4.0])
    ps, a_s, qs = p_ill.data.copy(), a_ill.data.copy(), q0.copy()
    ls_, us_, lxs, uxs = l0.copy(), u0.copy(), lx0.copy(), ux0.copy()
    dx_sc, ey_sc, c_sc, wn, wm = np.zeros(4), np.zeros(2), np.zeros(1), np.zeros(4), np.zeros(2)
    ruiz(
        4, 2, p_ap_i.ctypes.data, p_ai_i.ctypes.data, ps.ctypes.data,
        a_ap_i.ctypes.data, a_ai_i.ctypes.data, a_s.ctypes.data,
        qs.ctypes.data, ls_.ctypes.data, us_.ctypes.data, lxs.ctypes.data, uxs.ctypes.data,
        dx_sc.ctypes.data, ey_sc.ctypes.data, c_sc.ctypes.data, wn.ctypes.data, wm.ctypes.data, 10,
    )
    p_ref = c_sc[0] * np.diag(dx_sc) @ p_ill.toarray() @ np.diag(dx_sc)
    a_ref = np.diag(ey_sc) @ a_ill.toarray() @ np.diag(dx_sc)
    a_got = sp_sparse.csc_matrix((a_s, a_ill.indices, a_ill.indptr), (2, 4)).toarray()
    assert np.allclose(np.diag(ps), p_ref, rtol=1e-12) and np.allclose(a_got, a_ref, rtol=1e-12)
    assert np.allclose(qs, c_sc[0] * dx_sc * q0, rtol=1e-12) and np.linalg.cond(p_ref) < 10.0
    assert np.isneginf(ls_[0]) and np.isposinf(us_[1]) and np.isposinf(uxs[0])

    a = np.array
    x_v, dx_v, zb = a([0.0, 0.2, -0.5]), a([1.2, -0.7, 0.9]), a([0.1, -0.2, 0.0])
    lxb, uxb = a([-0.5, -1.0, -np.inf]), a([0.4, np.inf, 0.3])
    ax_v, dax_v, yb = a([0.1, -0.2, 0.0]), a([0.8, 1.5, -0.6]), a([0.0, 0.3, -0.1])
    lb, ub, is_eq = a([-np.inf, -0.5, -0.2]), a([0.5, 0.7, 0.4]), a([0, 0, 1], np.int8)
    b0, a0, wp, ry, rx = -3.2, 0.85, 1.0, 5.0, 3.0

    def g_ref(alp: float) -> float:
        p = 0.0
        for i in range(3):
            if is_eq[i] == 0:
                wi = ax_v[i] + yb[i] / ry + alp * dax_v[i]
                p += dax_v[i] * ry * (wi - np.clip(wi, lb[i], ub[i]))
        for j in range(3):
            wj = x_v[j] + zb[j] / rx + alp * dx_v[j]
            p += dx_v[j] * rx * (wj - np.clip(wj, lxb[j], uxb[j]))
        return b0 + alp * a0 + wp * p

    root_raw = brentq(g_ref, 0.0, 20.0, xtol=1e-14)
    assert isinstance(root_raw, float)
    alp_got = float(ls1d(
        3, 3, b0, a0, wp, ry, rx, x_v.ctypes.data, dx_v.ctypes.data, zb.ctypes.data,
        lxb.ctypes.data, uxb.ctypes.data, ax_v.ctypes.data, dax_v.ctypes.data,
        yb.ctypes.data, lb.ctypes.data, ub.ctypes.data, is_eq.ctypes.data,
    ))
    assert abs(alp_got - root_raw) < 1e-11 and abs(g_ref(alp_got)) < 1e-11


def test_sparse_qp_solver_accuracy_conditioning_lp_and_warmstart() -> None:
    cfn, _h = _compile_sparse_qp(np.dtype(np.float64), "test_qp_sparse_f64")
    rng = np.random.default_rng(123)
    for n, m_eq, m_in, dens in ((6, 2, 4, 0.5), (40, 8, 20, 0.15), (200, 20, 60, 0.12)):
        r_m = _rand_csc(rng, n, n, dens)
        p_full = sp_sparse.csc_matrix(r_m.T @ r_m + 0.5 * sp_sparse.eye(n))
        x_feas, q = rng.uniform(-0.8, 0.8, size=n), rng.standard_normal(n)
        a_mat = (
            sp_sparse.csc_matrix(rng.standard_normal((m_eq + m_in, n)))
            if n == 6
            else _rand_csc(rng, m_eq + m_in, n, dens)
        )
        ax_f = a_mat @ x_feas
        l, u = np.empty(m_eq + m_in), np.empty(m_eq + m_in)
        l[:m_eq] = u[:m_eq] = ax_f[:m_eq]
        l[m_eq:] = ax_f[m_eq:] - rng.uniform(0.05, 1.0, size=m_in)
        u[m_eq:] = ax_f[m_eq:] + rng.uniform(0.05, 1.0, size=m_in)
        l[m_eq], u[-1] = -np.inf, np.inf
        lx, ux = np.full(n, -1.2), np.full(n, 1.2)
        lx[0], ux[-1] = -np.inf, np.inf
        res = _solve_sparse_qp(cfn, p_full, q, a_mat, l, u, lx, ux, eps_abs=1e-10, eps_rel=1e-10)
        assert res["rc"] == 0 and res["stats"][1] <= 1e-8 and res["stats"][2] <= 1e-8
        x, y, z = res["x"], res["y"], res["z"]
        assert np.linalg.norm(p_full @ x + q + a_mat.T @ y + z, np.inf) <= 1e-8
        assert np.isclose(res["stats"][0], 0.5 * float(x @ (p_full @ x)) + float(q @ x), atol=1e-10)
        if n == 6:
            p_d, a_d = p_full.toarray(), a_mat.toarray()
            cons = [
                {"type": "eq", "fun": lambda v: a_d[:m_eq] @ v - l[:m_eq]},
                {"type": "ineq", "fun": lambda v: u[m_eq:-1] - a_d[m_eq:-1] @ v},
                {"type": "ineq", "fun": lambda v: a_d[m_eq + 1 :] @ v - l[m_eq + 1 :]},
            ]
            bnds = [
                (None if np.isneginf(lo) else lo, None if np.isposinf(hi) else hi)
                for lo, hi in zip(lx, ux)
            ]
            sol = minimize(
                lambda v: 0.5 * float(v @ (p_d @ v)) + float(q @ v), x_feas,
                jac=lambda v: p_d @ v + q, bounds=bnds, constraints=cons,
                method="SLSQP", options={"ftol": 1e-13, "maxiter": 500},
            )
            assert sol.success and np.allclose(x, sol.x, atol=1e-6)
            ws = _solve_sparse_qp(
                cfn, p_full, q, a_mat, l, u, lx, ux,
                sym=res["sym"], x0=x, y0=y, z0=z, eps_abs=1e-8, eps_rel=1e-8,
            )
            assert ws["rc"] == 0 and ws["stats"][3] == 0.0 and ws["stats"][4] == 0.0
            assert np.all(np.isfinite(ws["dinv_out"])) and np.all(ws["dinv_out"] != 0.0)

    a, csc = np.array, sp_sparse.csc_matrix
    scales, t_ill = np.geomspace(1.0, 1e8, 8), np.linspace(0.5, 1.5, 8)
    p_ill, q_ill = csc(np.diag(scales)), -scales * t_ill
    a_ill = csc(a([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    res_ill = _solve_sparse_qp(
        cfn, p_ill, q_ill, a_ill, a([-np.inf]), a([0.8]),
        np.full(8, -10.0), np.full(8, 10.0), ruiz_iters=10, eps_abs=1e-7, eps_rel=0.0,
    )
    y_ex = (t_ill[0] + t_ill[1] - 0.8) / (1.0 / scales[0] + 1.0 / scales[1])
    x_ex = t_ill.copy()
    x_ex[0], x_ex[1] = t_ill[0] - y_ex / scales[0], t_ill[1] - y_ex / scales[1]
    assert res_ill["rc"] == 0 and res_ill["stats"][1] <= 1e-7 and res_ill["stats"][2] <= 1e-7
    assert np.allclose(res_ill["x"], x_ex, atol=1e-7)
    p_lp, q_lp = csc((3, 3), dtype=np.float64), a([-2.0, -3.0, -1.0])
    a_lp = csc(a([[1.0, 1.0, 1.0], [2.0, 1.0, 0.0]]))
    l_lp, u_lp, lx_lp, ux_lp = a([-np.inf, -np.inf]), a([4.0, 5.0]), np.zeros(3), np.full(3, 3.0)
    r_lp = _solve_sparse_qp(cfn, p_lp, q_lp, a_lp, l_lp, u_lp, lx_lp, ux_lp, eps_abs=1e-9)
    lpr = linprog(q_lp, A_ub=a_lp.toarray(), b_ub=u_lp, bounds=(0.0, 3.0), method="highs")
    assert r_lp["rc"] == 0 and np.isclose(r_lp["stats"][0], float(lpr.fun), atol=1e-7)
    assert np.allclose(r_lp["x"], lpr.x, atol=1e-6)
    p_rd, a_rd = csc(np.eye(3)), csc(a([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]]))
    r_rd = _solve_sparse_qp(
        cfn, p_rd, a([-2.0, -4.0, 1.0]), a_rd, a([1.0, 2.0]), a([1.0, 2.0]),
        np.full(3, -5.0), np.full(3, 5.0), ruiz_iters=0, eps_abs=1e-10, eps_rel=1e-10,
    )
    assert r_rd["rc"] == 0 and np.allclose(r_rd["x"], [-0.5, 1.5, -1.0], atol=1e-7)
    assert np.array_equal(r_rd["active_in"], a([1, 1], dtype=np.int8))


def test_sparse_qp_admm_cached_factor_infeas_f32_and_edge_cases() -> None:
    f64, f32 = np.dtype(np.float64), np.dtype(np.float32)
    cfn64, _h64 = _compile_sparse_qp(f64, "test_qp_sp_m1_f64")
    cfn32, _h32 = _compile_sparse_qp(f32, "test_qp_sp_m1_f32")
    rng = np.random.default_rng(321)
    n, m = 30, 15
    rm = _rand_csc(rng, n, n, 0.15)
    p_m = sp_sparse.csc_matrix(rm.T @ rm + sp_sparse.eye(n))
    a_m = _rand_csc(rng, m, n, 0.2)
    l_m, u_m, lx_m, ux_m = np.full(m, -1.0), np.full(m, 1.0), np.full(n, -1.5), np.full(n, 1.5)
    l_m[0] = u_m[0] = 0.2
    q1, q2 = rng.standard_normal(n), rng.standard_normal(n)
    ref1 = _solve_sparse_qp(cfn64, p_m, q1, a_m, l_m, u_m, lx_m, ux_m, solve_mode=0)
    ad1 = _solve_sparse_qp(cfn64, p_m, q1, a_m, l_m, u_m, lx_m, ux_m, solve_mode=1, factor_valid=0)
    assert ad1["rc"] == 0 and np.allclose(ad1["x"], ref1["x"], atol=1e-7)
    ref2 = _solve_sparse_qp(cfn64, p_m, q2, a_m, l_m, u_m, lx_m, ux_m, solve_mode=0)
    ad2 = _solve_sparse_qp(
        cfn64, p_m, q2, a_m, l_m, u_m, lx_m, ux_m, sym=ad1["sym"],
        lx_cache=ad1["lx_cache"], dinv_cache=ad1["dinv_cache"], factor_valid=1, solve_mode=1,
    )
    assert ad2["rc"] == 0 and np.allclose(ad2["x"], ref2["x"], atol=1e-7)

    csc, a1, b10 = sp_sparse.csc_matrix, np.array, np.full(2, 10.0)
    p_pi, a_pi = csc(np.eye(2)), csc(a1([[1.0, 1.0], [1.0, 1.0]]))
    assert _solve_sparse_qp(
        cfn64, p_pi, np.zeros(2), a_pi, a1([2.0, -np.inf]), a1([np.inf, 1.0]), -b10, b10
    )["rc"] == 2
    assert _solve_sparse_qp(
        cfn64, csc((2, 2)), a1([-1.0, -1.0]), csc(a1([[1.0, -1.0]])),
        a1([-1.0]), a1([1.0]), np.zeros(2), a1([np.inf, np.inf]),
    )["rc"] == 3
    assert _solve_sparse_qp(
        cfn64, p_pi, np.zeros(2), a_pi, a1([3.0, 0.0]), np.ones(2), -np.ones(2), np.ones(2)
    )["rc"] == 5
    assert _solve_sparse_qp(
        cfn64, p_pi, np.zeros(2), a_pi, np.zeros(2), np.ones(2), -np.ones(2), np.ones(2),
        ws_override_bytes=8,
    )["rc"] == 4
    z0, e00, e10 = np.zeros(0), csc((0, 0)), csc((1, 0))
    assert _solve_sparse_qp(cfn64, e00, z0, e10, a1([-1.0]), a1([1.0]), z0, z0)["rc"] == 0
    assert _solve_sparse_qp(cfn64, e00, z0, e10, a1([1.0]), a1([2.0]), z0, z0)["rc"] == 2
    r_m0 = _solve_sparse_qp(
        cfn64, csc(np.diag([2.0, 4.0])), a1([-4.0, -4.0]), csc((0, 2)), z0, z0,
        np.zeros(2), a1([1.0, 0.5]),
    )
    assert r_m0["rc"] == 0 and np.allclose(r_m0["x"], [1.0, 0.5], atol=1e-9)
    assert np.array_equal(r_m0["active_box"], np.array([1, 1], dtype=np.int8))
    r_f32 = _solve_sparse_qp(
        cfn32, p_m, q1, a_m, l_m, u_m, lx_m, ux_m, dtype=f32,
        eps_abs=1e-4, eps_rel=1e-4, sigma_init=1e-4, delta_init=1e-4,
    )
    assert r_f32["rc"] == 0 and r_f32["stats"][1] <= 1e-3 and r_f32["stats"][2] <= 1e-3
    assert np.allclose(r_f32["x"], ref1["x"], atol=1e-3)
