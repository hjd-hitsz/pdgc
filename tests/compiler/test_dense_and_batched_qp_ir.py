from __future__ import annotations

import ctypes
from typing import Any

import llvmlite.ir as ir
import numpy as np
import pytest
from scipy.optimize import linprog, minimize

from pdgc.compiler.runtime.abi import WorkspacePool
from pdgc.compiler.runtime.llvm._solver_qp_dense import (
    batched_qp_workspace_bytes,
    emit_batched_qp_module,
    emit_qp_dense_core_fn,
    emit_qp_dense_module,
    qp_dense_workspace_bytes,
)
from pdgc.compiler.runtime.llvm._solver_qp_dense_core import (
    emit_sqd_ldl_factor_fn,
    emit_sqd_ldl_solve_fn,
)
from pdgc.compiler.runtime.llvm.engine import LLVMJITEngine, compile_module_function
from pdgc.compiler.runtime.parallel import dispatch_range_chunks
from pdgc.config import RuntimeConfig, thread_limits


def _compile_dense_qp(
    dtype: np.dtype, *, lapack_min_n: int | None = None
) -> tuple[Any, Any, str]:
    mod = emit_qp_dense_module(dtype, entry_name="qp_dense_test", lapack_min_n=lapack_min_n)
    addr, handle = compile_module_function(mod, "qp_dense_test", opt_level=3)
    vp, c64, c32, cd = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        c32, c64, c64, *([vp] * 10), vp, c64, c32, c32, cd, cd, cd, cd, cd, c32, *([vp] * 5)
    )(addr)
    return cfn, handle, str(mod)


def _run_dense_qp(
    cfn: Any, P: np.ndarray, q: np.ndarray, A: np.ndarray,
    l: np.ndarray, u: np.ndarray, lx: np.ndarray, ux: np.ndarray, *,
    x0: np.ndarray | None = None, y0: np.ndarray | None = None, z0: np.ndarray | None = None,
    max_outer: int = 200, max_inner: int = 25, eps_abs: float = 1e-8, eps_rel: float = 1e-8,
    sigma: float = 1e-6, rho: float = 1.0, delta: float = 1e-6, ruiz_iters: int = 10,
    export_masks: bool = False, export_kkt: bool = False, ws_override: int | None = None,
) -> dict[str, Any]:
    dt, n, m = P.dtype, q.shape[0], l.shape[0]
    p_c, q_c, a_c = (np.ascontiguousarray(v, dtype=dt) for v in (P, q, A))
    l_c, u_c, lx_c, ux_c = (np.ascontiguousarray(v, dtype=dt) for v in (l, u, lx, ux))
    x = np.zeros(n, dtype=dt) if x0 is None else np.array(x0, dtype=dt, copy=True)
    y = np.zeros(m, dtype=dt) if y0 is None else np.array(y0, dtype=dt, copy=True)
    z = np.zeros(n, dtype=dt) if z0 is None else np.array(z0, dtype=dt, copy=True)
    ws_b = qp_dense_workspace_bytes(n, m, dt) if ws_override is None else int(ws_override)
    ws = WorkspacePool(64).acquire(max(ws_b, 64))
    stats = np.zeros(6, dtype=np.float64)
    act_in = np.zeros(m, dtype=np.int8) if export_masks else None
    act_box = np.zeros(n, dtype=np.int8) if export_masks else None
    tot_n = n + int(np.sum(np.isfinite(l_c) & (l_c == u_c)))
    l_out = np.zeros((tot_n, tot_n), dtype=dt) if export_kkt else None
    dinv_out = np.zeros(tot_n, dtype=dt) if export_kkt else None
    rc = int(cfn(
        n, m, p_c.ctypes.data, q_c.ctypes.data, a_c.ctypes.data,
        l_c.ctypes.data, u_c.ctypes.data, lx_c.ctypes.data, ux_c.ctypes.data,
        x.ctypes.data, y.ctypes.data, z.ctypes.data, ws.ctypes.data, ws_b,
        max_outer, max_inner, eps_abs, eps_rel, sigma, rho, delta, ruiz_iters,
        0 if act_in is None else act_in.ctypes.data,
        0 if act_box is None else act_box.ctypes.data,
        0 if l_out is None else l_out.ctypes.data,
        0 if dinv_out is None else dinv_out.ctypes.data,
        stats.ctypes.data,
    ))
    return {
        "rc": rc, "x": x, "y": y, "z": z, "stats": stats,
        "act_in": act_in, "act_box": act_box, "L_out": l_out, "Dinv_out": dinv_out,
    }


def _kkt_residuals(
    P: np.ndarray, q: np.ndarray, A: np.ndarray, l: np.ndarray, u: np.ndarray,
    lx: np.ndarray, ux: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray,
) -> tuple[float, float, float]:
    ax = A @ x if A.shape[0] > 0 else np.empty(0, dtype=x.dtype)
    p_ax = float(np.max(np.abs(ax - np.clip(ax, l, u)))) if ax.size > 0 else 0.0
    p_x = float(np.max(np.abs(x - np.clip(x, lx, ux)))) if x.size > 0 else 0.0
    grad = (P @ x if x.size > 0 else np.empty(0, dtype=x.dtype)) + q + z
    grad = grad + A.T @ y if A.shape[0] > 0 else grad
    dual = float(np.max(np.abs(grad))) if grad.size > 0 else 0.0
    comp = 0.0
    for vec, mul, lo, hi in ((ax, y, l, u), (x, z, lx, ux)):
        for i in range(mul.size):
            if np.isfinite(lo[i]) and lo[i] == hi[i]:
                continue
            mv = float(mul[i])
            if mv > 0.0:
                comp = max(comp, min(mv, abs(float(hi[i] - vec[i])) if np.isfinite(hi[i]) else mv))
            elif mv < 0.0:
                g = abs(float(vec[i] - lo[i])) if np.isfinite(lo[i]) else -mv
                comp = max(comp, min(-mv, g))
    return max(p_ax, p_x), dual, comp


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sqd_ldl_factor_and_solve_direct(dtype: type[np.floating[Any]]) -> None:
    dt = np.dtype(dtype)
    mod = ir.Module(name=f"test_sqd_{dt.name}")
    emit_sqd_ldl_factor_fn(mod, dt, "sqd_fac", internal=False)
    emit_sqd_ldl_solve_fn(mod, dt, "sqd_sol", internal=False)
    addrs, _h = LLVMJITEngine.default().compile_module(mod, ("sqd_fac", "sqd_sol"), opt_level=3)
    vp, c64 = ctypes.c_void_p, ctypes.c_int64
    fac_fn = ctypes.CFUNCTYPE(ctypes.c_int32, c64, c64, vp, vp, vp, vp)(addrs["sqd_fac"])
    sol_fn = ctypes.CFUNCTYPE(None, c64, vp, vp, vp)(addrs["sqd_sol"])

    rng = np.random.default_rng(7)
    for n, m_eq in ((10, 0), (12, 5), (8, 4)):
        tot = n + m_eq
        b_mat, ae = rng.standard_normal((n, n)), rng.standard_normal((m_eq, n))
        if n == 8 and m_eq == 4:
            ae[3] = ae[0] + ae[1]
        k_mat = np.zeros((tot, tot), dtype=dt)
        k_mat[:n, :n] = b_mat.T @ b_mat + 0.5 * np.eye(n)
        if m_eq > 0:
            k_mat[n:, :n], k_mat[:n, n:], k_mat[n:, n:] = ae, ae.T, -1e-4 * np.eye(m_eq)
        l_mat = np.zeros_like(k_mat)
        dinv, vrow = np.zeros(tot, dtype=dt), np.zeros(tot, dtype=dt)
        st = fac_fn(
            n, m_eq, k_mat.ctypes.data, l_mat.ctypes.data, dinv.ctypes.data, vrow.ctypes.data
        )
        assert st == 0 and np.all(dinv[:n] > 0) and np.all(dinv[n:] < 0)
        tol = 1e-10 if dt == np.float64 else 1e-3
        assert np.max(np.abs(l_mat @ np.diag(1.0 / dinv) @ l_mat.T - k_mat)) < tol
        rhs = rng.standard_normal(tot).astype(dt)
        sol = rhs.copy()
        sol_fn(tot, l_mat.ctypes.data, dinv.ctypes.data, sol.ctypes.data)
        assert np.max(np.abs(k_mat @ sol - rhs)) < tol * max(1.0, float(np.max(np.abs(rhs))))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_dense_qp_convex_mixed_constraints_vs_scipy(dtype: type[np.floating[Any]]) -> None:
    dt = np.dtype(dtype)
    cfn, _h, _ir = _compile_dense_qp(dt)
    rng = np.random.default_rng(42)
    n, m_eq, m = 10, 3, 9
    b_mat = rng.standard_normal((n, n))
    P = (b_mat.T @ b_mat + 0.5 * np.eye(n)).astype(dt)
    q, x_feas = rng.standard_normal(n).astype(dt), rng.uniform(-0.5, 0.5, size=n)
    A = rng.standard_normal((m, n)).astype(dt)
    ax_f = A @ x_feas
    l, u = np.full(m, -np.inf, dtype=dt), np.full(m, np.inf, dtype=dt)
    l[:m_eq] = u[:m_eq] = ax_f[:m_eq]
    u[m_eq : m_eq + 3] = ax_f[m_eq : m_eq + 3] + 0.2
    l[m_eq + 3 :], u[m_eq + 3 :] = ax_f[m_eq + 3 :] - 0.15, ax_f[m_eq + 3 :] + 0.35
    lx, ux = np.full(n, -0.8, dtype=dt), np.full(n, 0.9, dtype=dt)
    lx[0], ux[1] = -np.inf, np.inf

    eps = 1e-9 if dt == np.float64 else 1e-4
    sd = 1e-6 if dt == np.float64 else 1e-4
    res = _run_dense_qp(cfn, P, q, A, l, u, lx, ux, eps_abs=eps, eps_rel=eps, sigma=sd, delta=sd)
    assert res["rc"] == 0
    pr, dr, cp = _kkt_residuals(P, q, A, l, u, lx, ux, res["x"], res["y"], res["z"])
    tol_chk = 1e-7 if dt == np.float64 else 2e-3
    assert pr < tol_chk and dr < tol_chk and cp < tol_chk
    obj_true = 0.5 * float(res["x"] @ (P @ res["x"])) + float(q @ res["x"])
    assert abs(res["stats"][0] - obj_true) < 1e-6 * max(1.0, abs(obj_true))
    assert res["stats"][3] >= 1.0 and res["stats"][4] >= 1.0

    if dt == np.float64:
        cons: list[dict[str, Any]] = [
            {"type": "eq", "fun": lambda xv: A[:m_eq] @ xv - l[:m_eq], "jac": lambda xv: A[:m_eq]}
        ]
        for i in range(m_eq, m):
            if np.isfinite(u[i]):
                cons.append({"type": "ineq", "fun": lambda xv, idx=i: u[idx] - A[idx] @ xv,
                             "jac": lambda xv, idx=i: -A[idx]})
            if np.isfinite(l[i]):
                cons.append({"type": "ineq", "fun": lambda xv, idx=i: A[idx] @ xv - l[idx],
                             "jac": lambda xv, idx=i: A[idx]})
        bnds = [
            (None if not np.isfinite(lx[j]) else float(lx[j]),
             None if not np.isfinite(ux[j]) else float(ux[j]))
            for j in range(n)
        ]
        ref = minimize(
            lambda xv: 0.5 * float(xv @ (P @ xv)) + float(q @ xv), x_feas,
            jac=lambda xv: P @ xv + q, bounds=bnds, constraints=cons, method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        assert ref.success and np.max(np.abs(res["x"] - ref.x)) < 1e-5


def test_dense_qp_lp_singular_pure_eq_and_box_only() -> None:
    dt = np.dtype(np.float64)
    cfn, _h, _ir = _compile_dense_qp(dt)
    q0 = np.array([1.0, 2.0, -3.0], dtype=dt)
    A0 = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]], dtype=dt)
    lp_res = _run_dense_qp(
        cfn, np.zeros((3, 3)), q0, A0, np.array([1.0, -np.inf]), np.array([4.0, 1.0]),
        np.zeros(3), np.full(3, 2.0), eps_abs=1e-9, eps_rel=1e-9,
    )
    ref_lp = linprog(
        q0, A_ub=np.vstack([A0, -A0[:1]]), b_ub=np.array([4.0, 1.0, -1.0]),
        bounds=[(0.0, 2.0)] * 3, method="highs",
    )
    assert lp_res["rc"] == 0 and ref_lp.success
    assert abs(lp_res["stats"][0] - float(ref_lp.fun)) < 1e-7
    assert np.max(np.abs(lp_res["x"] - ref_lp.x)) < 1e-6

    v_s = np.array([[1.0, 2.0, -1.0, 0.5], [0.5, -1.0, 1.0, 2.0]], dtype=dt)
    Ps, qs, As = v_s.T @ v_s, np.array([-1.0, 0.5, -2.0, 1.0]), np.ones((1, 4))
    ls, us, lxs, uxs = np.array([1.0]), np.array([1.0]), np.full(4, -2.0), np.full(4, 2.0)
    s_res = _run_dense_qp(cfn, Ps, qs, As, ls, us, lxs, uxs, eps_abs=1e-9, eps_rel=1e-9)
    pr, dr, cp = _kkt_residuals(Ps, qs, As, ls, us, lxs, uxs, s_res["x"], s_res["y"], s_res["z"])
    assert s_res["rc"] == 0 and pr < 1e-8 and dr < 1e-8 and cp < 1e-8

    P_u, q_u = np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([-2.0, 5.0])
    A_e, e0, inf2 = np.empty((0, 2)), np.empty(0), np.full(2, np.inf)
    u_res = _run_dense_qp(cfn, P_u, q_u, A_e, e0, e0, -inf2, inf2, eps_abs=1e-10, eps_rel=0.0)
    assert u_res["rc"] == 0 and np.max(np.abs(u_res["x"] - np.linalg.solve(P_u, -q_u))) < 1e-9
    b_res = _run_dense_qp(
        cfn, P_u, q_u, A_e, e0, e0, np.array([0.5, -1.0]), np.array([0.5, 0.0]),
        eps_abs=1e-10, eps_rel=0.0, export_masks=True,
    )
    assert b_res["rc"] == 0 and abs(b_res["x"][0] - 0.5) < 1e-9 and b_res["act_box"][0] == 2


def test_dense_qp_ill_conditioned_ruiz_and_warm_start() -> None:
    dt = np.dtype(np.float64)
    cfn, _h, _ir = _compile_dense_qp(dt)
    D = np.diag([1e-4, 1.0, 1e4, 1e-2])
    P = D @ np.array(
        [[4.0, 1.0, 0.5, 0.2], [1.0, 3.0, 0.1, 0.4], [0.5, 0.1, 5.0, 0.3], [0.2, 0.4, 0.3, 2.0]],
        dtype=dt,
    ) @ D
    q = D @ np.array([-1.0, 2.0, -3.0, 1.5], dtype=dt)
    A = np.array([[1e-4, 1.0, 1e4, 0.0], [0.0, 1.0, -1e4, 1e-2]], dtype=dt)
    l, u = np.array([0.5, -1.0]), np.array([0.5, 2.0])
    lx, ux = np.array([-1e5, -5.0, -1e-3, -100.0]), np.array([1e5, 5.0, 1e-3, 100.0])

    r_rz = _run_dense_qp(cfn, P, q, A, l, u, lx, ux, ruiz_iters=10, eps_abs=1e-8, eps_rel=0.0)
    pr, dr, cp = _kkt_residuals(P, q, A, l, u, lx, ux, r_rz["x"], r_rz["y"], r_rz["z"])
    assert r_rz["rc"] == 0 and pr < 1e-7 and dr < 1e-7 and cp < 1e-7

    r_ex = _run_dense_qp(
        cfn, P, q, A, l, u, lx, ux, x0=r_rz["x"], y0=r_rz["y"], z0=r_rz["z"],
        ruiz_iters=10, eps_abs=1e-8, eps_rel=0.0,
    )
    assert r_ex["rc"] == 0 and r_ex["stats"][3] == 0.0 and r_ex["stats"][4] == 0.0

    q_p = q + 1e-3 * (D @ np.ones(4))
    r_c = _run_dense_qp(cfn, P, q_p, A, l, u, lx, ux, ruiz_iters=10, eps_abs=1e-8, eps_rel=0.0)
    r_w = _run_dense_qp(
        cfn, P, q_p, A, l, u, lx, ux, x0=r_rz["x"], y0=r_rz["y"], z0=r_rz["z"],
        ruiz_iters=10, eps_abs=1e-8, eps_rel=0.0,
    )
    assert r_c["rc"] == 0 and r_w["rc"] == 0 and r_w["stats"][4] < r_c["stats"][4]
    assert np.max(np.abs(r_w["x"] - r_c["x"])) < 1e-5

    r_bad = _run_dense_qp(
        cfn, np.array([[1.0]]), np.array([0.0]), np.array([[1.0]]),
        np.array([-np.inf]), np.array([1.0]), np.array([-np.inf]), np.array([np.inf]),
        x0=np.array([-0.82]), y0=np.array([0.82]), z0=np.array([0.0]),
        rho=0.1, ruiz_iters=0, eps_abs=1e-9, eps_rel=0.0,
    )
    assert r_bad["rc"] == 0 and abs(r_bad["x"][0]) < 1e-8 and abs(r_bad["y"][0]) < 1e-8


def test_dense_qp_infeasibility_bounds_and_edge_cases() -> None:
    dt = np.dtype(np.float64)
    cfn, _h, _ir = _compile_dense_qp(dt)
    I2, z2, inf2, e0 = np.eye(2), np.zeros(2), np.full(2, np.inf), np.empty(0)
    cases = [
        (I2, z2, np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([2.0, -np.inf]),
         np.array([np.inf, 1.0]), -inf2, inf2, {}, 2),
        (I2, z2, np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([1.0, 2.0]),
         np.array([1.0, 2.0]), -inf2, inf2, {}, 2),
        (np.zeros((2, 2)), np.array([-1.0, 0.0]), np.empty((0, 2)), e0, e0,
         np.array([0.0, -np.inf]), inf2, {}, 3),
        (I2, z2, np.array([[1.0, 0.0]]), np.array([2.0]), np.array([1.0]), -inf2, inf2, {}, 5),
        (I2, z2, np.empty((0, 2)), e0, e0, np.array([np.nan, 0.0]), inf2, {}, 5),
        (I2, z2, np.empty((0, 2)), e0, e0, -inf2, inf2, {"ws_override": 8}, 4),
        (np.empty((0, 0)), e0, np.empty((1, 0)), np.array([1.0]), np.array([2.0]), e0, e0, {}, 2),
    ]
    for P, q, A, l, u, lx, ux, kw, exp_rc in cases:
        assert _run_dense_qp(cfn, P, q, A, l, u, lx, ux, **kw)["rc"] == exp_rc
    r_n0 = _run_dense_qp(
        cfn, np.empty((0, 0)), e0, np.empty((2, 0)),
        np.array([-1.0, 0.0]), np.array([1.0, 0.0]), e0, e0, export_masks=True,
    )
    assert r_n0["rc"] == 0 and r_n0["act_in"][1] == 2


def test_dense_qp_kkt_factor_export_and_lapack_dispatch() -> None:
    dt = np.dtype(np.float64)
    cfn, _h1, ir_lap = _compile_dense_qp(dt, lapack_min_n=48)
    assert "pdgc_lapack_dpotrf" in ir_lap and "pdgc_lapack_dgetrf" in ir_lap
    P = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    q, A = np.array([-3.0, 1.0, -2.0]), np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]])
    l, u = np.array([1.0, -np.inf]), np.array([1.0, 0.2])
    lx, ux = np.array([-2.0, -2.0, -2.0]), np.array([2.0, 2.0, 0.5])
    for rz in (0, 10):
        res = _run_dense_qp(
            cfn, P, q, A, l, u, lx, ux, ruiz_iters=rz, export_masks=True, export_kkt=True
        )
        assert res["rc"] == 0 and res["act_in"][0] == 2
        L_out, Dinv_out = res["L_out"], res["Dinv_out"]
        assert L_out.shape == (4, 4) and np.allclose(np.diag(L_out), 1.0)
        assert np.all(Dinv_out[:3] > 0) and Dinv_out[3] < 0
        K_rec = L_out @ np.diag(1.0 / Dinv_out) @ L_out.T
        assert np.allclose(K_rec[3, :3], A[0], atol=1e-9)
        assert np.allclose(K_rec[:3, 3], A[0], atol=1e-9)

    rng = np.random.default_rng(123)
    for n, m_eq in ((52, 0), (48, 8)):
        m = m_eq + 12
        B = rng.standard_normal((n, n))
        Pl, ql = (B.T @ B / n + 0.5 * np.eye(n)), rng.standard_normal(n)
        Al = rng.standard_normal((m, n)) / np.sqrt(n)
        axf = Al @ rng.uniform(-0.5, 0.5, size=n)
        ll, ul = np.full(m, -np.inf), np.full(m, np.inf)
        ll[:m_eq] = ul[:m_eq] = axf[:m_eq]
        ul[m_eq:] = axf[m_eq:] + 0.5
        lxl, uxl = np.full(n, -1.5), np.full(n, 1.5)
        rl = _run_dense_qp(cfn, Pl, ql, Al, ll, ul, lxl, uxl, export_kkt=True)
        pr, dr, cp = _kkt_residuals(Pl, ql, Al, ll, ul, lxl, uxl, rl["x"], rl["y"], rl["z"])
        assert rl["rc"] == 0 and pr < 1e-6 and dr < 1e-6 and cp < 1e-6
        assert np.all(rl["Dinv_out"][:n] > 0) and np.all(rl["Dinv_out"][n:] < 0)


def test_batched_qp_dynamic_batch_and_parallel_range() -> None:
    dt, n, m = np.dtype(np.float64), 6, 4
    mod = emit_batched_qp_module(n, m, dt, entry_name="bqp_solve")
    addrs, _h = LLVMJITEngine.default().compile_module(
        mod, ("bqp_solve", "bqp_solve_range"), opt_level=3
    )
    vp, c64, c32, cd = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cmn = [*([vp] * 11), c64, c32, c32, cd, cd, cd, cd, cd, c32, vp, vp]
    full_fn = ctypes.CFUNCTYPE(c32, *cmn, c64)(addrs["bqp_solve"])
    rng_fn = ctypes.CFUNCTYPE(c32, *cmn, c64, c64)(addrs["bqp_solve_range"])

    ws_b = batched_qp_workspace_bytes(n, m, dt)
    assert ws_b == qp_dense_workspace_bytes(n, m, dt)
    ws_pool = WorkspacePool(64)
    ws0 = ws_pool.acquire(max(ws_b, 64))
    e_f, e_i = np.empty(0, dtype=dt), np.empty(0, dtype=np.int32)
    opts = (150, 25, 1e-8, 1e-8, 1e-6, 1.0, 1e-6, 10)
    assert full_fn(
        *([e_f.ctypes.data] * 10), ws0.ctypes.data, ws_b, *opts, e_i.ctypes.data, e_f.ctypes.data, 0
    ) == 0

    B, rng = 32, np.random.default_rng(99)
    P_b, q_b, A_b = np.zeros((B, n, n)), rng.standard_normal((B, n)), rng.standard_normal((B, m, n))
    l_b, u_b = np.full((B, m), -np.inf), np.full((B, m), np.inf)
    lx_b, ux_b = np.full((B, n), -1.0), np.full((B, n), 1.0)
    for b in range(B):
        M = rng.standard_normal((n, n))
        P_b[b] = M.T @ M + 0.5 * np.eye(n)
        axf = A_b[b] @ rng.uniform(-0.4, 0.4, size=n)
        l_b[b, 0] = u_b[b, 0] = axf[0]
        u_b[b, 1:] = axf[1:] + 0.3
    P_b[5] = 0.0
    A_b[7, 1], l_b[7, 1], u_b[7, 1] = A_b[7, 0], u_b[7, 0] + 1.0, np.inf

    in_ptrs = tuple(arr.ctypes.data for arr in (P_b, q_b, A_b, l_b, u_b, lx_b, ux_b))
    x_s, y_s, z_s = np.zeros((B, n)), np.zeros((B, m)), np.zeros((B, n))
    rc_s, st_s = np.zeros(B, dtype=np.int32), np.zeros((B, 6), dtype=np.float64)
    assert full_fn(
        *in_ptrs, x_s.ctypes.data, y_s.ctypes.data, z_s.ctypes.data, ws0.ctypes.data, ws_b,
        *opts, rc_s.ctypes.data, st_s.ctypes.data, B,
    ) == 2
    assert rc_s[7] == 2 and np.all(np.delete(rc_s, 7) == 0)

    x_p, y_p, z_p = np.zeros((B, n)), np.zeros((B, m)), np.zeros((B, n))
    rc_p, st_p = np.zeros(B, dtype=np.int32), np.zeros((B, 6), dtype=np.float64)
    old_min = int(RuntimeConfig.get("parallel_min_batch"))
    try:
        RuntimeConfig.update("parallel_min_batch", 1)
        with thread_limits(4):
            def _worker(start: int, end: int) -> int:
                ws_loc = ws_pool.acquire(ws_b)
                return int(rng_fn(
                    *in_ptrs, x_p.ctypes.data, y_p.ctypes.data, z_p.ctypes.data,
                    ws_loc.ctypes.data, ws_b, *opts, rc_p.ctypes.data, st_p.ctypes.data, start, end,
                ))
            agg_p = dispatch_range_chunks(B, 1, _worker)
    finally:
        RuntimeConfig.update("parallel_min_batch", old_min)

    assert agg_p == 2 and np.array_equal(rc_p, rc_s)
    for b in range(B):
        if b != 7:
            assert np.max(np.abs(x_p[b] - x_s[b])) < 1e-12
            pr, dr, cp = _kkt_residuals(
                P_b[b], q_b[b], A_b[b], l_b[b], u_b[b], lx_b[b], ux_b[b], x_p[b], y_p[b], z_p[b]
            )
            assert pr < 1e-7 and dr < 1e-7 and cp < 1e-7

    core_mod = ir.Module(name="test_reuse_core")
    f_core = emit_qp_dense_core_fn(core_mod, dt, fn_name="__qp_dense_core", internal=True)
    assert f_core.linkage == "internal"
