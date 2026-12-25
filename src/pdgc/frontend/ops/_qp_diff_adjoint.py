from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

from ...compiler.runtime.llvm._solver_qp_sparse import SparseKKTSymbolic
from ._qp_diff_runtime import DenseQPCache, SparseQPCache


def _preconditioned_gmres(
    apply_a: Callable[[np.ndarray], np.ndarray],
    apply_m_inv: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    tol: float,
    max_restart: int = 40,
    max_outer: int = 4,
) -> tuple[np.ndarray, int]:
    dim = rhs.size
    if dim == 0:
        return np.empty(0, dtype=np.float64), 0
    b_norm = float(np.linalg.norm(rhs))
    if b_norm == 0.0:
        return np.zeros(dim, dtype=np.float64), 0
    x = apply_m_inv(rhs)
    solves = 1
    r = rhs - apply_a(x)
    r_norm = float(np.linalg.norm(r))
    if r_norm <= tol * b_norm:
        return x, solves
    m_sub = min(dim, max_restart)
    for _ in range(max_outer):
        v_basis = np.zeros((m_sub + 1, dim), dtype=np.float64)
        z_basis = np.zeros((m_sub, dim), dtype=np.float64)
        h_mat = np.zeros((m_sub + 1, m_sub), dtype=np.float64)
        cs = np.zeros(m_sub, dtype=np.float64)
        sn = np.zeros(m_sub, dtype=np.float64)
        g = np.zeros(m_sub + 1, dtype=np.float64)
        v_basis[0] = r / r_norm
        g[0] = r_norm
        k_done = 0
        for k in range(m_sub):
            z_k = apply_m_inv(v_basis[k])
            solves += 1
            z_basis[k] = z_k
            w = apply_a(z_k)
            for _ in range(2):
                for j in range(k + 1):
                    hij = float(np.dot(v_basis[j], w))
                    h_mat[j, k] += hij
                    w = w - hij * v_basis[j]
            h_next = float(np.linalg.norm(w))
            h_mat[k + 1, k] = h_next
            if h_next > 1e-15 * r_norm:
                v_basis[k + 1] = w / h_next
            for j in range(k):
                tmp = cs[j] * h_mat[j, k] + sn[j] * h_mat[j + 1, k]
                h_mat[j + 1, k] = -sn[j] * h_mat[j, k] + cs[j] * h_mat[j + 1, k]
                h_mat[j, k] = tmp
            h_kk, h_kp1 = h_mat[k, k], h_mat[k + 1, k]
            denom = float(np.hypot(h_kk, h_kp1))
            if denom > 0.0:
                cs[k], sn[k] = h_kk / denom, h_kp1 / denom
                h_mat[k, k], h_mat[k + 1, k] = denom, 0.0
                g[k], g[k + 1] = cs[k] * g[k], -sn[k] * g[k]
            k_done = k + 1
            if abs(g[k + 1]) <= tol * b_norm or h_next <= 1e-15 * r_norm:
                break
        r_tri, g_rhs = h_mat[:k_done, :k_done], g[:k_done]
        diag_abs = np.abs(np.diag(r_tri))
        if float(np.min(diag_abs)) > 1e-14 * max(1.0, float(np.max(diag_abs))):
            y_sol = np.zeros(k_done, dtype=np.float64)
            for i in range(k_done - 1, -1, -1):
                y_sol[i] = (g_rhs[i] - float(np.dot(r_tri[i, i + 1 :], y_sol[i + 1 :]))) / r_tri[
                    i, i
                ]
        else:
            y_sol = np.linalg.lstsq(r_tri, g_rhs, rcond=None)[0]
        x = x + y_sol @ z_basis[:k_done]
        r = rhs - apply_a(x)
        r_norm = float(np.linalg.norm(r))
        if r_norm <= tol * b_norm:
            break
    return x, solves


def solve_dense_qp_adjoint(
    back_cfn: Any,
    cache: DenseQPCache,
    p_arr: np.ndarray,
    a_arr: np.ndarray,
    x_star: np.ndarray,
    x_bar: np.ndarray,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    int,
]:
    dt = np.dtype(x_star.dtype)
    n, m = int(x_star.shape[0]), int(a_arr.shape[0])
    if n == 0 or not np.any(x_bar):
        z_n, z_m = np.zeros(n, dtype=dt), np.zeros(m, dtype=dt)
        return (
            np.zeros((n, n), dtype=dt), z_n, np.zeros((m, n), dtype=dt),
            z_m, z_m.copy(), z_n.copy(), z_n.copy(),
        ), 0
    p_raw = np.asarray(p_arr, dtype=np.float64)
    p_f64 = 0.5 * (p_raw + p_raw.T)
    a_f64 = np.asarray(a_arr, dtype=np.float64)
    eq_idx = cache.eq_idx
    in_idx = np.flatnonzero((cache.active_in == 1) | (cache.active_in == -1)).astype(np.int64)
    box_idx = np.flatnonzero(cache.active_box != 0).astype(np.int64)
    a_eq = a_f64[eq_idx] if eq_idx.size > 0 else np.empty((0, n), dtype=np.float64)
    a_in = a_f64[in_idx] if in_idx.size > 0 else np.empty((0, n), dtype=np.float64)
    meq, min_c, nbox = int(eq_idx.size), int(in_idx.size), int(box_idx.size)
    tot_n = n + meq
    off_in, off_bx, dim = tot_n, tot_n + min_c, tot_n + min_c + nbox
    rho = cache.rho
    l_ptr, d_ptr = cache.l_out.ctypes.data, cache.dinv_out.ctypes.data
    buf = np.empty(tot_n, dtype=dt)

    def apply_a(vec: np.ndarray) -> np.ndarray:
        vx, ve, vi, vb = vec[:n], vec[n:tot_n], vec[off_in:off_bx], vec[off_bx:]
        out = np.empty(dim, dtype=np.float64)
        rx = p_f64 @ vx
        if meq > 0:
            rx = rx + a_eq.T @ ve
            out[n:tot_n] = a_eq @ vx
        if min_c > 0:
            rx = rx + a_in.T @ vi
            out[off_in:off_bx] = a_in @ vx
        if nbox > 0:
            rx[box_idx] += vb
            out[off_bx:] = vx[box_idx]
        out[:n] = rx
        return out

    def apply_m_inv(res: np.ndarray) -> np.ndarray:
        rx = res[:n].copy()
        if min_c > 0:
            rx += rho * (a_in.T @ res[off_in:off_bx])
        if nbox > 0:
            rx[box_idx] += rho * res[off_bx:]
        buf[:n] = rx
        if meq > 0:
            buf[n:tot_n] = res[n:tot_n]
        back_cfn(tot_n, l_ptr, d_ptr, buf.ctypes.data)
        ux = buf[:n].astype(np.float64, copy=True)
        out = np.empty(dim, dtype=np.float64)
        out[:n] = ux
        if meq > 0:
            out[n:tot_n] = buf[n:tot_n]
        if min_c > 0:
            out[off_in:off_bx] = rho * (a_in @ ux - res[off_in:off_bx])
        if nbox > 0:
            out[off_bx:] = rho * (ux[box_idx] - res[off_bx:])
        return out

    rhs = np.zeros(dim, dtype=np.float64)
    rhs[:n] = -np.asarray(x_bar, dtype=np.float64)
    tol = 1e-5 if dt == np.dtype(np.float32) else 1e-11
    sol, solves = _preconditioned_gmres(apply_a, apply_m_inv, rhs, tol=tol)

    vx = sol[:n]
    vy, vz = np.zeros(m, dtype=np.float64), np.zeros(n, dtype=np.float64)
    if meq > 0:
        vy[eq_idx] = sol[n:tot_n]
    if min_c > 0:
        vy[in_idx] = sol[off_in:off_bx]
    if nbox > 0:
        vz[box_idx] = sol[off_bx:]

    x_f64 = np.asarray(x_star, dtype=np.float64)
    y_f64 = np.asarray(cache.y_star, dtype=np.float64)
    g_p = (0.5 * (np.outer(vx, x_f64) + np.outer(x_f64, vx))).astype(dt, copy=False)
    g_q = vx.astype(dt, copy=False)
    g_a = (
        (np.outer(vy, x_f64) + np.outer(y_f64, vx)).astype(dt, copy=False)
        if m > 0
        else np.empty((0, n), dtype=dt)
    )
    g_l, g_u = np.zeros(m, dtype=np.float64), np.zeros(m, dtype=np.float64)
    if m > 0:
        ai = cache.active_in
        eq_m, hi_m, lo_m = ai == 2, ai == 1, ai == -1
        g_l[eq_m], g_u[eq_m] = -0.5 * vy[eq_m], -0.5 * vy[eq_m]
        g_u[hi_m], g_l[lo_m] = -vy[hi_m], -vy[lo_m]
    g_lx, g_ux = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    ab = cache.active_box
    fx_m, hb_m, lb_m = ab == 2, ab == 1, ab == -1
    g_lx[fx_m], g_ux[fx_m] = -0.5 * vz[fx_m], -0.5 * vz[fx_m]
    g_ux[hb_m], g_lx[lb_m] = -vz[hb_m], -vz[lb_m]
    return (
        g_p, g_q, g_a,
        g_l.astype(dt, copy=False), g_u.astype(dt, copy=False),
        g_lx.astype(dt, copy=False), g_ux.astype(dt, copy=False),
    ), solves


def solve_sparse_qp_adjoint(
    back_cfn: Any,
    sym: SparseKKTSymbolic,
    cache: SparseQPCache,
    p_ap: np.ndarray,
    p_ai: np.ndarray,
    p_cols: np.ndarray,
    p_ax: np.ndarray,
    a_ap: np.ndarray,
    a_ai: np.ndarray,
    a_cols: np.ndarray,
    a_ax: np.ndarray,
    l_arr: np.ndarray,
    u_arr: np.ndarray,
    lx_arr: np.ndarray,
    ux_arr: np.ndarray,
    x_star: np.ndarray,
    x_bar: np.ndarray,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    int,
]:
    dt = np.dtype(x_star.dtype)
    n, m = sym.n, sym.m
    if n == 0 or not np.any(x_bar):
        z_n, z_m = np.zeros(n, dtype=dt), np.zeros(m, dtype=dt)
        return (
            np.zeros(p_ax.size, dtype=dt), z_n, np.zeros(a_ax.size, dtype=dt),
            z_m, z_m.copy(), z_n.copy(), z_n.copy(),
        ), 0
    p_u = sp_sparse.csc_matrix(
        (np.asarray(p_ax, dtype=np.float64), p_ai, p_ap), shape=(n, n)
    )
    p_diag = p_u.diagonal()
    a_mat = sp_sparse.csc_matrix(
        (np.asarray(a_ax, dtype=np.float64), a_ai, a_ap), shape=(m, n)
    )
    is_eq = np.isfinite(l_arr) & (l_arr == u_arr) if m > 0 else np.zeros(0, dtype=bool)
    is_fx = np.isfinite(lx_arr) & (lx_arr == ux_arr)
    lin_idx = np.flatnonzero((cache.active_in != 0) | is_eq).astype(np.int64)
    box_idx = np.flatnonzero((cache.active_box != 0) | is_fx).astype(np.int64)
    m_act, n_box = int(lin_idx.size), int(box_idx.size)
    off_bx, dim, n_tot = n + m_act, n + m_act + n_box, n + m
    perm = sym.perm
    lp_ptr, li_ptr = sym.Lp.ctypes.data, sym.Li.ctypes.data if sym.Li.size else 0
    lx_ptr, di_ptr = cache.lx_out.ctypes.data, cache.dinv_out.ctypes.data
    rhsp = np.empty(max(n_tot, 1), dtype=dt)
    full_rhs = np.zeros(n_tot, dtype=np.float64)
    full_sol = np.zeros(n_tot, dtype=np.float64)
    if cache.dx_sc is not None and cache.ey_sc is not None:
        sq_c = float(np.sqrt(cache.c_sc))
        sx, sy = sq_c * cache.dx_sc, cache.ey_sc / sq_c
        rho_bx = (
            cache.rho / (cache.c_sc * cache.dx_sc[box_idx] ** 2)
            if n_box > 0
            else np.empty(0, dtype=np.float64)
        )
    else:
        sx, sy = None, None
        rho_bx = np.full(n_box, cache.rho, dtype=np.float64)

    def apply_a(vec: np.ndarray) -> np.ndarray:
        vx, vy_act, vb = vec[:n], vec[n:off_bx], vec[off_bx:]
        out = np.empty(dim, dtype=np.float64)
        rx = p_u @ vx + p_u.T @ vx - p_diag * vx
        if m_act > 0:
            vy_full = np.zeros(m, dtype=np.float64)
            vy_full[lin_idx] = vy_act
            rx = rx + a_mat.T @ vy_full
            out[n:off_bx] = (a_mat @ vx)[lin_idx]
        if n_box > 0:
            rx[box_idx] += vb
            out[off_bx:] = vx[box_idx]
        out[:n] = rx
        return out

    def apply_m_inv(res: np.ndarray) -> np.ndarray:
        full_rhs.fill(0.0)
        full_rhs[:n] = res[:n]
        if n_box > 0:
            full_rhs[box_idx] += rho_bx * res[off_bx:]
        if m_act > 0:
            full_rhs[n + lin_idx] = res[n:off_bx]
        if sx is not None and sy is not None:
            full_rhs[:n] *= sx
            if m > 0:
                full_rhs[n:] *= sy
        rhsp[:n_tot] = full_rhs[perm]
        back_cfn(n_tot, lp_ptr, li_ptr, lx_ptr, di_ptr, rhsp.ctypes.data)
        full_sol[perm] = rhsp[:n_tot]
        if sx is not None and sy is not None:
            full_sol[:n] *= sx
            if m > 0:
                full_sol[n:] *= sy
        ux = full_sol[:n]
        out = np.empty(dim, dtype=np.float64)
        out[:n] = ux
        if m_act > 0:
            out[n:off_bx] = full_sol[n + lin_idx]
        if n_box > 0:
            out[off_bx:] = rho_bx * (ux[box_idx] - res[off_bx:])
        return out

    rhs = np.zeros(dim, dtype=np.float64)
    rhs[:n] = -np.asarray(x_bar, dtype=np.float64)
    tol = 1e-5 if dt == np.dtype(np.float32) else 1e-11
    sol, solves = _preconditioned_gmres(apply_a, apply_m_inv, rhs, tol=tol)

    vx = sol[:n]
    vy, vz = np.zeros(m, dtype=np.float64), np.zeros(n, dtype=np.float64)
    if m_act > 0:
        vy[lin_idx] = sol[n:off_bx]
    if n_box > 0:
        vz[box_idx] = sol[off_bx:]

    x_f64 = np.asarray(x_star, dtype=np.float64)
    y_f64 = np.asarray(cache.y_star, dtype=np.float64)
    z_f64 = np.asarray(cache.z_star, dtype=np.float64)
    g_p_ax = (
        np.where(
            p_ai == p_cols,
            vx[p_ai] * x_f64[p_cols],
            vx[p_ai] * x_f64[p_cols] + vx[p_cols] * x_f64[p_ai],
        ).astype(dt, copy=False)
        if p_ax.size > 0
        else np.empty(0, dtype=dt)
    )
    g_q = vx.astype(dt, copy=False)
    g_a_ax = (
        (vy[a_ai] * x_f64[a_cols] + y_f64[a_ai] * vx[a_cols]).astype(dt, copy=False)
        if a_ax.size > 0
        else np.empty(0, dtype=dt)
    )
    g_l, g_u = np.zeros(m, dtype=np.float64), np.zeros(m, dtype=np.float64)
    if m > 0:
        ax_val = a_mat @ x_f64
        for idx in lin_idx:
            i = int(idx)
            if is_eq[i]:
                g_l[i], g_u[i] = -0.5 * vy[i], -0.5 * vy[i]
            elif y_f64[i] > 0.0 or (
                y_f64[i] == 0.0
                and abs(ax_val[i] - float(u_arr[i])) <= abs(ax_val[i] - float(l_arr[i]))
            ):
                g_u[i] = -vy[i]
            else:
                g_l[i] = -vy[i]
    g_lx, g_ux = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    for idx in box_idx:
        j = int(idx)
        if is_fx[j]:
            g_lx[j], g_ux[j] = -0.5 * vz[j], -0.5 * vz[j]
        elif z_f64[j] > 0.0 or (
            z_f64[j] == 0.0
            and abs(x_f64[j] - float(ux_arr[j])) <= abs(x_f64[j] - float(lx_arr[j]))
        ):
            g_ux[j] = -vz[j]
        else:
            g_lx[j] = -vz[j]
    return (
        g_p_ax, g_q, g_a_ax,
        g_l.astype(dt, copy=False), g_u.astype(dt, copy=False),
        g_lx.astype(dt, copy=False), g_ux.astype(dt, copy=False),
    ), solves


__all__ = [
    "solve_dense_qp_adjoint",
    "solve_sparse_qp_adjoint",
]
