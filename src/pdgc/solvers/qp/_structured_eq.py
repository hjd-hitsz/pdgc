from __future__ import annotations

import numpy as np

from ...compiler.passes._sparse_symbolic import BlockSymbolicFactor
from ...compiler.runtime.llvm._block_ldl_emit import (
    banded_block_ldl_workspace_bytes,
    block_sqd_ldl_workspace_bytes,
)
from ...compiler.runtime.llvm._chain_riccati_emit import chain_riccati_workspace_bytes
from ._qp_registry import _NativeQPRegistry
from .types import QPResult, QPStatus


def _resolve_float_dtype(*dtypes: np.dtype) -> np.dtype:
    dt = np.dtype(np.result_type(*dtypes))
    if dt not in (np.dtype(np.float64), np.dtype(np.float32)):
        if np.issubdtype(dt, np.integer) or np.issubdtype(dt, np.bool_):
            return np.dtype(np.float64)
        raise ValueError(f"Expected float32/float64 compatible dtype, got {dt}")
    return dt


def solve_banded_eq_native(
    band_blocks: np.ndarray,
    rhs: np.ndarray,
    *,
    shift: np.ndarray | None = None,
    signs: np.ndarray | None = None,
    reg_eps: float = 0.0,
    reg_delta: float = 0.0,
) -> QPResult:
    band = np.ascontiguousarray(band_blocks)
    if band.ndim != 4 or band.shape[2] != band.shape[3]:
        raise ValueError(f"Expected band_blocks shape (V, b+1, d, d), got {band.shape}")
    dt = _resolve_float_dtype(np.dtype(band.dtype), np.dtype(np.asarray(rhs).dtype))
    band = np.ascontiguousarray(band, dtype=dt)
    v_cnt, b_p1, d, _ = band.shape
    half_bw = b_p1 - 1
    rhs_a = np.ascontiguousarray(rhs, dtype=dt)
    if rhs_a.shape != (v_cnt * d,):
        raise ValueError(f"Expected rhs shape ({v_cnt * d},), got {rhs_a.shape}")
    if v_cnt == 0:
        return QPResult(
            x=np.empty(0, dtype=dt), y=np.empty(0, dtype=dt), z=np.empty(0, dtype=dt),
            value=0.0, primal_residual=0.0, dual_residual=0.0,
            num_outer_iters=0, num_inner_iters=0,
            status=QPStatus.CONVERGED, converged=True,
            active_in=np.empty(0, dtype=np.int8), active_box=np.empty(0, dtype=np.int8),
            compile_count=0, python_callbacks=0, ffi_calls=0, execution_mode="native_fused",
        )
    sh = np.zeros(v_cnt * d, dtype=dt) if shift is None else np.ascontiguousarray(shift, dt)
    sg = (
        np.ones(v_cnt, dtype=np.int8)
        if signs is None
        else np.ascontiguousarray(signs, np.int8)
    )
    if sh.shape != (v_cnt * d,) or sg.shape != (v_cnt,):
        raise ValueError("shift/signs shapes must match (V*d,) and (V,)")
    cfn = _NativeQPRegistry.get_banded(d, half_bw, dt)
    ws_b = banded_block_ldl_workspace_bytes(v_cnt, d, half_bw, dt)
    ws = _NativeQPRegistry.acquire_ws(ws_b)
    x_out = np.zeros(v_cnt * d, dtype=dt)
    rc = int(cfn(
        v_cnt, band.ctypes.data, sh.ctypes.data, sg.ctypes.data,
        rhs_a.ctypes.data, x_out.ctypes.data, float(reg_eps), float(reg_delta),
        ws.ctypes.data, ws_b,
    ))
    ok = rc == 0
    return QPResult(
        x=x_out, y=np.empty(0, dtype=dt), z=np.empty(0, dtype=dt),
        value=-0.5 * float(np.dot(rhs_a, x_out)) if ok else 0.0,
        primal_residual=0.0, dual_residual=0.0,
        num_outer_iters=1, num_inner_iters=1,
        status=QPStatus.CONVERGED if ok else QPStatus.NUMERIC_ERROR, converged=ok,
        active_in=np.empty(0, dtype=np.int8), active_box=np.empty(0, dtype=np.int8),
        compile_count=1, python_callbacks=0, ffi_calls=1, execution_mode="native_fused",
    )


def solve_block_sparse_eq_native(
    fac: BlockSymbolicFactor,
    block_values: np.ndarray,
    rhs: np.ndarray,
    *,
    shift: np.ndarray | None = None,
    signs: np.ndarray | None = None,
    reg_eps: float = 0.0,
    reg_delta: float = 0.0,
) -> QPResult:
    v_cnt, d = fac.num_blocks, fac.block_size
    bax = np.ascontiguousarray(block_values)
    dt = _resolve_float_dtype(np.dtype(bax.dtype), np.dtype(np.asarray(rhs).dtype))
    bax = np.ascontiguousarray(bax, dtype=dt)
    if bax.shape != (fac.bnnz, d, d):
        raise ValueError(f"Expected block_values shape ({fac.bnnz}, {d}, {d}), got {bax.shape}")
    rhs_a = np.ascontiguousarray(rhs, dtype=dt)
    if rhs_a.shape != (v_cnt * d,):
        raise ValueError(f"Expected rhs shape ({v_cnt * d},), got {rhs_a.shape}")
    if v_cnt == 0:
        return QPResult(
            x=np.empty(0, dtype=dt), y=np.empty(0, dtype=dt), z=np.empty(0, dtype=dt),
            value=0.0, primal_residual=0.0, dual_residual=0.0,
            num_outer_iters=0, num_inner_iters=0,
            status=QPStatus.CONVERGED, converged=True,
            active_in=np.empty(0, dtype=np.int8), active_box=np.empty(0, dtype=np.int8),
            compile_count=0, python_callbacks=0, ffi_calls=0, execution_mode="native_fused",
        )
    sh = np.zeros(v_cnt * d, dtype=dt) if shift is None else np.ascontiguousarray(shift, dt)
    sg = (
        np.ones(v_cnt, dtype=np.int8)
        if signs is None
        else np.ascontiguousarray(signs, np.int8)
    )
    if sh.shape != (v_cnt * d,) or sg.shape != (v_cnt,):
        raise ValueError("shift/signs shapes must match (V*d,) and (V,)")
    cfn = _NativeQPRegistry.get_block_sqd(d, dt)
    ws_b = block_sqd_ldl_workspace_bytes(v_cnt, d, fac.blnnz, dt)
    ws = _NativeQPRegistry.acquire_ws(ws_b)
    x_out = np.zeros(v_cnt * d, dtype=dt)
    rc = int(cfn(
        v_cnt, fac.blnnz, fac.bperm.ctypes.data, fac.BAp.ctypes.data, fac.BAi.ctypes.data,
        bax.ctypes.data if bax.size > 0 else 0, sh.ctypes.data, sg.ctypes.data,
        fac.Betree.ctypes.data, fac.BLp.ctypes.data, rhs_a.ctypes.data, x_out.ctypes.data,
        float(reg_eps), float(reg_delta), ws.ctypes.data, ws_b,
    ))
    ok = rc == 0
    return QPResult(
        x=x_out, y=np.empty(0, dtype=dt), z=np.empty(0, dtype=dt),
        value=-0.5 * float(np.dot(rhs_a, x_out)) if ok else 0.0,
        primal_residual=0.0, dual_residual=0.0,
        num_outer_iters=1, num_inner_iters=1,
        status=QPStatus.CONVERGED if ok else QPStatus.NUMERIC_ERROR, converged=ok,
        active_in=np.empty(0, dtype=np.int8), active_box=np.empty(0, dtype=np.int8),
        compile_count=1, python_callbacks=0, ffi_calls=1, execution_mode="native_fused",
    )


def solve_chain_eq_native(
    Q: np.ndarray,
    S: np.ndarray,
    R: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    F: np.ndarray,
    G: np.ndarray,
    c: np.ndarray,
    *,
    z_init: np.ndarray | None = None,
    nu_bar: np.ndarray | None = None,
    fix_z0: bool = True,
    sigma: float = 0.0,
    delta: float = 0.0,
) -> QPResult:
    dt = _resolve_float_dtype(
        np.dtype(np.asarray(Q).dtype), np.dtype(np.asarray(R).dtype),
        np.dtype(np.asarray(q).dtype),
    )
    q_m = np.ascontiguousarray(Q, dtype=dt)
    r_m = np.ascontiguousarray(R, dtype=dt)
    s_m = np.ascontiguousarray(S, dtype=dt)
    q_v = np.ascontiguousarray(q, dtype=dt)
    r_v = np.ascontiguousarray(r, dtype=dt)
    f_m = np.ascontiguousarray(F, dtype=dt)
    g_m = np.ascontiguousarray(G, dtype=dt)
    c_v = np.ascontiguousarray(c, dtype=dt)
    t_n = int(f_m.shape[0])
    dz = int(q_m.shape[1])
    dw = int(r_m.shape[1])
    if q_m.shape != (t_n + 1, dz, dz) or q_v.shape != (t_n + 1, dz):
        raise ValueError("Q/q shapes must be (T+1, d_z, d_z) and (T+1, d_z)")
    if (
        s_m.shape != (t_n, dw, dz) or r_m.shape != (t_n, dw, dw) or r_v.shape != (t_n, dw)
        or f_m.shape != (t_n, dz, dz) or g_m.shape != (t_n, dz, dw) or c_v.shape != (t_n, dz)
    ):
        raise ValueError("Chain stage matrix shapes must align with (T, d_z, d_w)")
    if fix_z0 and z_init is None:
        raise ValueError("z_init must be provided when fix_z0=True")
    zi = np.zeros(dz, dtype=dt) if z_init is None else np.ascontiguousarray(z_init, dtype=dt)
    nb = (
        np.zeros((t_n + 1, dz), dtype=dt)
        if nu_bar is None
        else np.ascontiguousarray(nu_bar, dtype=dt)
    )
    if zi.shape != (dz,) or nb.shape != (t_n + 1, dz):
        raise ValueError("z_init/nu_bar shapes must be (d_z,) and (T+1, d_z)")
    tc = max(t_n, 1)
    s_in = s_m if t_n > 0 else np.zeros((1, dw, dz), dtype=dt)
    r_in = r_m if t_n > 0 else np.zeros((1, dw, dw), dtype=dt)
    rv_in = r_v if t_n > 0 else np.zeros((1, dw), dtype=dt)
    f_in = f_m if t_n > 0 else np.zeros((1, dz, dz), dtype=dt)
    g_in = g_m if t_n > 0 else np.zeros((1, dz, dw), dtype=dt)
    c_in = c_v if t_n > 0 else np.zeros((1, dz), dtype=dt)
    cfn = _NativeQPRegistry.get_chain(dz, dw, dt)
    ws_b = chain_riccati_workspace_bytes(t_n, dz, dw, dt)
    ws = _NativeQPRegistry.acquire_ws(ws_b)
    z_out = np.zeros((t_n + 1, dz), dtype=dt)
    w_buf = np.zeros((tc, dw), dtype=dt)
    nu_out = np.zeros((t_n + 1, dz), dtype=dt)
    rc = int(cfn(
        t_n, q_m.ctypes.data, s_in.ctypes.data, r_in.ctypes.data,
        q_v.ctypes.data, rv_in.ctypes.data, f_in.ctypes.data, g_in.ctypes.data,
        c_in.ctypes.data, zi.ctypes.data, nb.ctypes.data,
        1 if fix_z0 else 0, float(sigma), float(delta),
        z_out.ctypes.data, w_buf.ctypes.data, nu_out.ctypes.data,
        ws.ctypes.data, ws_b,
    ))
    w_out = w_buf[:t_n].copy()
    ok = rc == 0
    val = 0.0
    if ok:
        val = 0.5 * float(np.einsum("ti,tij,tj->", z_out, q_m, z_out)) + float(
            np.sum(q_v * z_out)
        )
        if t_n > 0:
            val += 0.5 * float(np.einsum("ti,tij,tj->", w_out, r_m, w_out)) + float(
                np.einsum("ti,tij,tj->", w_out, s_m, z_out[:t_n])
            ) + float(np.sum(r_v * w_out))
    return QPResult(
        x=(z_out, w_out), y=nu_out, z=np.empty(0, dtype=dt),
        value=val, primal_residual=0.0, dual_residual=0.0,
        num_outer_iters=1, num_inner_iters=1,
        status=QPStatus.CONVERGED if ok else QPStatus.NUMERIC_ERROR, converged=ok,
        active_in=np.empty(0, dtype=np.int8), active_box=np.empty(0, dtype=np.int8),
        compile_count=1, python_callbacks=0, ffi_calls=1, execution_mode="native_fused",
    )


__all__ = [
    "_resolve_float_dtype",
    "solve_banded_eq_native",
    "solve_block_sparse_eq_native",
    "solve_chain_eq_native",
]
