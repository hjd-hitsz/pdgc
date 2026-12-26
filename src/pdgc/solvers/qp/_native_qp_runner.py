from __future__ import annotations

import threading
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

from ...compiler.runtime.llvm._solver_qp_dense import (
    batched_qp_workspace_bytes,
    qp_dense_workspace_bytes,
)
from ...compiler.runtime.llvm._solver_qp_sparse import (
    SparseKKTSymbolic,
    qp_sparse_workspace_bytes,
)
from ...compiler.runtime.parallel import dispatch_range_chunks
from ...exceptions import PDGCCompileError
from ._cuda_qp_runner import run_cuda_batched_qp
from ._qp_registry import _NativeQPRegistry
from .types import BatchedQPResult, QPOptions, QPResult, QPStatus, QPWarmStart, decode_qp_status


def _solve_n0_result(
    l_arr: np.ndarray,
    u_arr: np.ndarray,
    eps_abs: float,
    dtype: np.dtype,
    compile_count: int,
) -> QPResult:
    m = l_arr.size
    if np.any(np.isnan(l_arr)) or np.any(np.isnan(u_arr)) or np.any(l_arr > u_arr):
        status, conv = QPStatus.BOUNDS_ERROR, False
        pr = 0.0
    else:
        pr = float(np.max(np.abs(np.clip(0.0, l_arr, u_arr)))) if m > 0 else 0.0
        status, conv = (
            (QPStatus.CONVERGED, True) if pr <= eps_abs else (QPStatus.PRIMAL_INFEASIBLE, False)
        )
    act_in = np.where(np.isfinite(l_arr) & (l_arr == u_arr), 2, 0).astype(np.int8)
    return QPResult(
        x=np.empty(0, dtype=dtype),
        y=np.zeros(m, dtype=dtype),
        z=np.empty(0, dtype=dtype),
        value=0.0,
        primal_residual=pr,
        dual_residual=0.0,
        num_outer_iters=0,
        num_inner_iters=0,
        status=status,
        converged=conv,
        active_in=act_in,
        active_box=np.empty(0, dtype=np.int8),
        compile_count=compile_count,
        python_callbacks=0,
        ffi_calls=0,
        execution_mode="native_fused",
        kkt_cache=None,
    )


def run_dense_qp(
    P: np.ndarray,
    q: np.ndarray,
    A: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    lx: np.ndarray,
    ux: np.ndarray,
    options: QPOptions,
    *,
    warm_start: QPWarmStart | None = None,
    retain_kkt: bool = False,
    compile_count: int | None = None,
) -> QPResult:
    if options.backend == "cuda":
        raise PDGCCompileError(
            "Dense/sparse single-instance QP is not supported on CUDA backend; use BatchedQP"
        )
    if options.backend != "llvm":
        raise ValueError(f"Unsupported QP backend: {options.backend!r}")
    if options.solve_mode != "ssn":
        raise ValueError(
            f"Dense QP backend supports solve_mode='ssn', got {options.solve_mode!r}"
        )
    dt = np.dtype(q.dtype)
    n, m = q.size, l.size
    if n == 0:
        cc = 0 if compile_count is None else compile_count
        return _solve_n0_result(l, u, options.eps_abs, dt, cc)
    cfn, compiled = _NativeQPRegistry.get_dense(dt)
    p_c = np.ascontiguousarray(P, dtype=dt)
    q_c = np.ascontiguousarray(q, dtype=dt)
    a_c = np.ascontiguousarray(A, dtype=dt)
    l_c = np.ascontiguousarray(l, dtype=dt)
    u_c = np.ascontiguousarray(u, dtype=dt)
    lx_c = np.ascontiguousarray(lx, dtype=dt)
    ux_c = np.ascontiguousarray(ux, dtype=dt)
    x = np.zeros(n, dtype=dt) if warm_start is None or warm_start.x is None else np.array(
        warm_start.x, dtype=dt, copy=True
    ).reshape(n)
    y = np.zeros(m, dtype=dt) if warm_start is None or warm_start.y is None else np.array(
        warm_start.y, dtype=dt, copy=True
    ).reshape(m)
    z = np.zeros(n, dtype=dt) if warm_start is None or warm_start.z is None else np.array(
        warm_start.z, dtype=dt, copy=True
    ).reshape(n)
    act_in = np.zeros(m, dtype=np.int8)
    act_box = np.zeros(n, dtype=np.int8)
    meq = int(np.sum(np.isfinite(l_c) & (l_c == u_c)))
    l_out = np.zeros((n + meq, n + meq), dtype=dt) if retain_kkt else None
    dinv_out = np.zeros(n + meq, dtype=dt) if retain_kkt else None
    ws_b = qp_dense_workspace_bytes(n, m, dt)
    ws = _NativeQPRegistry.acquire_ws(ws_b)
    stats = np.zeros(6, dtype=np.float64)
    rc = int(cfn(
        n, m,
        p_c.ctypes.data if p_c.size > 0 else 0,
        q_c.ctypes.data,
        a_c.ctypes.data if a_c.size > 0 else 0,
        l_c.ctypes.data if l_c.size > 0 else 0,
        u_c.ctypes.data if u_c.size > 0 else 0,
        lx_c.ctypes.data, ux_c.ctypes.data,
        x.ctypes.data,
        y.ctypes.data if y.size > 0 else 0,
        z.ctypes.data,
        ws.ctypes.data, ws_b,
        int(options.max_outer), int(options.max_inner),
        float(options.eps_abs), float(options.eps_rel),
        float(options.sigma_init), float(options.rho_init), float(options.delta_init),
        int(options.ruiz_iters),
        act_in.ctypes.data if act_in.size > 0 else 0,
        act_box.ctypes.data,
        0 if l_out is None else l_out.ctypes.data,
        0 if dinv_out is None else dinv_out.ctypes.data,
        stats.ctypes.data,
    ))
    status, conv = decode_qp_status(rc)
    return QPResult(
        x=x, y=y, z=z, value=float(stats[0]),
        primal_residual=float(stats[1]), dual_residual=float(stats[2]),
        num_outer_iters=int(stats[3]), num_inner_iters=int(stats[4]),
        status=status, converged=conv, active_in=act_in, active_box=act_box,
        compile_count=compiled if compile_count is None else compile_count,
        python_callbacks=0, ffi_calls=1, execution_mode="native_fused",
        kkt_cache=(l_out, dinv_out) if (retain_kkt and l_out is not None) else None,
    )


def run_sparse_qp(
    p_csc: sp_sparse.csc_matrix,
    q: np.ndarray,
    a_csc: sp_sparse.csc_matrix,
    l: np.ndarray,
    u: np.ndarray,
    lx: np.ndarray,
    ux: np.ndarray,
    options: QPOptions,
    sym: SparseKKTSymbolic,
    *,
    warm_start: QPWarmStart | None = None,
    lx_cache: np.ndarray | None = None,
    dinv_cache: np.ndarray | None = None,
    factor_valid: int = 0,
    retain_kkt: bool = False,
    compile_count: int | None = None,
) -> tuple[QPResult, int]:
    if options.backend == "cuda":
        raise PDGCCompileError(
            "Dense/sparse single-instance QP is not supported on CUDA backend; use BatchedQP"
        )
    if options.backend != "llvm":
        raise ValueError(f"Unsupported QP backend: {options.backend!r}")
    if options.solve_mode == "ssn":
        mode_code = 0
    elif options.solve_mode == "admm_polish":
        mode_code = 1
    else:
        raise ValueError(f"Unsupported QP solve_mode: {options.solve_mode!r}")
    dt = np.dtype(q.dtype)
    n, m = q.size, l.size
    if n == 0:
        cc = 0 if compile_count is None else compile_count
        return _solve_n0_result(l, u, options.eps_abs, dt, cc), 0
    cfn, compiled = _NativeQPRegistry.get_sparse(dt)
    p_ap = np.ascontiguousarray(p_csc.indptr, dtype=np.int64)
    p_ai = np.ascontiguousarray(p_csc.indices, dtype=np.int64)
    p_ax = np.ascontiguousarray(p_csc.data, dtype=dt)
    a_ap = np.ascontiguousarray(a_csc.indptr, dtype=np.int64)
    a_ai = np.ascontiguousarray(a_csc.indices, dtype=np.int64)
    a_ax = np.ascontiguousarray(a_csc.data, dtype=dt)
    q_c = np.ascontiguousarray(q, dtype=dt)
    l_c = np.ascontiguousarray(l, dtype=dt)
    u_c = np.ascontiguousarray(u, dtype=dt)
    lx_c = np.ascontiguousarray(lx, dtype=dt)
    ux_c = np.ascontiguousarray(ux, dtype=dt)
    x = np.zeros(n, dtype=dt) if warm_start is None or warm_start.x is None else np.array(
        warm_start.x, dtype=dt, copy=True
    ).reshape(n)
    y = np.zeros(m, dtype=dt) if warm_start is None or warm_start.y is None else np.array(
        warm_start.y, dtype=dt, copy=True
    ).reshape(m)
    z = np.zeros(n, dtype=dt) if warm_start is None or warm_start.z is None else np.array(
        warm_start.z, dtype=dt, copy=True
    ).reshape(n)
    act_in = np.zeros(max(m, 1), dtype=np.int8)
    act_box = np.zeros(max(n, 1), dtype=np.int8)
    lnnz_c, ntot_c = max(sym.kkt_lnnz, 1), max(n + m, 1)
    lx_out = np.zeros(lnnz_c, dtype=dt)
    dinv_out = np.zeros(ntot_c, dtype=dt)
    lx_buf = np.zeros(lnnz_c, dtype=dt) if lx_cache is None else lx_cache
    dinv_buf = np.zeros(ntot_c, dtype=dt) if dinv_cache is None else dinv_cache
    ws_b = qp_sparse_workspace_bytes(n, m, p_ax.size, a_ax.size, sym.kkt_nnz, sym.kkt_lnnz, dt)
    ws = _NativeQPRegistry.acquire_ws(ws_b)
    stats = np.zeros(6, dtype=np.float64)
    rc = int(cfn(
        n, m, p_ax.size, a_ax.size, sym.kkt_nnz, sym.kkt_lnnz,
        p_ap.ctypes.data, p_ai.ctypes.data, p_ax.ctypes.data if p_ax.size > 0 else 0,
        q_c.ctypes.data,
        a_ap.ctypes.data, a_ai.ctypes.data if a_ai.size > 0 else 0,
        a_ax.ctypes.data if a_ax.size > 0 else 0,
        l_c.ctypes.data if l_c.size > 0 else 0,
        u_c.ctypes.data if u_c.size > 0 else 0,
        lx_c.ctypes.data, ux_c.ctypes.data,
        sym.Ap.ctypes.data, sym.Ai.ctypes.data if sym.Ai.size > 0 else 0,
        sym.etree.ctypes.data, sym.Lnz.ctypes.data, sym.Lp.ctypes.data,
        sym.Li.ctypes.data if sym.Li.size > 0 else 0,
        sym.perm.ctypes.data, sym.col_signs.ctypes.data,
        sym.p_to_kkt.ctypes.data if sym.p_to_kkt.size > 0 else 0,
        sym.a_to_kkt.ctypes.data if sym.a_to_kkt.size > 0 else 0,
        sym.a_row_idx.ctypes.data if sym.a_row_idx.size > 0 else 0,
        x.ctypes.data, y.ctypes.data if m > 0 else 0, z.ctypes.data,
        act_in.ctypes.data, act_box.ctypes.data,
        lx_out.ctypes.data, dinv_out.ctypes.data,
        lx_buf.ctypes.data, dinv_buf.ctypes.data, int(factor_valid),
        ws.ctypes.data, ws_b, mode_code,
        int(options.max_outer), int(options.max_inner), int(options.ruiz_iters),
        float(options.eps_abs), float(options.eps_rel),
        float(options.sigma_init), float(options.rho_init), float(options.delta_init),
        stats.ctypes.data,
    ))
    status, conv = decode_qp_status(rc)
    new_valid = 1 if (mode_code == 1 and rc in (0, 1)) else int(factor_valid)
    return QPResult(
        x=x, y=y, z=z, value=float(stats[0]),
        primal_residual=float(stats[1]), dual_residual=float(stats[2]),
        num_outer_iters=int(stats[3]), num_inner_iters=int(stats[4]),
        status=status, converged=conv,
        active_in=act_in[:m].copy(), active_box=act_box[:n].copy(),
        compile_count=compiled if compile_count is None else compile_count,
        python_callbacks=0, ffi_calls=1, execution_mode="native_fused",
        kkt_cache=(sym, lx_out, dinv_out) if retain_kkt else None,
    ), new_valid


def run_batched_qp(
    n: int,
    m: int,
    P: Any,
    q: Any,
    A: Any,
    l: Any,
    u: Any,
    lx: Any,
    ux: Any,
    options: QPOptions,
    *,
    warm_start: QPWarmStart | None = None,
    compile_count: int = 1,
) -> tuple[BatchedQPResult, int]:
    if options.backend == "cuda":
        return run_cuda_batched_qp(
            n, m, P, q, A, l, u, lx, ux, options,
            warm_start=warm_start, compile_count=compile_count,
        )
    if options.backend != "llvm":
        raise ValueError(f"Unsupported QP backend: {options.backend!r}")
    dt = np.dtype(q.dtype)
    batch_size = int(q.shape[0])
    if batch_size == 0:
        return BatchedQPResult(
            x=np.empty((0, n), dtype=dt), y=np.empty((0, m), dtype=dt),
            z=np.empty((0, n), dtype=dt), values=np.empty(0, dtype=np.float64),
            primal_residuals=np.empty(0, dtype=np.float64),
            dual_residuals=np.empty(0, dtype=np.float64),
            num_outer_iters=np.empty(0, dtype=np.int64),
            num_inner_iters=np.empty(0, dtype=np.int64),
            statuses=(), converged=np.empty(0, dtype=bool),
            compile_count=0, python_callbacks=0, ffi_calls=0, execution_mode="native_fused",
        ), 0
    if n == 0:
        bad = np.any(np.isnan(l), axis=1) | np.any(np.isnan(u), axis=1) | np.any(l > u, axis=1)
        pr = np.max(np.abs(np.clip(0.0, l, u)), axis=1) if m > 0 else np.zeros(batch_size)
        rc_n0 = np.where(bad, 5, np.where(pr <= options.eps_abs, 0, 2)).astype(np.int32)
        return BatchedQPResult(
            x=np.empty((batch_size, 0), dtype=dt), y=np.zeros((batch_size, m), dtype=dt),
            z=np.empty((batch_size, 0), dtype=dt), values=np.zeros(batch_size, dtype=np.float64),
            primal_residuals=np.where(bad, 0.0, pr).astype(np.float64),
            dual_residuals=np.zeros(batch_size, dtype=np.float64),
            num_outer_iters=np.zeros(batch_size, dtype=np.int64),
            num_inner_iters=np.zeros(batch_size, dtype=np.int64),
            statuses=tuple(decode_qp_status(int(rc))[0] for rc in rc_n0),
            converged=(rc_n0 == 0),
            compile_count=0, python_callbacks=0, ffi_calls=0, execution_mode="native_fused",
        ), 0

    _full_fn, rng_fn, compiled = _NativeQPRegistry.get_batched(n, m, dt)
    x = np.zeros((batch_size, n), dtype=dt) if warm_start is None or warm_start.x is None else (
        np.array(warm_start.x, dtype=dt, copy=True)
    )
    y = np.zeros((batch_size, m), dtype=dt) if warm_start is None or warm_start.y is None else (
        np.array(warm_start.y, dtype=dt, copy=True)
    )
    z = np.zeros((batch_size, n), dtype=dt) if warm_start is None or warm_start.z is None else (
        np.array(warm_start.z, dtype=dt, copy=True)
    )
    if x.shape != (batch_size, n) or y.shape != (batch_size, m) or z.shape != (batch_size, n):
        raise ValueError("Warm-start shapes must match (B, n), (B, m), (B, n)")
    rc_out = np.zeros(batch_size, dtype=np.int32)
    stats_out = np.zeros((batch_size, 6), dtype=np.float64)
    ws_b = batched_qp_workspace_bytes(n, m, dt)
    in_ptrs = (
        P.ctypes.data, q.ctypes.data, A.ctypes.data if A.size > 0 else 0,
        l.ctypes.data if l.size > 0 else 0, u.ctypes.data if u.size > 0 else 0,
        lx.ctypes.data, ux.ctypes.data,
        x.ctypes.data, y.ctypes.data if y.size > 0 else 0, z.ctypes.data,
    )
    opts_args = (
        int(options.max_outer), int(options.max_inner),
        float(options.eps_abs), float(options.eps_rel),
        float(options.sigma_init), float(options.rho_init), float(options.delta_init),
        int(options.ruiz_iters),
    )
    call_lock = threading.Lock()
    call_count = [0]

    def _worker(start: int, end: int) -> int:
        ws_loc = _NativeQPRegistry.acquire_ws(ws_b)
        with call_lock:
            call_count[0] += 1
        return int(rng_fn(
            *in_ptrs, ws_loc.ctypes.data, ws_b, *opts_args,
            rc_out.ctypes.data, stats_out.ctypes.data, int(start), int(end),
        ))

    dispatch_range_chunks(batch_size, 1, _worker)
    return BatchedQPResult(
        x=x, y=y, z=z, values=stats_out[:, 0].copy(),
        primal_residuals=stats_out[:, 1].copy(), dual_residuals=stats_out[:, 2].copy(),
        num_outer_iters=stats_out[:, 3].astype(np.int64),
        num_inner_iters=stats_out[:, 4].astype(np.int64),
        statuses=tuple(decode_qp_status(int(rc))[0] for rc in rc_out),
        converged=(rc_out == 0),
        compile_count=compile_count if compiled == 0 else max(compile_count, 1),
        python_callbacks=0, ffi_calls=call_count[0], execution_mode="native_fused",
    ), compiled


__all__ = [
    "_NativeQPRegistry",
    "run_dense_qp",
    "run_sparse_qp",
    "run_batched_qp",
]
