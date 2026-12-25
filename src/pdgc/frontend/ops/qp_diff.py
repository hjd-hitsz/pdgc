from __future__ import annotations

from typing import Any

import numpy as np

import pdgc.frontend.graph_builder

from ...compiler.runtime.llvm._solver_qp_sparse import SparseKKTSymbolic
from ...exceptions import PDGCShapeError, PDGCTypeError
from ...typing.dtypes import is_float_dtype, validate_dtype
from ._qp_diff_adjoint import solve_dense_qp_adjoint, solve_sparse_qp_adjoint
from ._qp_diff_runtime import DenseQPCache, QPDiffRuntime, QPDiffStats, SparseQPCache
from .custom import CustomOpHandle


def _dense_op_handle(
    n: int,
    m: int,
    has_lin: bool,
    dt: np.dtype,
    eps_abs: float,
    eps_rel: float,
    max_outer: int,
    max_inner: int,
    ruiz_iters: int,
    sigma_init: float,
    rho_init: float,
    delta_init: float,
) -> CustomOpHandle:
    key = (
        "dense", n, m, has_lin, dt.str, eps_abs, eps_rel,
        max_outer, max_inner, ruiz_iters, sigma_init, rho_init, delta_init,
    )
    existing = QPDiffRuntime.get_op(key)
    if existing is not None:
        return existing

    rt = QPDiffRuntime.dense_llvm(dt)
    i64_dt = np.dtype(np.int64)
    in_shapes: tuple[tuple[int, ...], ...] = (
        ((n, n), (n,), (m, n), (m,), (m,), (n,), (n,)) if has_lin else ((n, n), (n,), (n,), (n,))
    )

    def _run_fwd(*args: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if has_lin:
            p_a, q_a, a_a, l_a, u_a, lx_a, ux_a = args
        else:
            p_a, q_a, lx_a, ux_a = args
            a_a = np.empty((0, n), dtype=dt)
            l_a, u_a = np.empty(0, dtype=dt), np.empty(0, dtype=dt)
        x, cache = rt.solve(
            p_a, q_a, a_a, l_a, u_a, lx_a, ux_a, max_outer, max_inner,
            eps_abs, eps_rel, sigma_init, rho_init, delta_init, ruiz_iters,
        )
        return x, np.asarray(QPDiffRuntime.put_cache(cache), dtype=i64_dt)

    def _run_bwd(*args: np.ndarray) -> tuple[np.ndarray, ...]:
        n_in = len(in_shapes)
        p_a = args[0]
        a_a = args[2] if has_lin else np.empty((0, n), dtype=dt)
        x_star = args[n_in]
        tok = int(np.asarray(args[n_in + 1], dtype=i64_dt).reshape(()))
        x_bar = args[n_in + 2]
        cache: DenseQPCache = QPDiffRuntime.get_cache(tok)
        grads, solves = solve_dense_qp_adjoint(rt.back_cfn, cache, p_a, a_a, x_star, x_bar)
        QPDiffRuntime.record_triangular_solves(solves)
        g_p, g_q, g_a, g_l, g_u, g_lx, g_ux = grads
        return (g_p, g_q, g_a, g_l, g_u, g_lx, g_ux) if has_lin else (g_p, g_q, g_lx, g_ux)

    return QPDiffRuntime.register_op(key, "qp_dense", n, dt, in_shapes, _run_fwd, _run_bwd)


def _sparse_op_handle(
    sym: SparseKKTSymbolic,
    sig: str,
    p_ap: np.ndarray,
    p_ai: np.ndarray,
    a_ap: np.ndarray,
    a_ai: np.ndarray,
    dt: np.dtype,
    eps_abs: float,
    eps_rel: float,
    max_outer: int,
    max_inner: int,
    ruiz_iters: int,
    sigma_init: float,
    rho_init: float,
    delta_init: float,
) -> CustomOpHandle:
    n, m = sym.n, sym.m
    p_nnz, a_nnz = int(p_ai.size), int(a_ai.size)
    has_p, has_a, has_m = p_nnz > 0, a_nnz > 0, m > 0
    key = (
        "sparse", n, m, sig, dt.str, eps_abs, eps_rel,
        max_outer, max_inner, ruiz_iters, sigma_init, rho_init, delta_init,
    )
    existing = QPDiffRuntime.get_op(key)
    if existing is not None:
        return existing

    rt = QPDiffRuntime.sparse_llvm(dt)
    i64_dt = np.dtype(np.int64)
    p_cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(p_ap))
    a_cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(a_ap))
    shape_list: list[tuple[int, ...]] = []
    if has_p:
        shape_list.append((p_nnz,))
    shape_list.append((n,))
    if has_a:
        shape_list.append((a_nnz,))
    if has_m:
        shape_list.extend(((m,), (m,)))
    shape_list.extend(((n,), (n,)))
    in_shapes = tuple(shape_list)

    def _unpack(args: tuple[np.ndarray, ...]) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        pos = 0
        p_ax = args[pos] if has_p else np.empty(0, dtype=dt)
        pos += int(has_p)
        q_a = args[pos]
        pos += 1
        a_ax = args[pos] if has_a else np.empty(0, dtype=dt)
        pos += int(has_a)
        l_a = args[pos] if has_m else np.empty(0, dtype=dt)
        u_a = args[pos + 1] if has_m else np.empty(0, dtype=dt)
        pos += 2 * int(has_m)
        return p_ax, q_a, a_ax, l_a, u_a, args[pos], args[pos + 1]

    def _run_fwd(*args: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_ax, q_a, a_ax, l_a, u_a, lx_a, ux_a = _unpack(args)
        x, cache = rt.solve(
            sym, p_ap, p_ai, p_ax, q_a, a_ap, a_ai, a_ax, l_a, u_a, lx_a, ux_a,
            max_outer, max_inner, eps_abs, eps_rel, sigma_init, rho_init, delta_init, ruiz_iters,
        )
        return x, np.asarray(QPDiffRuntime.put_cache(cache), dtype=i64_dt)

    def _run_bwd(*args: np.ndarray) -> tuple[np.ndarray, ...]:
        n_in = len(in_shapes)
        p_ax, _q_a, a_ax, l_a, u_a, lx_a, ux_a = _unpack(args[:n_in])
        x_star = args[n_in]
        tok = int(np.asarray(args[n_in + 1], dtype=i64_dt).reshape(()))
        x_bar = args[n_in + 2]
        cache: SparseQPCache = QPDiffRuntime.get_cache(tok)
        grads, solves = solve_sparse_qp_adjoint(
            rt.back_cfn, sym, cache, p_ap, p_ai, p_cols, p_ax,
            a_ap, a_ai, a_cols, a_ax, l_a, u_a, lx_a, ux_a, x_star, x_bar,
        )
        QPDiffRuntime.record_triangular_solves(solves)
        g_p, g_q, g_a, g_l, g_u, g_lx, g_ux = grads
        out: list[np.ndarray] = []
        if has_p:
            out.append(g_p)
        out.append(g_q)
        if has_a:
            out.append(g_a)
        if has_m:
            out.extend((g_l, g_u))
        out.extend((g_lx, g_ux))
        return tuple(out)

    return QPDiffRuntime.register_op(key, "qp_sparse", n, dt, in_shapes, _run_fwd, _run_bwd)


def qp_diff_stats() -> QPDiffStats:
    return QPDiffRuntime.stats()


def _static_shape(arr: Any, traced_cls: Any, label: str) -> tuple[int, ...]:
    if isinstance(arr, traced_cls):
        return tuple(
            arr.builder.dims.demote(d, f"{label} requires static shape") for d in arr.shape
        )
    return tuple(int(d) for d in arr.shape)


def qp_solve(
    P: Any,
    q: Any,
    A: Any | None = None,
    l: Any | None = None,
    u: Any | None = None,
    lx: Any | None = None,
    ux: Any | None = None,
    *,
    eps_abs: float = 1e-10,
    eps_rel: float = 1e-10,
    max_outer: int = 60,
    max_inner: int = 40,
    ruiz_iters: int = 0,
    sigma_init: float = 1e-6,
    rho_init: float = 1.0,
    delta_init: float = 1e-4,
) -> Any:
    traced_cls = pdgc.frontend.graph_builder.TracedArray
    p_v = P if isinstance(P, traced_cls) else np.asarray(P)
    q_v = q if isinstance(q, traced_cls) else np.asarray(q)
    dt = validate_dtype(q_v.dtype)
    if not is_float_dtype(dt) or p_v.dtype != dt:
        raise PDGCTypeError(
            f"qp_solve expects matching float P and q, got {p_v.dtype}, {q_v.dtype}"
        )
    p_sh = _static_shape(p_v, traced_cls, "qp_solve")
    q_sh = _static_shape(q_v, traced_cls, "qp_solve")
    if len(q_sh) != 1 or len(p_sh) != 2:
        raise PDGCShapeError(f"qp_solve expects 2D P and 1D q, got {p_sh}, {q_sh}")
    n = q_sh[0]
    if p_sh != (n, n):
        raise PDGCShapeError(f"qp_solve P shape mismatch: {p_sh} vs {(n, n)}")
    if n == 0:
        return np.empty(0, dtype=dt)
    lx_v = (
        np.full(n, -np.inf, dtype=dt)
        if lx is None
        else (lx if isinstance(lx, traced_cls) else np.asarray(lx, dtype=dt))
    )
    ux_v = (
        np.full(n, np.inf, dtype=dt)
        if ux is None
        else (ux if isinstance(ux, traced_cls) else np.asarray(ux, dtype=dt))
    )
    lx_sh = _static_shape(lx_v, traced_cls, "qp_solve")
    ux_sh = _static_shape(ux_v, traced_cls, "qp_solve")
    if lx_sh != (n,) or ux_sh != (n,):
        raise PDGCShapeError(f"qp_solve box shapes mismatch: {lx_sh}, {ux_sh} vs {(n,)}")
    if A is None:
        if l is not None or u is not None:
            raise PDGCShapeError("qp_solve requires A when l or u is provided")
        op = _dense_op_handle(
            n, 0, False, dt, float(eps_abs), float(eps_rel), int(max_outer), int(max_inner),
            int(ruiz_iters), float(sigma_init), float(rho_init), float(delta_init),
        )
        x_star, _ = op(p_v, q_v, lx_v, ux_v)
        return x_star
    a_v = A if isinstance(A, traced_cls) else np.asarray(A, dtype=dt)
    a_sh = _static_shape(a_v, traced_cls, "qp_solve")
    if len(a_sh) != 2 or a_sh[1] != n:
        raise PDGCShapeError(f"qp_solve A shape mismatch: {a_sh} vs (m, {n})")
    m = a_sh[0]
    if m == 0:
        op = _dense_op_handle(
            n, 0, False, dt, float(eps_abs), float(eps_rel), int(max_outer), int(max_inner),
            int(ruiz_iters), float(sigma_init), float(rho_init), float(delta_init),
        )
        x_star, _ = op(p_v, q_v, lx_v, ux_v)
        return x_star
    l_v = (
        np.full(m, -np.inf, dtype=dt)
        if l is None
        else (l if isinstance(l, traced_cls) else np.asarray(l, dtype=dt))
    )
    u_v = (
        np.full(m, np.inf, dtype=dt)
        if u is None
        else (u if isinstance(u, traced_cls) else np.asarray(u, dtype=dt))
    )
    l_sh = _static_shape(l_v, traced_cls, "qp_solve")
    u_sh = _static_shape(u_v, traced_cls, "qp_solve")
    if l_sh != (m,) or u_sh != (m,):
        raise PDGCShapeError(f"qp_solve l/u shape mismatch: {l_sh}, {u_sh} vs {(m,)}")
    op = _dense_op_handle(
        n, m, True, dt, float(eps_abs), float(eps_rel), int(max_outer), int(max_inner),
        int(ruiz_iters), float(sigma_init), float(rho_init), float(delta_init),
    )
    x_star, _ = op(p_v, q_v, a_v, l_v, u_v, lx_v, ux_v)
    return x_star


def qp_solve_sparse(
    p_ap: Any,
    p_ai: Any,
    p_ax: Any,
    q: Any,
    a_ap: Any,
    a_ai: Any,
    a_ax: Any,
    l: Any | None = None,
    u: Any | None = None,
    lx: Any | None = None,
    ux: Any | None = None,
    *,
    n: int | None = None,
    m: int | None = None,
    eps_abs: float = 1e-10,
    eps_rel: float = 1e-10,
    max_outer: int = 60,
    max_inner: int = 40,
    ruiz_iters: int = 0,
    sigma_init: float = 1e-6,
    rho_init: float = 1.0,
    delta_init: float = 1e-4,
    use_rcm: bool = True,
) -> Any:
    traced_cls = pdgc.frontend.graph_builder.TracedArray
    for idx_arr in (p_ap, p_ai, a_ap, a_ai):
        if isinstance(idx_arr, traced_cls):
            raise PDGCTypeError("qp_solve_sparse CSC index arrays must be concrete integers")
    p_ap_c = np.ascontiguousarray(p_ap, dtype=np.int64)
    p_ai_c = np.ascontiguousarray(p_ai, dtype=np.int64)
    a_ap_c = np.ascontiguousarray(a_ap, dtype=np.int64)
    a_ai_c = np.ascontiguousarray(a_ai, dtype=np.int64)
    q_v = q if isinstance(q, traced_cls) else np.asarray(q)
    dt = validate_dtype(q_v.dtype)
    if not is_float_dtype(dt):
        raise PDGCTypeError(f"qp_solve_sparse expects float q, got {dt}")
    q_sh = _static_shape(q_v, traced_cls, "qp_solve_sparse")
    if len(q_sh) != 1:
        raise PDGCShapeError(f"qp_solve_sparse expects 1D q, got {q_sh}")
    ni = q_sh[0] if n is None else int(n)
    if q_sh != (ni,) or p_ap_c.shape != (ni + 1,) or a_ap_c.shape != (ni + 1,):
        raise PDGCShapeError("qp_solve_sparse n / CSC indptr mismatch")
    if ni == 0:
        return np.empty(0, dtype=dt)
    p_ax_v = p_ax if isinstance(p_ax, traced_cls) else np.asarray(p_ax, dtype=dt)
    a_ax_v = a_ax if isinstance(a_ax, traced_cls) else np.asarray(a_ax, dtype=dt)
    p_ax_sh = _static_shape(p_ax_v, traced_cls, "qp_solve_sparse")
    a_ax_sh = _static_shape(a_ax_v, traced_cls, "qp_solve_sparse")
    if p_ax_sh != (p_ai_c.size,) or a_ax_sh != (a_ai_c.size,):
        raise PDGCShapeError("qp_solve_sparse CSC data/indices length mismatch")
    if int(p_ap_c[-1]) != p_ai_c.size or int(a_ap_c[-1]) != a_ai_c.size:
        raise PDGCShapeError("qp_solve_sparse CSC indptr[-1] != nnz")
    if m is not None:
        mi = int(m)
    elif l is not None:
        l_sh0 = _static_shape(
            l if isinstance(l, traced_cls) else np.asarray(l), traced_cls, "qp_solve_sparse"
        )
        mi = l_sh0[0]
    elif u is not None:
        u_sh0 = _static_shape(
            u if isinstance(u, traced_cls) else np.asarray(u), traced_cls, "qp_solve_sparse"
        )
        mi = u_sh0[0]
    elif a_ai_c.size == 0:
        mi = 0
    else:
        raise PDGCShapeError("qp_solve_sparse requires m, l, or u when A is non-empty")
    lx_v = (
        np.full(ni, -np.inf, dtype=dt)
        if lx is None
        else (lx if isinstance(lx, traced_cls) else np.asarray(lx, dtype=dt))
    )
    ux_v = (
        np.full(ni, np.inf, dtype=dt)
        if ux is None
        else (ux if isinstance(ux, traced_cls) else np.asarray(ux, dtype=dt))
    )
    l_v = (
        np.full(mi, -np.inf, dtype=dt)
        if l is None
        else (l if isinstance(l, traced_cls) else np.asarray(l, dtype=dt))
    )
    u_v = (
        np.full(mi, np.inf, dtype=dt)
        if u is None
        else (u if isinstance(u, traced_cls) else np.asarray(u, dtype=dt))
    )
    l_sh = _static_shape(l_v, traced_cls, "qp_solve_sparse")
    u_sh = _static_shape(u_v, traced_cls, "qp_solve_sparse")
    lx_sh = _static_shape(lx_v, traced_cls, "qp_solve_sparse")
    ux_sh = _static_shape(ux_v, traced_cls, "qp_solve_sparse")
    if l_sh != (mi,) or u_sh != (mi,) or lx_sh != (ni,) or ux_sh != (ni,):
        raise PDGCShapeError("qp_solve_sparse bound shape mismatch")
    sym, sig = QPDiffRuntime.sparse_symbolic(ni, mi, p_ap_c, p_ai_c, a_ap_c, a_ai_c, bool(use_rcm))
    op = _sparse_op_handle(
        sym, sig, p_ap_c, p_ai_c, a_ap_c, a_ai_c, dt,
        float(eps_abs), float(eps_rel), int(max_outer), int(max_inner),
        int(ruiz_iters), float(sigma_init), float(rho_init), float(delta_init),
    )
    call_args: list[Any] = []
    if p_ai_c.size > 0:
        call_args.append(p_ax_v)
    call_args.append(q_v)
    if a_ai_c.size > 0:
        call_args.append(a_ax_v)
    if mi > 0:
        call_args.extend((l_v, u_v))
    call_args.extend((lx_v, ux_v))
    x_star, _ = op(*call_args)
    return x_star


__all__ = ["QPDiffStats", "qp_diff_stats", "qp_solve", "qp_solve_sparse"]
