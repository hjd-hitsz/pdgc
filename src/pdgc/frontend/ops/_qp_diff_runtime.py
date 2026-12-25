from __future__ import annotations

import ctypes
import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import llvmlite.ir as ir
import numpy as np
from scipy import sparse as sp_sparse

from ...compiler.runtime.abi import WorkspacePool
from ...compiler.runtime.cache import ShapePolyCache
from ...compiler.runtime.llvm._solver_qp_dense import (
    emit_qp_dense_core_fn,
    qp_dense_workspace_bytes,
)
from ...compiler.runtime.llvm._solver_qp_dense_core import emit_sqd_ldl_solve_fn
from ...compiler.runtime.llvm._solver_qp_sparse import (
    SparseKKTSymbolic,
    build_sparse_kkt_symbolic,
    emit_qp_sparse_core_fn,
    qp_sparse_workspace_bytes,
)
from ...compiler.runtime.llvm._sparse_ldl_emit import emit_qdldl_solve_fn
from ...compiler.runtime.llvm._sparse_qp_ops import emit_ruiz_equil_sparse_fn
from ...compiler.runtime.llvm.engine import LLVMJITEngine
from ...exceptions import PDGCBoundsError, PDGCError
from .custom import CustomOpHandle, custom_op


@dataclass
class QPDiffStats:
    forward_solves: int = 0
    backward_solves: int = 0
    factor_cache_hits: int = 0
    triangular_solves: int = 0
    refactorizations: int = 0


@dataclass(frozen=True)
class DenseQPCache:
    y_star: np.ndarray
    z_star: np.ndarray
    active_in: np.ndarray
    active_box: np.ndarray
    l_out: np.ndarray
    dinv_out: np.ndarray
    eq_idx: np.ndarray
    rho: float


@dataclass(frozen=True)
class SparseQPCache:
    y_star: np.ndarray
    z_star: np.ndarray
    active_in: np.ndarray
    active_box: np.ndarray
    lx_out: np.ndarray
    dinv_out: np.ndarray
    rho: float
    dx_sc: np.ndarray | None
    ey_sc: np.ndarray | None
    c_sc: float


@dataclass(frozen=True)
class _CachedOp:
    handle: CustomOpHandle
    fwd_cb: Any
    bwd_cb: Any


class _DenseLLVM:
    def __init__(self, dtype: np.dtype) -> None:
        self.dtype = np.dtype(dtype)
        mod = ir.Module(name=f"pdgc_qp_diff_dense_{self.dtype.name}")
        s_name = f"pdgc_qp_diff_dense_solve_{self.dtype.name}"
        b_name = f"pdgc_qp_diff_sqd_ldl_solve_{self.dtype.name}"
        emit_qp_dense_core_fn(mod, self.dtype, fn_name=s_name, internal=False)
        emit_sqd_ldl_solve_fn(mod, self.dtype, fn_name=b_name, internal=False)
        addrs, handle = LLVMJITEngine.default().compile_module(mod, (s_name, b_name), opt_level=3)
        self._handle = handle
        vp, c64, c32, cd = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
        self.solve_cfn = ctypes.CFUNCTYPE(
            c32,
            c64, c64, *([vp] * 10), vp, c64, c32, c32,
            cd, cd, cd, cd, cd, c32, *([vp] * 5),
        )(addrs[s_name])
        self.back_cfn = ctypes.CFUNCTYPE(None, c64, vp, vp, vp)(addrs[b_name])
        self.ws_pool = WorkspacePool(64)

    def solve(
        self, p_a: np.ndarray, q_a: np.ndarray, a_a: np.ndarray,
        l_a: np.ndarray, u_a: np.ndarray, lx_a: np.ndarray, ux_a: np.ndarray,
        max_outer: int, max_inner: int, eps_abs: float, eps_rel: float,
        sigma_init: float, rho_init: float, delta_init: float, ruiz_iters: int,
    ) -> tuple[np.ndarray, DenseQPCache]:
        dt = self.dtype
        n, m = int(q_a.shape[0]), int(l_a.shape[0])
        p_sym = np.ascontiguousarray(0.5 * (p_a + p_a.T), dtype=dt)
        q_c, a_c = np.ascontiguousarray(q_a, dtype=dt), np.ascontiguousarray(a_a, dtype=dt)
        l_c, u_c = np.ascontiguousarray(l_a, dtype=dt), np.ascontiguousarray(u_a, dtype=dt)
        lx_c, ux_c = np.ascontiguousarray(lx_a, dtype=dt), np.ascontiguousarray(ux_a, dtype=dt)
        x, y, z = np.zeros(n, dtype=dt), np.zeros(m, dtype=dt), np.zeros(n, dtype=dt)
        act_in, act_box = np.zeros(max(m, 1), dtype=np.int8), np.zeros(max(n, 1), dtype=np.int8)
        eq_idx = np.flatnonzero(np.isfinite(l_c) & (l_c == u_c)).astype(np.int64)
        tot_n = n + int(eq_idx.size)
        l_out, dinv_out = np.zeros((tot_n, tot_n), dtype=dt), np.zeros(tot_n, dtype=dt)
        stats = np.zeros(6, dtype=np.float64)
        ws_b = qp_dense_workspace_bytes(n, m, dt)
        ws = self.ws_pool.acquire(max(ws_b, 64))
        rc = int(
            self.solve_cfn(
                n, m, p_sym.ctypes.data, q_c.ctypes.data,
                a_c.ctypes.data if a_c.size else 0,
                l_c.ctypes.data if l_c.size else 0,
                u_c.ctypes.data if u_c.size else 0,
                lx_c.ctypes.data, ux_c.ctypes.data,
                x.ctypes.data, y.ctypes.data if y.size else 0, z.ctypes.data,
                ws.ctypes.data, ws_b, max_outer, max_inner,
                eps_abs, eps_rel, sigma_init, rho_init, delta_init, ruiz_iters,
                act_in.ctypes.data, act_box.ctypes.data,
                l_out.ctypes.data, dinv_out.ctypes.data, stats.ctypes.data,
            )
        )
        check_qp_rc(rc, "qp_solve")
        cache = DenseQPCache(
            y, z, act_in[:m].copy(), act_box[:n].copy(),
            l_out, dinv_out, eq_idx, max(float(stats[5]), 1e-12),
        )
        return x, cache


class _SparseLLVM:
    def __init__(self, dtype: np.dtype) -> None:
        self.dtype = np.dtype(dtype)
        mod = ir.Module(name=f"pdgc_qp_diff_sparse_{self.dtype.name}")
        s_name = f"pdgc_qp_diff_sparse_solve_{self.dtype.name}"
        b_name = f"pdgc_qp_diff_qdldl_solve_{self.dtype.name}"
        r_name = f"pdgc_qp_diff_ruiz_sparse_{self.dtype.name}"
        emit_qp_sparse_core_fn(mod, self.dtype, fn_name=s_name, internal=False)
        emit_qdldl_solve_fn(mod, self.dtype, fn_name=b_name, internal=False)
        emit_ruiz_equil_sparse_fn(mod, self.dtype, fn_name=r_name, internal=False)
        addrs, handle = LLVMJITEngine.default().compile_module(
            mod, (s_name, b_name, r_name), opt_level=3
        )
        self._handle = handle
        vp, c64, c32, cd = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
        self.solve_cfn = ctypes.CFUNCTYPE(
            c32,
            c64, c64, c64, c64, c64, c64,
            *([vp] * 22),
            *([vp] * 9),
            c32, vp, c64, c32, c32, c32, c32,
            cd, cd, cd, cd, cd, vp,
        )(addrs[s_name])
        self.back_cfn = ctypes.CFUNCTYPE(None, c64, vp, vp, vp, vp, vp)(addrs[b_name])
        self.ruiz_cfn = ctypes.CFUNCTYPE(
            None, c64, c64, *([vp] * 16), c32
        )(addrs[r_name])
        self.ws_pool = WorkspacePool(64)

    def solve(
        self, sym: SparseKKTSymbolic, p_ap: np.ndarray, p_ai: np.ndarray, p_ax: np.ndarray,
        q_a: np.ndarray, a_ap: np.ndarray, a_ai: np.ndarray, a_ax: np.ndarray,
        l_a: np.ndarray, u_a: np.ndarray, lx_a: np.ndarray, ux_a: np.ndarray,
        max_outer: int, max_inner: int, eps_abs: float, eps_rel: float,
        sigma_init: float, rho_init: float, delta_init: float, ruiz_iters: int,
    ) -> tuple[np.ndarray, SparseQPCache]:
        dt, n, m = self.dtype, sym.n, sym.m
        p_nnz, a_nnz = int(p_ai.size), int(a_ai.size)
        p_ax_c, q_c = np.ascontiguousarray(p_ax, dtype=dt), np.ascontiguousarray(q_a, dtype=dt)
        a_ax_c = np.ascontiguousarray(a_ax, dtype=dt)
        l_c, u_c = np.ascontiguousarray(l_a, dtype=dt), np.ascontiguousarray(u_a, dtype=dt)
        lx_c, ux_c = np.ascontiguousarray(lx_a, dtype=dt), np.ascontiguousarray(ux_a, dtype=dt)
        x, y, z = np.zeros(n, dtype=dt), np.zeros(m, dtype=dt), np.zeros(n, dtype=dt)
        act_in, act_bx = np.zeros(max(m, 1), dtype=np.int8), np.zeros(max(n, 1), dtype=np.int8)
        lx_out = np.zeros(max(sym.kkt_lnnz, 1), dtype=dt)
        dinv_out = np.zeros(max(n + m, 1), dtype=dt)
        lxc, dinvc = np.zeros_like(lx_out), np.zeros_like(dinv_out)
        stats = np.zeros(6, dtype=np.float64)
        ws_b = qp_sparse_workspace_bytes(n, m, p_nnz, a_nnz, sym.kkt_nnz, sym.kkt_lnnz, dt)
        ws = self.ws_pool.acquire(max(ws_b, 64))
        rc = int(self.solve_cfn(
            n, m, p_nnz, a_nnz, sym.kkt_nnz, sym.kkt_lnnz,
            p_ap.ctypes.data, p_ai.ctypes.data if p_ai.size else 0,
            p_ax_c.ctypes.data if p_ax_c.size else 0, q_c.ctypes.data,
            a_ap.ctypes.data, a_ai.ctypes.data if a_ai.size else 0,
            a_ax_c.ctypes.data if a_ax_c.size else 0,
            l_c.ctypes.data if l_c.size else 0, u_c.ctypes.data if u_c.size else 0,
            lx_c.ctypes.data, ux_c.ctypes.data,
            sym.Ap.ctypes.data, sym.Ai.ctypes.data if sym.Ai.size else 0,
            sym.etree.ctypes.data, sym.Lnz.ctypes.data, sym.Lp.ctypes.data,
            sym.Li.ctypes.data if sym.Li.size else 0, sym.perm.ctypes.data,
            sym.col_signs.ctypes.data,
            sym.p_to_kkt.ctypes.data if sym.p_to_kkt.size else 0,
            sym.a_to_kkt.ctypes.data if sym.a_to_kkt.size else 0,
            sym.a_row_idx.ctypes.data if sym.a_row_idx.size else 0,
            x.ctypes.data, y.ctypes.data if y.size else 0, z.ctypes.data,
            act_in.ctypes.data, act_bx.ctypes.data,
            lx_out.ctypes.data, dinv_out.ctypes.data, lxc.ctypes.data, dinvc.ctypes.data, 0,
            ws.ctypes.data, ws_b, 0, max_outer, max_inner, ruiz_iters,
            eps_abs, eps_rel, sigma_init, rho_init, delta_init, stats.ctypes.data,
        ))
        check_qp_rc(rc, "qp_solve_sparse")
        dx_sc: np.ndarray | None = None
        ey_sc: np.ndarray | None = None
        c_sc = 1.0
        if ruiz_iters > 0:
            ps_t, as_t = p_ax_c.copy(), a_ax_c.copy()
            q_t, l_t, u_t = q_c.copy(), l_c.copy(), u_c.copy()
            lx_t, ux_t = lx_c.copy(), ux_c.copy()
            dx_arr, ey_arr = np.ones(n, dtype=dt), np.ones(max(m, 1), dtype=dt)
            c_arr, wn, wm = np.ones(1, dtype=dt), np.zeros(n, dtype=dt), np.zeros(max(m, 1), dt)
            self.ruiz_cfn(
                n, m, p_ap.ctypes.data, p_ai.ctypes.data if p_ai.size else 0,
                ps_t.ctypes.data if ps_t.size else 0,
                a_ap.ctypes.data, a_ai.ctypes.data if a_ai.size else 0,
                as_t.ctypes.data if as_t.size else 0,
                q_t.ctypes.data, l_t.ctypes.data if l_t.size else 0,
                u_t.ctypes.data if u_t.size else 0, lx_t.ctypes.data, ux_t.ctypes.data,
                dx_arr.ctypes.data, ey_arr.ctypes.data, c_arr.ctypes.data,
                wn.ctypes.data, wm.ctypes.data, ruiz_iters,
            )
            dx_sc, ey_sc, c_sc = dx_arr.astype(np.float64), ey_arr[:m].astype(np.float64), float(
                c_arr[0]
            )
        cache = SparseQPCache(
            y, z, act_in[:m].copy(), act_bx[:n].copy(), lx_out, dinv_out,
            max(float(stats[5]), 1e-12), dx_sc, ey_sc, c_sc,
        )
        return x, cache


class QPDiffRuntime:
    _lock = threading.RLock()
    _dense_llvm: dict[np.dtype, _DenseLLVM] = {}
    _sparse_llvm: dict[np.dtype, _SparseLLVM] = {}
    _sym_cache: ShapePolyCache[SparseKKTSymbolic] = ShapePolyCache(max_entries=256)
    _op_cache: dict[Any, _CachedOp] = {}
    _ring: list[tuple[int, Any] | None] = [None] * 256
    _token: int = 0
    _stats: QPDiffStats = QPDiffStats()

    @classmethod
    def dense_llvm(cls, dtype: np.dtype) -> _DenseLLVM:
        dt = np.dtype(dtype)
        with cls._lock:
            rt = cls._dense_llvm.get(dt)
            if rt is None:
                rt = _DenseLLVM(dt)
                cls._dense_llvm[dt] = rt
            return rt

    @classmethod
    def sparse_llvm(cls, dtype: np.dtype) -> _SparseLLVM:
        dt = np.dtype(dtype)
        with cls._lock:
            rt = cls._sparse_llvm.get(dt)
            if rt is None:
                rt = _SparseLLVM(dt)
                cls._sparse_llvm[dt] = rt
            return rt

    @classmethod
    def sparse_symbolic(
        cls, n: int, m: int, p_ap: np.ndarray, p_ai: np.ndarray,
        a_ap: np.ndarray, a_ai: np.ndarray, use_rcm: bool,
    ) -> tuple[SparseKKTSymbolic, str]:
        h = hashlib.blake2b(digest_size=12)
        h.update(f"{n}:{m}:{int(use_rcm)}:".encode())
        for arr in (p_ap, p_ai, a_ap, a_ai):
            h.update(arr.tobytes())
        sig = h.hexdigest()
        key = (n, m, sig, bool(use_rcm))
        cached = cls._sym_cache.get(key)
        if cached is not None:
            return cached, sig
        p_csc = sp_sparse.csc_matrix(
            (np.ones(p_ai.size, dtype=np.float64), p_ai, p_ap), shape=(n, n)
        )
        a_csc = sp_sparse.csc_matrix(
            (np.ones(a_ai.size, dtype=np.float64), a_ai, a_ap), shape=(m, n)
        )
        sym = build_sparse_kkt_symbolic(n, m, p_csc, a_csc, use_rcm=use_rcm)
        return cls._sym_cache.put(key, sym), sig

    @classmethod
    def get_op(cls, key: Any) -> CustomOpHandle | None:
        with cls._lock:
            cached = cls._op_cache.get(key)
            return None if cached is None else cached.handle

    @classmethod
    def register_op(
        cls, key: Any, prefix: str, n: int, dt: np.dtype,
        in_shapes: tuple[tuple[int, ...], ...],
        run_fwd: Callable[..., tuple[np.ndarray, np.ndarray]],
        run_bwd: Callable[..., tuple[np.ndarray, ...]],
    ) -> CustomOpHandle:
        ct_f = ctypes.c_float if dt == np.dtype(np.float32) else ctypes.c_double
        i64_dt = np.dtype(np.int64)
        in_dtypes = (dt,) * len(in_shapes)
        out_shapes, out_dtypes = ((n,), ()), (dt, i64_dt)
        bwd_in_shapes = (*in_shapes, *out_shapes, *out_shapes)
        bwd_in_dtypes = (*in_dtypes, *out_dtypes, *out_dtypes)
        tag = hashlib.blake2b(repr(key).encode(), digest_size=8).hexdigest()

        @ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
        def fwd_cb(ins: Any, outs: Any) -> None:
            in_arrs = [
                np.ctypeslib.as_array(ctypes.cast(ins[k], ctypes.POINTER(ct_f)), shape=sh)
                for k, sh in enumerate(in_shapes)
            ]
            x_v, tok_v = run_fwd(*in_arrs)
            np.ctypeslib.as_array(ctypes.cast(outs[0], ctypes.POINTER(ct_f)), shape=(n,))[...] = x_v
            ctypes.cast(outs[1], ctypes.POINTER(ctypes.c_int64))[0] = int(tok_v)

        @ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
        def bwd_cb(ins: Any, outs: Any) -> None:
            b_arrs: list[np.ndarray] = []
            for k, (sh, bdt) in enumerate(zip(bwd_in_shapes, bwd_in_dtypes)):
                if bdt == i64_dt:
                    val = ctypes.cast(ins[k], ctypes.POINTER(ctypes.c_int64))[0]
                    b_arrs.append(np.asarray(val, dtype=i64_dt))
                else:
                    b_arrs.append(
                        np.ctypeslib.as_array(ctypes.cast(ins[k], ctypes.POINTER(ct_f)), shape=sh)
                    )
            grads = run_bwd(*b_arrs)
            for s, (sh, g_arr) in enumerate(zip(in_shapes, grads)):
                out_view = np.ctypeslib.as_array(
                    ctypes.cast(outs[s], ctypes.POINTER(ct_f)), shape=sh
                )
                out_view[...] = g_arr

        fwd_addr = int(ctypes.cast(fwd_cb, ctypes.c_void_p).value or 0)
        bwd_addr = int(ctypes.cast(bwd_cb, ctypes.c_void_p).value or 0)
        bwd_op = custom_op(
            name=f"{prefix}_bwd_{tag}", in_shapes=bwd_in_shapes, in_dtypes=bwd_in_dtypes,
            out_shapes=in_shapes, out_dtypes=in_dtypes, py_fwd=run_bwd, c_fwd_addr=bwd_addr,
        )
        fwd_op = custom_op(
            name=f"{prefix}_fwd_{tag}", in_shapes=in_shapes, in_dtypes=in_dtypes,
            out_shapes=out_shapes, out_dtypes=out_dtypes, py_fwd=run_fwd,
            vjp_rule=bwd_op.spec, c_fwd_addr=fwd_addr,
        )
        with cls._lock:
            entry = cls._op_cache.setdefault(key, _CachedOp(fwd_op, fwd_cb, bwd_cb))
            return entry.handle

    @classmethod
    def put_cache(cls, entry: Any) -> int:
        with cls._lock:
            cls._token += 1
            tok = cls._token
            cls._ring[tok & 255] = (tok, entry)
            cls._stats.forward_solves += 1
            return tok

    @classmethod
    def get_cache(cls, token: int) -> Any:
        with cls._lock:
            slot = cls._ring[int(token) & 255]
            if slot is None or slot[0] != int(token):
                raise PDGCError(f"QP forward factorization cache miss for token {token}")
            cls._stats.backward_solves += 1
            cls._stats.factor_cache_hits += 1
            return slot[1]

    @classmethod
    def record_triangular_solves(cls, count: int) -> None:
        with cls._lock:
            cls._stats.triangular_solves += int(count)

    @classmethod
    def stats(cls) -> QPDiffStats:
        with cls._lock:
            s = cls._stats
            return QPDiffStats(
                s.forward_solves, s.backward_solves, s.factor_cache_hits,
                s.triangular_solves, s.refactorizations,
            )


def check_qp_rc(rc: int, label: str) -> None:
    if rc == 5:
        raise PDGCBoundsError(f"{label} failed with BOUNDS_ERROR (rc=5)")
    if rc in (2, 3, 4):
        raise PDGCError(f"{label} failed with rc={rc}")


__all__ = ["QPDiffStats", "DenseQPCache", "SparseQPCache", "QPDiffRuntime", "check_qp_rc"]
