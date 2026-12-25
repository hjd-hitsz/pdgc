from __future__ import annotations

import ctypes
import hashlib
import threading
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

from ...compiler.runtime.abi import WorkspacePool
from ...compiler.runtime.cache import ShapePolyCache
from ...compiler.runtime.llvm._block_ldl_emit import (
    emit_banded_block_ldl_module,
    emit_block_sqd_ldl_module,
)
from ...compiler.runtime.llvm._chain_riccati_emit import emit_chain_riccati_module
from ...compiler.runtime.llvm._solver_qp_dense import (
    emit_batched_qp_module,
    emit_qp_dense_module,
)
from ...compiler.runtime.llvm._solver_qp_sparse import (
    SparseKKTSymbolic,
    build_sparse_kkt_symbolic,
    emit_qp_sparse_module,
)
from ...compiler.runtime.llvm.engine import LLVMJITEngine


class _NativeQPRegistry:
    _lock = threading.RLock()
    _ws_pool = WorkspacePool(64)
    _dense_cache: ShapePolyCache[tuple[Any, Any]] = ShapePolyCache()
    _sparse_cache: ShapePolyCache[tuple[Any, Any]] = ShapePolyCache()
    _batched_cache: ShapePolyCache[tuple[Any, Any, Any]] = ShapePolyCache()
    _block_sqd_cache: ShapePolyCache[tuple[Any, Any]] = ShapePolyCache()
    _banded_cache: ShapePolyCache[tuple[Any, Any]] = ShapePolyCache()
    _chain_cache: ShapePolyCache[tuple[Any, Any]] = ShapePolyCache()
    _sym_cache: ShapePolyCache[SparseKKTSymbolic] = ShapePolyCache()

    @classmethod
    def acquire_ws(cls, nbytes: int) -> np.ndarray:
        return cls._ws_pool.acquire(max(int(nbytes), 64))

    @classmethod
    def get_dense(cls, dtype: np.dtype) -> tuple[Any, int]:
        dt = np.dtype(dtype)
        key = dt.name
        with cls._lock:
            cached = cls._dense_cache.get(key)
            if cached is not None:
                return cached[0], 0
            name = f"pdgc_qp_dense_{dt.name}"
            mod = emit_qp_dense_module(dt, entry_name=name)
            addr, handle = LLVMJITEngine.default().compile_function(mod, name, opt_level=3)
            vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
            cfn = ctypes.CFUNCTYPE(
                i32, i64, i64, *([vp] * 10), vp, i64, i32, i32, *([f64] * 5), i32, *([vp] * 5)
            )(addr)
            cls._dense_cache.put(key, (cfn, handle))
            return cfn, 1

    @classmethod
    def get_sparse(cls, dtype: np.dtype) -> tuple[Any, int]:
        dt = np.dtype(dtype)
        key = dt.name
        with cls._lock:
            cached = cls._sparse_cache.get(key)
            if cached is not None:
                return cached[0], 0
            name = f"pdgc_qp_sparse_{dt.name}"
            mod = emit_qp_sparse_module(dt, entry_name=name)
            addr, handle = LLVMJITEngine.default().compile_function(mod, name, opt_level=3)
            vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
            cfn = ctypes.CFUNCTYPE(
                i32, *([i64] * 6), *([vp] * 11), *([vp] * 11), *([vp] * 9), i32,
                vp, i64, *([i32] * 4), *([f64] * 5), vp,
            )(addr)
            cls._sparse_cache.put(key, (cfn, handle))
            return cfn, 1

    @classmethod
    def get_batched(cls, n: int, m: int, dtype: np.dtype) -> tuple[Any, Any, int]:
        dt = np.dtype(dtype)
        ni, mi = int(n), int(m)
        key = (ni, mi, dt.name)
        with cls._lock:
            cached = cls._batched_cache.get(key)
            if cached is not None:
                return cached[0], cached[1], 0
            name = f"pdgc_bqp_{ni}_{mi}_{dt.name}"
            rname = f"{name}_range"
            mod = emit_batched_qp_module(ni, mi, dt, entry_name=name, range_entry_name=rname)
            addrs, handle = LLVMJITEngine.default().compile_module(mod, (name, rname), opt_level=3)
            vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
            common = [*([vp] * 11), i64, i32, i32, *([f64] * 5), i32, vp, vp]
            full_fn = ctypes.CFUNCTYPE(i32, *common, i64)(addrs[name])
            rng_fn = ctypes.CFUNCTYPE(i32, *common, i64, i64)(addrs[rname])
            cls._batched_cache.put(key, (full_fn, rng_fn, handle))
            return full_fn, rng_fn, 1

    @classmethod
    def get_block_sqd(cls, block_size: int, dtype: np.dtype) -> Any:
        dt = np.dtype(dtype)
        d = int(block_size)
        key = (d, dt.name)
        with cls._lock:
            cached = cls._block_sqd_cache.get(key)
            if cached is not None:
                return cached[0]
            name = f"pdgc_bsqd_{d}_{dt.name}"
            mod = emit_block_sqd_ldl_module(d, dt, entry_name=name)
            addr, handle = LLVMJITEngine.default().compile_function(mod, name, opt_level=3)
            vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
            cf = ctypes.c_float if dt == np.dtype(np.float32) else ctypes.c_double
            cfn = ctypes.CFUNCTYPE(i32, i64, i64, *([vp] * 10), cf, cf, vp, i64)(addr)
            cls._block_sqd_cache.put(key, (cfn, handle))
            return cfn

    @classmethod
    def get_banded(cls, block_size: int, half_bw: int, dtype: np.dtype) -> Any:
        dt = np.dtype(dtype)
        d, b = int(block_size), int(half_bw)
        key = (d, b, dt.name)
        with cls._lock:
            cached = cls._banded_cache.get(key)
            if cached is not None:
                return cached[0]
            name = f"pdgc_band_{d}_{b}_{dt.name}"
            mod = emit_banded_block_ldl_module(d, b, dt, entry_name=name)
            addr, handle = LLVMJITEngine.default().compile_function(mod, name, opt_level=3)
            vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
            cf = ctypes.c_float if dt == np.dtype(np.float32) else ctypes.c_double
            cfn = ctypes.CFUNCTYPE(i32, i64, *([vp] * 5), cf, cf, vp, i64)(addr)
            cls._banded_cache.put(key, (cfn, handle))
            return cfn

    @classmethod
    def get_chain(cls, d_z: int, d_w: int, dtype: np.dtype) -> Any:
        dt = np.dtype(dtype)
        dz, dw = int(d_z), int(d_w)
        key = (dz, dw, dt.name)
        with cls._lock:
            cached = cls._chain_cache.get(key)
            if cached is not None:
                return cached[0]
            name = f"pdgc_chain_{dz}_{dw}_{dt.name}"
            mod = emit_chain_riccati_module(dz, dw, dt, entry_name=name)
            addr, handle = LLVMJITEngine.default().compile_function(mod, name, opt_level=3)
            vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
            cf = ctypes.c_float if dt == np.dtype(np.float32) else ctypes.c_double
            cfn = ctypes.CFUNCTYPE(i32, i64, *([vp] * 10), i32, cf, cf, *([vp] * 3), vp, i64)(addr)
            cls._chain_cache.put(key, (cfn, handle))
            return cfn

    @classmethod
    def get_sparse_sym(
        cls,
        n: int,
        m: int,
        p_csc: sp_sparse.csc_matrix,
        a_csc: sp_sparse.csc_matrix,
    ) -> tuple[SparseKKTSymbolic, tuple[Any, ...]]:
        p_ap = np.ascontiguousarray(p_csc.indptr, dtype=np.int64)
        p_ai = np.ascontiguousarray(p_csc.indices, dtype=np.int64)
        a_ap = np.ascontiguousarray(a_csc.indptr, dtype=np.int64)
        a_ai = np.ascontiguousarray(a_csc.indices, dtype=np.int64)
        key = (
            int(n),
            int(m),
            hashlib.blake2b(p_ap.tobytes(), digest_size=16).digest(),
            hashlib.blake2b(p_ai.tobytes(), digest_size=16).digest(),
            hashlib.blake2b(a_ap.tobytes(), digest_size=16).digest(),
            hashlib.blake2b(a_ai.tobytes(), digest_size=16).digest(),
        )
        with cls._lock:
            cached = cls._sym_cache.get(key)
            if cached is not None:
                return cached, key
            sym = build_sparse_kkt_symbolic(n, m, p_csc, a_csc, use_rcm=True)
            cls._sym_cache.put(key, sym)
            return sym, key


__all__ = ["_NativeQPRegistry"]
