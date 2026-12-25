from __future__ import annotations

import ctypes
import importlib
import re
import threading

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from .scalar_emit import dtype_to_llvm


class _BlasSymbolRegistry:
    _lock = threading.RLock()
    _table: dict[str, int] | None = None

    @classmethod
    def resolve_all(cls) -> dict[str, int]:
        with cls._lock:
            if cls._table is not None:
                return cls._table
            get_name = ctypes.pythonapi.PyCapsule_GetName
            get_name.argtypes = [ctypes.py_object]
            get_name.restype = ctypes.c_char_p
            get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
            get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
            get_ptr.restype = ctypes.c_void_p

            cython_blas = importlib.import_module("scipy.linalg.cython_blas")
            cython_lapack = importlib.import_module("scipy.linalg.cython_lapack")
            sources = (
                (
                    getattr(cython_blas, "__pyx_capi__"),
                    (
                        ("pdgc_blas_dgemm", "dgemm"),
                        ("pdgc_blas_sgemm", "sgemm"),
                        ("pdgc_blas_dtrsm", "dtrsm"),
                        ("pdgc_blas_strsm", "strsm"),
                    ),
                ),
                (
                    getattr(cython_lapack, "__pyx_capi__"),
                    (
                        ("pdgc_lapack_dpotrf", "dpotrf"),
                        ("pdgc_lapack_spotrf", "spotrf"),
                        ("pdgc_lapack_dpotrs", "dpotrs"),
                        ("pdgc_lapack_spotrs", "spotrs"),
                        ("pdgc_lapack_dgetrf", "dgetrf"),
                        ("pdgc_lapack_sgetrf", "sgetrf"),
                        ("pdgc_lapack_dgetrs", "dgetrs"),
                        ("pdgc_lapack_sgetrs", "sgetrs"),
                    ),
                ),
            )
            table: dict[str, int] = {}
            for capi, pairs in sources:
                for sym_name, raw_name in pairs:
                    if raw_name not in capi:
                        raise PDGCCompileError(f"Missing scipy Cython symbol: {raw_name!r}")
                    cap = capi[raw_name]
                    cname = get_name(cap)
                    addr = get_ptr(cap, cname)
                    if not addr:
                        raise PDGCCompileError(f"Null pointer for symbol: {sym_name!r}")
                    table[sym_name] = int(addr)
            cls._table = table
            return table


def required_blas_symbols(ir_text: str) -> dict[str, int]:
    if "pdgc_blas_" not in ir_text and "pdgc_lapack_" not in ir_text:
        return {}
    found = sorted(set(re.findall(r"\b(pdgc_(?:blas|lapack)_[a-z0-9_]+)\b", ir_text)))
    if not found:
        return {}
    table = _BlasSymbolRegistry.resolve_all()
    resolved: dict[str, int] = {}
    for sym in found:
        if sym not in table:
            raise PDGCCompileError(f"Unknown BLAS/LAPACK symbol referenced in LLVM IR: {sym!r}")
        resolved[sym] = table[sym]
    return resolved


def _float_prefix(dtype: np.dtype) -> str:
    dt = np.dtype(dtype)
    if dt == np.dtype(np.float64):
        return "d"
    if dt == np.dtype(np.float32):
        return "s"
    raise PDGCCompileError(f"BLAS/LAPACK requires float64 or float32, got {dt}")


def _declare_ext(module: ir.Module, name: str, arg_tys: list[ir.Type]) -> ir.Function:
    existing = module.globals.get(name)
    if isinstance(existing, ir.Function):
        return existing
    return ir.Function(module, ir.FunctionType(ir.VoidType(), arg_tys), name=name)


def declare_gemm(module: ir.Module, dtype: np.dtype) -> ir.Function:
    p = _float_prefix(dtype)
    i8p = ir.IntType(8).as_pointer()
    i32p = ir.IntType(32).as_pointer()
    tp = dtype_to_llvm(dtype).as_pointer()
    return _declare_ext(
        module,
        f"pdgc_blas_{p}gemm",
        [i8p, i8p, i32p, i32p, i32p, tp, tp, i32p, tp, i32p, tp, tp, i32p],
    )


def declare_trsm(module: ir.Module, dtype: np.dtype) -> ir.Function:
    p = _float_prefix(dtype)
    i8p = ir.IntType(8).as_pointer()
    i32p = ir.IntType(32).as_pointer()
    tp = dtype_to_llvm(dtype).as_pointer()
    return _declare_ext(
        module,
        f"pdgc_blas_{p}trsm",
        [i8p, i8p, i8p, i8p, i32p, i32p, tp, tp, i32p, tp, i32p],
    )


def declare_potrf(module: ir.Module, dtype: np.dtype) -> ir.Function:
    p = _float_prefix(dtype)
    i8p = ir.IntType(8).as_pointer()
    i32p = ir.IntType(32).as_pointer()
    tp = dtype_to_llvm(dtype).as_pointer()
    return _declare_ext(module, f"pdgc_lapack_{p}potrf", [i8p, i32p, tp, i32p, i32p])


def declare_potrs(module: ir.Module, dtype: np.dtype) -> ir.Function:
    p = _float_prefix(dtype)
    i8p = ir.IntType(8).as_pointer()
    i32p = ir.IntType(32).as_pointer()
    tp = dtype_to_llvm(dtype).as_pointer()
    return _declare_ext(
        module, f"pdgc_lapack_{p}potrs", [i8p, i32p, i32p, tp, i32p, tp, i32p, i32p]
    )


def declare_getrf(module: ir.Module, dtype: np.dtype) -> ir.Function:
    p = _float_prefix(dtype)
    i32p = ir.IntType(32).as_pointer()
    tp = dtype_to_llvm(dtype).as_pointer()
    return _declare_ext(module, f"pdgc_lapack_{p}getrf", [i32p, i32p, tp, i32p, i32p, i32p])


def declare_getrs(module: ir.Module, dtype: np.dtype) -> ir.Function:
    p = _float_prefix(dtype)
    i8p = ir.IntType(8).as_pointer()
    i32p = ir.IntType(32).as_pointer()
    tp = dtype_to_llvm(dtype).as_pointer()
    return _declare_ext(
        module, f"pdgc_lapack_{p}getrs", [i8p, i32p, i32p, tp, i32p, i32p, tp, i32p, i32p]
    )


__all__ = [
    "required_blas_symbols",
    "declare_gemm",
    "declare_trsm",
    "declare_potrf",
    "declare_potrs",
    "declare_getrf",
    "declare_getrs",
]
