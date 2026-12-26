from __future__ import annotations

from typing import Any

import llvmlite.binding as llvm
import llvmlite.ir as ir
import numpy as np

from ....config import RuntimeConfig
from ....typing.dtypes import is_float_dtype
from .scalar_emit import dtype_to_llvm


class _HostFeatureCache:
    _features: dict[str, bool] | None = None

    @classmethod
    def features(cls) -> dict[str, bool]:
        if cls._features is None:
            llvm.initialize_native_target()
            raw = llvm.get_host_cpu_features()
            cls._features = {str(k): bool(v) for k, v in raw.items()}
        return cls._features


def is_nvptx_module(module: ir.Module | None) -> bool:
    return bool(module is not None and str(module.triple).startswith("nvptx"))


def detect_simd_width(dtype: np.dtype, module: ir.Module | None = None) -> int:
    if is_nvptx_module(module):
        return 1
    dt = np.dtype(dtype)
    if not RuntimeConfig.get("enable_simd") or not is_float_dtype(dt):
        return 1
    feats = _HostFeatureCache.features()
    is_f64 = dt == np.dtype(np.float64)
    if feats.get("avx512f", False):
        return 8 if is_f64 else 16
    if feats.get("avx2", False) or feats.get("avx", False):
        return 4 if is_f64 else 8
    if (
        feats.get("neon", False)
        or feats.get("sse2", False)
        or llvm.get_default_triple().startswith(("aarch64", "arm64"))
    ):
        return 2 if is_f64 else 4
    return 1


def llvm_float_dtype(ty: ir.Type) -> np.dtype | None:
    if isinstance(ty, ir.DoubleType):
        return np.dtype(np.float64)
    if isinstance(ty, ir.FloatType):
        return np.dtype(np.float32)
    return None


def vec_type(dtype: np.dtype, width: int) -> ir.VectorType:
    return ir.VectorType(dtype_to_llvm(dtype), width)


def vec_const(dtype: np.dtype, width: int, value: float) -> ir.Constant:
    return ir.Constant(vec_type(dtype, width), [float(value)] * width)


def emit_splat(builder: Any, scalar_val: Any, width: int) -> Any:
    vty = ir.VectorType(scalar_val.type, width)
    undef_v = ir.Constant(vty, ir.Undefined)
    ins = builder.insert_element(undef_v, scalar_val, ir.Constant(ir.IntType(32), 0))
    mask = ir.Constant(ir.VectorType(ir.IntType(32), width), [0] * width)
    return builder.shuffle_vector(ins, undef_v, mask)


def emit_vec_load(
    builder: Any,
    elem_ptr: Any,
    idx: Any,
    dtype: np.dtype,
    width: int,
) -> Any:
    gep = builder.gep(elem_ptr, [idx])
    vptr = builder.bitcast(gep, vec_type(dtype, width).as_pointer())
    return builder.load(vptr, align=dtype.itemsize)


def emit_vec_store(
    builder: Any,
    vec_val: Any,
    elem_ptr: Any,
    idx: Any,
    dtype: np.dtype,
    width: int,
) -> None:
    gep = builder.gep(elem_ptr, [idx])
    vptr = builder.bitcast(gep, vec_type(dtype, width).as_pointer())
    builder.store(vec_val, vptr, align=dtype.itemsize)


def _declare_vec_intrinsic(
    module: ir.Module,
    name: str,
    ret_ty: ir.Type,
    arg_tys: list[ir.Type],
) -> ir.Function:
    existing = module.globals.get(name)
    if isinstance(existing, ir.Function):
        return existing
    return ir.Function(module, ir.FunctionType(ret_ty, arg_tys), name=name)


def _vec_suffix(dtype: np.dtype, width: int) -> str:
    bits = 64 if dtype == np.dtype(np.float64) else 32
    return f"v{width}f{bits}"


def declare_vec_fmuladd(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.fmuladd.{_vec_suffix(dtype, width)}", vty, [vty, vty, vty]
    )


def declare_vec_sqrt(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(module, f"llvm.sqrt.{_vec_suffix(dtype, width)}", vty, [vty])


def declare_vec_fabs(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(module, f"llvm.fabs.{_vec_suffix(dtype, width)}", vty, [vty])


def declare_vec_floor(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(module, f"llvm.floor.{_vec_suffix(dtype, width)}", vty, [vty])


def declare_vec_ceil(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(module, f"llvm.ceil.{_vec_suffix(dtype, width)}", vty, [vty])


def declare_vec_maxnum(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.maxnum.{_vec_suffix(dtype, width)}", vty, [vty, vty]
    )


def declare_vec_minnum(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.minnum.{_vec_suffix(dtype, width)}", vty, [vty, vty]
    )


def declare_vec_maximum(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.maximum.{_vec_suffix(dtype, width)}", vty, [vty, vty]
    )


def declare_vec_minimum(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.minimum.{_vec_suffix(dtype, width)}", vty, [vty, vty]
    )


def declare_vec_reduce_fadd(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    ty = dtype_to_llvm(dtype)
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.vector.reduce.fadd.{_vec_suffix(dtype, width)}", ty, [ty, vty]
    )


def declare_vec_reduce_fmax(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    ty = dtype_to_llvm(dtype)
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.vector.reduce.fmaximum.{_vec_suffix(dtype, width)}", ty, [vty]
    )


def declare_vec_reduce_fmin(module: ir.Module, dtype: np.dtype, width: int) -> ir.Function:
    ty = dtype_to_llvm(dtype)
    vty = vec_type(dtype, width)
    return _declare_vec_intrinsic(
        module, f"llvm.vector.reduce.fminimum.{_vec_suffix(dtype, width)}", ty, [vty]
    )


__all__ = [
    "is_nvptx_module",
    "detect_simd_width",
    "llvm_float_dtype",
    "vec_type",
    "vec_const",
    "emit_splat",
    "emit_vec_load",
    "emit_vec_store",
    "declare_vec_fmuladd",
    "declare_vec_sqrt",
    "declare_vec_fabs",
    "declare_vec_floor",
    "declare_vec_ceil",
    "declare_vec_maxnum",
    "declare_vec_minnum",
    "declare_vec_maximum",
    "declare_vec_minimum",
    "declare_vec_reduce_fadd",
    "declare_vec_reduce_fmax",
    "declare_vec_reduce_fmin",
]
