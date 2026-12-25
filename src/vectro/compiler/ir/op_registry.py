from __future__ import annotations

from dataclasses import dataclass

from .tensor_ir import ScalarOp


@dataclass(frozen=True)
class ScalarOpSpec:
    op: ScalarOp
    arity: int
    num_kind: str
    np_name: str | None = None
    llvm_intrinsic: str | None = None
    libm_f64: str | None = None
    libm_f32: str | None = None
    simd_vectorizable: bool = False


def scalar_op_specs() -> dict[ScalarOp, ScalarOpSpec]:
    items = (
        ScalarOpSpec(ScalarOp.CONST, 0, "special"),
        ScalarOpSpec(ScalarOp.LOAD, 0, "special"),
        ScalarOpSpec(ScalarOp.ENV_ARG, 0, "special"),
        ScalarOpSpec(ScalarOp.COND_OUT, 0, "special"),
        ScalarOpSpec(ScalarOp.OPAQUE_CALL, -1, "special"),
        ScalarOpSpec(ScalarOp.CAST, 1, "cast", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.DIM_SIZE, 0, "special"),
        ScalarOpSpec(ScalarOp.NEG, 1, "numeric", "negative", simd_vectorizable=True),
        ScalarOpSpec(
            ScalarOp.ABS, 1, "numeric", "absolute", llvm_intrinsic="llvm.fabs",
            simd_vectorizable=True,
        ),
        ScalarOpSpec(ScalarOp.SIGN, 1, "numeric", "sign", simd_vectorizable=True),
        ScalarOpSpec(
            ScalarOp.FLOOR, 1, "float", "floor", llvm_intrinsic="llvm.floor",
            simd_vectorizable=True,
        ),
        ScalarOpSpec(
            ScalarOp.CEIL, 1, "float", "ceil", llvm_intrinsic="llvm.ceil",
            simd_vectorizable=True,
        ),
        ScalarOpSpec(
            ScalarOp.SQRT, 1, "float", "sqrt", llvm_intrinsic="llvm.sqrt",
            simd_vectorizable=True,
        ),
        ScalarOpSpec(
            ScalarOp.EXP, 1, "float", "exp", llvm_intrinsic="llvm.exp",
            libm_f64="exp", libm_f32="expf",
        ),
        ScalarOpSpec(
            ScalarOp.EXPM1, 1, "float", "expm1", libm_f64="expm1", libm_f32="expm1f"
        ),
        ScalarOpSpec(
            ScalarOp.LOG, 1, "float", "log", llvm_intrinsic="llvm.log",
            libm_f64="log", libm_f32="logf",
        ),
        ScalarOpSpec(
            ScalarOp.LOG1P, 1, "float", "log1p", libm_f64="log1p", libm_f32="log1pf"
        ),
        ScalarOpSpec(
            ScalarOp.SIN, 1, "float", "sin", llvm_intrinsic="llvm.sin",
            libm_f64="sin", libm_f32="sinf",
        ),
        ScalarOpSpec(
            ScalarOp.COS, 1, "float", "cos", llvm_intrinsic="llvm.cos",
            libm_f64="cos", libm_f32="cosf",
        ),
        ScalarOpSpec(ScalarOp.TAN, 1, "float", "tan", libm_f64="tan", libm_f32="tanf"),
        ScalarOpSpec(
            ScalarOp.ARCSIN, 1, "float", "arcsin", libm_f64="asin", libm_f32="asinf"
        ),
        ScalarOpSpec(
            ScalarOp.ARCCOS, 1, "float", "arccos", libm_f64="acos", libm_f32="acosf"
        ),
        ScalarOpSpec(
            ScalarOp.ARCTAN, 1, "float", "arctan", libm_f64="atan", libm_f32="atanf"
        ),
        ScalarOpSpec(ScalarOp.TANH, 1, "float", "tanh", libm_f64="tanh", libm_f32="tanhf"),
        ScalarOpSpec(ScalarOp.SINH, 1, "float", "sinh", libm_f64="sinh", libm_f32="sinhf"),
        ScalarOpSpec(ScalarOp.COSH, 1, "float", "cosh", libm_f64="cosh", libm_f32="coshf"),
        ScalarOpSpec(
            ScalarOp.ASINH, 1, "float", "arcsinh", libm_f64="asinh", libm_f32="asinhf"
        ),
        ScalarOpSpec(
            ScalarOp.ACOSH, 1, "float", "arccosh", libm_f64="acosh", libm_f32="acoshf"
        ),
        ScalarOpSpec(
            ScalarOp.ATANH, 1, "float", "arctanh", libm_f64="atanh", libm_f32="atanhf"
        ),
        ScalarOpSpec(ScalarOp.ADD, 2, "numeric", "add", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.SUB, 2, "numeric", "subtract", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.MUL, 2, "numeric", "multiply", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.DIV, 2, "float", "divide", simd_vectorizable=True),
        ScalarOpSpec(
            ScalarOp.POW, 2, "numeric", "power", llvm_intrinsic="llvm.pow",
            libm_f64="pow", libm_f32="powf",
        ),
        ScalarOpSpec(ScalarOp.FMOD, 2, "float", "fmod", libm_f64="fmod", libm_f32="fmodf"),
        ScalarOpSpec(
            ScalarOp.MAX, 2, "numeric", "maximum", llvm_intrinsic="llvm.maximum",
            simd_vectorizable=True,
        ),
        ScalarOpSpec(
            ScalarOp.MIN, 2, "numeric", "minimum", llvm_intrinsic="llvm.minimum",
            simd_vectorizable=True,
        ),
        ScalarOpSpec(
            ScalarOp.HYPOT, 2, "float", "hypot", libm_f64="hypot", libm_f32="hypotf"
        ),
        ScalarOpSpec(
            ScalarOp.ATAN2, 2, "float", "arctan2", libm_f64="atan2", libm_f32="atan2f"
        ),
        ScalarOpSpec(ScalarOp.LT, 2, "cmp", "less", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.LE, 2, "cmp", "less_equal", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.GT, 2, "cmp", "greater", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.GE, 2, "cmp", "greater_equal", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.EQ, 2, "cmp", "equal", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.NE, 2, "cmp", "not_equal", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.AND, 2, "bool", "logical_and", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.OR, 2, "bool", "logical_or", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.NOT, 1, "bool", "logical_not", simd_vectorizable=True),
        ScalarOpSpec(ScalarOp.SELECT, 3, "select", simd_vectorizable=True),
    )
    return {item.op: item for item in items}


__all__ = ["ScalarOpSpec", "scalar_op_specs"]
