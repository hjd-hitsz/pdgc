from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ...compiler.ir.op_registry import ScalarOpSpec, scalar_op_specs
from ...compiler.ir.tensor_ir import ElementwisePayload, ScalarOp, TensorOp
from ...exceptions import VectroTypeError, VectroUnsupportedOpError
from ...typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype, validate_dtype
from ...typing.shapes import SymDim

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def emit_unary(
    builder: GraphBuilder,
    scalar_op: ScalarOp,
    x: Any,
    *,
    float_only: bool = False,
    bool_only: bool = False,
    numeric_only: bool = False,
) -> TracedArray:
    arr = builder.lift(x)
    if float_only and not is_float_dtype(arr.dtype):
        raise VectroTypeError(f"Op {scalar_op.value} requires float dtype, got {arr.dtype}")
    if bool_only and not is_bool_dtype(arr.dtype):
        raise VectroTypeError(f"Op {scalar_op.value} requires bool dtype, got {arr.dtype}")
    if numeric_only and is_bool_dtype(arr.dtype):
        raise VectroTypeError(f"Op {scalar_op.value} requires numeric dtype, got {arr.dtype}")
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    nid = builder.emit(
        TensorOp.ELEMENTWISE,
        (arr.node_id,),
        shape,
        arr.dtype,
        ElementwisePayload(scalar_op=scalar_op),
    )
    return builder.wrap(nid)


def emit_binary(
    builder: GraphBuilder,
    scalar_op: ScalarOp,
    a: Any,
    b: Any,
    *,
    float_only: bool = False,
    bool_only: bool = False,
    numeric_only: bool = False,
    promote_int_to_float: bool = False,
) -> TracedArray:
    lhs, rhs = builder.lift2(a, b)
    if bool_only:
        if not is_bool_dtype(lhs.dtype):
            raise VectroTypeError(f"Op {scalar_op.value} requires bool dtype, got {lhs.dtype}")
    elif promote_int_to_float:
        if is_bool_dtype(lhs.dtype):
            raise VectroTypeError(f"Op {scalar_op.value} requires numeric dtype, got {lhs.dtype}")
        if is_int_dtype(lhs.dtype):
            lhs = builder.cast(lhs, builder.default_float_dtype)
            rhs = builder.cast(rhs, builder.default_float_dtype)
    elif float_only:
        if not is_float_dtype(lhs.dtype):
            raise VectroTypeError(f"Op {scalar_op.value} requires float dtype, got {lhs.dtype}")
    elif numeric_only:
        if is_bool_dtype(lhs.dtype):
            raise VectroTypeError(f"Op {scalar_op.value} requires numeric dtype, got {lhs.dtype}")
    out_shape = builder.dims.broadcast_shapes(lhs.hybrid_shape, rhs.hybrid_shape)
    lhs = builder.broadcast_to(lhs, out_shape)
    rhs = builder.broadcast_to(rhs, out_shape)
    nid = builder.emit(
        TensorOp.ELEMENTWISE,
        (lhs.node_id, rhs.node_id),
        out_shape,
        lhs.dtype,
        ElementwisePayload(scalar_op=scalar_op),
    )
    return builder.wrap(nid)


def emit_comparison(
    builder: GraphBuilder,
    scalar_op: ScalarOp,
    a: Any,
    b: Any,
    *,
    allow_bool: bool = False,
) -> TracedArray:
    lhs, rhs = builder.lift2(a, b)
    if not allow_bool and is_bool_dtype(lhs.dtype):
        raise VectroTypeError(f"Comparison {scalar_op.value} requires numeric dtype, got bool")
    out_shape = builder.dims.broadcast_shapes(lhs.hybrid_shape, rhs.hybrid_shape)
    lhs = builder.broadcast_to(lhs, out_shape)
    rhs = builder.broadcast_to(rhs, out_shape)
    nid = builder.emit(
        TensorOp.ELEMENTWISE,
        (lhs.node_id, rhs.node_id),
        out_shape,
        np.dtype(np.bool_),
        ElementwisePayload(scalar_op=scalar_op),
    )
    return builder.wrap(nid)


def emit_remainder(builder: GraphBuilder, a: Any, b: Any) -> TracedArray:
    lhs, rhs = builder.lift2(a, b)
    if not is_float_dtype(lhs.dtype):
        raise VectroTypeError(f"Remainder requires float dtype, got {lhs.dtype}")
    rem = emit_binary(builder, ScalarOp.FMOD, lhs, rhs, float_only=True)
    adjust = (rem != 0.0) & ((rem < 0.0) != (rhs < 0.0))
    return emit_where(builder, adjust, rem + rhs, rem)


def emit_floor_divide(builder: GraphBuilder, a: Any, b: Any) -> TracedArray:
    lhs, rhs = builder.lift2(a, b)
    if is_bool_dtype(lhs.dtype):
        raise VectroTypeError("floor_divide requires numeric dtype, got bool")
    if is_float_dtype(lhs.dtype):
        return emit_unary(builder, ScalarOp.FLOOR, lhs / rhs, float_only=True)
    q = builder.cast(lhs, np.dtype(np.float64)) / builder.cast(rhs, np.dtype(np.float64))
    return builder.cast(emit_unary(builder, ScalarOp.FLOOR, q, float_only=True), lhs.dtype)


def emit_where(builder: GraphBuilder, condition: Any, x: Any = None, y: Any = None) -> TracedArray:
    if x is None and y is None:
        raise VectroUnsupportedOpError("Single-argument np.where is not supported")
    if x is None or y is None:
        raise ValueError("either both or neither of x and y should be given")
    cond = builder.lift(condition)
    if not is_bool_dtype(cond.dtype):
        raise VectroTypeError(f"np.where condition must have bool dtype, got {cond.dtype}")
    lhs, rhs = builder.lift2(x, y)
    shape_xy = builder.dims.broadcast_shapes(lhs.hybrid_shape, rhs.hybrid_shape)
    out_shape = builder.dims.broadcast_shapes(cond.hybrid_shape, shape_xy)
    cond = builder.broadcast_to(cond, out_shape)
    lhs = builder.broadcast_to(lhs, out_shape)
    rhs = builder.broadcast_to(rhs, out_shape)
    nid = builder.emit(
        TensorOp.ELEMENTWISE,
        (cond.node_id, lhs.node_id, rhs.node_id),
        out_shape,
        lhs.dtype,
        ElementwisePayload(scalar_op=ScalarOp.SELECT),
    )
    return builder.wrap(nid)


def emit_clip(
    builder: GraphBuilder,
    a: Any,
    a_min: Any = None,
    a_max: Any = None,
    *,
    out: Any = None,
    min: Any = None,
    max: Any = None,
) -> TracedArray:
    if out is not None:
        raise VectroUnsupportedOpError("In-place 'out=' is not supported for np.clip")
    if a_min is not None and min is not None:
        raise TypeError("clip() received both a_min and min")
    if a_max is not None and max is not None:
        raise TypeError("clip() received both a_max and max")
    lo = min if a_min is None else a_min
    hi = max if a_max is None else a_max
    if lo is None and hi is None:
        raise ValueError("One of max or min must be given")
    raw_items: list[Any] = [a]
    if lo is not None:
        raw_items.append(lo)
    if hi is not None:
        raw_items.append(hi)
    lifted = builder.lift_many(*raw_items)
    res = lifted[0]
    if is_bool_dtype(res.dtype):
        raise VectroTypeError("np.clip requires numeric dtype, got bool")
    idx = 1
    if lo is not None:
        lo_arr = lifted[idx]
        idx += 1
        res = emit_binary(builder, ScalarOp.MAX, res, lo_arr, numeric_only=True)
    if hi is not None:
        hi_arr = lifted[idx]
        res = emit_binary(builder, ScalarOp.MIN, res, hi_arr, numeric_only=True)
    return res


def emit_like(
    builder: GraphBuilder,
    a: Any,
    fill_value: Any,
    *,
    dtype: Any = None,
    shape: Any = None,
) -> TracedArray:
    ref = builder.lift(a)
    target_dtype = validate_dtype(dtype) if dtype is not None else ref.dtype
    if shape is None:
        target_shape = builder.dims.resolve_shape(ref.hybrid_shape)
    elif isinstance(shape, (bool, np.bool_)):
        raise VectroTypeError(f"Invalid shape: {shape!r}")
    elif isinstance(shape, SymDim):
        target_shape = builder.dims.make_hybrid_shape((shape,))
    elif isinstance(shape, (int, np.integer)):
        target_shape = builder.dims.make_hybrid_shape((int(shape),))
    else:
        target_shape = builder.dims.make_hybrid_shape(tuple(shape))
    if builder.is_traced(fill_value):
        builder.assert_owned(fill_value)
        if dtype is not None:
            val_arr = builder.cast(fill_value, target_dtype)
        else:
            val_arr = builder.lift(fill_value, hint_dtype=target_dtype)
        return builder.broadcast_to(val_arr, target_shape)
    if isinstance(fill_value, np.ndarray) and fill_value.ndim > 0:
        if dtype is not None:
            arr = builder.lift(fill_value)
            val_arr = builder.cast(arr, target_dtype)
        else:
            val_arr = builder.lift(fill_value, hint_dtype=target_dtype)
        return builder.broadcast_to(val_arr, target_shape)
    if isinstance(fill_value, np.generic):
        f_dt = validate_dtype(fill_value.dtype)
        if dtype is None and f_dt != target_dtype:
            raise VectroTypeError(
                f"Strong scalar fill_value dtype {f_dt} does not match {target_dtype}"
            )
        return builder.const_fill(target_shape, fill_value, target_dtype)
    if dtype is None and isinstance(fill_value, float) and is_int_dtype(target_dtype):
        raise VectroTypeError(f"Cannot truncate weak float {fill_value!r} to {target_dtype}")
    if dtype is None and isinstance(fill_value, bool) and not is_bool_dtype(target_dtype):
        raise VectroTypeError(f"Cannot coerce bool {fill_value!r} to {target_dtype}")
    return builder.const_fill(target_shape, fill_value, target_dtype)


def emit_broadcast_to(builder: GraphBuilder, array: Any, shape: Any) -> TracedArray:
    arr = builder.lift(array)
    if isinstance(shape, (bool, np.bool_)):
        raise VectroTypeError(f"Invalid shape: {shape!r}")
    if isinstance(shape, SymDim):
        target = builder.dims.make_hybrid_shape((shape,))
    elif isinstance(shape, (int, np.integer)):
        target = builder.dims.make_hybrid_shape((int(shape),))
    else:
        target = builder.dims.make_hybrid_shape(tuple(shape))
    return builder.broadcast_to(arr, target)


def emit_logaddexp(builder: GraphBuilder, a: Any, b: Any) -> TracedArray:
    lhs, rhs = builder.lift2(a, b)
    if not is_float_dtype(lhs.dtype):
        raise VectroTypeError(f"logaddexp requires float dtype, got {lhs.dtype}")
    hi = emit_binary(builder, ScalarOp.MAX, lhs, rhs, float_only=True)
    neg_diff = -abs(lhs - rhs)
    term = emit_unary(
        builder, ScalarOp.LOG1P, emit_unary(builder, ScalarOp.EXP, neg_diff, float_only=True),
        float_only=True,
    )
    return hi + term


class _UfuncDispatch:
    _by_ufunc: dict[Any, ScalarOpSpec] | None = None

    @classmethod
    def lookup(cls, ufunc: Any) -> ScalarOpSpec | None:
        if cls._by_ufunc is None:
            cls._by_ufunc = {
                getattr(np, spec.np_name): spec
                for spec in scalar_op_specs().values()
                if spec.np_name is not None
            }
        return cls._by_ufunc.get(ufunc)


def dispatch_ufunc(
    builder: GraphBuilder,
    ufunc: Any,
    inputs: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> TracedArray:
    if kwargs.get("out") is not None:
        raise VectroUnsupportedOpError("In-place 'out=' ufunc argument is not supported")
    if kwargs.get("where") is not None:
        raise VectroUnsupportedOpError("'where=' ufunc argument is not supported; use np.where")
    spec = _UfuncDispatch.lookup(ufunc)
    if spec is not None:
        if spec.num_kind == "cmp":
            allow_bool = spec.op in (ScalarOp.EQ, ScalarOp.NE)
            return emit_comparison(builder, spec.op, inputs[0], inputs[1], allow_bool=allow_bool)
        if spec.op is ScalarOp.DIV:
            return emit_binary(builder, spec.op, inputs[0], inputs[1], promote_int_to_float=True)
        flags = {
            "float_only": spec.num_kind == "float",
            "bool_only": spec.num_kind == "bool",
            "numeric_only": spec.num_kind == "numeric",
        }
        if spec.arity == 1:
            return emit_unary(builder, spec.op, inputs[0], **flags)
        return emit_binary(builder, spec.op, inputs[0], inputs[1], **flags)
    if ufunc is np.fabs:
        return emit_unary(builder, ScalarOp.ABS, inputs[0], float_only=True)
    if ufunc is np.positive:
        arr = builder.lift(inputs[0])
        if is_bool_dtype(arr.dtype):
            raise VectroTypeError("np.positive requires numeric dtype, got bool")
        return arr
    if ufunc is np.square:
        arr = builder.lift(inputs[0])
        return emit_binary(builder, ScalarOp.MUL, arr, arr, numeric_only=True)
    if ufunc is np.reciprocal:
        arr = builder.lift(inputs[0])
        return emit_binary(builder, ScalarOp.DIV, 1.0, arr, float_only=True)
    if ufunc is np.exp2:
        arr = builder.lift(inputs[0])
        scaled = emit_binary(builder, ScalarOp.MUL, arr, math.log(2.0), float_only=True)
        return emit_unary(builder, ScalarOp.EXP, scaled, float_only=True)
    if ufunc is np.log2:
        arr = builder.lift(inputs[0])
        lv = emit_unary(builder, ScalarOp.LOG, arr, float_only=True)
        return emit_binary(builder, ScalarOp.DIV, lv, math.log(2.0), float_only=True)
    if ufunc is np.log10:
        arr = builder.lift(inputs[0])
        lv = emit_unary(builder, ScalarOp.LOG, arr, float_only=True)
        return emit_binary(builder, ScalarOp.DIV, lv, math.log(10.0), float_only=True)
    if ufunc in (np.deg2rad, np.radians):
        arr = builder.lift(inputs[0])
        return emit_binary(builder, ScalarOp.MUL, arr, math.pi / 180.0, float_only=True)
    if ufunc in (np.rad2deg, np.degrees):
        arr = builder.lift(inputs[0])
        return emit_binary(builder, ScalarOp.MUL, arr, 180.0 / math.pi, float_only=True)
    if ufunc is np.invert:
        return emit_unary(builder, ScalarOp.NOT, inputs[0], bool_only=True)
    if ufunc is np.floor_divide:
        return emit_floor_divide(builder, inputs[0], inputs[1])
    if ufunc is np.float_power:
        return emit_binary(builder, ScalarOp.POW, inputs[0], inputs[1], float_only=True)
    if ufunc is np.remainder:
        return emit_remainder(builder, inputs[0], inputs[1])
    if ufunc is np.logaddexp:
        return emit_logaddexp(builder, inputs[0], inputs[1])
    if ufunc in (np.bitwise_and, np.bitwise_or):
        op = ScalarOp.AND if ufunc is np.bitwise_and else ScalarOp.OR
        return emit_binary(builder, op, inputs[0], inputs[1], bool_only=True)
    if ufunc is np.logical_xor:
        return emit_comparison(builder, ScalarOp.NE, inputs[0], inputs[1], allow_bool=True)
    raise VectroUnsupportedOpError(f"Unsupported NumPy ufunc: {ufunc.__name__}")


__all__ = [
    "emit_unary",
    "emit_binary",
    "emit_comparison",
    "emit_remainder",
    "emit_floor_divide",
    "emit_where",
    "emit_clip",
    "emit_like",
    "emit_broadcast_to",
    "emit_logaddexp",
    "dispatch_ufunc",
]
