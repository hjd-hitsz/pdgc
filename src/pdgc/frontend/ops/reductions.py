from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import logsumexp as scipy_logsumexp

import pdgc.frontend.graph_builder

from ...compiler.ir.tensor_ir import (
    DimSizePayload,
    ReducePayload,
    ScalarOp,
    TensorOp,
)
from ...exceptions import PDGCTypeError, PDGCUnsupportedOpError
from ...typing.dtypes import (
    is_bool_dtype,
    is_float_dtype,
    validate_dtype,
)
from ...typing.shapes import HybridShape, SymDim, normalize_axis_tuple
from .elementwise import emit_binary, emit_unary
from .views import view_reshape, view_squeeze

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _find_traced_builder(value: Any) -> GraphBuilder | None:
    traced_cls = pdgc.frontend.graph_builder.TracedArray
    if isinstance(value, traced_cls):
        return value.builder
    return None


def _emit_reduce(
    builder: GraphBuilder,
    arr: TracedArray,
    inner_op: TensorOp,
    batch_op: TensorOp,
    *,
    axis: Any = None,
    keepdims: bool = False,
) -> TracedArray:
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    ndim = shape.ndim
    if axis is None:
        axes = tuple(range(ndim))
    else:
        axes = tuple(sorted(normalize_axis_tuple(axis, ndim)))
    if not axes:
        return arr
    batch_ndim = shape.batch_ndim
    inner_axes = tuple(a for a in axes if a >= batch_ndim)
    batch_axes = tuple(a for a in axes if a < batch_ndim)
    cur = arr
    if inner_axes:
        out_dims: list[int | SymDim] = []
        for i, d in enumerate(shape.dims):
            if i in inner_axes:
                if keepdims:
                    out_dims.append(1)
            else:
                out_dims.append(d)
        out_shape = builder.dims.make_hybrid_shape(out_dims)
        nid = builder.emit(
            inner_op,
            (cur.node_id,),
            out_shape,
            cur.dtype,
            ReducePayload(axes=inner_axes, keepdims=keepdims, batch_ndim=batch_ndim),
        )
        cur = builder.wrap(nid)
    if batch_axes:
        cur_shape = builder.dims.resolve_shape(cur.hybrid_shape)
        if all(cur_shape.dims[a] == 1 for a in batch_axes):
            if keepdims:
                return cur
            kept = [d for i, d in enumerate(cur_shape.dims) if i not in batch_axes]
            return view_reshape(builder, cur, tuple(kept))
        if not builder.allow_level1_ops:
            raise PDGCUnsupportedOpError(
                "Cross-batch reduction is not allowed inside cond"
            )
        out_dims = []
        for i, d in enumerate(cur_shape.dims):
            if i in batch_axes:
                if keepdims:
                    out_dims.append(1)
            else:
                out_dims.append(d)
        out_shape = builder.dims.make_hybrid_shape(out_dims)
        nid = builder.emit(
            batch_op,
            (cur.node_id,),
            out_shape,
            cur.dtype,
            ReducePayload(
                axes=batch_axes, keepdims=keepdims, batch_ndim=cur_shape.batch_ndim
            ),
        )
        cur = builder.wrap(nid)
    return cur


def reduce_sum(
    builder: GraphBuilder,
    a: Any,
    axis: Any = None,
    dtype: Any = None,
    keepdims: bool = False,
) -> TracedArray:
    arr = builder.lift(a)
    if dtype is not None:
        arr = builder.cast(arr, validate_dtype(dtype))
    elif is_bool_dtype(arr.dtype):
        arr = builder.cast(arr, np.dtype(np.int64))
    return _emit_reduce(
        builder,
        arr,
        TensorOp.INNER_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_SUM,
        axis=axis,
        keepdims=keepdims,
    )


def reduce_max(
    builder: GraphBuilder, a: Any, axis: Any = None, keepdims: bool = False
) -> TracedArray:
    arr = builder.lift(a)
    if is_bool_dtype(arr.dtype):
        raise PDGCTypeError("reduce_max requires numeric dtype, got bool")
    return _emit_reduce(
        builder,
        arr,
        TensorOp.INNER_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MAX,
        axis=axis,
        keepdims=keepdims,
    )


def reduce_min(
    builder: GraphBuilder, a: Any, axis: Any = None, keepdims: bool = False
) -> TracedArray:
    arr = builder.lift(a)
    if is_bool_dtype(arr.dtype):
        raise PDGCTypeError("reduce_min requires numeric dtype, got bool")
    return _emit_reduce(
        builder,
        arr,
        TensorOp.INNER_REDUCE_MIN,
        TensorOp.BATCH_REDUCE_MIN,
        axis=axis,
        keepdims=keepdims,
    )


def reduce_mean(
    builder: GraphBuilder,
    a: Any,
    axis: Any = None,
    dtype: Any = None,
    keepdims: bool = False,
) -> TracedArray:
    arr = builder.lift(a)
    if dtype is not None:
        target_dtype = validate_dtype(dtype)
        if not is_float_dtype(target_dtype):
            raise PDGCTypeError(f"reduce_mean dtype must be float, got {target_dtype}")
    elif is_float_dtype(arr.dtype):
        target_dtype = arr.dtype
    else:
        target_dtype = builder.default_float_dtype
    if arr.dtype != target_dtype:
        arr = builder.cast(arr, target_dtype)
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if axis is None:
        axes = tuple(range(shape.ndim))
    else:
        axes = tuple(sorted(normalize_axis_tuple(axis, shape.ndim)))
    if not axes:
        return arr
    total = reduce_sum(builder, arr, axis=axes, keepdims=keepdims)
    static_count = 1
    dyn_syms: list[SymDim] = []
    for ax in axes:
        d = shape.dims[ax]
        if isinstance(d, SymDim):
            dyn_syms.append(d)
        else:
            static_count *= d
    denom: TracedArray | None = None
    if static_count != 1 or not dyn_syms:
        denom = builder.const(float(static_count), dtype=target_dtype)
    for sym in dyn_syms:
        nid = builder.emit(
            TensorOp.DIM_SIZE,
            (),
            HybridShape(()),
            target_dtype,
            DimSizePayload(sym=sym),
        )
        sym_arr = builder.wrap(nid)
        if denom is None:
            denom = sym_arr
        else:
            denom = emit_binary(builder, ScalarOp.MUL, denom, sym_arr, float_only=True)
    assert denom is not None
    return emit_binary(builder, ScalarOp.DIV, total, denom, float_only=True)


def logsumexp(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    builder = _find_traced_builder(a)
    if builder is None:
        return scipy_logsumexp(np.asarray(a), axis=axis, keepdims=keepdims)
    arr = builder.lift(a)
    if not is_float_dtype(arr.dtype):
        raise PDGCTypeError(f"logsumexp requires float dtype, got {arr.dtype}")
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if axis is None:
        axes = tuple(range(shape.ndim))
    else:
        axes = tuple(sorted(normalize_axis_tuple(axis, shape.ndim)))
    if not axes:
        return arr
    batch_ndim = shape.batch_ndim
    inner_axes = tuple(ax for ax in axes if ax >= batch_ndim)
    batch_axes = tuple(ax for ax in axes if ax < batch_ndim)
    cur = arr
    if inner_axes:
        out_dims: list[int | SymDim] = []
        for i, d in enumerate(shape.dims):
            if i in inner_axes:
                if keepdims:
                    out_dims.append(1)
            else:
                out_dims.append(d)
        out_shape = builder.dims.make_hybrid_shape(out_dims)
        nid = builder.emit(
            TensorOp.INNER_LOGSUMEXP,
            (cur.node_id,),
            out_shape,
            cur.dtype,
            ReducePayload(axes=inner_axes, keepdims=keepdims, batch_ndim=batch_ndim),
        )
        cur = builder.wrap(nid)
    if batch_axes:
        m_keep = reduce_max(builder, cur, axis=batch_axes, keepdims=True)
        shifted = emit_binary(builder, ScalarOp.SUB, cur, m_keep, float_only=True)
        exp_sum = reduce_sum(
            builder,
            emit_unary(builder, ScalarOp.EXP, shifted, float_only=True),
            axis=batch_axes,
            keepdims=keepdims,
        )
        log_sum = emit_unary(builder, ScalarOp.LOG, exp_sum, float_only=True)
        m_out = m_keep if keepdims else view_squeeze(builder, m_keep, axis=batch_axes)
        cur = emit_binary(builder, ScalarOp.ADD, m_out, log_sum, float_only=True)
    return cur


__all__ = [
    "reduce_sum",
    "reduce_max",
    "reduce_min",
    "reduce_mean",
    "logsumexp",
]
