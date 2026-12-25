from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np

from ...compiler.ir.tensor_ir import ScalarOp, SliceInnerPayload, TensorOp
from ...exceptions import (
    PDGCShapeError,
    PDGCTypeError,
    PDGCUnsupportedOpError,
)
from ...typing.dtypes import is_float_dtype
from ...typing.shapes import SymDim, normalize_axis_tuple
from .elementwise import emit_binary, emit_comparison, emit_unary
from .indexing import (
    reduce_max,
    reduce_min,
    reduce_sum,
    view_expand_dims,
    view_getitem,
    view_moveaxis,
    view_reshape,
    view_stack,
    view_transpose,
)

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _require_static(builder: GraphBuilder, dim: int | SymDim, reason: str) -> int:
    resolved = builder.dims.resolve_dim(dim)
    if isinstance(resolved, SymDim):
        return builder.dims.demote(resolved, reason)
    return resolved


def linalg_norm(
    builder: GraphBuilder,
    x: Any,
    ord: Any = None,
    axis: Any = None,
    keepdims: bool = False,
) -> TracedArray:
    arr = builder.lift(x)
    if not is_float_dtype(arr.dtype):
        raise PDGCTypeError(f"norm requires float dtype, got {arr.dtype}")
    ndim = arr.ndim
    if axis is None:
        if ord is None:
            sq = emit_binary(builder, ScalarOp.MUL, arr, arr, float_only=True)
            s = reduce_sum(builder, sq, axis=None, keepdims=keepdims)
            return emit_unary(builder, ScalarOp.SQRT, s, float_only=True)
        if ndim == 1:
            axes: tuple[int, ...] = (0,)
        elif ndim == 2:
            axes = (0, 1)
        else:
            raise ValueError("Improper number of dimensions to norm.")
    else:
        axes = normalize_axis_tuple(axis, ndim, allow_duplicate=False)
        if len(axes) not in (1, 2):
            raise ValueError("Improper number of dimensions to norm.")
    if len(axes) == 1:
        ax = axes[0]
        if ord is None or ord == 2:
            sq = emit_binary(builder, ScalarOp.MUL, arr, arr, float_only=True)
            s = reduce_sum(builder, sq, axis=ax, keepdims=keepdims)
            return emit_unary(builder, ScalarOp.SQRT, s, float_only=True)
        if ord == 1:
            ab = emit_unary(builder, ScalarOp.ABS, arr, float_only=True)
            return reduce_sum(builder, ab, axis=ax, keepdims=keepdims)
        if ord == np.inf:
            ab = emit_unary(builder, ScalarOp.ABS, arr, float_only=True)
            return reduce_max(builder, ab, axis=ax, keepdims=keepdims)
        if ord == -np.inf:
            ab = emit_unary(builder, ScalarOp.ABS, arr, float_only=True)
            return reduce_min(builder, ab, axis=ax, keepdims=keepdims)
        if ord == 0:
            nz = emit_comparison(builder, ScalarOp.NE, arr, 0.0)
            return reduce_sum(
                builder, builder.cast(nz, arr.dtype), axis=ax, keepdims=keepdims
            )
        if isinstance(ord, (int, float)) and not isinstance(ord, bool):
            p = float(ord)
            mag = emit_unary(builder, ScalarOp.ABS, arr, float_only=True)
            powered = emit_binary(builder, ScalarOp.POW, mag, p, float_only=True)
            summed = reduce_sum(builder, powered, axis=ax, keepdims=keepdims)
            return emit_binary(builder, ScalarOp.POW, summed, 1.0 / p, float_only=True)
        raise ValueError(f"Invalid norm order {ord!r} for vectors.")
    row_ax, col_ax = axes
    if ord is None or ord == "fro":
        sq = emit_binary(builder, ScalarOp.MUL, arr, arr, float_only=True)
        s = reduce_sum(builder, sq, axis=(row_ax, col_ax), keepdims=keepdims)
        return emit_unary(builder, ScalarOp.SQRT, s, float_only=True)
    if ord in (2, -2, "nuc"):
        raise PDGCUnsupportedOpError(
            f"Matrix norm ord={ord!r} requires SVD and is unsupported; use ord='fro'"
        )
    abs_arr = emit_unary(builder, ScalarOp.ABS, arr, float_only=True)
    if ord in (1, -1):
        col_sums = reduce_sum(builder, abs_arr, axis=row_ax, keepdims=keepdims)
        next_ax = col_ax if keepdims else (col_ax - 1 if row_ax < col_ax else col_ax)
        if ord == 1:
            return reduce_max(builder, col_sums, axis=next_ax, keepdims=keepdims)
        return reduce_min(builder, col_sums, axis=next_ax, keepdims=keepdims)
    if ord in (np.inf, -np.inf):
        row_sums = reduce_sum(builder, abs_arr, axis=col_ax, keepdims=keepdims)
        next_ax = row_ax if keepdims else (row_ax - 1 if col_ax < row_ax else row_ax)
        if ord == np.inf:
            return reduce_max(builder, row_sums, axis=next_ax, keepdims=keepdims)
        return reduce_min(builder, row_sums, axis=next_ax, keepdims=keepdims)
    raise ValueError(f"Invalid norm order {ord!r} for matrices.")


def linalg_trace(
    builder: GraphBuilder,
    a: Any,
    offset: int = 0,
    axis1: int = 0,
    axis2: int = 1,
    dtype: Any = None,
    out: Any = None,
) -> TracedArray:
    if out is not None:
        raise PDGCUnsupportedOpError("In-place 'out=' is not supported for np.trace")
    if isinstance(offset, (bool, np.bool_)) or not isinstance(
        offset, (int, np.integer)
    ):
        raise PDGCTypeError(f"np.trace offset must be int, got {offset!r}")
    if int(offset) != 0:
        raise PDGCUnsupportedOpError(
            f"Non-zero offset={offset} is not supported for np.trace"
        )
    arr = builder.lift(a)
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if shape.ndim < 2:
        raise ValueError("diag requires an array of at least two dimensions")
    ax1 = normalize_axis_tuple(axis1, shape.ndim)[0]
    ax2 = normalize_axis_tuple(axis2, shape.ndim)[0]
    if ax1 == ax2:
        raise ValueError("axis1 and axis2 cannot be the same")
    _require_static(builder, shape.dims[ax1], "trace axis1")
    _require_static(builder, shape.dims[ax2], "trace axis2")
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    batch_ndim = shape.batch_ndim
    if ax1 < batch_ndim or ax2 < batch_ndim:
        raise PDGCShapeError(
            f"trace axes ({ax1}, {ax2}) cannot lie before dynamic batch dims {shape.batch_dims}"
        )
    inner_shape = shape.inner_shape
    inner_size = prod(inner_shape)
    grid = (
        np.empty(inner_shape, dtype=np.int64)
        if inner_size == 0
        else np.arange(inner_size, dtype=np.int64).reshape(inner_shape)
    )
    diag_grid = np.diagonal(
        grid, offset=0, axis1=ax1 - batch_ndim, axis2=ax2 - batch_ndim
    )
    out_inner = tuple(int(s) for s in diag_grid.shape)
    index_map = tuple(int(i) for i in diag_grid.reshape(-1))
    diag_shape = builder.dims.make_hybrid_shape(shape.batch_dims + out_inner)
    nid = builder.emit(
        TensorOp.SLICE_INNER,
        (arr.node_id,),
        diag_shape,
        arr.dtype,
        SliceInnerPayload(index_map=index_map, out_inner=out_inner),
    )
    diag_arr = builder.wrap(nid)
    return reduce_sum(builder, diag_arr, axis=-1, dtype=dtype, keepdims=False)


def linalg_cross(
    builder: GraphBuilder,
    a: Any,
    b: Any,
    axisa: int = -1,
    axisb: int = -1,
    axisc: int = -1,
    axis: int | None = None,
) -> TracedArray:
    if axis is not None:
        axisa = axis
        axisb = axis
        axisc = axis
    lhs, rhs = builder.lift2(a, b)
    if lhs.ndim < 1 or rhs.ndim < 1:
        raise PDGCShapeError("cross requires inputs with at least 1 dimension")
    norm_a = normalize_axis_tuple(axisa, lhs.ndim)[0]
    norm_b = normalize_axis_tuple(axisb, rhs.ndim)[0]
    if norm_a != lhs.ndim - 1:
        lhs = view_moveaxis(builder, lhs, norm_a, -1)
    if norm_b != rhs.ndim - 1:
        rhs = view_moveaxis(builder, rhs, norm_b, -1)
    la = _require_static(builder, lhs.shape[-1], "cross vector length")
    lb = _require_static(builder, rhs.shape[-1], "cross vector length")
    if la not in (2, 3) or lb not in (2, 3):
        raise PDGCShapeError(
            f"incompatible dimensions for cross product (must be 2 or 3, got {la} and {lb})"
        )
    a0 = view_getitem(builder, lhs, (Ellipsis, 0))
    a1 = view_getitem(builder, lhs, (Ellipsis, 1))
    b0 = view_getitem(builder, rhs, (Ellipsis, 0))
    b1 = view_getitem(builder, rhs, (Ellipsis, 1))
    cz = emit_binary(
        builder,
        ScalarOp.SUB,
        emit_binary(builder, ScalarOp.MUL, a0, b1, numeric_only=True),
        emit_binary(builder, ScalarOp.MUL, a1, b0, numeric_only=True),
        numeric_only=True,
    )
    if la == 2 and lb == 2:
        return cz
    if la == 3 and lb == 3:
        a2 = view_getitem(builder, lhs, (Ellipsis, 2))
        b2 = view_getitem(builder, rhs, (Ellipsis, 2))
        cx = emit_binary(
            builder,
            ScalarOp.SUB,
            emit_binary(builder, ScalarOp.MUL, a1, b2, numeric_only=True),
            emit_binary(builder, ScalarOp.MUL, a2, b1, numeric_only=True),
            numeric_only=True,
        )
        cy = emit_binary(
            builder,
            ScalarOp.SUB,
            emit_binary(builder, ScalarOp.MUL, a2, b0, numeric_only=True),
            emit_binary(builder, ScalarOp.MUL, a0, b2, numeric_only=True),
            numeric_only=True,
        )
    elif la == 2 and lb == 3:
        b2 = view_getitem(builder, rhs, (Ellipsis, 2))
        cx = emit_binary(builder, ScalarOp.MUL, a1, b2, numeric_only=True)
        cy = emit_unary(
            builder,
            ScalarOp.NEG,
            emit_binary(builder, ScalarOp.MUL, a0, b2, numeric_only=True),
            numeric_only=True,
        )
    else:
        a2 = view_getitem(builder, lhs, (Ellipsis, 2))
        cx = emit_unary(
            builder,
            ScalarOp.NEG,
            emit_binary(builder, ScalarOp.MUL, a2, b1, numeric_only=True),
            numeric_only=True,
        )
        cy = emit_binary(builder, ScalarOp.MUL, a2, b0, numeric_only=True)
    out_shape = builder.dims.broadcast_shapes(
        builder.dims.broadcast_shapes(cx.hybrid_shape, cy.hybrid_shape), cz.hybrid_shape
    )
    cx = builder.broadcast_to(cx, out_shape)
    cy = builder.broadcast_to(cy, out_shape)
    cz = builder.broadcast_to(cz, out_shape)
    res = view_stack(builder, [cx, cy, cz], axis=-1)
    norm_c = normalize_axis_tuple(axisc, res.ndim)[0]
    if norm_c != res.ndim - 1:
        res = view_moveaxis(builder, res, -1, norm_c)
    return res


def linalg_outer(builder: GraphBuilder, a: Any, b: Any, out: Any = None) -> TracedArray:
    if out is not None:
        raise PDGCUnsupportedOpError("In-place 'out=' is not supported for np.outer")
    lhs, rhs = builder.lift2(a, b)
    a_flat = view_reshape(builder, lhs, (-1,))
    b_flat = view_reshape(builder, rhs, (-1,))
    return emit_binary(
        builder,
        ScalarOp.MUL,
        view_expand_dims(builder, a_flat, 1),
        view_expand_dims(builder, b_flat, 0),
        numeric_only=True,
    )


def linalg_dot_general(
    builder: GraphBuilder,
    lhs: TracedArray,
    rhs: TracedArray,
    matmul_fn: Any,
) -> TracedArray:
    sa = builder.dims.resolve_shape(lhs.hybrid_shape)
    sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    k = _require_static(
        builder, builder.dims.unify(sa.dims[-1], sb.dims[-2]), "dot contracting dim"
    )
    sa = builder.dims.resolve_shape(lhs.hybrid_shape)
    sb = builder.dims.resolve_shape(rhs.hybrid_shape)
    b_prefix = tuple(
        _require_static(builder, d, "dot rhs prefix") for d in sb.dims[:-2]
    )
    b_last = _require_static(builder, sb.dims[-1], "dot rhs last dim")
    rhs_perm = (sb.ndim - 2,) + tuple(range(sb.ndim - 2)) + (sb.ndim - 1,)
    rhs_moved = view_transpose(builder, rhs, rhs_perm)
    rhs_2d = view_reshape(builder, rhs_moved, (k, prod(b_prefix) * b_last))
    out_2d = matmul_fn(builder, lhs, rhs_2d)
    final_dims = sa.dims[:-1] + b_prefix + (b_last,)
    return view_reshape(builder, out_2d, final_dims)


__all__ = [
    "linalg_norm",
    "linalg_trace",
    "linalg_cross",
    "linalg_outer",
    "linalg_dot_general",
]
