from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np

from ...compiler.ir.tensor_ir import (
    AffineSlicePayload,
    DimSizePayload,
    ReshapeInnerPayload,
    ScalarOp,
    SliceInnerPayload,
    TensorOp,
)
from ...config import RuntimeConfig
from ...exceptions import PDGCShapeError, PDGCUnsupportedOpError
from ...typing.dtypes import is_bool_dtype
from ...typing.shapes import HybridShape, SymDim
from .elementwise import emit_binary
from .reductions import logsumexp, reduce_max, reduce_mean, reduce_min, reduce_sum
from .scatter import (
    _emit_scatter,
    _match_window,
    emit_add_at,
    emit_gather,
    scatter_add,
    scatter_add_2d,
)
from .views import (
    view_atleast_1d,
    view_atleast_2d,
    view_column_stack,
    view_concat,
    view_expand_dims,
    view_hstack,
    view_moveaxis,
    view_reshape,
    view_squeeze,
    view_stack,
    view_swapaxes,
    view_transpose,
    view_vstack,
)

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _is_fancy_index(builder: GraphBuilder, item: Any) -> bool:
    return builder.is_traced(item) or isinstance(item, (np.ndarray, list))


def view_getitem(builder: GraphBuilder, arr: TracedArray, key: Any) -> TracedArray:
    arr = builder.capture(arr)
    raw_keys: tuple[Any, ...] = key if isinstance(key, tuple) else (key,)
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    ndim = shape.ndim
    n_ellipsis = sum(1 for k in raw_keys if k is Ellipsis)
    if n_ellipsis > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    n_axis_keys = sum(1 for k in raw_keys if k is not None and k is not Ellipsis)
    if n_axis_keys > ndim:
        raise IndexError(
            f"too many indices for array: ndim={ndim}, indexed={n_axis_keys}"
        )
    expanded: list[Any] = []
    for k in raw_keys:
        if k is Ellipsis:
            expanded.extend([slice(None)] * (ndim - n_axis_keys))
        else:
            expanded.append(k)
    if n_ellipsis == 0:
        expanded.extend([slice(None)] * (ndim - n_axis_keys))
    for k in expanded:
        if isinstance(k, (bool, np.bool_)):
            raise PDGCUnsupportedOpError("Boolean indexing is not supported; use np.where")
        if builder.is_traced(k) and is_bool_dtype(k.dtype):
            raise PDGCUnsupportedOpError("Boolean mask indexing is not supported; use np.where")
        if isinstance(k, np.ndarray) and is_bool_dtype(k.dtype):
            raise PDGCUnsupportedOpError("Boolean mask indexing is not supported; use np.where")
    axis_positions = [i for i, k in enumerate(expanded) if k is not None]
    fancy_positions = [i for i in axis_positions if _is_fancy_index(builder, expanded[i])]
    if fancy_positions:
        if len(fancy_positions) > 1 or fancy_positions[0] != axis_positions[0]:
            raise PDGCUnsupportedOpError(
                "Only single-axis fancy indexing on axis 0 is supported"
            )
        pos0 = fancy_positions[0]
        leading_nones = tuple(None for _ in expanded[:pos0])
        idx_key = expanded[pos0]
        rest = tuple(expanded[pos0 + 1 :])
        gathered = emit_gather(builder, arr, idx_key)
        idx_ndim = gathered.ndim - (ndim - 1)
        if not leading_nones and all(k == slice(None) for k in rest):
            return gathered
        follow_key = leading_nones + (slice(None),) * idx_ndim + rest
        return view_getitem(builder, gathered, follow_key)
    cur = arr
    shape = builder.dims.resolve_shape(cur.hybrid_shape)
    batch_ndim = shape.batch_ndim
    if batch_ndim > 0:
        pos0 = axis_positions[0]
        k0 = expanded[pos0]
        d0 = shape.dims[0]
        if (
            isinstance(d0, SymDim)
            and isinstance(k0, (int, np.integer))
            and not isinstance(k0, (bool, np.bool_))
        ):
            idx_int = int(k0)
            if builder.dims.is_locked(d0):
                if not builder.allow_level1_ops:
                    raise PDGCUnsupportedOpError(
                        "Indexing locked dynamic axis is not allowed inside cond"
                    )
                if idx_int >= 0:
                    idx_node: Any = builder.const(idx_int, dtype=np.dtype(np.int32))
                else:
                    dim_n = builder.emit(
                        TensorOp.DIM_SIZE,
                        (),
                        HybridShape(()),
                        np.dtype(np.int32),
                        DimSizePayload(sym=d0),
                    )
                    idx_node = emit_binary(
                        builder,
                        ScalarOp.ADD,
                        builder.wrap(dim_n),
                        builder.const(idx_int, dtype=np.dtype(np.int32)),
                        numeric_only=True,
                    )
                gathered = emit_gather(builder, cur, idx_node)
                leading_nones = tuple(None for _ in expanded[:pos0])
                rest = tuple(expanded[pos0 + 1 :])
                if not leading_nones and all(k == slice(None) for k in rest):
                    return gathered
                return view_getitem(builder, gathered, leading_nones + rest)
            builder.dims.demote(d0, "static integer indexing")
            shape = builder.dims.resolve_shape(cur.hybrid_shape)
            batch_ndim = shape.batch_ndim
    batch_keys_out: list[int | SymDim] = []
    inner_keys: list[Any] = []
    axis_idx = 0
    for k in expanded:
        if k is None:
            if axis_idx < batch_ndim:
                batch_keys_out.append(1)
            else:
                inner_keys.append(None)
            continue
        if axis_idx < batch_ndim:
            dim = shape.dims[axis_idx]
            if k == slice(None):
                batch_keys_out.append(dim)
            elif isinstance(dim, int) and dim == 1:
                if isinstance(k, (int, np.integer)):
                    iv = int(k)
                    if iv not in (0, -1):
                        raise IndexError(
                            f"index {iv} is out of bounds for axis {axis_idx} with size 1"
                        )
                elif isinstance(k, slice):
                    start, stop, step = k.indices(1)
                    sliced_len = len(range(start, stop, step))
                    if sliced_len != 1:
                        raise PDGCShapeError(
                            f"Slicing leading static-1 dim to {sliced_len} before SymDim is invalid"
                        )
                    batch_keys_out.append(1)
                else:
                    raise PDGCUnsupportedOpError(f"Unsupported index on leading axis: {k!r}")
            else:
                assert isinstance(dim, SymDim)
                builder.dims.demote(dim, f"static slice {k!r} on axis {axis_idx}")
                return view_getitem(builder, cur, key)
            axis_idx += 1
        else:
            inner_keys.append(k)
            axis_idx += 1
    if tuple(batch_keys_out) != shape.batch_dims:
        new_shape = builder.dims.make_hybrid_shape(tuple(batch_keys_out) + shape.inner_shape)
        nid = builder.emit(
            TensorOp.RESHAPE_INNER,
            (cur.node_id,),
            new_shape,
            cur.dtype,
            ReshapeInnerPayload(),
        )
        cur = builder.wrap(nid)
        shape = builder.dims.resolve_shape(cur.hybrid_shape)
    if not inner_keys or all(k == slice(None) for k in inner_keys):
        return cur
    inner_shape = shape.inner_shape
    inner_size = prod(inner_shape)
    if (
        inner_size > int(RuntimeConfig.get("inner_unroll_budget"))
        and builder.allow_level1_ops
        and all(k is None or isinstance(k, (int, np.integer, slice)) for k in inner_keys)
    ):
        in_strides = [1] * len(inner_shape)
        for i in range(len(inner_shape) - 2, -1, -1):
            in_strides[i] = in_strides[i + 1] * inner_shape[i + 1]
        offset = 0
        out_inner_list: list[int] = []
        strides_list: list[int] = []
        ax = 0
        for k in inner_keys:
            if k is None:
                out_inner_list.append(1)
                strides_list.append(0)
            elif isinstance(k, (int, np.integer)):
                dim = inner_shape[ax]
                iv = int(k)
                if iv < 0:
                    iv += dim
                if iv < 0 or iv >= dim:
                    raise IndexError(
                        f"index {int(k)} is out of bounds for axis "
                        f"{shape.batch_ndim + ax} with size {dim}"
                    )
                offset += iv * in_strides[ax]
                ax += 1
            else:
                dim = inner_shape[ax]
                start, stop, step = k.indices(dim)
                length = len(range(start, stop, step))
                out_inner_list.append(length)
                if length > 0:
                    offset += start * in_strides[ax]
                    strides_list.append(step * in_strides[ax])
                else:
                    strides_list.append(0)
                ax += 1
        out_inner = tuple(out_inner_list)
        out_strides = (0,) * len(out_inner) if 0 in out_inner else tuple(strides_list)
        if 0 in out_inner:
            offset = 0
        out_shape = builder.dims.make_hybrid_shape(shape.batch_dims + out_inner)
        if prod(out_inner) == inner_size and offset == 0:
            rm_strides = [1] * len(out_inner)
            for i in range(len(out_inner) - 2, -1, -1):
                rm_strides[i] = rm_strides[i + 1] * out_inner[i + 1]
            if all(d == 1 or s == rs for d, s, rs in zip(out_inner, out_strides, rm_strides)):
                if out_shape == shape:
                    return cur
                nid = builder.emit(
                    TensorOp.RESHAPE_INNER,
                    (cur.node_id,),
                    out_shape,
                    cur.dtype,
                    ReshapeInnerPayload(),
                )
                return builder.wrap(nid)
        nid = builder.emit(
            TensorOp.AFFINE_SLICE,
            (cur.node_id,),
            out_shape,
            cur.dtype,
            AffineSlicePayload(offset=offset, out_inner=out_inner, strides=out_strides),
        )
        return builder.wrap(nid)
    grid = (
        np.empty(inner_shape, dtype=np.int64)
        if inner_size == 0
        else np.arange(inner_size, dtype=np.int64).reshape(inner_shape)
    )
    sliced = grid[tuple(inner_keys)]
    out_inner = tuple(int(s) for s in sliced.shape)
    index_map = tuple(int(i) for i in sliced.reshape(-1))
    out_shape = builder.dims.make_hybrid_shape(shape.batch_dims + out_inner)
    if index_map == tuple(range(inner_size)):
        if out_shape == shape:
            return cur
        nid = builder.emit(
            TensorOp.RESHAPE_INNER,
            (cur.node_id,),
            out_shape,
            cur.dtype,
            ReshapeInnerPayload(),
        )
        return builder.wrap(nid)
    nid = builder.emit(
        TensorOp.SLICE_INNER,
        (cur.node_id,),
        out_shape,
        cur.dtype,
        SliceInnerPayload(index_map=index_map, out_inner=out_inner),
    )
    return builder.wrap(nid)


__all__ = [
    "_match_window",
    "emit_gather",
    "_emit_scatter",
    "emit_add_at",
    "scatter_add",
    "scatter_add_2d",
    "view_getitem",
    "view_reshape",
    "view_squeeze",
    "view_expand_dims",
    "view_transpose",
    "view_swapaxes",
    "view_moveaxis",
    "view_concat",
    "view_stack",
    "view_atleast_1d",
    "view_atleast_2d",
    "view_hstack",
    "view_vstack",
    "view_column_stack",
    "reduce_sum",
    "reduce_max",
    "reduce_min",
    "reduce_mean",
    "logsumexp",
]
