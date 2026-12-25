from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np

from ...compiler.ir.tensor_ir import (
    BatchPermutePayload,
    ConcatInnerPayload,
    ReshapeInnerPayload,
    SliceInnerPayload,
    TensorOp,
)
from ...config import RuntimeConfig
from ...exceptions import (
    PDGCShapeError,
    PDGCTypeError,
    PDGCUnsupportedOpError,
)
from ...typing.shapes import SymDim, normalize_axis_tuple

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def view_reshape(builder: GraphBuilder, arr: TracedArray, newshape: Any) -> TracedArray:
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if isinstance(newshape, (bool, np.bool_)):
        raise PDGCTypeError(f"Invalid reshape shape: {newshape!r}")
    if isinstance(newshape, SymDim):
        raw: tuple[Any, ...] = (newshape,)
    elif isinstance(newshape, (int, np.integer)):
        raw = (int(newshape),)
    else:
        raw = tuple(newshape)
    parsed: list[int | SymDim] = []
    neg_idx = -1
    for i, d in enumerate(raw):
        if isinstance(d, SymDim):
            parsed.append(builder.dims.resolve_dim(d))
        elif isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)):
            raise PDGCTypeError(f"Invalid reshape dimension: {d!r}")
        else:
            iv = int(d)
            if iv < -1:
                raise PDGCShapeError(f"Invalid reshape dimension: {iv}")
            if iv == -1:
                if neg_idx != -1:
                    raise ValueError("can only specify one unknown dimension")
                neg_idx = i
            parsed.append(iv)
    in_syms = [d for d in shape.dims if isinstance(d, SymDim)]
    in_static = prod(d for d in shape.dims if isinstance(d, int))
    out_syms = [d for d in parsed if isinstance(d, SymDim)]
    out_static_prod = prod(d for d in parsed if isinstance(d, int) and d != -1)
    final_dims: list[int | SymDim] | None = None
    if not in_syms:
        resolved_parsed = [
            (
                builder.dims.demote(d, "reshape of static tensor")
                if isinstance(d, SymDim)
                else d
            )
            for d in parsed
        ]
        known_prod = prod(d for d in resolved_parsed if d != -1)
        if neg_idx != -1:
            if known_prod == 0 or in_static % known_prod != 0:
                raise PDGCShapeError(
                    f"Cannot reshape size {in_static} into {tuple(raw)}"
                )
            resolved_parsed[neg_idx] = in_static // known_prod
        elif known_prod != in_static:
            raise PDGCShapeError(f"Cannot reshape size {in_static} into {tuple(raw)}")
        final_dims = list(resolved_parsed)
    else:
        if neg_idx == -1:
            if out_syms == in_syms and out_static_prod == in_static:
                final_dims = list(parsed)
        else:
            if out_syms == in_syms:
                if out_static_prod > 0 and in_static % out_static_prod == 0:
                    cand = list(parsed)
                    cand[neg_idx] = in_static // out_static_prod
                    final_dims = cand
            elif len(in_syms) == len(out_syms) + 1 and out_static_prod == in_static:
                missing_idx = 0
                while (
                    missing_idx < len(out_syms)
                    and out_syms[missing_idx] == in_syms[missing_idx]
                ):
                    missing_idx += 1
                cand = list(parsed)
                cand[neg_idx] = in_syms[missing_idx]
                if [d for d in cand if isinstance(d, SymDim)] == in_syms:
                    final_dims = cand
        if final_dims is None:
            for s in in_syms:
                builder.dims.demote(s, f"reshape to {tuple(raw)}")
            return view_reshape(builder, arr, newshape)
    out_shape = builder.dims.make_hybrid_shape(final_dims)
    if out_shape == shape:
        return arr
    nid = builder.emit(
        TensorOp.RESHAPE_INNER,
        (arr.node_id,),
        out_shape,
        arr.dtype,
        ReshapeInnerPayload(),
    )
    return builder.wrap(nid)


def view_squeeze(
    builder: GraphBuilder, arr: TracedArray, axis: Any = None
) -> TracedArray:
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    if axis is None:
        kept: list[int | SymDim] = [d for d in shape.dims if d != 1]
    else:
        axes = set(normalize_axis_tuple(axis, shape.ndim))
        kept = []
        for i, d in enumerate(shape.dims):
            if i in axes:
                if isinstance(d, SymDim):
                    if (
                        builder.dims.is_provisional(d)
                        and builder.dims.concrete_length(d) == 1
                    ):
                        builder.dims.demote(d, f"squeeze axis {i}")
                    else:
                        raise PDGCShapeError(
                            f"Cannot squeeze dynamic axis {i} ({d.name})"
                        )
                elif d != 1:
                    raise ValueError(f"cannot squeeze axis {i} with size {d} != 1")
            else:
                kept.append(d)
    out_shape = builder.dims.make_hybrid_shape(kept)
    if out_shape == shape:
        return arr
    nid = builder.emit(
        TensorOp.RESHAPE_INNER,
        (arr.node_id,),
        out_shape,
        arr.dtype,
        ReshapeInnerPayload(),
    )
    return builder.wrap(nid)


def view_expand_dims(builder: GraphBuilder, arr: TracedArray, axis: Any) -> TracedArray:
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    extra = 1 if isinstance(axis, (int, np.integer)) else len(axis)
    axes = normalize_axis_tuple(axis, shape.ndim + extra)
    dims = list(shape.dims)
    for ax in sorted(axes):
        dims.insert(ax, 1)
    out_shape = builder.dims.make_hybrid_shape(dims)
    nid = builder.emit(
        TensorOp.RESHAPE_INNER,
        (arr.node_id,),
        out_shape,
        arr.dtype,
        ReshapeInnerPayload(),
    )
    return builder.wrap(nid)


def view_transpose(
    builder: GraphBuilder, arr: TracedArray, axes: Any = None
) -> TracedArray:
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    ndim = shape.ndim
    if axes is None:
        perm = tuple(reversed(range(ndim)))
    else:
        perm = normalize_axis_tuple(axes, ndim, allow_duplicate=False)
        if len(perm) != ndim:
            raise ValueError("axes don't match array")
    if perm == tuple(range(ndim)):
        return arr
    raw_out_dims = tuple(shape.dims[p] for p in perm)
    out_shape = builder.dims.make_hybrid_shape(raw_out_dims)
    shape = builder.dims.resolve_shape(arr.hybrid_shape)
    batch_ndim = shape.batch_ndim
    if perm[:batch_ndim] == tuple(range(batch_ndim)):
        inner_perm = tuple(p - batch_ndim for p in perm[batch_ndim:])
        inner_shape = shape.inner_shape
        inner_size = prod(inner_shape)
        non_one_inner = [p for p in inner_perm if inner_shape[p] != 1]
        if inner_size == 0 or non_one_inner == sorted(non_one_inner):
            nid = builder.emit(
                TensorOp.RESHAPE_INNER,
                (arr.node_id,),
                out_shape,
                arr.dtype,
                ReshapeInnerPayload(),
            )
            return builder.wrap(nid)
        if inner_size > int(RuntimeConfig.get("inner_unroll_budget")) and builder.allow_level1_ops:
            nid = builder.emit(
                TensorOp.BATCH_PERMUTE,
                (arr.node_id,),
                out_shape,
                arr.dtype,
                BatchPermutePayload(perm=perm),
            )
            return builder.wrap(nid)
        grid = np.arange(inner_size, dtype=np.int64).reshape(inner_shape)
        transposed = grid.transpose(inner_perm)
        out_inner = tuple(int(s) for s in transposed.shape)
        index_map = tuple(int(i) for i in transposed.reshape(-1))
        nid = builder.emit(
            TensorOp.SLICE_INNER,
            (arr.node_id,),
            out_shape,
            arr.dtype,
            SliceInnerPayload(index_map=index_map, out_inner=out_inner),
        )
        return builder.wrap(nid)
    if not builder.allow_level1_ops:
        in_sym_axes = [i for i, d in enumerate(shape.dims) if isinstance(d, SymDim)]
        out_sym_order = [p for p in perm if p in in_sym_axes]
        if out_sym_order != in_sym_axes:
            raise PDGCUnsupportedOpError("Batch transpose is not allowed inside cond")
    if set(perm[:batch_ndim]) == set(range(batch_ndim)):
        batch_perm = perm[:batch_ndim]
        mid_dims = tuple(shape.dims[p] for p in batch_perm) + shape.inner_shape
        mid_shape = builder.dims.make_hybrid_shape(mid_dims)
        if not builder.allow_level1_ops:
            raise PDGCUnsupportedOpError("Batch permutation is not allowed inside cond")
        nid = builder.emit(
            TensorOp.BATCH_PERMUTE,
            (arr.node_id,),
            mid_shape,
            arr.dtype,
            BatchPermutePayload(perm=batch_perm),
        )
        cur = builder.wrap(nid)
        inner_perm = tuple(p - batch_ndim for p in perm[batch_ndim:])
        if inner_perm == tuple(range(len(inner_perm))):
            return cur
        follow_perm = tuple(range(batch_ndim)) + tuple(
            batch_ndim + p for p in inner_perm
        )
        return view_transpose(builder, cur, follow_perm)
    non_one_in = [i for i, d in enumerate(shape.dims) if d != 1]
    non_one_out = [p for p in perm if shape.dims[p] != 1]
    squeezed = view_squeeze(builder, arr)
    pos_map = {orig_ax: idx for idx, orig_ax in enumerate(non_one_in)}
    squeezed_perm = tuple(pos_map[p] for p in non_one_out)
    transposed_sq = view_transpose(builder, squeezed, squeezed_perm)
    return view_reshape(builder, transposed_sq, out_shape.dims)


def view_swapaxes(
    builder: GraphBuilder, arr: TracedArray, axis1: int, axis2: int
) -> TracedArray:
    ax1 = normalize_axis_tuple(axis1, arr.ndim)[0]
    ax2 = normalize_axis_tuple(axis2, arr.ndim)[0]
    if ax1 == ax2:
        return arr
    perm = list(range(arr.ndim))
    perm[ax1], perm[ax2] = perm[ax2], perm[ax1]
    return view_transpose(builder, arr, tuple(perm))


def view_moveaxis(
    builder: GraphBuilder, arr: TracedArray, source: Any, destination: Any
) -> TracedArray:
    src = normalize_axis_tuple(source, arr.ndim)
    dst = normalize_axis_tuple(destination, arr.ndim)
    if len(src) != len(dst):
        raise ValueError(
            "source and destination arguments must have the same number of elements"
        )
    order = [i for i in range(arr.ndim) if i not in src]
    for d, s in sorted(zip(dst, src)):
        order.insert(d, s)
    return view_transpose(builder, arr, tuple(order))


def view_concat(
    builder: GraphBuilder, arrays: Sequence[Any], axis: int = 0, *, stack: bool = False
) -> TracedArray:
    if len(arrays) == 0:
        raise ValueError("need at least one array to concatenate")
    lifted = builder.lift_many(*arrays)
    shapes = [builder.dims.resolve_shape(a.hybrid_shape) for a in lifted]
    ndim0 = shapes[0].ndim
    for s in shapes[1:]:
        if s.ndim != ndim0:
            raise PDGCShapeError(
                "All input arrays must have the same number of dimensions"
            )
    if stack:
        norm_axis = normalize_axis_tuple(axis, ndim0 + 1)[0]
        unified: list[int | SymDim] = []
        for ax in range(ndim0):
            dim = shapes[0].dims[ax]
            for s in shapes[1:]:
                dim = builder.dims.unify(dim, s.dims[ax])
            unified.append(dim)
        out_dims_list = list(unified)
        out_dims_list.insert(norm_axis, len(lifted))
        out_shape = builder.dims.make_hybrid_shape(out_dims_list)
        if len(lifted) == 1:
            return view_reshape(builder, lifted[0], out_shape.dims)
        if norm_axis < out_shape.batch_ndim:
            for d in out_shape.dims[norm_axis : out_shape.batch_ndim]:
                if isinstance(d, SymDim):
                    builder.dims.demote(d, "stack before dynamic axis")
            out_shape = builder.dims.make_hybrid_shape(out_dims_list)
        nid = builder.emit(
            TensorOp.CONCAT_INNER,
            tuple(a.node_id for a in lifted),
            out_shape,
            lifted[0].dtype,
            ConcatInnerPayload(axis=norm_axis, stack=True),
        )
        return builder.wrap(nid)
    if ndim0 == 0:
        raise ValueError("zero-dimensional arrays cannot be concatenated")
    norm_axis = normalize_axis_tuple(axis, ndim0)[0]
    out_dims_list = []
    for ax in range(ndim0):
        if ax == norm_axis:
            total = 0
            for s in shapes:
                d = builder.dims.resolve_dim(s.dims[ax])
                if isinstance(d, SymDim):
                    d = builder.dims.demote(d, "concatenate along dynamic axis")
                total += d
            out_dims_list.append(total)
        else:
            dim = shapes[0].dims[ax]
            for s in shapes[1:]:
                dim = builder.dims.unify(dim, s.dims[ax])
            out_dims_list.append(dim)
    out_shape = builder.dims.make_hybrid_shape(out_dims_list)
    if len(lifted) == 1:
        return lifted[0]
    if norm_axis < out_shape.batch_ndim:
        for d in out_shape.dims[norm_axis : out_shape.batch_ndim]:
            if isinstance(d, SymDim):
                builder.dims.demote(d, "concatenate before dynamic axis")
        out_shape = builder.dims.make_hybrid_shape(out_dims_list)
    nid = builder.emit(
        TensorOp.CONCAT_INNER,
        tuple(a.node_id for a in lifted),
        out_shape,
        lifted[0].dtype,
        ConcatInnerPayload(axis=norm_axis, stack=False),
    )
    return builder.wrap(nid)


def view_stack(
    builder: GraphBuilder, arrays: Sequence[Any], axis: int = 0
) -> TracedArray:
    return view_concat(builder, arrays, axis=axis, stack=True)


def view_atleast_1d(builder: GraphBuilder, *arys: Any) -> Any:
    res: list[TracedArray] = []
    for a in arys:
        t = builder.lift(a)
        res.append(view_reshape(builder, t, (1,)) if t.ndim == 0 else t)
    return res[0] if len(res) == 1 else res


def view_atleast_2d(builder: GraphBuilder, *arys: Any) -> Any:
    res: list[TracedArray] = []
    for a in arys:
        t = builder.lift(a)
        if t.ndim == 0:
            res.append(view_reshape(builder, t, (1, 1)))
        elif t.ndim == 1:
            res.append(view_expand_dims(builder, t, 0))
        else:
            res.append(t)
    return res[0] if len(res) == 1 else res


def view_hstack(builder: GraphBuilder, tup: Sequence[Any]) -> TracedArray:
    arrs = [view_atleast_1d(builder, a) for a in tup]
    if arrs[0].ndim == 1:
        return view_concat(builder, arrs, axis=0)
    return view_concat(builder, arrs, axis=1)


def view_vstack(builder: GraphBuilder, tup: Sequence[Any]) -> TracedArray:
    arrs = [view_atleast_2d(builder, a) for a in tup]
    return view_concat(builder, arrs, axis=0)


def view_column_stack(builder: GraphBuilder, tup: Sequence[Any]) -> TracedArray:
    arrs: list[TracedArray] = []
    for a in tup:
        t = builder.lift(a)
        if t.ndim == 0:
            arrs.append(view_reshape(builder, t, (1, 1)))
        elif t.ndim == 1:
            arrs.append(view_expand_dims(builder, t, 1))
        else:
            arrs.append(t)
    return view_concat(builder, arrs, axis=1)


__all__ = [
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
]
