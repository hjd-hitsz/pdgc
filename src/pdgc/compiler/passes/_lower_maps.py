from __future__ import annotations

from math import prod
from typing import Any

import numpy as np

from ...exceptions import PDGCCompileError, PDGCShapeError
from ...typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype
from ...typing.shapes import HybridShape, SymDim
from ..ir.kernel_ir import ReduceOpKind
from ..ir.tensor_ir import ConstPayload, TensorNode


def compute_dim_map(
    src_shape: HybridShape,
    consumer_shape: HybridShape,
    loop_dims: tuple[SymDim | int, ...],
    *,
    broadcast: bool = False,
) -> tuple[int | None, ...]:
    n_static = sum(1 for d in loop_dims if isinstance(d, int))
    if src_shape.is_static and n_static == 0:
        return ()
    consumer_axis_loop: list[int | None] = []
    cursor = 0
    for d in consumer_shape.batch_dims:
        if isinstance(d, SymDim):
            if cursor >= len(loop_dims) or loop_dims[cursor] != d:
                raise PDGCShapeError(
                    f"Loop domain {loop_dims} incompatible with shape {consumer_shape.dims}"
                )
            consumer_axis_loop.append(cursor)
            cursor += 1
        else:
            consumer_axis_loop.append(None)
    if n_static > len(consumer_shape.inner_shape):
        raise PDGCShapeError(
            f"Loop domain {loop_dims} exceeds inner rank of {consumer_shape.dims}"
        )
    for sd in consumer_shape.inner_shape[:n_static]:
        if cursor >= len(loop_dims) or loop_dims[cursor] != sd:
            raise PDGCShapeError(
                f"Loop domain {loop_dims} incompatible with shape {consumer_shape.dims}"
            )
        consumer_axis_loop.append(cursor)
        cursor += 1
    if cursor != len(loop_dims):
        raise PDGCShapeError(
            f"Loop domain {loop_dims} has unused axes for shape {consumer_shape.dims}"
        )
    consumer_loop_end = len(consumer_axis_loop)
    if broadcast:
        pad = consumer_shape.ndim - src_shape.ndim
        if pad < 0:
            raise PDGCShapeError(
                f"Source shape {src_shape.dims} has higher rank than {consumer_shape.dims}"
            )
        src_loop_end = max(0, consumer_loop_end - pad)
        out: list[int | None] = []
        for i in range(src_loop_end):
            sd = src_shape.dims[i]
            if sd == 1:
                out.append(None)
            else:
                tgt_ax = pad + i
                mapped = consumer_axis_loop[tgt_ax]
                if mapped is None or consumer_shape.dims[tgt_ax] != sd:
                    raise PDGCShapeError(
                        f"Cannot map axis {i} of {src_shape.dims} into {consumer_shape.dims}"
                    )
                out.append(mapped)
        for d in src_shape.dims[src_loop_end:]:
            if isinstance(d, SymDim):
                raise PDGCShapeError(
                    f"Dynamic dim {d} of {src_shape.dims} falls into unroll suffix of "
                    f"{consumer_shape.dims}"
                )
        return tuple(out)
    batch_pad = consumer_shape.batch_ndim - src_shape.batch_ndim
    if batch_pad < 0:
        raise PDGCShapeError(
            f"Source batch rank {src_shape.batch_dims} exceeds {consumer_shape.batch_dims}"
        )
    if n_static > len(src_shape.inner_shape):
        raise PDGCShapeError(
            f"Source shape {src_shape.dims} has fewer inner dims than {n_static} static loops"
        )
    out = []
    for i in range(src_shape.batch_ndim):
        sd = src_shape.dims[i]
        if sd == 1:
            out.append(None)
        else:
            tgt_ax = batch_pad + i
            mapped = consumer_axis_loop[tgt_ax]
            if mapped is None or consumer_shape.dims[tgt_ax] != sd:
                raise PDGCShapeError(
                    f"Cannot map dynamic axis {i} of {src_shape.dims} into {consumer_shape.dims}"
                )
            out.append(mapped)
    for j in range(n_static):
        sd = src_shape.inner_shape[j]
        if sd == 1:
            out.append(None)
        else:
            tgt_ax = consumer_shape.batch_ndim + j
            mapped = consumer_axis_loop[tgt_ax]
            if mapped is None or consumer_shape.dims[tgt_ax] != sd:
                raise PDGCShapeError(
                    f"Cannot map static axis {j} of {src_shape.dims} into {consumer_shape.dims}"
                )
            out.append(mapped)
    return tuple(out)


def reduce_out_dim_map(
    src_shape: HybridShape,
    loop_dims: tuple[SymDim | int, ...],
    axes: tuple[int, ...],
    keepdims: bool,
) -> tuple[int | None, ...]:
    n_static = sum(1 for d in loop_dims if isinstance(d, int))
    axis_to_loop: list[int | None] = []
    cursor = 0
    for d in src_shape.batch_dims:
        if isinstance(d, SymDim):
            axis_to_loop.append(cursor)
            cursor += 1
        else:
            axis_to_loop.append(None)
    for sd in src_shape.inner_shape[:n_static]:
        axis_to_loop.append(None if sd == 1 else cursor)
        cursor += 1
    reduced = set(axes)
    out_map: list[int | None] = []
    for ax in range(len(axis_to_loop)):
        if ax in reduced:
            if keepdims:
                out_map.append(None)
        else:
            out_map.append(axis_to_loop[ax])
    return tuple(out_map)


def inner_flat_index(
    coord: tuple[int, ...],
    out_inner: tuple[int, ...],
    arg_inner: tuple[int, ...],
) -> int:
    if not arg_inner:
        return 0
    diff = len(out_inner) - len(arg_inner)
    flat = 0
    for j, dim in enumerate(arg_inner):
        if diff >= 0:
            c = 0 if dim == 1 else coord[diff + j]
        else:
            extra = -diff
            c = 0 if (j < extra or dim == 1) else coord[j - extra]
        flat = flat * dim + c
    return flat


def const_inner_scalars(
    node: TensorNode,
    unroll_shape: tuple[int, ...],
) -> list[Any]:
    assert isinstance(node.payload, ConstPayload)
    count = prod(unroll_shape)
    if node.payload.fill is not None:
        return [node.payload.fill] * count
    if node.payload.value is None:
        raise PDGCCompileError(f"CONST node {node.id} has neither value nor fill")
    arr = np.asarray(node.payload.value, dtype=node.dtype)
    if arr.size == 1:
        return [arr.reshape(-1)[0].item()] * count
    if arr.ndim > len(unroll_shape):
        lead = arr.ndim - len(unroll_shape)
        if any(d != 1 for d in arr.shape[:lead]):
            raise PDGCCompileError(
                f"Non-uniform CONST node {node.id} shape {arr.shape} cannot inline into "
                f"unroll {unroll_shape}"
            )
        arr = arr.reshape(arr.shape[lead:])
    bcast = np.broadcast_to(arr, unroll_shape)
    return [v.item() for v in bcast.reshape(-1)]


def scalar_reduce_identity(kind: ReduceOpKind, dtype: np.dtype) -> Any:
    if kind == ReduceOpKind.SUM:
        return 0.0 if is_float_dtype(dtype) else (False if is_bool_dtype(dtype) else 0)
    if kind == ReduceOpKind.MAX:
        if is_float_dtype(dtype):
            return float("-inf")
        return int(np.iinfo(dtype).min) if is_int_dtype(dtype) else False
    if is_float_dtype(dtype):
        return float("inf")
    return int(np.iinfo(dtype).max) if is_int_dtype(dtype) else True


__all__ = [
    "compute_dim_map",
    "reduce_out_dim_map",
    "inner_flat_index",
    "const_inner_scalars",
    "scalar_reduce_identity",
]
