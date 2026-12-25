from __future__ import annotations

from typing import Any

import numpy as np

from ...exceptions import VectroCompileError, VectroShapeError
from ...typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype
from ...typing.shapes import HybridShape, SymDim
from ..ir.kernel_ir import ReduceOpKind
from ..ir.tensor_ir import ConstPayload, TensorNode


def compute_dim_map(
    src_shape: HybridShape,
    consumer_shape: HybridShape,
    loop_dims: tuple[SymDim, ...],
    *,
    broadcast: bool = False,
) -> tuple[int | None, ...]:
    if src_shape.is_static:
        return ()
    consumer_axis_loop: list[int | None] = []
    cursor = 0
    for d in consumer_shape.batch_dims:
        if isinstance(d, SymDim):
            if cursor >= len(loop_dims) or loop_dims[cursor] != d:
                raise VectroShapeError(
                    f"Loop domain {loop_dims} incompatible with shape {consumer_shape.dims}"
                )
            consumer_axis_loop.append(cursor)
            cursor += 1
        else:
            consumer_axis_loop.append(None)
    if broadcast:
        pad = consumer_shape.ndim - src_shape.ndim
        if pad < 0:
            raise VectroShapeError(
                f"Source shape {src_shape.dims} has higher rank than {consumer_shape.dims}"
            )
    else:
        pad = consumer_shape.batch_ndim - src_shape.batch_ndim
        if pad < 0:
            raise VectroShapeError(
                f"Source batch rank {src_shape.batch_dims} exceeds {consumer_shape.batch_dims}"
            )
    out: list[int | None] = []
    for i in range(src_shape.batch_ndim):
        sd = src_shape.dims[i]
        if sd == 1:
            out.append(None)
        else:
            tgt_ax = pad + i
            if tgt_ax >= len(consumer_axis_loop) or consumer_axis_loop[tgt_ax] is None:
                raise VectroShapeError(
                    f"Cannot map dynamic axis {i} of {src_shape.dims} into {consumer_shape.dims}"
                )
            out.append(consumer_axis_loop[tgt_ax])
    return tuple(out)


def reduce_out_dim_map(
    src_shape: HybridShape,
    out_shape: HybridShape,
    axes: tuple[int, ...],
    keepdims: bool,
) -> tuple[int | None, ...]:
    axis_to_loop: list[int | None] = []
    cursor = 0
    for d in src_shape.batch_dims:
        if isinstance(d, SymDim):
            axis_to_loop.append(cursor)
            cursor += 1
        else:
            axis_to_loop.append(None)
    reduced = set(axes)
    full_map: list[int | None] = []
    for ax in range(src_shape.batch_ndim):
        if ax in reduced:
            if keepdims:
                full_map.append(None)
        else:
            full_map.append(axis_to_loop[ax])
    return tuple(full_map[: out_shape.batch_ndim])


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


def const_inner_scalars(node: TensorNode) -> list[Any]:
    assert isinstance(node.payload, ConstPayload)
    count = node.shape.inner_size
    if node.payload.fill is not None:
        return [node.payload.fill] * count
    if node.payload.value is None:
        raise VectroCompileError(f"CONST node {node.id} has neither value nor fill")
    arr = np.asarray(node.payload.value, dtype=node.dtype)
    if arr.size == 1:
        return [arr.reshape(-1)[0].item()] * count
    if arr.size == count:
        return [v.item() for v in arr.reshape(-1)]
    bcast = np.broadcast_to(arr, node.shape.inner_shape)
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
