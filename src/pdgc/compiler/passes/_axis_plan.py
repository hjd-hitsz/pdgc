from __future__ import annotations

from collections.abc import Sequence
from math import prod

import numpy as np

from ...config import RuntimeConfig
from ...typing.shapes import HybridShape, SymDim
from ..ir.tensor_ir import (
    ConcatInnerPayload,
    ConstPayload,
    ReducePayload,
    TensorNode,
    TensorOp,
)


def batch_sym_dims(shape: HybridShape) -> tuple[SymDim, ...]:
    return tuple(d for d in shape.batch_dims if isinstance(d, SymDim))


def const_varying_tail(node: TensorNode) -> int:
    assert isinstance(node.payload, ConstPayload)
    if node.payload.fill is not None or node.payload.value is None:
        return 0
    arr = np.asarray(node.payload.value)
    if arr.size <= 1:
        return 0
    inner = node.shape.inner_shape
    if not inner:
        return 0
    pad = len(inner) - arr.ndim
    aligned = (1,) * max(0, pad) + arr.shape[max(0, -pad) :]
    for idx, dim in enumerate(aligned):
        if dim > 1:
            return len(inner) - idx
    return 0


def split_shape_axes(
    shape: HybridShape,
    min_coupled_tail: int = 0,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    budget = int(RuntimeConfig.get("inner_unroll_budget"))
    inner = shape.inner_shape
    rank = len(inner)
    if shape.inner_size <= budget or min_coupled_tail >= rank:
        return (), inner
    tail_cap = min(8, budget)
    split = rank - min_coupled_tail
    tail_prod = prod(inner[split:])
    while split > 1 and tail_prod * inner[split - 1] <= tail_cap:
        split -= 1
        tail_prod *= inner[split]
    return inner[:split], inner[split:]


def plan_reduce_axes(
    src_shape: HybridShape,
    out_shape: HybridShape,
    axes: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
    budget = int(RuntimeConfig.get("inner_unroll_budget"))
    inner = src_shape.inner_shape
    rank = len(inner)
    if src_shape.inner_size > budget or (
        src_shape.inner_size == 0 and out_shape.inner_size > budget and rank > 0
    ):
        tail_cap = min(8, budget)
        split = rank
        tail_prod = 1
        while split > 1 and tail_prod * inner[split - 1] <= tail_cap:
            split -= 1
            tail_prod *= inner[split]
        static_loops = inner[:split]
        src_unroll = inner[split:]
    else:
        static_loops = ()
        src_unroll = inner
    split_axis = src_shape.batch_ndim + len(static_loops)
    reduces_loop = any(ax < split_axis for ax in axes)
    return static_loops, src_unroll, reduces_loop


def is_split_inner_reduce(node: TensorNode, nodes: Sequence[TensorNode]) -> bool:
    if node.op not in (
        TensorOp.INNER_REDUCE_SUM,
        TensorOp.INNER_REDUCE_MAX,
        TensorOp.INNER_REDUCE_MIN,
        TensorOp.INNER_LOGSUMEXP,
    ):
        return False
    assert isinstance(node.payload, ReducePayload)
    _, _, reduces_loop = plan_reduce_axes(
        nodes[node.args[0]].shape, node.shape, node.payload.axes
    )
    return reduces_loop


def plan_node_loop_dims(
    node: TensorNode,
    nodes: Sequence[TensorNode],
) -> tuple[SymDim | int, ...]:
    op = node.op
    if op == TensorOp.SCAN_OUT:
        return ()
    if op in (
        TensorOp.MATMUL,
        TensorOp.CHOLESKY,
        TensorOp.TRSM,
        TensorOp.LU_SOLVE,
        TensorOp.BATCH_PERMUTE,
        TensorOp.COND_OUT,
        TensorOp.OPAQUE_CALL,
        TensorOp.SLICE_INNER,
        TensorOp.GATHER,
        TensorOp.GATHER_WINDOW,
    ):
        return batch_sym_dims(node.shape)
    if op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
        return batch_sym_dims(nodes[node.args[2]].shape)
    if op == TensorOp.SCATTER_ADD_2D:
        return batch_sym_dims(nodes[node.args[3]].shape)
    if op == TensorOp.AFFINE_SCATTER_ADD:
        val_shape = nodes[node.args[0]].shape
        static_loops, _ = split_shape_axes(val_shape)
        return (*batch_sym_dims(val_shape), *static_loops)
    if op in (
        TensorOp.BATCH_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MIN,
    ):
        src_shape = nodes[node.args[0]].shape
        static_loops, _ = split_shape_axes(src_shape)
        return (*batch_sym_dims(src_shape), *static_loops)
    if op in (
        TensorOp.INNER_REDUCE_SUM,
        TensorOp.INNER_REDUCE_MAX,
        TensorOp.INNER_REDUCE_MIN,
        TensorOp.INNER_LOGSUMEXP,
    ):
        assert isinstance(node.payload, ReducePayload)
        src_shape = nodes[node.args[0]].shape
        static_loops, _, _ = plan_reduce_axes(src_shape, node.shape, node.payload.axes)
        return (*batch_sym_dims(src_shape), *static_loops)
    if op == TensorOp.CONCAT_INNER:
        assert isinstance(node.payload, ConcatInnerPayload)
        in_ax = node.payload.axis - node.shape.batch_ndim
        min_tail = len(node.shape.inner_shape) - in_ax
        static_loops, _ = split_shape_axes(node.shape, min_tail)
        return (*batch_sym_dims(node.shape), *static_loops)
    if op == TensorOp.CONST:
        static_loops, _ = split_shape_axes(node.shape, const_varying_tail(node))
        return (*batch_sym_dims(node.shape), *static_loops)
    static_loops, _ = split_shape_axes(node.shape)
    return (*batch_sym_dims(node.shape), *static_loops)


def unroll_shape_for_loop(
    shape: HybridShape,
    loop_dims: Sequence[SymDim | int],
) -> tuple[int, ...]:
    n_static = sum(1 for d in loop_dims if isinstance(d, int))
    return shape.inner_shape[n_static:]


__all__ = [
    "batch_sym_dims",
    "const_varying_tail",
    "split_shape_axes",
    "plan_reduce_axes",
    "is_split_inner_reduce",
    "plan_node_loop_dims",
    "unroll_shape_for_loop",
]
