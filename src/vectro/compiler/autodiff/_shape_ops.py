from __future__ import annotations

from math import prod

import numpy as np

from ...exceptions import VectroShapeError
from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape, SymDim
from ..ir.tensor_ir import (
    CondOutPayload,
    ElementwisePayload,
    ReducePayload,
    ScalarOp,
    TensorCondRegion,
    TensorGraph,
    TensorOp,
)
from ._graph_ops import GraphEmitter


def clone_tensor_graph(graph: TensorGraph) -> TensorGraph:
    regions = [
        TensorCondRegion(
            id=region.id,
            pred_id=region.pred_id,
            env_ids=region.env_ids,
            true_graph=clone_tensor_graph(region.true_graph),
            false_graph=clone_tensor_graph(region.false_graph),
            true_outs=region.true_outs,
            false_outs=region.false_outs,
        )
        for region in graph.regions
    ]
    return TensorGraph(nodes=list(graph.nodes), regions=regions)


def compute_active_nodes(
    graph: TensorGraph,
    seed_ids: set[int],
    node_count: int | None = None,
) -> set[int]:
    limit = len(graph.nodes) if node_count is None else node_count
    active: set[int] = set(seed_ids)
    region_by_id = {region.id: region for region in graph.regions}
    for idx in range(limit):
        node = graph.nodes[idx]
        if node.id in active or not is_float_dtype(node.dtype):
            continue
        if node.op == TensorOp.COND_OUT:
            payload = node.payload
            assert isinstance(payload, CondOutPayload)
            region = region_by_id[payload.region_id]
            if any(eid in active for eid in region.env_ids):
                active.add(node.id)
        elif node.op == TensorOp.ELEMENTWISE:
            payload = node.payload
            assert isinstance(payload, ElementwisePayload)
            if payload.scalar_op in (ScalarOp.SIGN, ScalarOp.FLOOR, ScalarOp.CEIL):
                continue
            if payload.scalar_op == ScalarOp.SELECT:
                if node.args[1] in active or node.args[2] in active:
                    active.add(node.id)
            elif any(aid in active for aid in node.args):
                active.add(node.id)
        elif node.op in (TensorOp.GATHER, TensorOp.GATHER_WINDOW):
            if node.args[0] in active:
                active.add(node.id)
        elif node.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
            if node.args[0] in active or node.args[2] in active:
                active.add(node.id)
        elif node.op == TensorOp.SCATTER_ADD_2D:
            if node.args[0] in active or node.args[3] in active:
                active.add(node.id)
        elif any(aid in active for aid in node.args):
            active.add(node.id)
    return active


def transpose_last2(em: GraphEmitter, node_id: int) -> int:
    src = em.node(node_id)
    inner = src.shape.inner_shape
    if len(inner) < 2:
        raise VectroShapeError(
            f"transpose_last2 requires >= 2 inner dims, got {src.shape.dims}"
        )
    grid = np.arange(prod(inner), dtype=np.int64).reshape(inner)
    transposed = np.swapaxes(grid, -1, -2)
    index_map = tuple(int(v) for v in transposed.reshape(-1))
    out_inner = (*inner[:-2], inner[-1], inner[-2])
    return em.slice_inner(node_id, index_map, out_inner)


def reduce_to_shape(em: GraphEmitter, node_id: int, target_shape: HybridShape) -> int:
    cur_id = node_id
    cur_shape = em.node(cur_id).shape
    if cur_shape == target_shape:
        return cur_id
    lead_pad = cur_shape.ndim - target_shape.ndim
    if lead_pad < 0:
        raise VectroShapeError(
            f"Cannot reduce shape {cur_shape.dims} to higher-rank {target_shape.dims}"
        )
    padded_target: tuple[int | SymDim, ...] = (1,) * lead_pad + target_shape.dims
    inner_keep = tuple(
        i
        for i in range(cur_shape.batch_ndim, cur_shape.ndim)
        if i >= lead_pad and padded_target[i] == 1 and cur_shape.dims[i] != 1
    )
    if inner_keep:
        cur_id = em.reduce(TensorOp.INNER_REDUCE_SUM, cur_id, inner_keep, keepdims=True)
        cur_shape = em.node(cur_id).shape
    inner_drop = tuple(
        i for i in range(cur_shape.batch_ndim, cur_shape.ndim) if i < lead_pad
    )
    if inner_drop:
        cur_id = em.reduce(TensorOp.INNER_REDUCE_SUM, cur_id, inner_drop, keepdims=False)
        cur_shape = em.node(cur_id).shape
        lead_pad -= len(inner_drop)
    batch_drop = tuple(i for i in range(cur_shape.batch_ndim) if i < lead_pad)
    if batch_drop:
        cur_id = em.reduce(TensorOp.BATCH_REDUCE_SUM, cur_id, batch_drop, keepdims=False)
        cur_shape = em.node(cur_id).shape
        lead_pad -= len(batch_drop)
    if cur_shape != target_shape:
        batch_keep = tuple(
            i
            for i in range(cur_shape.batch_ndim)
            if target_shape.dims[i] == 1 and cur_shape.dims[i] != 1
        )
        if batch_keep:
            cur_id = em.reduce(TensorOp.BATCH_REDUCE_SUM, cur_id, batch_keep, keepdims=True)
            cur_shape = em.node(cur_id).shape
    if cur_shape != target_shape:
        raise VectroShapeError(
            f"Failed to reduce shape {cur_shape.dims} to target {target_shape.dims}"
        )
    return cur_id


def expand_reduced(
    em: GraphEmitter,
    node_id: int,
    src_shape: HybridShape,
    payload: ReducePayload,
) -> int:
    if payload.keepdims:
        return em.broadcast(node_id, src_shape)
    axis_set = set(payload.axes)
    if all(a >= src_shape.batch_ndim for a in payload.axes):
        keep_dims = tuple(1 if i in axis_set else d for i, d in enumerate(src_shape.dims))
        reshaped = em.reshape_inner(node_id, HybridShape(keep_dims))
        return em.broadcast(reshaped, src_shape)
    b_ndim = src_shape.batch_ndim
    src_batch = src_shape.batch_dims
    kept_indices = [i for i in range(b_ndim) if i not in axis_set]
    last_kept_sym = max(
        (pos for pos, idx in enumerate(kept_indices) if isinstance(src_batch[idx], SymDim)),
        default=-1,
    )
    if last_kept_sym == -1:
        stripped = em.reshape_inner(node_id, HybridShape(src_shape.inner_shape))
        return em.broadcast(stripped, src_shape)
    prefix_kept = kept_indices[: last_kept_sym + 1]
    trailing_ones = kept_indices[last_kept_sym + 1 :]
    cur_id = node_id
    if trailing_ones:
        prefix_dims = tuple(src_batch[i] for i in prefix_kept)
        cur_id = em.reshape_inner(cur_id, HybridShape(prefix_dims + src_shape.inner_shape))
    pre_perm_indices = list(payload.axes) + trailing_ones + prefix_kept
    pre_perm_dims = tuple(src_batch[i] for i in pre_perm_indices) + src_shape.inner_shape
    bcast_id = em.broadcast(cur_id, HybridShape(pre_perm_dims))
    if pre_perm_indices == list(range(b_ndim)):
        return bcast_id
    perm = tuple(pre_perm_indices.index(k) for k in range(b_ndim))
    return em.batch_permute(bcast_id, perm)


__all__ = [
    "clone_tensor_graph",
    "compute_active_nodes",
    "transpose_last2",
    "reduce_to_shape",
    "expand_reduced",
]
