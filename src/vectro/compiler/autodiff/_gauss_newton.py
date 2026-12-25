from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...exceptions import VectroShapeError, VectroTypeError
from ...typing.shapes import HybridShape, broadcast_hybrid_shapes
from ..ir.tensor_ir import ScalarOp, TensorGraph, TensorOp
from ._graph_ops import GraphEmitter
from ._shape_ops import basis_node, clone_tensor_graph, reduce_to_shape, transpose_last2
from .jvp import run_jvp_sweep
from .vjp import run_vjp_sweep


@dataclass(frozen=True)
class GaussNewtonResult:
    graph: TensorGraph
    residual_id: int
    jacobian_ids: tuple[int, ...]
    grad_ids: tuple[int, ...]
    hessian_block_ids: tuple[tuple[int, ...], ...]


def _apply_gn_weight(
    em: GraphEmitter,
    weight_id: int | None,
    r_shape: HybridShape,
    r_dtype: np.dtype,
    mat_id: int,
) -> int:
    if weight_id is None:
        return mat_id
    w_node = em.require_float_node(weight_id, "gauss_newton weight")
    if w_node.dtype != r_dtype:
        raise VectroTypeError(
            f"gauss_newton weight dtype {w_node.dtype} != residual dtype {r_dtype}"
        )
    r_batch = r_shape.batch_dims
    m = r_shape.inner_size
    mat_node = em.node(mat_id)
    w_dims = w_node.shape.dims

    if (
        w_node.shape.ndim >= 2
        and w_dims[-2:] == (m, m)
        and broadcast_hybrid_shapes(HybridShape(w_dims[:-2]), HybridShape(r_batch)).dims == r_batch
    ):
        return em.matmul(weight_id, mat_id, mat_node.shape)

    if w_node.shape == r_shape:
        w_col = em.reshape_inner(weight_id, HybridShape((*r_batch, m, 1)))
        return em.elem(ScalarOp.MUL, (em.broadcast(w_col, mat_node.shape), mat_id))

    if (
        w_node.shape.ndim >= 1
        and w_dims[-1] == m
        and broadcast_hybrid_shapes(HybridShape(w_dims[:-1]), HybridShape(r_batch)).dims == r_batch
    ):
        w_col = em.reshape_inner(weight_id, HybridShape((*w_dims[:-1], m, 1)))
        return em.elem(ScalarOp.MUL, (em.broadcast(w_col, mat_node.shape), mat_id))

    if broadcast_hybrid_shapes(w_node.shape, HybridShape(r_batch)).dims == r_batch:
        w_11 = em.reshape_inner(weight_id, HybridShape((*w_dims, 1, 1)))
        return em.elem(ScalarOp.MUL, (em.broadcast(w_11, mat_node.shape), mat_id))

    raise VectroShapeError(
        f"Incompatible gauss_newton weight shape {w_dims} for residual shape {r_shape.dims}"
    )


def gauss_newton_graph(
    graph: TensorGraph,
    residual_out_id: int,
    wrt_node_ids: tuple[int, ...],
    weight_id: int | None = None,
) -> GaussNewtonResult:
    cloned = clone_tensor_graph(graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)

    r_node = em.require_float_node(residual_out_id, "gauss_newton residual")
    r_batch = r_node.shape.batch_dims
    m = r_node.shape.inner_size
    wrt_nodes = [em.require_float_node(wid, "gauss_newton wrt") for wid in wrt_node_ids]
    for wrt_node in wrt_nodes:
        if wrt_node.dtype != r_node.dtype:
            raise VectroTypeError(
                f"gauss_newton wrt dtype {wrt_node.dtype} != residual dtype {r_node.dtype}"
            )
        if wrt_node.shape.batch_dims not in ((), r_batch):
            raise VectroShapeError(
                f"gauss_newton wrt batch {wrt_node.shape.batch_dims} incompatible with "
                f"residual batch {r_batch}"
            )

    rev_wrt_indices: list[int] = []
    fwd_wrt_indices: list[int] = []
    for idx, wrt_node in enumerate(wrt_nodes):
        if wrt_node.shape.batch_dims == r_batch and m <= wrt_node.shape.inner_size:
            rev_wrt_indices.append(idx)
        else:
            fwd_wrt_indices.append(idx)

    jac_by_idx: dict[int, int] = {}
    if rev_wrt_indices:
        rev_wrt_set = {wrt_node_ids[i] for i in rev_wrt_indices}
        rows_by_idx: dict[int, list[int]] = {i: [] for i in rev_wrt_indices}
        for row_idx in range(m):
            seed = basis_node(em, r_node.shape, r_node.dtype, row_idx)
            cots = run_vjp_sweep(em, fwd_count, {residual_out_id: seed}, rev_wrt_set)
            for i in rev_wrt_indices:
                wid = wrt_node_ids[i]
                g_id = cots.get(wid)
                if g_id is None:
                    g_id = em.const_fill(0.0, wrt_nodes[i].shape, wrt_nodes[i].dtype)
                flat_shape = HybridShape((*r_batch, wrt_nodes[i].shape.inner_size))
                rows_by_idx[i].append(em.reshape_inner(g_id, flat_shape))
        for i in rev_wrt_indices:
            n_i = wrt_nodes[i].shape.inner_size
            j_shape = HybridShape((*r_batch, m, n_i))
            if m == 0 or n_i == 0:
                jac_by_idx[i] = em.const_fill(0.0, j_shape, r_node.dtype)
            else:
                jac_by_idx[i] = em.concat_inner(
                    tuple(rows_by_idx[i]), axis=len(r_batch), stack=True, out_shape=j_shape
                )

    for i in fwd_wrt_indices:
        wid = wrt_node_ids[i]
        wrt_node = wrt_nodes[i]
        n_i = wrt_node.shape.inner_size
        j_shape = HybridShape((*r_batch, m, n_i))
        if m == 0 or n_i == 0:
            jac_by_idx[i] = em.const_fill(0.0, j_shape, r_node.dtype)
            continue
        cols: list[int] = []
        for col_idx in range(n_i):
            seed = basis_node(em, wrt_node.shape, wrt_node.dtype, col_idx)
            tans = run_jvp_sweep(em, fwd_count, {wid: seed}, output_ids=(residual_out_id,))
            t_out = tans.get(residual_out_id)
            if t_out is None:
                t_out = em.const_fill(0.0, r_node.shape, r_node.dtype)
            cols.append(em.reshape_inner(t_out, HybridShape((*r_batch, m))))
        jac_by_idx[i] = em.concat_inner(
            tuple(cols), axis=len(r_batch) + 1, stack=True, out_shape=j_shape
        )

    jac_ids = [jac_by_idx[i] for i in range(len(wrt_node_ids))]
    jac_t_ids = [transpose_last2(em, jid) for jid in jac_ids]
    r_col = em.reshape_inner(residual_out_id, HybridShape((*r_batch, m, 1)))
    w_r_col = _apply_gn_weight(em, weight_id, r_node.shape, r_node.dtype, r_col)
    w_jac_ids = [
        _apply_gn_weight(em, weight_id, r_node.shape, r_node.dtype, jid) for jid in jac_ids
    ]

    grad_ids: list[int] = []
    for wrt_node, jt_id in zip(wrt_nodes, jac_t_ids):
        n_i = wrt_node.shape.inner_size
        g_col = em.matmul(jt_id, w_r_col, HybridShape((*r_batch, n_i, 1)))
        g_shaped = em.reshape_inner(g_col, HybridShape((*r_batch, *wrt_node.shape.inner_shape)))
        grad_ids.append(reduce_to_shape(em, g_shaped, wrt_node.shape))

    batch_axes = tuple(range(len(r_batch)))
    hessian_rows: list[tuple[int, ...]] = []
    for wrt_i, jt_i in zip(wrt_nodes, jac_t_ids):
        n_i = wrt_i.shape.inner_size
        row_blocks: list[int] = []
        for wrt_j, wj_j in zip(wrt_nodes, w_jac_ids):
            n_j = wrt_j.shape.inner_size
            block = em.matmul(jt_i, wj_j, HybridShape((*r_batch, n_i, n_j)))
            if r_batch and not wrt_i.shape.batch_dims and not wrt_j.shape.batch_dims:
                block = em.reduce(TensorOp.BATCH_REDUCE_SUM, block, batch_axes, keepdims=False)
            row_blocks.append(block)
        hessian_rows.append(tuple(row_blocks))

    return GaussNewtonResult(
        graph=cloned,
        residual_id=residual_out_id,
        jacobian_ids=tuple(jac_ids),
        grad_ids=tuple(grad_ids),
        hessian_block_ids=tuple(hessian_rows),
    )


__all__ = ["GaussNewtonResult", "gauss_newton_graph"]
