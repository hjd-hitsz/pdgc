from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...exceptions import VectroShapeError, VectroTypeError
from ...typing.shapes import HybridShape, broadcast_hybrid_shapes
from ..ir.tensor_ir import ScalarOp, TensorGraph, TensorOp
from ._graph_ops import GraphEmitter
from ._shape_ops import clone_tensor_graph, reduce_to_shape, transpose_last2
from .jvp import jvp_graph, run_jvp_sweep
from .vjp import run_vjp_sweep


@dataclass(frozen=True)
class ValueAndGradResult:
    graph: TensorGraph
    value_id: int
    grad_ids: tuple[int, ...]


@dataclass(frozen=True)
class HVPResult:
    graph: TensorGraph
    value_id: int
    grad_ids: tuple[int, ...]
    tangent_input_ids: tuple[int, ...]
    hvp_ids: tuple[int, ...]


@dataclass(frozen=True)
class JacobianResult:
    graph: TensorGraph
    output_id: int
    jac_ids: tuple[int, ...]


@dataclass(frozen=True)
class GaussNewtonResult:
    graph: TensorGraph
    residual_id: int
    jacobian_ids: tuple[int, ...]
    grad_ids: tuple[int, ...]
    hessian_block_ids: tuple[tuple[int, ...], ...]


def value_and_grad_graph(
    graph: TensorGraph,
    scalar_out_id: int,
    wrt_node_ids: tuple[int, ...],
) -> ValueAndGradResult:
    cloned = clone_tensor_graph(graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)

    out_node = em.require_float_node(scalar_out_id, "value_and_grad output")
    if out_node.shape != HybridShape(()):
        raise VectroShapeError(
            f"value_and_grad_graph requires 0-d scalar output, got {out_node.shape.dims}"
        )
    for wid in wrt_node_ids:
        em.require_float_node(wid, "value_and_grad wrt")

    one_id = em.const_fill(1.0, HybridShape(()), out_node.dtype)
    cotangents = run_vjp_sweep(em, fwd_count, {scalar_out_id: one_id}, set(wrt_node_ids))

    grad_ids: list[int] = []
    for wid in wrt_node_ids:
        g_id = cotangents.get(wid)
        if g_id is None:
            wrt_node = em.node(wid)
            g_id = em.const_fill(0.0, wrt_node.shape, wrt_node.dtype)
        grad_ids.append(g_id)

    return ValueAndGradResult(graph=cloned, value_id=scalar_out_id, grad_ids=tuple(grad_ids))


def hvp_graph(
    graph: TensorGraph,
    scalar_out_id: int,
    wrt_node_ids: tuple[int, ...],
) -> HVPResult:
    vg = value_and_grad_graph(graph, scalar_out_id, wrt_node_ids)
    jvp = jvp_graph(vg.graph, vg.grad_ids, wrt_node_ids)
    return HVPResult(
        graph=jvp.graph,
        value_id=vg.value_id,
        grad_ids=vg.grad_ids,
        tangent_input_ids=jvp.tangent_input_ids,
        hvp_ids=jvp.tangent_output_ids,
    )


def _basis_node(
    em: GraphEmitter,
    shape: HybridShape,
    dtype: np.dtype,
    flat_index: int,
) -> int:
    inner = shape.inner_shape
    size = shape.inner_size
    arr = np.zeros(size, dtype=dtype)
    arr[flat_index] = np.asarray(1.0, dtype=dtype)
    static_basis = em.const_value(arr.reshape(inner), HybridShape(inner), dtype)
    return em.broadcast(static_basis, shape)


def jacrev_graph(
    graph: TensorGraph,
    out_id: int,
    wrt_node_ids: tuple[int, ...],
) -> JacobianResult:
    cloned = clone_tensor_graph(graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)

    out_node = em.require_float_node(out_id, "jacrev output")
    out_batch = out_node.shape.batch_dims
    out_inner = out_node.shape.inner_shape
    m = out_node.shape.inner_size

    wrt_nodes = [em.require_float_node(wid, "jacrev wrt") for wid in wrt_node_ids]
    for wrt_node in wrt_nodes:
        if out_batch and wrt_node.shape.batch_dims != out_batch:
            raise VectroShapeError(
                f"jacrev output batch {out_batch} incompatible with wrt batch "
                f"{wrt_node.shape.batch_dims}"
            )

    rows_per_wrt: list[list[int]] = [[] for _ in wrt_node_ids]
    wrt_set = set(wrt_node_ids)
    for row_idx in range(m):
        seed = _basis_node(em, out_node.shape, out_node.dtype, row_idx)
        cots = run_vjp_sweep(em, fwd_count, {out_id: seed}, wrt_set)
        for idx, (wid, wrt_node) in enumerate(zip(wrt_node_ids, wrt_nodes)):
            g_id = cots.get(wid)
            if g_id is None:
                g_id = em.const_fill(0.0, wrt_node.shape, wrt_node.dtype)
            rows_per_wrt[idx].append(g_id)

    jac_ids: list[int] = []
    for wrt_node, rows in zip(wrt_nodes, rows_per_wrt):
        w_batch = wrt_node.shape.batch_dims
        w_inner = wrt_node.shape.inner_shape
        jac_shape = HybridShape((*w_batch, *out_inner, *w_inner))
        if m == 0 or wrt_node.shape.inner_size == 0:
            jac_ids.append(em.const_fill(0.0, jac_shape, wrt_node.dtype))
            continue
        stacked_shape = HybridShape((*w_batch, m, *w_inner))
        stacked = em.concat_inner(
            tuple(rows), axis=len(w_batch), stack=True, out_shape=stacked_shape
        )
        jac_ids.append(em.reshape_inner(stacked, jac_shape))

    return JacobianResult(graph=cloned, output_id=out_id, jac_ids=tuple(jac_ids))


def jacfwd_graph(
    graph: TensorGraph,
    out_id: int,
    wrt_node_ids: tuple[int, ...],
) -> JacobianResult:
    cloned = clone_tensor_graph(graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)

    out_node = em.require_float_node(out_id, "jacfwd output")
    out_batch = out_node.shape.batch_dims
    out_inner = out_node.shape.inner_shape
    wrt_nodes = [em.require_float_node(wid, "jacfwd wrt") for wid in wrt_node_ids]

    jac_ids: list[int] = []
    for wid, wrt_node in zip(wrt_node_ids, wrt_nodes):
        w_batch = wrt_node.shape.batch_dims
        w_inner = wrt_node.shape.inner_shape
        if w_batch and w_batch != out_batch:
            raise VectroShapeError(
                f"jacfwd wrt batch {w_batch} incompatible with output batch {out_batch}"
            )
        n = wrt_node.shape.inner_size
        jac_shape = HybridShape((*out_batch, *out_inner, *w_inner))
        if n == 0 or out_node.shape.inner_size == 0:
            jac_ids.append(em.const_fill(0.0, jac_shape, out_node.dtype))
            continue
        cols: list[int] = []
        for col_idx in range(n):
            seed = _basis_node(em, wrt_node.shape, wrt_node.dtype, col_idx)
            tans = run_jvp_sweep(em, fwd_count, {wid: seed})
            t_out = tans.get(out_id)
            if t_out is None:
                t_out = em.const_fill(0.0, out_node.shape, out_node.dtype)
            cols.append(t_out)
        stacked_shape = HybridShape((*out_batch, *out_inner, n))
        stacked = em.concat_inner(
            tuple(cols), axis=out_node.shape.ndim, stack=True, out_shape=stacked_shape
        )
        jac_ids.append(em.reshape_inner(stacked, jac_shape))

    return JacobianResult(graph=cloned, output_id=out_id, jac_ids=tuple(jac_ids))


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
            seed = _basis_node(em, r_node.shape, r_node.dtype, row_idx)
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
            seed = _basis_node(em, wrt_node.shape, wrt_node.dtype, col_idx)
            tans = run_jvp_sweep(em, fwd_count, {wid: seed})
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


__all__ = [
    "ValueAndGradResult",
    "HVPResult",
    "JacobianResult",
    "GaussNewtonResult",
    "value_and_grad_graph",
    "hvp_graph",
    "jacrev_graph",
    "jacfwd_graph",
    "gauss_newton_graph",
]
