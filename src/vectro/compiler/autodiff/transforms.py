from __future__ import annotations

from dataclasses import dataclass

from ...exceptions import VectroShapeError
from ...typing.shapes import HybridShape
from ..ir.tensor_ir import TensorGraph
from ._gauss_newton import GaussNewtonResult, gauss_newton_graph
from ._graph_ops import GraphEmitter
from ._shape_ops import basis_node, clone_tensor_graph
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
        seed = basis_node(em, out_node.shape, out_node.dtype, row_idx)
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
            seed = basis_node(em, wrt_node.shape, wrt_node.dtype, col_idx)
            tans = run_jvp_sweep(em, fwd_count, {wid: seed}, output_ids=(out_id,))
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


@dataclass(frozen=True)
class HessianResult:
    graph: TensorGraph
    value_id: int
    hessian_ids: tuple[tuple[int, ...], ...]


def hessian_graph(
    graph: TensorGraph,
    scalar_out_id: int,
    wrt_node_ids: tuple[int, ...],
) -> HessianResult:
    vg = value_and_grad_graph(graph, scalar_out_id, wrt_node_ids)
    cloned = clone_tensor_graph(vg.graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)
    wrt_nodes = [em.require_float_node(wid, "hessian wrt") for wid in wrt_node_ids]
    if wrt_nodes:
        ref_batch = wrt_nodes[0].shape.batch_dims
        for node in wrt_nodes[1:]:
            if node.shape.batch_dims != ref_batch:
                raise VectroShapeError(
                    f"hessian wrt batch {node.shape.batch_dims} incompatible with {ref_batch}"
                )
    m = len(wrt_node_ids)
    cols: list[list[list[int]]] = [[[] for _ in range(m)] for _ in range(m)]
    for j, wrt_j in enumerate(wrt_nodes):
        n_j = wrt_j.shape.inner_size
        for col_idx in range(n_j):
            seed = basis_node(em, wrt_j.shape, wrt_j.dtype, col_idx)
            tans = run_jvp_sweep(
                em, fwd_count, {wrt_node_ids[j]: seed}, output_ids=vg.grad_ids
            )
            for i, gid in enumerate(vg.grad_ids):
                gnode = em.node(gid)
                t_id = tans.get(gid)
                if t_id is None:
                    t_id = em.const_fill(0.0, gnode.shape, gnode.dtype)
                cols[i][j].append(t_id)
    rows: list[tuple[int, ...]] = []
    for i, gid in enumerate(vg.grad_ids):
        gnode = em.node(gid)
        row: list[int] = []
        for j, wrt_j in enumerate(wrt_nodes):
            n_j = wrt_j.shape.inner_size
            target = HybridShape(
                (*gnode.shape.batch_dims, *gnode.shape.inner_shape, *wrt_j.shape.inner_shape)
            )
            if gnode.shape.inner_size == 0 or n_j == 0:
                row.append(em.const_fill(0.0, target, gnode.dtype))
                continue
            stacked_shape = HybridShape((*gnode.shape.dims, n_j))
            stacked = em.concat_inner(
                tuple(cols[i][j]),
                axis=gnode.shape.ndim,
                stack=True,
                out_shape=stacked_shape,
            )
            row.append(em.reshape_inner(stacked, target))
        rows.append(tuple(row))
    return HessianResult(graph=cloned, value_id=vg.value_id, hessian_ids=tuple(rows))


__all__ = [
    "ValueAndGradResult",
    "HVPResult",
    "JacobianResult",
    "GaussNewtonResult",
    "HessianResult",
    "value_and_grad_graph",
    "hvp_graph",
    "jacrev_graph",
    "jacfwd_graph",
    "gauss_newton_graph",
    "hessian_graph",
]
