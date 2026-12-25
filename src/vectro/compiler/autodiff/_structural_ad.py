from __future__ import annotations

from math import prod

import numpy as np

from ...exceptions import VectroShapeError, VectroTypeError, VectroUnsupportedOpError
from ...typing.shapes import HybridShape, SymDim
from ..ir.tensor_ir import (
    ConcatInnerPayload,
    CustomOp,
    OpaqueCallPayload,
    ReducePayload,
    ScalarOp,
    SliceInnerPayload,
    TensorNode,
    TensorOp,
)
from ._graph_ops import GraphEmitter
from ._shape_ops import expand_reduced


def emit_slice_inner_vjp(em: GraphEmitter, node: TensorNode, dy: int) -> int:
    payload = node.payload
    assert isinstance(payload, SliceInnerPayload)
    x_node = em.node(node.args[0])
    in_inner = x_node.shape.inner_shape
    in_size = prod(in_inner)
    out_size = len(payload.index_map)
    if in_size == 0 or out_size == 0:
        return em.const_fill(0.0, x_node.shape, x_node.dtype)
    buckets: list[list[int]] = [[] for _ in range(in_size)]
    for out_idx, src_idx in enumerate(payload.index_map):
        buckets[src_idx].append(out_idx)
    max_mult = max(len(b) for b in buckets)
    min_mult = min(len(b) for b in buckets)
    if max_mult == 1 and min_mult == 1:
        inv_map = tuple(buckets[k][0] for k in range(in_size))
        return em.slice_inner(dy, inv_map, in_inner)
    batch = x_node.shape.batch_dims
    dy_flat = em.reshape_inner(dy, HybridShape((*batch, out_size)))
    if min_mult < max_mult:
        zero_slot = em.const_fill(0.0, HybridShape((*batch, 1)), x_node.dtype)
        dy_pad = em.concat_inner(
            (dy_flat, zero_slot),
            axis=len(batch),
            stack=False,
            out_shape=HybridShape((*batch, out_size + 1)),
        )
    else:
        dy_pad = dy_flat
    acc: int | None = None
    for layer in range(max_mult):
        layer_map = tuple(
            buckets[k][layer] if layer < len(buckets[k]) else out_size for k in range(in_size)
        )
        part = em.slice_inner(dy_pad, layer_map, in_inner)
        acc = part if acc is None else em.elem(ScalarOp.ADD, (acc, part))
    assert acc is not None
    return acc


def emit_concat_inner_vjp(
    em: GraphEmitter,
    node: TensorNode,
    dy: int,
    active: set[int],
) -> tuple[int | None, ...]:
    payload = node.payload
    assert isinstance(payload, ConcatInnerPayload)
    inner_axis = payload.axis - node.shape.batch_ndim
    out_inner = node.shape.inner_shape
    total_out = prod(out_inner)
    idx_grid = np.arange(total_out, dtype=np.int64).reshape(out_inner)
    grads: list[int | None] = []
    offset = 0
    for idx, arg_id in enumerate(node.args):
        arg_node = em.node(arg_id)
        arg_inner = arg_node.shape.inner_shape
        if payload.stack:
            if arg_id in active:
                if total_out == 0:
                    grads.append(em.const_fill(0.0, arg_node.shape, arg_node.dtype))
                else:
                    sub = idx_grid[(slice(None),) * inner_axis + (idx,)].reshape(-1)
                    grads.append(em.slice_inner(dy, tuple(int(v) for v in sub), arg_inner))
            else:
                grads.append(None)
        else:
            width = arg_inner[inner_axis]
            if arg_id in active:
                if total_out == 0 or prod(arg_inner) == 0:
                    grads.append(em.const_fill(0.0, arg_node.shape, arg_node.dtype))
                else:
                    sl = (slice(None),) * inner_axis + (slice(offset, offset + width),)
                    sub = idx_grid[sl].reshape(-1)
                    grads.append(em.slice_inner(dy, tuple(int(v) for v in sub), arg_inner))
            else:
                grads.append(None)
            offset += width
    return tuple(grads)


def emit_reduce_extremum_vjp(em: GraphEmitter, node: TensorNode, dy: int) -> int:
    payload = node.payload
    assert isinstance(payload, ReducePayload)
    x_id = node.args[0]
    x_node = em.node(x_id)
    bool_dt = np.dtype(np.bool_)
    sum_op = (
        TensorOp.INNER_REDUCE_SUM
        if node.op in (TensorOp.INNER_REDUCE_MAX, TensorOp.INNER_REDUCE_MIN)
        else TensorOp.BATCH_REDUCE_SUM
    )
    y_exp = expand_reduced(em, node.id, x_node.shape, payload)
    is_eq = em.elem(ScalarOp.EQ, (x_id, y_exp), dtype=bool_dt)
    mask = em.elem(ScalarOp.CAST, (is_eq,), dtype=x_node.dtype)
    count = em.reduce(sum_op, mask, payload.axes, payload.keepdims)
    count_exp = expand_reduced(em, count, x_node.shape, payload)
    zero = em.const_fill(0.0, x_node.shape, x_node.dtype)
    one = em.const_fill(1.0, x_node.shape, x_node.dtype)
    pos = em.elem(ScalarOp.GT, (count_exp, zero), dtype=bool_dt)
    safe_cnt = em.elem(ScalarOp.SELECT, (pos, count_exp, one))
    weight = em.elem(ScalarOp.DIV, (mask, safe_cnt))
    dy_exp = expand_reduced(em, dy, x_node.shape, payload)
    return em.elem(ScalarOp.MUL, (dy_exp, weight))


def emit_reduce_extremum_jvp(em: GraphEmitter, node: TensorNode, tx: int) -> int:
    payload = node.payload
    assert isinstance(payload, ReducePayload)
    x_id = node.args[0]
    x_node = em.node(x_id)
    bool_dt = np.dtype(np.bool_)
    sum_op = (
        TensorOp.INNER_REDUCE_SUM
        if node.op in (TensorOp.INNER_REDUCE_MAX, TensorOp.INNER_REDUCE_MIN)
        else TensorOp.BATCH_REDUCE_SUM
    )
    y_exp = expand_reduced(em, node.id, x_node.shape, payload)
    is_eq = em.elem(ScalarOp.EQ, (x_id, y_exp), dtype=bool_dt)
    mask = em.elem(ScalarOp.CAST, (is_eq,), dtype=x_node.dtype)
    count = em.reduce(sum_op, mask, payload.axes, payload.keepdims)
    count_exp = expand_reduced(em, count, x_node.shape, payload)
    zero = em.const_fill(0.0, x_node.shape, x_node.dtype)
    one = em.const_fill(1.0, x_node.shape, x_node.dtype)
    pos = em.elem(ScalarOp.GT, (count_exp, zero), dtype=bool_dt)
    safe_cnt = em.elem(ScalarOp.SELECT, (pos, count_exp, one))
    weight = em.elem(ScalarOp.DIV, (mask, safe_cnt))
    weighted = em.elem(ScalarOp.MUL, (tx, weight))
    return em.reduce(sum_op, weighted, payload.axes, payload.keepdims)


def emit_scatter_2d_values_vjp(em: GraphEmitter, node: TensorNode, dy: int) -> int:
    target_id, row_idx_id, col_idx_id, values_id = node.args
    tgt_node = em.node(target_id)
    row_node = em.node(row_idx_id)
    val_node = em.node(values_id)
    n_dim = tgt_node.shape.dims[0]
    m_dim = tgt_node.shape.dims[1]
    block_shape = tgt_node.shape.dims[2:]
    if row_node.shape.ndim == 0:
        row_slice = em.gather(dy, row_idx_id, HybridShape((m_dim, *block_shape)))
        return em.gather(row_slice, col_idx_id, val_node.shape)
    if isinstance(n_dim, int) and isinstance(m_dim, int):
        flat_dy = em.reshape_inner(dy, HybridShape((n_dim * m_dim, *block_shape)))
        m_const = em.const_fill(m_dim, row_node.shape, row_node.dtype)
        flat_idx = em.elem(
            ScalarOp.ADD, (em.elem(ScalarOp.MUL, (row_idx_id, m_const)), col_idx_id)
        )
        return em.gather(flat_dy, flat_idx, val_node.shape)
    if isinstance(m_dim, int):
        row_gathered = em.gather(
            dy, row_idx_id, HybridShape((*row_node.shape.dims, m_dim, *block_shape))
        )
        rg_inner = em.node(row_gathered).shape.inner_shape
        axis_m = len(row_node.shape.inner_shape)
        idx_grid = np.arange(prod(rg_inner), dtype=np.int64).reshape(rg_inner)
        acc = em.const_fill(0.0, val_node.shape, val_node.dtype)
        bool_dt = np.dtype(np.bool_)
        trail_ones = (1,) * len(block_shape)
        for k in range(m_dim):
            sub = idx_grid[(slice(None),) * axis_m + (k,)].reshape(-1)
            slice_k = em.slice_inner(
                row_gathered, tuple(int(v) for v in sub), val_node.shape.inner_shape
            )
            k_const = em.const_fill(k, row_node.shape, row_node.dtype)
            eq_k = em.elem(ScalarOp.EQ, (col_idx_id, k_const), dtype=bool_dt)
            eq_k_exp = em.reshape_inner(eq_k, HybridShape((*row_node.shape.dims, *trail_ones)))
            eq_k_bcast = em.broadcast(eq_k_exp, val_node.shape)
            acc = em.elem(ScalarOp.SELECT, (eq_k_bcast, slice_k, acc))
        return acc
    assert isinstance(m_dim, SymDim)
    raise VectroUnsupportedOpError(
        "VJP of SCATTER_ADD_2D with dynamic second axis and non-scalar indices is unsupported"
    )


def emit_opaque_vjp(
    em: GraphEmitter,
    slot_nodes: dict[int, int],
    cotangents: dict[int, int],
    active: set[int],
) -> list[tuple[int, int]]:
    first_node = em.node(slot_nodes[min(slot_nodes)])
    payload = first_node.payload
    assert isinstance(payload, OpaqueCallPayload)
    custom_op = payload.custom_op
    primal_in_ids = first_node.args
    if not any(aid in active for aid in primal_in_ids):
        return []
    num_outs = len(custom_op.out_shapes)
    if not any(slot in slot_nodes and slot_nodes[slot] in cotangents for slot in range(num_outs)):
        return []
    if custom_op.vjp_rule is None:
        raise VectroUnsupportedOpError(f"CustomOp {custom_op.name!r} has no vjp_rule registered")
    if any(slot not in slot_nodes for slot in range(num_outs)):
        raise VectroShapeError(f"Incomplete OPAQUE_CALL output slots for {custom_op.name!r}")
    primal_out_ids = tuple(slot_nodes[s] for s in range(num_outs))
    cotangent_ids = tuple(
        cotangents[primal_out_ids[s]]
        if primal_out_ids[s] in cotangents
        else em.const_fill(0.0, custom_op.out_shapes[s], custom_op.out_dtypes[s])
        for s in range(num_outs)
    )
    contribs: list[tuple[int, int]] = []
    if isinstance(custom_op.vjp_rule, CustomOp):
        vjp_op = custom_op.vjp_rule
        if len(vjp_op.out_shapes) != len(primal_in_ids):
            raise VectroShapeError(
                f"vjp_rule CustomOp {vjp_op.name!r} output count {len(vjp_op.out_shapes)} "
                f"!= input count {len(primal_in_ids)}"
            )
        call_id = em.next_call_id()
        call_args = (*primal_in_ids, *primal_out_ids, *cotangent_ids)
        for slot in range(len(vjp_op.out_shapes)):
            g_id = em.add_node(
                TensorOp.OPAQUE_CALL,
                call_args,
                vjp_op.out_shapes[slot],
                vjp_op.out_dtypes[slot],
                OpaqueCallPayload(custom_op=vjp_op, call_id=call_id, out_slot=slot),
            )
            if primal_in_ids[slot] in active:
                contribs.append((primal_in_ids[slot], g_id))
        return contribs
    if callable(custom_op.vjp_rule):
        grad_ids = custom_op.vjp_rule(em.graph, primal_in_ids, primal_out_ids, cotangent_ids)
        if len(grad_ids) != len(primal_in_ids):
            raise VectroShapeError(
                f"vjp_rule for {custom_op.name!r} returned {len(grad_ids)} grads, "
                f"expected {len(primal_in_ids)}"
            )
        for in_id, g_id in zip(primal_in_ids, grad_ids):
            if g_id is not None and in_id in active:
                contribs.append((in_id, g_id))
        return contribs
    raise VectroTypeError(f"Invalid vjp_rule for CustomOp {custom_op.name!r}")


def emit_opaque_jvp(
    em: GraphEmitter,
    slot_nodes: dict[int, int],
    tangents: dict[int, int],
) -> None:
    first_node = em.node(slot_nodes[min(slot_nodes)])
    payload = first_node.payload
    assert isinstance(payload, OpaqueCallPayload)
    custom_op = payload.custom_op
    primal_in_ids = first_node.args
    if not any(aid in tangents for aid in primal_in_ids):
        return
    if custom_op.jvp_rule is None:
        raise VectroUnsupportedOpError(f"CustomOp {custom_op.name!r} has no jvp_rule registered")
    num_outs = len(custom_op.out_shapes)
    if any(slot not in slot_nodes for slot in range(num_outs)):
        raise VectroShapeError(f"Incomplete OPAQUE_CALL output slots for {custom_op.name!r}")
    primal_out_ids = tuple(slot_nodes[s] for s in range(num_outs))
    tangent_ids = tuple(
        tangents[aid]
        if aid in tangents
        else em.const_fill(0, em.node(aid).shape, em.node(aid).dtype)
        for aid in primal_in_ids
    )
    if isinstance(custom_op.jvp_rule, CustomOp):
        jvp_op = custom_op.jvp_rule
        if len(jvp_op.out_shapes) != num_outs:
            raise VectroShapeError(
                f"jvp_rule CustomOp {jvp_op.name!r} output count {len(jvp_op.out_shapes)} "
                f"!= primal output count {num_outs}"
            )
        call_id = em.next_call_id()
        call_args = (*primal_in_ids, *tangent_ids)
        for slot in range(num_outs):
            t_out = em.add_node(
                TensorOp.OPAQUE_CALL,
                call_args,
                jvp_op.out_shapes[slot],
                jvp_op.out_dtypes[slot],
                OpaqueCallPayload(custom_op=jvp_op, call_id=call_id, out_slot=slot),
            )
            tangents[primal_out_ids[slot]] = t_out
        return
    if callable(custom_op.jvp_rule):
        tan_out_ids = custom_op.jvp_rule(em.graph, primal_in_ids, primal_out_ids, tangent_ids)
        if len(tan_out_ids) != num_outs:
            raise VectroShapeError(
                f"jvp_rule for {custom_op.name!r} returned {len(tan_out_ids)} tangents, "
                f"expected {num_outs}"
            )
        for out_id, t_id in zip(primal_out_ids, tan_out_ids):
            if t_id is not None:
                tangents[out_id] = t_id
        return
    raise VectroTypeError(f"Invalid jvp_rule for CustomOp {custom_op.name!r}")


__all__ = [
    "emit_slice_inner_vjp",
    "emit_concat_inner_vjp",
    "emit_reduce_extremum_vjp",
    "emit_reduce_extremum_jvp",
    "emit_scatter_2d_values_vjp",
    "emit_opaque_vjp",
    "emit_opaque_jvp",
]
