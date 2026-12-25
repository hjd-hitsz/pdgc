from __future__ import annotations

from dataclasses import dataclass

from ...exceptions import VectroUnsupportedOpError
from ..ir.tensor_ir import (
    BatchPermutePayload,
    CondOutPayload,
    ElementwisePayload,
    EnvArgPayload,
    GatherWindowPayload,
    OpaqueCallPayload,
    ReducePayload,
    ScalarOp,
    ScatterAddWindowPayload,
    TensorGraph,
    TensorOp,
)
from ._graph_ops import GraphEmitter
from ._linalg_vjp import (
    emit_cholesky_vjp,
    emit_lu_solve_vjp,
    emit_matmul_vjp,
    emit_trsm_vjp,
)
from ._scalar_vjp import emit_scalar_vjp
from ._shape_ops import clone_tensor_graph, compute_active_nodes, expand_reduced, reduce_to_shape
from ._structural_ad import (
    emit_concat_inner_vjp,
    emit_opaque_vjp,
    emit_reduce_extremum_vjp,
    emit_scatter_2d_values_vjp,
    emit_slice_inner_vjp,
)


@dataclass(frozen=True)
class VJPResult:
    graph: TensorGraph
    output_ids: tuple[int, ...]
    cotangent_input_ids: tuple[int, ...]
    grad_output_ids: tuple[int, ...]


def _accumulate(
    em: GraphEmitter,
    cotangents: dict[int, int],
    target_id: int,
    contrib: int | None,
) -> None:
    if contrib is None:
        return
    prev = cotangents.get(target_id)
    if prev is None:
        cotangents[target_id] = contrib
    else:
        cotangents[target_id] = em.elem(ScalarOp.ADD, (prev, contrib))


def _emit_cond_vjp(
    em: GraphEmitter,
    region_id: int,
    slot_nodes: dict[int, int],
    cotangents: dict[int, int],
    active: set[int],
) -> None:
    region = em.graph.regions[region_id]
    active_env_slots = [k for k, eid in enumerate(region.env_ids) if eid in active]
    if not active_env_slots:
        return
    num_outs = len(region.true_outs)
    cot_pairs: list[tuple[int, int]] = []
    for s in range(num_outs):
        if s in slot_nodes and slot_nodes[s] in cotangents:
            cot_pairs.append((s, cotangents[slot_nodes[s]]))
    if not cot_pairs:
        return
    bwd_env_ids = region.env_ids + tuple(cid for _, cid in cot_pairs)
    cot_slots = [s for s, _ in cot_pairs]
    base_env_count = len(region.env_ids)
    branch_results: list[tuple[TensorGraph, tuple[int, ...]]] = []
    for branch_graph, branch_outs in (
        (region.true_graph, region.true_outs),
        (region.false_graph, region.false_outs),
    ):
        cloned = clone_tensor_graph(branch_graph)
        branch_fwd_count = len(cloned.nodes)
        b_em = GraphEmitter(cloned)
        env_nodes_by_slot: dict[int, list[int]] = {}
        for idx in range(branch_fwd_count):
            b_node = cloned.nodes[idx]
            if b_node.op == TensorOp.ENV_ARG:
                assert isinstance(b_node.payload, EnvArgPayload)
                env_nodes_by_slot.setdefault(b_node.payload.slot, []).append(b_node.id)
        branch_wrt = {nid for k in active_env_slots for nid in env_nodes_by_slot.get(k, ())}
        branch_seeds: dict[int, int] = {}
        for cot_idx, slot in enumerate(cot_slots):
            out_id = branch_outs[slot]
            out_node = b_em.node(out_id)
            cot_env = b_em.add_env_arg(base_env_count + cot_idx, out_node.shape, out_node.dtype)
            if out_id in branch_seeds:
                branch_seeds[out_id] = b_em.elem(ScalarOp.ADD, (branch_seeds[out_id], cot_env))
            else:
                branch_seeds[out_id] = cot_env
        branch_cots = run_vjp_sweep(b_em, branch_fwd_count, branch_seeds, branch_wrt)
        bwd_outs: list[int] = []
        for k in active_env_slots:
            acc: int | None = None
            for nid in env_nodes_by_slot.get(k, ()):
                g_id = branch_cots.get(nid)
                if g_id is not None:
                    acc = g_id if acc is None else b_em.elem(ScalarOp.ADD, (acc, g_id))
            if acc is None:
                outer_env = em.node(region.env_ids[k])
                acc = b_em.const_fill(0.0, outer_env.shape, outer_env.dtype)
            bwd_outs.append(acc)
        branch_results.append((cloned, tuple(bwd_outs)))
    new_reg_id = em.add_region(
        pred_id=region.pred_id,
        env_ids=bwd_env_ids,
        true_graph=branch_results[0][0],
        false_graph=branch_results[1][0],
        true_outs=branch_results[0][1],
        false_outs=branch_results[1][1],
    )
    for out_idx, k in enumerate(active_env_slots):
        outer_env = em.node(region.env_ids[k])
        d_env = em.add_cond_out(new_reg_id, out_idx, outer_env.shape, outer_env.dtype)
        _accumulate(em, cotangents, region.env_ids[k], d_env)


def run_vjp_sweep(
    em: GraphEmitter,
    fwd_count: int,
    seed_cotangents: dict[int, int],
    wrt_set: set[int],
) -> dict[int, int]:
    active = compute_active_nodes(em.graph, wrt_set, node_count=fwd_count)
    cotangents: dict[int, int] = dict(seed_cotangents)

    cond_groups: dict[int, dict[int, int]] = {}
    opaque_groups: dict[int, dict[int, int]] = {}
    for idx in range(fwd_count):
        node = em.graph.nodes[idx]
        if node.op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            cond_groups.setdefault(node.payload.region_id, {})[node.payload.slot] = node.id
        elif node.op == TensorOp.OPAQUE_CALL:
            assert isinstance(node.payload, OpaqueCallPayload)
            opaque_groups.setdefault(node.payload.call_id, {})[node.payload.out_slot] = node.id
    cond_trigger = {rid: min(slots.values()) for rid, slots in cond_groups.items()}
    opaque_trigger = {cid: min(slots.values()) for cid, slots in opaque_groups.items()}

    for node_id in range(fwd_count - 1, -1, -1):
        node = em.graph.nodes[node_id]
        op = node.op

        if op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            rid = node.payload.region_id
            if node_id == cond_trigger[rid]:
                _emit_cond_vjp(em, rid, cond_groups[rid], cotangents, active)
            continue

        if op == TensorOp.OPAQUE_CALL:
            assert isinstance(node.payload, OpaqueCallPayload)
            cid = node.payload.call_id
            if node_id == opaque_trigger[cid]:
                contribs = emit_opaque_vjp(em, opaque_groups[cid], cotangents, active)
                for target_id, contrib in contribs:
                    _accumulate(em, cotangents, target_id, contrib)
            continue

        dy = cotangents.get(node_id)
        if dy is None or node_id not in active:
            continue

        if op in (TensorOp.INPUT, TensorOp.CONST, TensorOp.ENV_ARG, TensorOp.DIM_SIZE):
            continue

        if op == TensorOp.ELEMENTWISE:
            assert isinstance(node.payload, ElementwisePayload)
            grads = emit_scalar_vjp(em, node, node.payload.scalar_op, dy, active)
            for arg_id, g_id in zip(node.args, grads):
                _accumulate(em, cotangents, arg_id, g_id)
            continue

        if op == TensorOp.BROADCAST:
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, reduce_to_shape(em, dy, em.node(x_id).shape))
            continue

        if op == TensorOp.SLICE_INNER:
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, emit_slice_inner_vjp(em, node, dy))
            continue

        if op == TensorOp.CONCAT_INNER:
            grads = emit_concat_inner_vjp(em, node, dy, active)
            for arg_id, g_id in zip(node.args, grads):
                _accumulate(em, cotangents, arg_id, g_id)
            continue

        if op == TensorOp.RESHAPE_INNER:
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, em.reshape_inner(dy, em.node(x_id).shape))
            continue

        if op == TensorOp.BATCH_PERMUTE:
            x_id = node.args[0]
            if x_id in active:
                assert isinstance(node.payload, BatchPermutePayload)
                inv = [0] * len(node.payload.perm)
                for out_pos, in_pos in enumerate(node.payload.perm):
                    inv[in_pos] = out_pos
                _accumulate(em, cotangents, x_id, em.batch_permute(dy, tuple(inv)))
            continue

        if op in (TensorOp.INNER_REDUCE_SUM, TensorOp.BATCH_REDUCE_SUM):
            x_id = node.args[0]
            if x_id in active:
                assert isinstance(node.payload, ReducePayload)
                dx = expand_reduced(em, dy, em.node(x_id).shape, node.payload)
                _accumulate(em, cotangents, x_id, dx)
            continue

        if op in (
            TensorOp.INNER_REDUCE_MAX,
            TensorOp.BATCH_REDUCE_MAX,
            TensorOp.INNER_REDUCE_MIN,
            TensorOp.BATCH_REDUCE_MIN,
        ):
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, emit_reduce_extremum_vjp(em, node, dy))
            continue

        if op == TensorOp.INNER_LOGSUMEXP:
            x_id = node.args[0]
            if x_id in active:
                assert isinstance(node.payload, ReducePayload)
                x_shape = em.node(x_id).shape
                y_exp = expand_reduced(em, node.id, x_shape, node.payload)
                softmax = em.elem(ScalarOp.EXP, (em.elem(ScalarOp.SUB, (x_id, y_exp)),))
                dy_exp = expand_reduced(em, dy, x_shape, node.payload)
                _accumulate(em, cotangents, x_id, em.elem(ScalarOp.MUL, (dy_exp, softmax)))
            continue

        if op == TensorOp.MATMUL:
            da, db = emit_matmul_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            _accumulate(em, cotangents, node.args[1], db)
            continue

        if op == TensorOp.CHOLESKY:
            (da,) = emit_cholesky_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            continue

        if op == TensorOp.TRSM:
            da, db = emit_trsm_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            _accumulate(em, cotangents, node.args[1], db)
            continue

        if op == TensorOp.LU_SOLVE:
            da, db = emit_lu_solve_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            _accumulate(em, cotangents, node.args[1], db)
            continue

        if op == TensorOp.GATHER:
            table_id, idx_id = node.args
            if table_id in active:
                prev = cotangents.get(table_id)
                if prev is None:
                    tbl = em.node(table_id)
                    prev = em.const_fill(0.0, tbl.shape, tbl.dtype)
                cotangents[table_id] = em.scatter_add(prev, idx_id, dy)
            continue

        if op == TensorOp.GATHER_WINDOW:
            table_id, base_id = node.args
            if table_id in active:
                assert isinstance(node.payload, GatherWindowPayload)
                prev = cotangents.get(table_id)
                if prev is None:
                    tbl = em.node(table_id)
                    prev = em.const_fill(0.0, tbl.shape, tbl.dtype)
                cotangents[table_id] = em.scatter_add_window(
                    prev, base_id, dy, node.payload.width, node.payload.offset
                )
            continue

        if op == TensorOp.SCATTER_ADD:
            target_id, idx_id, values_id = node.args
            if target_id in active:
                _accumulate(em, cotangents, target_id, dy)
            if values_id in active:
                d_val = em.gather(dy, idx_id, em.node(values_id).shape)
                _accumulate(em, cotangents, values_id, d_val)
            continue

        if op == TensorOp.SCATTER_ADD_WINDOW:
            target_id, base_id, values_id = node.args
            assert isinstance(node.payload, ScatterAddWindowPayload)
            if target_id in active:
                _accumulate(em, cotangents, target_id, dy)
            if values_id in active:
                d_val = em.gather_window(
                    dy,
                    base_id,
                    node.payload.width,
                    node.payload.offset,
                    em.node(values_id).shape,
                )
                _accumulate(em, cotangents, values_id, d_val)
            continue

        if op == TensorOp.SCATTER_ADD_2D:
            target_id, _, _, values_id = node.args
            if target_id in active:
                _accumulate(em, cotangents, target_id, dy)
            if values_id in active:
                _accumulate(em, cotangents, values_id, emit_scatter_2d_values_vjp(em, node, dy))
            continue

        raise VectroUnsupportedOpError(f"Unsupported TensorOp in VJP: {op}")

    return cotangents


def vjp_graph(
    graph: TensorGraph,
    output_ids: tuple[int, ...],
    wrt_node_ids: tuple[int, ...],
) -> VJPResult:
    cloned = clone_tensor_graph(graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)

    for oid in output_ids:
        em.require_float_node(oid, "VJP output")
    for wid in wrt_node_ids:
        em.require_float_node(wid, "VJP wrt")

    cotangent_input_ids: list[int] = []
    seed_cotangents: dict[int, int] = {}
    for oid in output_ids:
        out_node = em.node(oid)
        cot_id = em.add_input("__cotangent", out_node.shape, out_node.dtype)
        cotangent_input_ids.append(cot_id)
        _accumulate(em, seed_cotangents, oid, cot_id)

    cotangents = run_vjp_sweep(em, fwd_count, seed_cotangents, set(wrt_node_ids))

    grad_output_ids: list[int] = []
    for wid in wrt_node_ids:
        g_id = cotangents.get(wid)
        if g_id is None:
            wrt_node = em.node(wid)
            g_id = em.const_fill(0.0, wrt_node.shape, wrt_node.dtype)
        grad_output_ids.append(g_id)

    return VJPResult(
        graph=cloned,
        output_ids=tuple(output_ids),
        cotangent_input_ids=tuple(cotangent_input_ids),
        grad_output_ids=tuple(grad_output_ids),
    )


__all__ = ["VJPResult", "vjp_graph"]
