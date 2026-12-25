from __future__ import annotations

from dataclasses import dataclass

from ...exceptions import VectroUnsupportedOpError
from ..ir.tensor_ir import (
    BatchPermutePayload,
    ConcatInnerPayload,
    CondOutPayload,
    ElementwisePayload,
    EnvArgPayload,
    GatherWindowPayload,
    OpaqueCallPayload,
    ReducePayload,
    ScalarOp,
    ScatterAddWindowPayload,
    SliceInnerPayload,
    TensorGraph,
    TensorOp,
)
from ._graph_ops import GraphEmitter
from ._linalg_jvp import (
    emit_cholesky_jvp,
    emit_lu_solve_jvp,
    emit_matmul_jvp,
    emit_trsm_jvp,
)
from ._scalar_jvp import emit_scalar_jvp
from ._shape_ops import clone_tensor_graph, expand_reduced
from ._structural_ad import emit_opaque_jvp, emit_reduce_extremum_jvp


@dataclass(frozen=True)
class JVPResult:
    graph: TensorGraph
    output_ids: tuple[int, ...]
    tangent_input_ids: tuple[int, ...]
    tangent_output_ids: tuple[int, ...]


def _emit_cond_jvp(
    em: GraphEmitter,
    region_id: int,
    slot_nodes: dict[int, int],
    tangents: dict[int, int],
) -> None:
    region = em.graph.regions[region_id]
    tan_env_slots = [k for k, eid in enumerate(region.env_ids) if eid in tangents]
    if not tan_env_slots:
        return
    jvp_env_ids = region.env_ids + tuple(tangents[region.env_ids[k]] for k in tan_env_slots)
    base_env_count = len(region.env_ids)
    num_outs = len(region.true_outs)
    branch_graphs: list[TensorGraph] = []
    branch_out_tans: list[list[int | None]] = []
    branch_emitters: list[GraphEmitter] = []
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
        branch_seeds: dict[int, int] = {}
        for tan_idx, slot in enumerate(tan_env_slots):
            outer_env = em.node(region.env_ids[slot])
            t_env = b_em.add_env_arg(base_env_count + tan_idx, outer_env.shape, outer_env.dtype)
            for nid in env_nodes_by_slot.get(slot, ()):
                branch_seeds[nid] = t_env
        branch_tans = run_jvp_sweep(b_em, branch_fwd_count, branch_seeds)
        branch_graphs.append(cloned)
        branch_emitters.append(b_em)
        branch_out_tans.append([branch_tans.get(oid) for oid in branch_outs])

    active_out_slots = [
        s
        for s in range(num_outs)
        if s in slot_nodes
        and (branch_out_tans[0][s] is not None or branch_out_tans[1][s] is not None)
    ]
    if not active_out_slots:
        return
    final_outs: list[tuple[int, ...]] = []
    for b_idx, b_em in enumerate(branch_emitters):
        outs_for_branch: list[int] = []
        for s in active_out_slots:
            tid = branch_out_tans[b_idx][s]
            if tid is None:
                out_node = em.node(slot_nodes[s])
                tid = b_em.const_fill(0.0, out_node.shape, out_node.dtype)
            outs_for_branch.append(tid)
        final_outs.append(tuple(outs_for_branch))
    new_reg_id = em.add_region(
        pred_id=region.pred_id,
        env_ids=jvp_env_ids,
        true_graph=branch_graphs[0],
        false_graph=branch_graphs[1],
        true_outs=final_outs[0],
        false_outs=final_outs[1],
    )
    for out_idx, s in enumerate(active_out_slots):
        out_node = em.node(slot_nodes[s])
        tangents[slot_nodes[s]] = em.add_cond_out(
            new_reg_id, out_idx, out_node.shape, out_node.dtype
        )


def run_jvp_sweep(
    em: GraphEmitter,
    fwd_count: int,
    seed_tangents: dict[int, int],
) -> dict[int, int]:
    tangents: dict[int, int] = dict(seed_tangents)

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
    cond_first = {rid: min(slots.values()) for rid, slots in cond_groups.items()}
    opaque_first = {cid: min(slots.values()) for cid, slots in opaque_groups.items()}

    for node_id in range(fwd_count):
        node = em.graph.nodes[node_id]
        op = node.op

        if op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            rid = node.payload.region_id
            if node_id == cond_first[rid]:
                _emit_cond_jvp(em, rid, cond_groups[rid], tangents)
            continue

        if op == TensorOp.OPAQUE_CALL:
            assert isinstance(node.payload, OpaqueCallPayload)
            cid = node.payload.call_id
            if node_id == opaque_first[cid]:
                emit_opaque_jvp(em, opaque_groups[cid], tangents)
            continue

        if op in (TensorOp.INPUT, TensorOp.CONST, TensorOp.ENV_ARG, TensorOp.DIM_SIZE):
            continue

        if not any(aid in tangents for aid in node.args):
            continue

        if op == TensorOp.ELEMENTWISE:
            assert isinstance(node.payload, ElementwisePayload)
            arg_tans = tuple(tangents.get(aid) for aid in node.args)
            t_out = emit_scalar_jvp(em, node, node.payload.scalar_op, arg_tans)
            if t_out is not None:
                tangents[node_id] = t_out
            continue

        if op == TensorOp.BROADCAST:
            tx = tangents.get(node.args[0])
            if tx is not None:
                tangents[node_id] = em.broadcast(tx, node.shape)
            continue

        if op == TensorOp.SLICE_INNER:
            tx = tangents.get(node.args[0])
            if tx is not None:
                assert isinstance(node.payload, SliceInnerPayload)
                tangents[node_id] = em.slice_inner(
                    tx, node.payload.index_map, node.payload.out_inner
                )
            continue

        if op == TensorOp.CONCAT_INNER:
            assert isinstance(node.payload, ConcatInnerPayload)
            t_args = tuple(
                tangents[aid]
                if aid in tangents
                else em.const_fill(0.0, em.node(aid).shape, em.node(aid).dtype)
                for aid in node.args
            )
            tangents[node_id] = em.concat_inner(
                t_args, node.payload.axis, node.payload.stack, node.shape
            )
            continue

        if op == TensorOp.RESHAPE_INNER:
            tx = tangents.get(node.args[0])
            if tx is not None:
                tangents[node_id] = em.reshape_inner(tx, node.shape)
            continue

        if op == TensorOp.BATCH_PERMUTE:
            tx = tangents.get(node.args[0])
            if tx is not None:
                assert isinstance(node.payload, BatchPermutePayload)
                tangents[node_id] = em.batch_permute(tx, node.payload.perm)
            continue

        if op in (TensorOp.INNER_REDUCE_SUM, TensorOp.BATCH_REDUCE_SUM):
            tx = tangents.get(node.args[0])
            if tx is not None:
                assert isinstance(node.payload, ReducePayload)
                tangents[node_id] = em.reduce(op, tx, node.payload.axes, node.payload.keepdims)
            continue

        if op in (
            TensorOp.INNER_REDUCE_MAX,
            TensorOp.BATCH_REDUCE_MAX,
            TensorOp.INNER_REDUCE_MIN,
            TensorOp.BATCH_REDUCE_MIN,
        ):
            tx = tangents.get(node.args[0])
            if tx is not None:
                tangents[node_id] = emit_reduce_extremum_jvp(em, node, tx)
            continue

        if op == TensorOp.INNER_LOGSUMEXP:
            tx = tangents.get(node.args[0])
            if tx is not None:
                assert isinstance(node.payload, ReducePayload)
                x_id = node.args[0]
                x_shape = em.node(x_id).shape
                y_exp = expand_reduced(em, node.id, x_shape, node.payload)
                softmax = em.elem(ScalarOp.EXP, (em.elem(ScalarOp.SUB, (x_id, y_exp)),))
                weighted = em.elem(ScalarOp.MUL, (tx, softmax))
                tangents[node_id] = em.reduce(
                    TensorOp.INNER_REDUCE_SUM, weighted, node.payload.axes, node.payload.keepdims
                )
            continue

        if op == TensorOp.MATMUL:
            t_out = emit_matmul_jvp(
                em, node, tangents.get(node.args[0]), tangents.get(node.args[1])
            )
            if t_out is not None:
                tangents[node_id] = t_out
            continue

        if op == TensorOp.CHOLESKY:
            t_out = emit_cholesky_jvp(em, node, tangents.get(node.args[0]))
            if t_out is not None:
                tangents[node_id] = t_out
            continue

        if op == TensorOp.TRSM:
            t_out = emit_trsm_jvp(em, node, tangents.get(node.args[0]), tangents.get(node.args[1]))
            if t_out is not None:
                tangents[node_id] = t_out
            continue

        if op == TensorOp.LU_SOLVE:
            t_out = emit_lu_solve_jvp(
                em, node, tangents.get(node.args[0]), tangents.get(node.args[1])
            )
            if t_out is not None:
                tangents[node_id] = t_out
            continue

        if op == TensorOp.GATHER:
            t_tbl = tangents.get(node.args[0])
            if t_tbl is not None:
                tangents[node_id] = em.gather(t_tbl, node.args[1], node.shape)
            continue

        if op == TensorOp.GATHER_WINDOW:
            t_tbl = tangents.get(node.args[0])
            if t_tbl is not None:
                assert isinstance(node.payload, GatherWindowPayload)
                tangents[node_id] = em.gather_window(
                    t_tbl, node.args[1], node.payload.width, node.payload.offset, node.shape
                )
            continue

        if op == TensorOp.SCATTER_ADD:
            target_id, idx_id, values_id = node.args
            t_tgt = tangents.get(target_id)
            t_val = tangents.get(values_id)
            if t_val is not None:
                tgt_base = (
                    t_tgt
                    if t_tgt is not None
                    else em.const_fill(0.0, em.node(target_id).shape, em.node(target_id).dtype)
                )
                tangents[node_id] = em.scatter_add(tgt_base, idx_id, t_val)
            elif t_tgt is not None:
                tangents[node_id] = t_tgt
            continue

        if op == TensorOp.SCATTER_ADD_WINDOW:
            target_id, base_id, values_id = node.args
            assert isinstance(node.payload, ScatterAddWindowPayload)
            t_tgt = tangents.get(target_id)
            t_val = tangents.get(values_id)
            if t_val is not None:
                tgt_base = (
                    t_tgt
                    if t_tgt is not None
                    else em.const_fill(0.0, em.node(target_id).shape, em.node(target_id).dtype)
                )
                tangents[node_id] = em.scatter_add_window(
                    tgt_base, base_id, t_val, node.payload.width, node.payload.offset
                )
            elif t_tgt is not None:
                tangents[node_id] = t_tgt
            continue

        if op == TensorOp.SCATTER_ADD_2D:
            target_id, row_idx_id, col_idx_id, values_id = node.args
            t_tgt = tangents.get(target_id)
            t_val = tangents.get(values_id)
            if t_val is not None:
                tgt_base = (
                    t_tgt
                    if t_tgt is not None
                    else em.const_fill(0.0, em.node(target_id).shape, em.node(target_id).dtype)
                )
                tangents[node_id] = em.scatter_add_2d(tgt_base, row_idx_id, col_idx_id, t_val)
            elif t_tgt is not None:
                tangents[node_id] = t_tgt
            continue

        raise VectroUnsupportedOpError(f"Unsupported TensorOp in JVP: {op}")

    return tangents


def jvp_graph(
    graph: TensorGraph,
    output_ids: tuple[int, ...],
    wrt_node_ids: tuple[int, ...],
) -> JVPResult:
    cloned = clone_tensor_graph(graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)

    for oid in output_ids:
        em.require_float_node(oid, "JVP output")
    for wid in wrt_node_ids:
        em.require_float_node(wid, "JVP wrt")

    tangent_input_ids: list[int] = []
    seed_tangents: dict[int, int] = {}
    for wid in wrt_node_ids:
        wrt_node = em.node(wid)
        tan_id = em.add_input("__tangent", wrt_node.shape, wrt_node.dtype)
        tangent_input_ids.append(tan_id)
        prev = seed_tangents.get(wid)
        seed_tangents[wid] = tan_id if prev is None else em.elem(ScalarOp.ADD, (prev, tan_id))

    tangents = run_jvp_sweep(em, fwd_count, seed_tangents)

    tangent_output_ids: list[int] = []
    for oid in output_ids:
        t_id = tangents.get(oid)
        if t_id is None:
            out_node = em.node(oid)
            t_id = em.const_fill(0.0, out_node.shape, out_node.dtype)
        tangent_output_ids.append(t_id)

    return JVPResult(
        graph=cloned,
        output_ids=tuple(output_ids),
        tangent_input_ids=tuple(tangent_input_ids),
        tangent_output_ids=tuple(tangent_output_ids),
    )


__all__ = ["JVPResult", "jvp_graph"]
