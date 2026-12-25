from __future__ import annotations

from collections.abc import Callable

from ..ir.tensor_ir import EnvArgPayload, TensorGraph, TensorOp
from ._graph_ops import GraphEmitter
from ._shape_ops import clone_tensor_graph


def emit_cond_jvp(
    em: GraphEmitter,
    region_id: int,
    slot_nodes: dict[int, int],
    tangents: dict[int, int],
    run_jvp: Callable[..., dict[int, int]],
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
        branch_tans = run_jvp(
            b_em, branch_fwd_count, branch_seeds, output_ids=branch_outs
        )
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


