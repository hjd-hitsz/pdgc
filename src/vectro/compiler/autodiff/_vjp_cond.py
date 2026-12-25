from __future__ import annotations

from collections.abc import Callable

from ..ir.tensor_ir import EnvArgPayload, ScalarOp, TensorGraph, TensorOp
from ._custom_ad import _accumulate
from ._graph_ops import GraphEmitter
from ._shape_ops import clone_tensor_graph


def emit_cond_vjp(
    em: GraphEmitter,
    region_id: int,
    slot_nodes: dict[int, int],
    cotangents: dict[int, int],
    active: set[int],
    run_vjp: Callable[[GraphEmitter, int, dict[int, int], set[int]], dict[int, int]],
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
        branch_cots = run_vjp(b_em, branch_fwd_count, branch_seeds, branch_wrt)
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


__all__ = ["emit_cond_vjp"]
