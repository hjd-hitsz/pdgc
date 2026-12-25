from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..ir.tensor_ir import (
    CondOutPayload,
    ConstPayload,
    ElementwisePayload,
    EnvArgPayload,
    OpaqueCallPayload,
    ScalarOp,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ..runtime.cache import freeze_static_value


def _cse_key(node: TensorNode, args: tuple[int, ...]) -> Any | None:
    if node.op in (TensorOp.INPUT, TensorOp.OPAQUE_CALL):
        return None
    if node.op == TensorOp.CONST:
        payload = node.payload
        assert isinstance(payload, ConstPayload)
        return (
            TensorOp.CONST,
            node.shape,
            node.dtype,
            freeze_static_value(payload.value),
            freeze_static_value(payload.fill),
        )
    if node.op == TensorOp.ELEMENTWISE:
        payload = node.payload
        assert isinstance(payload, ElementwisePayload)
        comm_ops = (
            ScalarOp.ADD,
            ScalarOp.MUL,
            ScalarOp.MAX,
            ScalarOp.MIN,
            ScalarOp.HYPOT,
            ScalarOp.EQ,
            ScalarOp.NE,
            ScalarOp.AND,
            ScalarOp.OR,
        )
        key_args = (min(args[0], args[1]), max(args[0], args[1])) if (
            payload.scalar_op in comm_ops and len(args) == 2
        ) else args
        return (TensorOp.ELEMENTWISE, payload.scalar_op, key_args, node.shape, node.dtype)
    return (node.op, args, node.shape, node.dtype, node.payload)


def _remap_env_slots(graph: TensorGraph, slot_map: dict[int, int]) -> TensorGraph:
    new_nodes: list[TensorNode] = []
    for node in graph.nodes:
        if node.op == TensorOp.ENV_ARG:
            payload = node.payload
            assert isinstance(payload, EnvArgPayload)
            new_nodes.append(
                TensorNode(
                    node.id,
                    node.op,
                    node.args,
                    node.shape,
                    node.dtype,
                    EnvArgPayload(slot_map[payload.slot]),
                )
            )
        else:
            new_nodes.append(node)
    return TensorGraph(nodes=new_nodes, regions=list(graph.regions))


def run_cse(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    new_nodes: list[TensorNode] = []
    new_regions: list[TensorCondRegion] = []
    id_map: dict[int, int] = {}
    region_map: dict[int, int] = {}
    seen: dict[Any, int] = {}
    regions_by_id = {reg.id: reg for reg in graph.regions}

    for node in graph.nodes:
        remapped_args = tuple(id_map[a] for a in node.args)
        payload = node.payload

        if node.op == TensorOp.COND_OUT:
            assert isinstance(payload, CondOutPayload)
            if payload.region_id not in region_map:
                old_reg = regions_by_id[payload.region_id]
                dedup_env: list[int] = []
                env_lookup: dict[int, int] = {}
                slot_map: dict[int, int] = {}
                for old_slot, env_nid in enumerate(old_reg.env_ids):
                    mapped_nid = id_map[env_nid]
                    if mapped_nid not in env_lookup:
                        env_lookup[mapped_nid] = len(dedup_env)
                        dedup_env.append(mapped_nid)
                    slot_map[old_slot] = env_lookup[mapped_nid]
                t_in = _remap_env_slots(old_reg.true_graph, slot_map)
                f_in = _remap_env_slots(old_reg.false_graph, slot_map)
                t_graph, t_outs = run_cse(t_in, old_reg.true_outs)
                f_graph, f_outs = run_cse(f_in, old_reg.false_outs)
                new_rid = len(new_regions)
                new_regions.append(
                    TensorCondRegion(
                        id=new_rid,
                        pred_id=id_map[old_reg.pred_id],
                        env_ids=tuple(dedup_env),
                        true_graph=t_graph,
                        false_graph=f_graph,
                        true_outs=t_outs,
                        false_outs=f_outs,
                    )
                )
                region_map[payload.region_id] = new_rid
            payload = CondOutPayload(region_map[payload.region_id], payload.slot)

        candidate = TensorNode(
            len(new_nodes), node.op, remapped_args, node.shape, node.dtype, payload
        )
        key = _cse_key(candidate, remapped_args)
        if key is not None and key in seen:
            id_map[node.id] = seen[key]
            continue
        new_id = len(new_nodes)
        new_nodes.append(candidate)
        if key is not None:
            seen[key] = new_id
        id_map[node.id] = new_id

    return TensorGraph(nodes=new_nodes, regions=new_regions), tuple(
        id_map[oid] for oid in output_ids
    )


def _trace_branch_live(
    graph: TensorGraph,
    roots: Sequence[int],
) -> tuple[set[int], set[int]]:
    live_nodes: set[int] = set(roots)
    used_env_slots: set[int] = set()
    regions_by_id = {reg.id: reg for reg in graph.regions}
    reg_live_slots: dict[int, set[int]] = {}
    stack = list(roots)

    while stack:
        nid = stack.pop()
        node = graph.nodes[nid]
        if node.op == TensorOp.ENV_ARG:
            payload = node.payload
            assert isinstance(payload, EnvArgPayload)
            used_env_slots.add(payload.slot)
        elif node.op == TensorOp.COND_OUT:
            payload = node.payload
            assert isinstance(payload, CondOutPayload)
            reg = regions_by_id[payload.region_id]
            slots = reg_live_slots.setdefault(reg.id, set())
            if payload.slot not in slots:
                slots.add(payload.slot)
                if reg.pred_id not in live_nodes:
                    live_nodes.add(reg.pred_id)
                    stack.append(reg.pred_id)
                _, t_envs = _trace_branch_live(reg.true_graph, (reg.true_outs[payload.slot],))
                _, f_envs = _trace_branch_live(reg.false_graph, (reg.false_outs[payload.slot],))
                for eslot in t_envs | f_envs:
                    enid = reg.env_ids[eslot]
                    if enid not in live_nodes:
                        live_nodes.add(enid)
                        stack.append(enid)
        for aid in node.args:
            if aid not in live_nodes:
                live_nodes.add(aid)
                stack.append(aid)

    return live_nodes, used_env_slots


def run_dce(
    graph: TensorGraph,
    output_ids: Sequence[int],
    *,
    keep_inputs: bool = True,
) -> tuple[TensorGraph, tuple[int, ...]]:
    live_nodes: set[int] = set(output_ids)
    if keep_inputs:
        for node in graph.nodes:
            if node.op == TensorOp.INPUT:
                live_nodes.add(node.id)

    regions_by_id = {reg.id: reg for reg in graph.regions}
    live_region_slots: dict[int, set[int]] = {}
    opaque_groups: dict[int, list[int]] = {}
    for node in graph.nodes:
        if node.op == TensorOp.OPAQUE_CALL:
            payload = node.payload
            assert isinstance(payload, OpaqueCallPayload)
            opaque_groups.setdefault(payload.call_id, []).append(node.id)

    stack = list(live_nodes)
    while stack:
        nid = stack.pop()
        node = graph.nodes[nid]
        if node.op == TensorOp.COND_OUT:
            payload = node.payload
            assert isinstance(payload, CondOutPayload)
            reg = regions_by_id[payload.region_id]
            slots = live_region_slots.setdefault(reg.id, set())
            if payload.slot not in slots:
                slots.add(payload.slot)
                if reg.pred_id not in live_nodes:
                    live_nodes.add(reg.pred_id)
                    stack.append(reg.pred_id)
                _, t_envs = _trace_branch_live(reg.true_graph, (reg.true_outs[payload.slot],))
                _, f_envs = _trace_branch_live(reg.false_graph, (reg.false_outs[payload.slot],))
                for eslot in t_envs | f_envs:
                    enid = reg.env_ids[eslot]
                    if enid not in live_nodes:
                        live_nodes.add(enid)
                        stack.append(enid)
        for aid in node.args:
            if aid not in live_nodes:
                live_nodes.add(aid)
                stack.append(aid)

    new_nodes: list[TensorNode] = []
    new_regions: list[TensorCondRegion] = []
    id_map: dict[int, int] = {}
    region_remap: dict[int, tuple[int, dict[int, int]]] = {}

    for node in graph.nodes:
        if node.id not in live_nodes:
            continue
        remapped_args = tuple(id_map[a] for a in node.args)
        payload = node.payload

        if node.op == TensorOp.COND_OUT:
            assert isinstance(payload, CondOutPayload)
            rid = payload.region_id
            if rid not in region_remap:
                old_reg = regions_by_id[rid]
                kept_slots = sorted(live_region_slots[rid])
                slot_remap = {old_s: new_s for new_s, old_s in enumerate(kept_slots)}
                t_raw_outs = tuple(old_reg.true_outs[s] for s in kept_slots)
                f_raw_outs = tuple(old_reg.false_outs[s] for s in kept_slots)
                t_dce, t_outs = run_dce(old_reg.true_graph, t_raw_outs, keep_inputs=False)
                f_dce, f_outs = run_dce(old_reg.false_graph, f_raw_outs, keep_inputs=False)
                used_env: set[int] = set()
                for bn in (*t_dce.nodes, *f_dce.nodes):
                    if bn.op == TensorOp.ENV_ARG:
                        assert isinstance(bn.payload, EnvArgPayload)
                        used_env.add(bn.payload.slot)
                kept_env_slots = sorted(used_env)
                env_slot_map = {old_e: new_e for new_e, old_e in enumerate(kept_env_slots)}
                t_final = _remap_env_slots(t_dce, env_slot_map)
                f_final = _remap_env_slots(f_dce, env_slot_map)
                new_rid = len(new_regions)
                new_regions.append(
                    TensorCondRegion(
                        id=new_rid,
                        pred_id=id_map[old_reg.pred_id],
                        env_ids=tuple(id_map[old_reg.env_ids[e]] for e in kept_env_slots),
                        true_graph=t_final,
                        false_graph=f_final,
                        true_outs=t_outs,
                        false_outs=f_outs,
                    )
                )
                region_remap[rid] = (new_rid, slot_remap)
            new_rid, slot_remap = region_remap[rid]
            payload = CondOutPayload(new_rid, slot_remap[payload.slot])

        new_id = len(new_nodes)
        new_nodes.append(
            TensorNode(new_id, node.op, remapped_args, node.shape, node.dtype, payload)
        )
        id_map[node.id] = new_id

    return TensorGraph(nodes=new_nodes, regions=new_regions), tuple(
        id_map[oid] for oid in output_ids
    )


def eliminate_cse_dce(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    g1, o1 = run_cse(graph, output_ids)
    return run_dce(g1, o1, keep_inputs=True)


__all__ = ["run_cse", "run_dce", "eliminate_cse_dce"]
