from __future__ import annotations

from collections.abc import Sequence

from ..autodiff._shape_ops import clone_tensor_graph
from ..ir.tensor_ir import (
    CondOutPayload,
    CustomADOutPayload,
    EnvArgPayload,
    OpaqueCallPayload,
    ScanOutPayload,
    TensorCondRegion,
    TensorCustomADRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TensorScanRegion,
)


def clone_custom_region(
    region: TensorCustomADRegion,
    new_id: int,
    input_ids: tuple[int, ...],
) -> TensorCustomADRegion:
    return TensorCustomADRegion(
        id=new_id,
        kind=region.kind,
        name=region.name,
        input_ids=input_ids,
        primal_graph=clone_tensor_graph(region.primal_graph),
        primal_outs=region.primal_outs,
        fwd_graph=None if region.fwd_graph is None else clone_tensor_graph(region.fwd_graph),
        fwd_primal_outs=region.fwd_primal_outs,
        fwd_res_outs=region.fwd_res_outs,
        bwd_graph=None if region.bwd_graph is None else clone_tensor_graph(region.bwd_graph),
        bwd_outs=region.bwd_outs,
        jvp_graph=None if region.jvp_graph is None else clone_tensor_graph(region.jvp_graph),
        jvp_primal_outs=region.jvp_primal_outs,
        jvp_tan_outs=region.jvp_tan_outs,
    )


def remap_env_slots(graph: TensorGraph, slot_map: dict[int, int]) -> TensorGraph:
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
    return TensorGraph(
        nodes=new_nodes,
        regions=list(graph.regions),
        custom_ad_regions=list(graph.custom_ad_regions),
        scan_regions=list(graph.scan_regions),
    )


def _trace_branch_live(
    graph: TensorGraph,
    roots: Sequence[int],
) -> tuple[set[int], set[int]]:
    live_nodes: set[int] = set(roots)
    used_env_slots: set[int] = set()
    regions_by_id = {reg.id: reg for reg in graph.regions}
    custom_by_id = {reg.id: reg for reg in graph.custom_ad_regions}
    scan_by_id = {reg.id: reg for reg in graph.scan_regions}
    reg_live_slots: dict[int, set[int]] = {}
    stack = list(roots)

    while stack:
        nid = stack.pop()
        node = graph.nodes[nid]
        if node.op == TensorOp.ENV_ARG:
            payload = node.payload
            assert isinstance(payload, EnvArgPayload)
            used_env_slots.add(payload.slot)
        elif node.op == TensorOp.CUSTOM_AD_OUT:
            payload = node.payload
            assert isinstance(payload, CustomADOutPayload)
            for iid in custom_by_id[payload.region_id].input_ids:
                if iid not in live_nodes:
                    live_nodes.add(iid)
                    stack.append(iid)
        elif node.op == TensorOp.SCAN_OUT:
            payload = node.payload
            assert isinstance(payload, ScanOutPayload)
            sreg = scan_by_id[payload.region_id]
            for dep in (*sreg.init_ids, *sreg.xs_ids, *sreg.env_ids):
                if dep not in live_nodes:
                    live_nodes.add(dep)
                    stack.append(dep)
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
    custom_by_id = {reg.id: reg for reg in graph.custom_ad_regions}
    scan_by_id = {reg.id: reg for reg in graph.scan_regions}

    stack = list(live_nodes)
    while stack:
        nid = stack.pop()
        node = graph.nodes[nid]
        if node.op == TensorOp.SCAN_OUT:
            payload = node.payload
            assert isinstance(payload, ScanOutPayload)
            sreg = scan_by_id[payload.region_id]
            for dep in (*sreg.init_ids, *sreg.xs_ids, *sreg.env_ids):
                if dep not in live_nodes:
                    live_nodes.add(dep)
                    stack.append(dep)
        elif node.op == TensorOp.CUSTOM_AD_OUT:
            payload = node.payload
            assert isinstance(payload, CustomADOutPayload)
            for iid in custom_by_id[payload.region_id].input_ids:
                if iid not in live_nodes:
                    live_nodes.add(iid)
                    stack.append(iid)
        elif node.op == TensorOp.COND_OUT:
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
    new_custom: list[TensorCustomADRegion] = []
    new_scans: list[TensorScanRegion] = []
    id_map: dict[int, int] = {}
    region_remap: dict[int, tuple[int, dict[int, int]]] = {}
    custom_remap: dict[int, int] = {}
    scan_remap: dict[int, int] = {}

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
                t_final = remap_env_slots(t_dce, env_slot_map)
                f_final = remap_env_slots(f_dce, env_slot_map)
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
        elif node.op == TensorOp.CUSTOM_AD_OUT:
            assert isinstance(payload, CustomADOutPayload)
            rid = payload.region_id
            if rid not in custom_remap:
                old = custom_by_id[rid]
                new_rid = len(new_custom)
                new_custom.append(
                    clone_custom_region(
                        old, new_rid, tuple(id_map[iid] for iid in old.input_ids)
                    )
                )
                custom_remap[rid] = new_rid
            payload = CustomADOutPayload(custom_remap[rid], payload.slot)
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(payload, ScanOutPayload)
            rid = payload.region_id
            if rid not in scan_remap:
                old_s = scan_by_id[rid]
                new_srid = len(new_scans)
                new_scans.append(
                    TensorScanRegion(
                        id=new_srid,
                        length_dim=old_s.length_dim,
                        reverse=old_s.reverse,
                        init_ids=tuple(id_map[i] for i in old_s.init_ids),
                        xs_ids=tuple(id_map[x] for x in old_s.xs_ids),
                        env_ids=tuple(id_map[e] for e in old_s.env_ids),
                        body_graph=clone_tensor_graph(old_s.body_graph),
                        body_carry_outs=old_s.body_carry_outs,
                        body_y_outs=old_s.body_y_outs,
                    )
                )
                scan_remap[rid] = new_srid
            payload = ScanOutPayload(scan_remap[rid], payload.is_carry, payload.slot)

        new_id = len(new_nodes)
        new_nodes.append(
            TensorNode(new_id, node.op, remapped_args, node.shape, node.dtype, payload)
        )
        id_map[node.id] = new_id

    return TensorGraph(
        nodes=new_nodes,
        regions=new_regions,
        custom_ad_regions=new_custom,
        scan_regions=new_scans,
    ), tuple(id_map[oid] for oid in output_ids)


__all__ = ["clone_custom_region", "remap_env_slots", "run_dce"]
