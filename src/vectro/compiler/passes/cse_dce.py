from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..autodiff._shape_ops import clone_tensor_graph
from ..ir.tensor_ir import (
    CondOutPayload,
    ConstPayload,
    CustomADOutPayload,
    ElementwisePayload,
    ScalarOp,
    ScanOutPayload,
    TensorCondRegion,
    TensorCustomADRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TensorScanRegion,
)
from ..runtime.cache import freeze_static_value
from ._dce import clone_custom_region, remap_env_slots, run_dce


def _cse_key(node: TensorNode, args: tuple[int, ...]) -> Any | None:
    if node.op in (
        TensorOp.INPUT,
        TensorOp.OPAQUE_CALL,
        TensorOp.CUSTOM_AD_OUT,
        TensorOp.SCAN_OUT,
    ):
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


def run_cse(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    new_nodes: list[TensorNode] = []
    new_regions: list[TensorCondRegion] = []
    new_custom: list[TensorCustomADRegion] = []
    new_scans: list[TensorScanRegion] = []
    id_map: dict[int, int] = {}
    region_map: dict[int, int] = {}
    custom_map: dict[int, int] = {}
    scan_map: dict[int, int] = {}
    seen: dict[Any, int] = {}
    regions_by_id = {reg.id: reg for reg in graph.regions}
    custom_by_id = {reg.id: reg for reg in graph.custom_ad_regions}
    scan_by_id = {reg.id: reg for reg in graph.scan_regions}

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
                t_in = remap_env_slots(old_reg.true_graph, slot_map)
                f_in = remap_env_slots(old_reg.false_graph, slot_map)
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
        elif node.op == TensorOp.CUSTOM_AD_OUT:
            assert isinstance(payload, CustomADOutPayload)
            rid = payload.region_id
            if rid not in custom_map:
                old = custom_by_id[rid]
                new_rid = len(new_custom)
                new_custom.append(
                    clone_custom_region(
                        old, new_rid, tuple(id_map[iid] for iid in old.input_ids)
                    )
                )
                custom_map[rid] = new_rid
            payload = CustomADOutPayload(custom_map[rid], payload.slot)
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(payload, ScanOutPayload)
            rid = payload.region_id
            if rid not in scan_map:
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
                scan_map[rid] = new_srid
            payload = ScanOutPayload(scan_map[rid], payload.is_carry, payload.slot)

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

    return TensorGraph(
        nodes=new_nodes,
        regions=new_regions,
        custom_ad_regions=new_custom,
        scan_regions=new_scans,
    ), tuple(id_map[oid] for oid in output_ids)


def eliminate_cse_dce(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    g1, o1 = run_cse(graph, output_ids)
    return run_dce(g1, o1, keep_inputs=True)


__all__ = ["run_cse", "run_dce", "eliminate_cse_dce"]
