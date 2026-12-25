from __future__ import annotations

from collections.abc import Callable

from ...exceptions import VectroCompileError, VectroShapeError, VectroTypeError
from ...typing.dtypes import is_float_dtype
from ..ir.tensor_ir import (
    CondOutPayload,
    CustomADOutPayload,
    EnvArgPayload,
    OpaqueCallPayload,
    ScalarOp,
    ScanOutPayload,
    TensorCustomADRegion,
    TensorGraph,
    TensorOp,
    TensorScanRegion,
)
from ._graph_ops import GraphEmitter
from ._shape_ops import clone_tensor_graph


def _zero(em: GraphEmitter, node_id: int) -> int:
    node = em.node(node_id)
    fill = 0.0 if is_float_dtype(node.dtype) else 0
    return em.const_fill(fill, node.shape, node.dtype)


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


def splice_subgraph(
    em: GraphEmitter,
    sub_graph: TensorGraph,
    env_node_ids: tuple[int, ...],
) -> dict[int, int]:
    base_custom = len(em.graph.custom_ad_regions)
    custom_map = {
        region.id: base_custom + idx for idx, region in enumerate(sub_graph.custom_ad_regions)
    }
    base_scan = len(em.graph.scan_regions)
    scan_map = {
        region.id: base_scan + idx for idx, region in enumerate(sub_graph.scan_regions)
    }
    cond_regs = {region.id: region for region in sub_graph.regions}
    cond_map: dict[int, int] = {}
    call_map: dict[int, int] = {}
    id_map: dict[int, int] = {}

    for node in sub_graph.nodes:
        payload = node.payload
        if node.op == TensorOp.ENV_ARG:
            assert isinstance(payload, EnvArgPayload)
            if payload.slot < 0 or payload.slot >= len(env_node_ids):
                raise VectroShapeError(
                    f"Subgraph ENV_ARG slot {payload.slot} out of range for "
                    f"{len(env_node_ids)} values"
                )
            env_id = env_node_ids[payload.slot]
            env_node = em.node(env_id)
            if env_node.dtype != node.dtype:
                raise VectroTypeError(
                    f"Subgraph ENV_ARG slot {payload.slot} dtype mismatch: "
                    f"{node.dtype} vs {env_node.dtype}"
                )
            if env_node.shape != node.shape:
                raise VectroShapeError(
                    f"Subgraph ENV_ARG slot {payload.slot} shape mismatch: "
                    f"{node.shape.dims} vs {env_node.shape.dims}"
                )
            id_map[node.id] = env_id
            continue
        remapped = tuple(id_map[aid] for aid in node.args)
        if node.op == TensorOp.CUSTOM_AD_OUT:
            assert isinstance(payload, CustomADOutPayload)
            if payload.region_id not in custom_map:
                raise VectroCompileError(
                    f"Unknown custom AD region id {payload.region_id} in subgraph"
                )
            payload = CustomADOutPayload(custom_map[payload.region_id], payload.slot)
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(payload, ScanOutPayload)
            if payload.region_id not in scan_map:
                raise VectroCompileError(
                    f"Unknown scan region id {payload.region_id} in subgraph"
                )
            payload = ScanOutPayload(
                scan_map[payload.region_id], payload.is_carry, payload.slot
            )
        elif node.op == TensorOp.OPAQUE_CALL:
            assert isinstance(payload, OpaqueCallPayload)
            if payload.call_id not in call_map:
                call_map[payload.call_id] = em.next_call_id()
            payload = OpaqueCallPayload(
                payload.custom_op, call_map[payload.call_id], payload.out_slot
            )
        elif node.op == TensorOp.COND_OUT:
            assert isinstance(payload, CondOutPayload)
            if payload.region_id not in cond_map:
                old = cond_regs[payload.region_id]
                new_rid = em.add_region(
                    id_map[old.pred_id],
                    tuple(id_map[eid] for eid in old.env_ids),
                    clone_tensor_graph(old.true_graph),
                    clone_tensor_graph(old.false_graph),
                    old.true_outs,
                    old.false_outs,
                )
                cond_map[payload.region_id] = new_rid
            payload = CondOutPayload(cond_map[payload.region_id], payload.slot)
        new_id = em.add_node(node.op, remapped, node.shape, node.dtype, payload)
        id_map[node.id] = new_id

    for region in sub_graph.custom_ad_regions:
        new_rid = custom_map[region.id]
        cloned = TensorCustomADRegion(
            id=new_rid,
            kind=region.kind,
            name=region.name,
            input_ids=tuple(id_map[iid] for iid in region.input_ids),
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
        if new_rid != len(em.graph.custom_ad_regions):
            raise VectroCompileError("Custom AD region splice order mismatch")
        em.graph.custom_ad_regions.append(cloned)
    for region in sub_graph.scan_regions:
        new_rid = scan_map[region.id]
        cloned_scan = TensorScanRegion(
            id=new_rid,
            length_dim=region.length_dim,
            reverse=region.reverse,
            init_ids=tuple(id_map[iid] for iid in region.init_ids),
            xs_ids=tuple(id_map[xid] for xid in region.xs_ids),
            env_ids=tuple(id_map[eid] for eid in region.env_ids),
            body_graph=clone_tensor_graph(region.body_graph),
            body_carry_outs=region.body_carry_outs,
            body_y_outs=region.body_y_outs,
        )
        if new_rid != len(em.graph.scan_regions):
            raise VectroCompileError("Scan region splice order mismatch")
        em.graph.scan_regions.append(cloned_scan)
    return id_map



def ancestor_ids(graph: TensorGraph, output_ids: tuple[int, ...]) -> set[int]:
    regions_by_id = {region.id: region for region in graph.regions}
    custom_by_id = {region.id: region for region in graph.custom_ad_regions}
    scan_by_id = {region.id: region for region in graph.scan_regions}
    seen = set(output_ids)
    stack = list(output_ids)
    while stack:
        node = graph.nodes[stack.pop()]
        deps = list(node.args)
        if node.op == TensorOp.COND_OUT:
            payload = node.payload
            assert isinstance(payload, CondOutPayload)
            region = regions_by_id[payload.region_id]
            deps.append(region.pred_id)
            deps.extend(region.env_ids)
        elif node.op == TensorOp.CUSTOM_AD_OUT:
            payload = node.payload
            assert isinstance(payload, CustomADOutPayload)
            deps.extend(custom_by_id[payload.region_id].input_ids)
        elif node.op == TensorOp.SCAN_OUT:
            payload = node.payload
            assert isinstance(payload, ScanOutPayload)
            reg = scan_by_id[payload.region_id]
            deps.extend(reg.init_ids)
            deps.extend(reg.xs_ids)
            deps.extend(reg.env_ids)
        for dep in deps:
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return seen

def emit_custom_vjp_vjp(
    em: GraphEmitter,
    region_id: int,
    slot_nodes: dict[int, int],
    cotangents: dict[int, int],
    active: set[int],
) -> None:
    region = em.graph.custom_ad_regions[region_id]
    if region.kind != "custom_vjp":
        raise VectroCompileError(f"Expected custom_vjp region, got {region.kind!r}")
    if region.fwd_graph is None or region.bwd_graph is None:
        raise VectroCompileError(f"custom_vjp {region.name!r} is missing defvjp rules")
    if not any(iid in active for iid in region.input_ids):
        return
    if not any(sid in cotangents for sid in slot_nodes.values()):
        return
    fwd_ids = splice_subgraph(em, region.fwd_graph, region.input_ids)
    res_ids = tuple(fwd_ids[oid] for oid in region.fwd_res_outs)
    n_out = len(region.primal_outs)
    cot_ids: list[int] = []
    for slot in range(n_out):
        if slot not in slot_nodes:
            raise VectroShapeError(f"Missing custom_vjp output slot {slot} for {region.name!r}")
        slot_node_id = slot_nodes[slot]
        cid = cotangents.get(slot_node_id)
        if cid is None:
            cid = _zero(em, slot_node_id)
        cot_ids.append(cid)
    bwd_ids = splice_subgraph(em, region.bwd_graph, (*res_ids, *cot_ids))
    if len(region.bwd_outs) != len(region.input_ids):
        raise VectroCompileError(
            f"custom_vjp {region.name!r} bwd_outs length mismatch: "
            f"{len(region.bwd_outs)} vs {len(region.input_ids)}"
        )
    for i, input_id in enumerate(region.input_ids):
        if input_id not in active or not is_float_dtype(em.node(input_id).dtype):
            continue
        out_id = region.bwd_outs[i]
        if out_id is None:
            continue
        _accumulate(em, cotangents, input_id, bwd_ids[out_id])


def emit_custom_jvp_jvp(
    em: GraphEmitter,
    region_id: int,
    slot_nodes: dict[int, int],
    tangents: dict[int, int],
) -> None:
    region = em.graph.custom_ad_regions[region_id]
    if region.kind != "custom_jvp":
        raise VectroCompileError(f"Expected custom_jvp region, got {region.kind!r}")
    if region.jvp_graph is None:
        raise VectroCompileError(f"custom_jvp {region.name!r} is missing defjvp rule")
    if not any(iid in tangents for iid in region.input_ids):
        return
    tan_ids: list[int] = []
    for input_id in region.input_ids:
        tid = tangents.get(input_id)
        if tid is None:
            tid = _zero(em, input_id)
        tan_ids.append(tid)
    id_map = splice_subgraph(em, region.jvp_graph, (*region.input_ids, *tan_ids))
    for slot, slot_node_id in slot_nodes.items():
        if slot < 0 or slot >= len(region.jvp_tan_outs):
            raise VectroShapeError(
                f"custom_jvp {region.name!r} slot {slot} out of range "
                f"for {len(region.jvp_tan_outs)} outputs"
            )
        tangents[slot_node_id] = id_map[region.jvp_tan_outs[slot]]


def emit_custom_jvp_vjp(
    em: GraphEmitter,
    region_id: int,
    slot_nodes: dict[int, int],
    cotangents: dict[int, int],
    active: set[int],
    run_vjp: Callable[
        [GraphEmitter, int, dict[int, int], set[int]], dict[int, int]
    ],
) -> None:
    region = em.graph.custom_ad_regions[region_id]
    if region.kind != "custom_jvp":
        raise VectroCompileError(f"Expected custom_jvp region, got {region.kind!r}")
    if region.jvp_graph is None:
        raise VectroCompileError(f"custom_jvp {region.name!r} is missing defjvp rule")
    if not any(iid in active for iid in region.input_ids):
        return
    if not any(sid in cotangents for sid in slot_nodes.values()):
        return
    n_in = len(region.input_ids)
    base_slots = 2 * n_in
    cloned = clone_tensor_graph(region.jvp_graph)
    fwd_count = len(cloned.nodes)
    em_j = GraphEmitter(cloned)
    n_out = len(region.primal_outs)
    seeds: dict[int, int] = {}
    cot_outer: list[int] = []
    for slot in range(n_out):
        if slot not in slot_nodes:
            raise VectroShapeError(f"Missing custom_jvp output slot {slot} for {region.name!r}")
        slot_node_id = slot_nodes[slot]
        cid = cotangents.get(slot_node_id)
        if cid is None:
            cid = _zero(em, slot_node_id)
            cot_outer.append(cid)
            continue
        cot_outer.append(cid)
        tan_out_id = region.jvp_tan_outs[slot]
        tan_node = em_j.node(tan_out_id)
        env_node = em_j.add_env_arg(base_slots + slot, tan_node.shape, tan_node.dtype)
        prev = seeds.get(tan_out_id)
        seeds[tan_out_id] = (
            env_node if prev is None else em_j.elem(ScalarOp.ADD, (prev, env_node))
        )
    if not seeds:
        return
    env_by_slot: dict[int, int] = {}
    for node in cloned.nodes:
        if node.op == TensorOp.ENV_ARG:
            payload = node.payload
            assert isinstance(payload, EnvArgPayload)
            env_by_slot[payload.slot] = node.id
    tan_env_ids: list[int] = []
    for i in range(n_in):
        slot = n_in + i
        if slot not in env_by_slot:
            raise VectroShapeError(
                f"custom_jvp {region.name!r} jvp_graph missing tangent ENV_ARG slot {slot}"
            )
        tan_env_ids.append(env_by_slot[slot])
    grads = run_vjp(em_j, fwd_count, seeds, set(tan_env_ids))
    zero_tans = [_zero(em, input_id) for input_id in region.input_ids]
    id_map = splice_subgraph(em, cloned, (*region.input_ids, *zero_tans, *cot_outer))
    for i, input_id in enumerate(region.input_ids):
        if input_id not in active or not is_float_dtype(em.node(input_id).dtype):
            continue
        gid = grads.get(tan_env_ids[i])
        if gid is None:
            continue
        _accumulate(em, cotangents, input_id, id_map[gid])


__all__ = [
    "splice_subgraph",
    "emit_custom_vjp_vjp",
    "emit_custom_jvp_jvp",
    "emit_custom_jvp_vjp",
    "ancestor_ids",
]
