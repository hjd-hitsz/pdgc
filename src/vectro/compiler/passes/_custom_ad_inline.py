from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ...exceptions import VectroCompileError
from ..autodiff._custom_ad import splice_subgraph
from ..autodiff._graph_ops import GraphEmitter
from ..ir.tensor_ir import (
    CondOutPayload,
    CustomADOutPayload,
    ScanOutPayload,
    TensorGraph,
    TensorOp,
    TensorScanRegion,
)


def _rewrite_graph(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...], dict[int, int]]:
    cond_rewrites: dict[int, tuple[TensorGraph, tuple[int, ...], TensorGraph, tuple[int, ...]]]
    cond_rewrites = {}
    for reg in graph.regions:
        tg, to, _ = _rewrite_graph(reg.true_graph, reg.true_outs)
        fg, fo, _ = _rewrite_graph(reg.false_graph, reg.false_outs)
        cond_rewrites[reg.id] = (tg, to, fg, fo)
    primal_rewrites: dict[int, tuple[TensorGraph, tuple[int, ...]]] = {}
    for reg in graph.custom_ad_regions:
        pg, po, _ = _rewrite_graph(reg.primal_graph, reg.primal_outs)
        primal_rewrites[reg.id] = (pg, po)
    scan_rewrites: dict[int, tuple[TensorGraph, tuple[int, ...], tuple[int, ...]]] = {}
    for reg in graph.scan_regions:
        all_o = (*reg.body_carry_outs, *reg.body_y_outs)
        bg, bo, _ = _rewrite_graph(reg.body_graph, all_o)
        n_c = len(reg.body_carry_outs)
        scan_rewrites[reg.id] = (bg, bo[:n_c], bo[n_c:])

    out = TensorGraph()
    em = GraphEmitter(out)
    id_map: dict[int, int] = {}
    cond_map: dict[int, int] = {}
    scan_map: dict[int, int] = {}
    spliced: dict[int, tuple[dict[int, int], tuple[int, ...]]] = {}
    for node in graph.nodes:
        op = node.op
        if op == TensorOp.STOP_GRADIENT:
            if not node.args:
                raise VectroCompileError("STOP_GRADIENT node missing argument")
            id_map[node.id] = id_map[node.args[0]]
            continue
        if op == TensorOp.CUSTOM_AD_OUT:
            payload = node.payload
            assert isinstance(payload, CustomADOutPayload)
            rid = payload.region_id
            if rid not in primal_rewrites:
                raise VectroCompileError(f"Unknown custom AD region id {rid}")
            if rid not in spliced:
                reg = next(r for r in graph.custom_ad_regions if r.id == rid)
                pg, po = primal_rewrites[rid]
                mapped_inputs = tuple(id_map[iid] for iid in reg.input_ids)
                sub_map = splice_subgraph(em, pg, mapped_inputs)
                spliced[rid] = (sub_map, po)
            sub_map, po = spliced[rid]
            if payload.slot < 0 or payload.slot >= len(po):
                raise VectroCompileError(
                    f"CUSTOM_AD_OUT slot {payload.slot} out of range for region {rid}"
                )
            id_map[node.id] = sub_map[po[payload.slot]]
            continue
        remapped = tuple(id_map[aid] for aid in node.args)
        payload: Any = node.payload
        if op == TensorOp.SCAN_OUT:
            assert isinstance(payload, ScanOutPayload)
            rid = payload.region_id
            if rid not in scan_map:
                old_s = next(r for r in graph.scan_regions if r.id == rid)
                bg, bc, by = scan_rewrites[rid]
                new_srid = len(out.scan_regions)
                out.scan_regions.append(
                    TensorScanRegion(
                        id=new_srid,
                        length_dim=old_s.length_dim,
                        reverse=old_s.reverse,
                        init_ids=tuple(id_map[i] for i in old_s.init_ids),
                        xs_ids=tuple(id_map[x] for x in old_s.xs_ids),
                        env_ids=tuple(id_map[e] for e in old_s.env_ids),
                        body_graph=bg,
                        body_carry_outs=bc,
                        body_y_outs=by,
                    )
                )
                scan_map[rid] = new_srid
            payload = ScanOutPayload(scan_map[rid], payload.is_carry, payload.slot)
        elif op == TensorOp.COND_OUT:
            assert isinstance(payload, CondOutPayload)
            rid = payload.region_id
            if rid not in cond_map:
                old = next(r for r in graph.regions if r.id == rid)
                tg, to, fg, fo = cond_rewrites[rid]
                cond_map[rid] = em.add_region(
                    id_map[old.pred_id],
                    tuple(id_map[eid] for eid in old.env_ids),
                    tg,
                    fg,
                    to,
                    fo,
                )
            payload = CondOutPayload(cond_map[rid], payload.slot)
        new_id = em.add_node(op, remapped, node.shape, node.dtype, payload)
        id_map[node.id] = new_id
    return out, tuple(id_map[oid] for oid in output_ids), id_map


def inline_custom_ad_graph(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    rewritten, outs, _ = _rewrite_graph(graph, output_ids)
    return rewritten, outs


__all__ = ["inline_custom_ad_graph"]
