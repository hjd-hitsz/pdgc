from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ...exceptions import VectroShapeError
from ...typing.shapes import HybridShape, broadcast_hybrid_shapes
from ..ir.tensor_ir import (
    BroadcastPayload,
    ConcatInnerPayload,
    CondOutPayload,
    GatherPayload,
    GatherWindowPayload,
    ReducePayload,
    ReshapeInnerPayload,
    ScanOutPayload,
    ScatterAddWindowPayload,
    SliceInnerPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TensorScanRegion,
)
from ._stencil_match import extract_base_and_offset, match_stencil_root, uniform_const


def _compute_needed_full_batch(graph: TensorGraph, output_ids: Sequence[int]) -> set[int]:
    needed: set[int] = set(output_ids)
    for reg in graph.regions:
        needed.add(reg.pred_id)
        needed.update(reg.env_ids)
    for sreg in graph.scan_regions:
        needed.update(sreg.init_ids)
        needed.update(sreg.xs_ids)
        needed.update(sreg.env_ids)
    stack = list(needed)
    while stack:
        nid = stack.pop()
        node = graph.nodes[nid]
        if node.op in (TensorOp.GATHER, TensorOp.GATHER_WINDOW):
            idx_id = node.args[1]
            if idx_id not in needed:
                needed.add(idx_id)
                stack.append(idx_id)
            continue
        for aid in node.args:
            if aid not in needed:
                needed.add(aid)
                stack.append(aid)
    return needed


def hoist_and_recognize_stencils(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    needed_full = _compute_needed_full_batch(graph, output_ids)
    new_nodes: list[TensorNode] = []
    new_regions: list[TensorCondRegion] = []
    new_scans: list[TensorScanRegion] = []
    id_map: dict[int, int] = {}
    region_map: dict[int, int] = {}
    scan_map: dict[int, int] = {}
    needed_full_new: set[int] = set()
    hoist_memo: dict[tuple[Any, ...], int] = {}
    regions_by_id = {reg.id: reg for reg in graph.regions}
    scans_by_id = {reg.id: reg for reg in graph.scan_regions}

    def emit(
        op: TensorOp,
        args: tuple[int, ...],
        shape: HybridShape,
        dtype: np.dtype,
        payload: Any,
    ) -> int:
        nid = len(new_nodes)
        new_nodes.append(TensorNode(nid, op, args, shape, dtype, payload))
        return nid

    def hoist_gather(
        src_id: int,
        is_window: bool,
        idx_id: int,
        width: int,
        offset: int,
        out_shape: HybridShape,
    ) -> int:
        key = (src_id, is_window, idx_id, width, offset)
        cached = hoist_memo.get(key)
        if cached is not None:
            return cached
        src = new_nodes[src_id]
        idx_node = new_nodes[idx_id]
        lead_dim = src.shape.dims[0] if src.shape.ndim > 0 else None
        prefix_dims = idx_node.shape.dims + ((width,) if is_window else ())
        prefix_inner_ndim = 1 if is_window else len(idx_node.shape.inner_shape)
        new_b_ndim = idx_node.shape.batch_ndim
        can_hoist = (
            src_id not in needed_full_new
            and lead_dim is not None
            and (src.shape.batch_ndim == 1 or src.shape.is_static)
        )
        result: int | None = None

        if can_hoist and src.op == TensorOp.ELEMENTWISE:
            new_args: list[int] = []
            any_g = False
            ok = True
            for aid in src.args:
                anode = new_nodes[aid]
                if anode.shape.ndim == src.shape.ndim and anode.shape.dims[0] == lead_dim:
                    a_out = HybridShape(prefix_dims + anode.shape.dims[1:])
                    new_args.append(hoist_gather(aid, is_window, idx_id, width, offset, a_out))
                    any_g = True
                elif anode.shape.ndim < src.shape.ndim or anode.shape.dims[0] == 1:
                    new_args.append(aid)
                else:
                    ok = False
                    break
            if ok and any_g:
                bc_shape = new_nodes[new_args[0]].shape
                try:
                    for aid in new_args[1:]:
                        bc_shape = broadcast_hybrid_shapes(bc_shape, new_nodes[aid].shape)
                except VectroShapeError:
                    ok = False
                if ok and bc_shape == out_shape:
                    result = emit(
                        TensorOp.ELEMENTWISE, tuple(new_args), out_shape, src.dtype, src.payload
                    )
        elif can_hoist and src.op == TensorOp.BROADCAST:
            anode = new_nodes[src.args[0]]
            if anode.shape.ndim == src.shape.ndim and anode.shape.dims[0] == lead_dim:
                a_out = HybridShape(prefix_dims + anode.shape.dims[1:])
                ga = hoist_gather(src.args[0], is_window, idx_id, width, offset, a_out)
                result = (
                    ga
                    if new_nodes[ga].shape == out_shape
                    else emit(TensorOp.BROADCAST, (ga,), out_shape, src.dtype, BroadcastPayload())
                )
        elif can_hoist and src.op == TensorOp.RESHAPE_INNER:
            anode = new_nodes[src.args[0]]
            if anode.shape.ndim >= 1 and anode.shape.dims[0] == lead_dim:
                a_out = HybridShape(prefix_dims + anode.shape.dims[1:])
                ga = hoist_gather(src.args[0], is_window, idx_id, width, offset, a_out)
                result = emit(
                    TensorOp.RESHAPE_INNER, (ga,), out_shape, src.dtype, ReshapeInnerPayload()
                )
        elif can_hoist and src.op == TensorOp.SLICE_INNER:
            assert isinstance(src.payload, SliceInnerPayload)
            anode = new_nodes[src.args[0]]
            if anode.shape.ndim >= 1 and anode.shape.dims[0] == lead_dim:
                a_out = HybridShape(prefix_dims + anode.shape.dims[1:])
                ga = hoist_gather(src.args[0], is_window, idx_id, width, offset, a_out)
                prefix_sz = width if is_window else idx_node.shape.inner_size
                a_in_sz = anode.shape.inner_size
                tiled = tuple(
                    p * a_in_sz + m for p in range(prefix_sz) for m in src.payload.index_map
                )
                result = emit(
                    TensorOp.SLICE_INNER,
                    (ga,),
                    out_shape,
                    src.dtype,
                    SliceInnerPayload(tiled, out_shape.inner_shape),
                )
        elif can_hoist and src.op == TensorOp.CONCAT_INNER:
            assert isinstance(src.payload, ConcatInnerPayload)
            if all(
                new_nodes[aid].shape.ndim >= 1 and new_nodes[aid].shape.dims[0] == lead_dim
                for aid in src.args
            ):
                new_args = [
                    hoist_gather(
                        aid,
                        is_window,
                        idx_id,
                        width,
                        offset,
                        HybridShape(prefix_dims + new_nodes[aid].shape.dims[1:]),
                    )
                    for aid in src.args
                ]
                new_ax = new_b_ndim + prefix_inner_ndim + (src.payload.axis - src.shape.batch_ndim)
                result = emit(
                    TensorOp.CONCAT_INNER,
                    tuple(new_args),
                    out_shape,
                    src.dtype,
                    ConcatInnerPayload(new_ax, src.payload.stack),
                )
        elif can_hoist and src.op in (
            TensorOp.INNER_REDUCE_SUM,
            TensorOp.INNER_REDUCE_MAX,
            TensorOp.INNER_REDUCE_MIN,
            TensorOp.INNER_LOGSUMEXP,
        ):
            assert isinstance(src.payload, ReducePayload)
            anode = new_nodes[src.args[0]]
            if anode.shape.ndim >= 1 and anode.shape.dims[0] == lead_dim:
                a_out = HybridShape(prefix_dims + anode.shape.dims[1:])
                ga = hoist_gather(src.args[0], is_window, idx_id, width, offset, a_out)
                shifted = tuple(
                    new_b_ndim + prefix_inner_ndim + (ax - src.payload.batch_ndim)
                    for ax in src.payload.axes
                )
                result = emit(
                    src.op,
                    (ga,),
                    out_shape,
                    src.dtype,
                    ReducePayload(shifted, src.payload.keepdims, new_b_ndim),
                )
        elif (
            can_hoist
            and not is_window
            and idx_node.shape.inner_shape == ()
            and src.op in (TensorOp.MATMUL, TensorOp.CHOLESKY, TensorOp.TRSM, TensorOp.LU_SOLVE)
        ):
            new_args = []
            ok = True
            any_g = False
            for aid in src.args:
                anode = new_nodes[aid]
                if anode.shape.ndim >= 1 and anode.shape.dims[0] == lead_dim:
                    a_out = HybridShape(prefix_dims + anode.shape.dims[1:])
                    new_args.append(hoist_gather(aid, False, idx_id, 0, 0, a_out))
                    any_g = True
                elif anode.shape.is_static:
                    new_args.append(aid)
                else:
                    ok = False
                    break
            if ok and any_g:
                result = emit(src.op, tuple(new_args), out_shape, src.dtype, src.payload)

        if result is None:
            if is_window:
                result = emit(
                    TensorOp.GATHER_WINDOW,
                    (src_id, idx_id),
                    out_shape,
                    src.dtype,
                    GatherWindowPayload(width, offset),
                )
            else:
                result = emit(
                    TensorOp.GATHER, (src_id, idx_id), out_shape, src.dtype, GatherPayload()
                )
        hoist_memo[key] = result
        return result

    for node in graph.nodes:
        remapped = tuple(id_map[a] for a in node.args)
        new_id: int | None = None

        if node.op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            rid = node.payload.region_id
            if rid not in scan_map:
                old_s = scans_by_id[rid]
                all_o = (*old_s.body_carry_outs, *old_s.body_y_outs)
                bg, bo = hoist_and_recognize_stencils(old_s.body_graph, all_o)
                n_c = len(old_s.body_carry_outs)
                new_srid = len(new_scans)
                new_scans.append(
                    TensorScanRegion(
                        new_srid,
                        old_s.length_dim,
                        old_s.reverse,
                        tuple(id_map[i] for i in old_s.init_ids),
                        tuple(id_map[x] for x in old_s.xs_ids),
                        tuple(id_map[e] for e in old_s.env_ids),
                        bg,
                        bo[:n_c],
                        bo[n_c:],
                    )
                )
                scan_map[rid] = new_srid
            new_id = emit(
                TensorOp.SCAN_OUT,
                (),
                node.shape,
                node.dtype,
                ScanOutPayload(scan_map[rid], node.payload.is_carry, node.payload.slot),
            )
        elif node.op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            rid = node.payload.region_id
            if rid not in region_map:
                old_r = regions_by_id[rid]
                tg, to = hoist_and_recognize_stencils(old_r.true_graph, old_r.true_outs)
                fg, fo = hoist_and_recognize_stencils(old_r.false_graph, old_r.false_outs)
                new_rid = len(new_regions)
                new_regions.append(
                    TensorCondRegion(
                        new_rid,
                        id_map[old_r.pred_id],
                        tuple(id_map[e] for e in old_r.env_ids),
                        tg,
                        fg,
                        to,
                        fo,
                    )
                )
                region_map[rid] = new_rid
            new_id = emit(
                TensorOp.COND_OUT,
                (),
                node.shape,
                node.dtype,
                CondOutPayload(region_map[rid], node.payload.slot),
            )
        elif node.op == TensorOp.CONCAT_INNER:
            assert isinstance(node.payload, ConcatInnerPayload)
            if (
                node.payload.stack
                and len(remapped) >= 1
                and all(new_nodes[aid].op == TensorOp.GATHER for aid in remapped)
            ):
                tables = [new_nodes[aid].args[0] for aid in remapped]
                parsed = [
                    extract_base_and_offset(new_nodes[aid].args[1], new_nodes)
                    for aid in remapped
                ]
                if all(t == tables[0] for t in tables) and all(p is not None for p in parsed):
                    bases = [p[0] for p in parsed if p is not None]
                    offs = [p[1] for p in parsed if p is not None]
                    width = len(offs)
                    base_id = bases[0]
                    tbl = new_nodes[tables[0]]
                    bnode = new_nodes[base_id]
                    if (
                        all(b == base_id for b in bases)
                        and node.payload.axis == bnode.shape.ndim
                        and node.shape.dims == bnode.shape.dims + (width,) + tbl.shape.dims[1:]
                        and all(offs[k] == offs[0] + k for k in range(width))
                    ):
                        new_id = hoist_gather(
                            tables[0], True, base_id, width, offs[0], node.shape
                        )
            if new_id is None:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.GATHER:
            tbl_id, idx_id = remapped
            stencil = match_stencil_root(idx_id, new_nodes)
            if stencil is not None:
                base_id, width, offset = stencil
                new_id = hoist_gather(tbl_id, True, base_id, width, offset, node.shape)
            else:
                new_id = hoist_gather(tbl_id, False, idx_id, 0, 0, node.shape)
        elif node.op == TensorOp.GATHER_WINDOW:
            assert isinstance(node.payload, GatherWindowPayload)
            tbl_id, base_id = remapped
            new_id = hoist_gather(
                tbl_id, True, base_id, node.payload.width, node.payload.offset, node.shape
            )
        elif node.op == TensorOp.SCATTER_ADD:
            tgt_id, idx_id, vals_id = remapped
            stencil = match_stencil_root(idx_id, new_nodes)
            if stencil is not None:
                base_id, width, offset = stencil
                new_id = emit(
                    TensorOp.SCATTER_ADD_WINDOW,
                    (tgt_id, base_id, vals_id),
                    node.shape,
                    node.dtype,
                    ScatterAddWindowPayload(width, offset),
                )
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        else:
            new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)

        id_map[node.id] = new_id
        if node.id in needed_full:
            needed_full_new.add(new_id)

    return TensorGraph(nodes=new_nodes, regions=new_regions, scan_regions=new_scans), tuple(
        id_map[oid] for oid in output_ids
    )


__all__ = ["uniform_const", "match_stencil_root", "hoist_and_recognize_stencils"]
