from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import prod

from ...exceptions import PDGCCompileError, PDGCShapeError, PDGCUnsupportedOpError
from ...typing.shapes import HybridShape, SymDim
from ..autodiff._graph_ops import GraphEmitter
from ..ir.tensor_ir import (
    AffineScatterAddPayload,
    AffineSlicePayload,
    BatchPermutePayload,
    ConcatInnerPayload,
    CondOutPayload,
    CustomADOutPayload,
    EnvArgPayload,
    GatherWindowPayload,
    InputPayload,
    OpaqueCallPayload,
    ReducePayload,
    ScanOutPayload,
    TensorGraph,
    TensorOp,
)
from ._vmap_regions import (
    lift_cond_region,
    lift_custom_region,
    lift_scan_region,
    prepend_batch,
    swap_leading_two,
)


def _broadcast_mapped(
    em: GraphEmitter,
    src_id: int,
    orig_src_shape: HybridShape,
    orig_tgt_shape: HybridShape,
    batch_dim: int | SymDim,
) -> int:
    target = prepend_batch(batch_dim, orig_tgt_shape)
    cur_shape = em.node(src_id).shape
    if cur_shape == target:
        return src_id
    pad = orig_tgt_shape.ndim - orig_src_shape.ndim
    if pad < 0:
        raise PDGCShapeError(
            f"Cannot vmap-broadcast shape {orig_src_shape.dims} to {orig_tgt_shape.dims}"
        )
    if pad == 0:
        return em.broadcast(src_id, target)
    if orig_src_shape.is_static:
        padded = HybridShape((batch_dim, *((1,) * pad), *orig_src_shape.dims))
        reshaped = em.reshape_inner(src_id, padded)
        return em.broadcast(reshaped, target)
    prefix = orig_tgt_shape.dims[:pad]
    pre_shape = HybridShape((*prefix, batch_dim, *orig_src_shape.dims))
    bcast = em.broadcast(src_id, pre_shape)
    b_ndim = pre_shape.batch_ndim
    if pad >= b_ndim:
        raise PDGCShapeError(
            f"Cannot permute vmap batch axis across static dims in {pre_shape.dims}"
        )
    perm = (pad, *range(pad), *range(pad + 1, b_ndim))
    moved = em.batch_permute(bcast, perm)
    if em.node(moved).shape == target:
        return moved
    return em.broadcast(moved, target)


def lift_graph_vmap(
    graph: TensorGraph,
    output_ids: Sequence[int],
    batch_dim: int | SymDim,
    mapped_env_slots: set[int],
) -> tuple[TensorGraph, tuple[int, ...], tuple[bool, ...]]:
    out = TensorGraph()
    em = GraphEmitter(out)
    id_map: dict[int, int] = {}
    mapped: set[int] = set()
    cond_by_id = {reg.id: reg for reg in graph.regions}
    custom_by_id = {reg.id: reg for reg in graph.custom_ad_regions}
    scan_by_id = {reg.id: reg for reg in graph.scan_regions}
    cond_lifted: dict[int, tuple[int, tuple[bool, ...]]] = {}
    custom_lifted: dict[int, tuple[int, bool]] = {}
    scan_lifted: dict[
        int,
        tuple[
            int | None,
            tuple[int, ...] | None,
            tuple[int, ...] | None,
            tuple[bool, ...],
            tuple[bool, ...],
        ],
    ] = {}

    def ensure_mapped(old_nid: int) -> int:
        new_nid = id_map[old_nid]
        if old_nid in mapped:
            return new_nid
        return em.broadcast(new_nid, prepend_batch(batch_dim, graph.nodes[old_nid].shape))

    for node in graph.nodes:
        op = node.op
        payload = node.payload

        if op == TensorOp.ENV_ARG:
            assert isinstance(payload, EnvArgPayload)
            if payload.slot in mapped_env_slots:
                nid = em.add_env_arg(
                    payload.slot, prepend_batch(batch_dim, node.shape), node.dtype
                )
                mapped.add(node.id)
            else:
                nid = em.add_env_arg(payload.slot, node.shape, node.dtype)
            id_map[node.id] = nid
            continue

        if op in (TensorOp.INPUT, TensorOp.CONST, TensorOp.DIM_SIZE):
            if op == TensorOp.INPUT:
                assert isinstance(payload, InputPayload)
            id_map[node.id] = em.add_node(op, (), node.shape, node.dtype, payload)
            continue

        if op == TensorOp.COND_OUT:
            assert isinstance(payload, CondOutPayload)
            rid = payload.region_id
            if rid not in cond_lifted:
                cond_lifted[rid] = lift_cond_region(
                    em, cond_by_id[rid], id_map, mapped, batch_dim, lift_graph_vmap
                )
            new_rid, slot_flags = cond_lifted[rid]
            is_m = slot_flags[payload.slot]
            sh = prepend_batch(batch_dim, node.shape) if is_m else node.shape
            id_map[node.id] = em.add_cond_out(new_rid, payload.slot, sh, node.dtype)
            if is_m:
                mapped.add(node.id)
            continue

        if op == TensorOp.CUSTOM_AD_OUT:
            assert isinstance(payload, CustomADOutPayload)
            rid = payload.region_id
            if rid not in custom_lifted:
                old = custom_by_id[rid]
                in_m = {slot for slot, iid in enumerate(old.input_ids) if iid in mapped}
                new_in_ids = tuple(id_map[iid] for iid in old.input_ids)
                new_rid = len(out.custom_ad_regions)
                if in_m:
                    out.custom_ad_regions.append(
                        lift_custom_region(
                            old, new_rid, new_in_ids, in_m, batch_dim, lift_graph_vmap
                        )
                    )
                    custom_lifted[rid] = (new_rid, True)
                else:
                    out.custom_ad_regions.append(replace(old, id=new_rid, input_ids=new_in_ids))
                    custom_lifted[rid] = (new_rid, False)
            new_rid, is_m = custom_lifted[rid]
            sh = prepend_batch(batch_dim, node.shape) if is_m else node.shape
            id_map[node.id] = em.add_node(
                TensorOp.CUSTOM_AD_OUT,
                (),
                sh,
                node.dtype,
                CustomADOutPayload(new_rid, payload.slot),
            )
            if is_m:
                mapped.add(node.id)
            continue

        if op == TensorOp.SCAN_OUT:
            assert isinstance(payload, ScanOutPayload)
            rid = payload.region_id
            if rid not in scan_lifted:
                scan_lifted[rid] = lift_scan_region(
                    em, scan_by_id[rid], id_map, mapped, batch_dim, lift_graph_vmap
                )
            new_rid, unrolled_c, unrolled_y, c_flags, y_flags = scan_lifted[rid]
            if new_rid is None:
                assert unrolled_c is not None and unrolled_y is not None
                if payload.is_carry:
                    is_m = c_flags[payload.slot]
                    nid = unrolled_c[payload.slot]
                else:
                    is_m = y_flags[payload.slot]
                    nid = unrolled_y[payload.slot]
            elif payload.is_carry:
                is_m = c_flags[payload.slot]
                sh = prepend_batch(batch_dim, node.shape) if is_m else node.shape
                nid = em.add_node(
                    TensorOp.SCAN_OUT,
                    (),
                    sh,
                    node.dtype,
                    ScanOutPayload(new_rid, True, payload.slot),
                )
            else:
                is_m = y_flags[payload.slot]
                if is_m:
                    scan_sh = HybridShape((node.shape.dims[0], batch_dim, *node.shape.dims[1:]))
                    raw_nid = em.add_node(
                        TensorOp.SCAN_OUT,
                        (),
                        scan_sh,
                        node.dtype,
                        ScanOutPayload(new_rid, False, payload.slot),
                    )
                    nid = swap_leading_two(em, raw_nid)
                else:
                    nid = em.add_node(
                        TensorOp.SCAN_OUT,
                        (),
                        node.shape,
                        node.dtype,
                        ScanOutPayload(new_rid, False, payload.slot),
                    )
            id_map[node.id] = nid
            if is_m:
                mapped.add(node.id)
            continue

        if not any(aid in mapped for aid in node.args):
            remapped = tuple(id_map[aid] for aid in node.args)
            id_map[node.id] = em.add_node(op, remapped, node.shape, node.dtype, payload)
            continue

        lifted_shape = prepend_batch(batch_dim, node.shape)
        if op == TensorOp.ELEMENTWISE:
            lifted_args = tuple(
                id_map[aid]
                if (aid in mapped and em.node(id_map[aid]).shape == lifted_shape)
                else (
                    _broadcast_mapped(
                        em, id_map[aid], graph.nodes[aid].shape, node.shape, batch_dim
                    )
                    if aid in mapped
                    else em.broadcast(id_map[aid], lifted_shape)
                )
                for aid in node.args
            )
            id_map[node.id] = em.add_node(op, lifted_args, lifted_shape, node.dtype, payload)
        elif op == TensorOp.BROADCAST:
            src = node.args[0]
            id_map[node.id] = _broadcast_mapped(
                em, id_map[src], graph.nodes[src].shape, node.shape, batch_dim
            )
        elif op in (TensorOp.SLICE_INNER, TensorOp.RESHAPE_INNER, TensorOp.STOP_GRADIENT):
            id_map[node.id] = em.add_node(
                op, (id_map[node.args[0]],), lifted_shape, node.dtype, payload
            )
        elif op == TensorOp.AFFINE_SLICE:
            assert isinstance(payload, AffineSlicePayload)
            new_ap = (
                AffineSlicePayload(
                    offset=payload.offset,
                    out_inner=(batch_dim, *payload.out_inner),
                    strides=(graph.nodes[node.args[0]].shape.inner_size, *payload.strides),
                )
                if isinstance(batch_dim, int) and node.shape.is_static
                else payload
            )
            id_map[node.id] = em.add_node(
                op, (id_map[node.args[0]],), lifted_shape, node.dtype, new_ap
            )
        elif op == TensorOp.AFFINE_SCATTER_ADD:
            assert isinstance(payload, AffineScatterAddPayload)
            new_sp = (
                AffineScatterAddPayload(
                    offset=payload.offset,
                    target_inner=(batch_dim, *payload.target_inner),
                    strides=(prod(payload.target_inner), *payload.strides),
                )
                if isinstance(batch_dim, int) and node.shape.is_static
                else payload
            )
            id_map[node.id] = em.add_node(
                op, (id_map[node.args[0]],), lifted_shape, node.dtype, new_sp
            )
        elif op == TensorOp.CONCAT_INNER:
            assert isinstance(payload, ConcatInnerPayload)
            lifted_args = tuple(ensure_mapped(aid) for aid in node.args)
            new_p = ConcatInnerPayload(axis=payload.axis + 1, stack=payload.stack)
            id_map[node.id] = em.add_node(op, lifted_args, lifted_shape, node.dtype, new_p)
        elif op == TensorOp.BATCH_PERMUTE:
            assert isinstance(payload, BatchPermutePayload)
            new_perm = (0, *(p + 1 for p in payload.perm))
            id_map[node.id] = em.add_node(
                op, (id_map[node.args[0]],), lifted_shape, node.dtype, BatchPermutePayload(new_perm)
            )
        elif op in (
            TensorOp.INNER_REDUCE_SUM,
            TensorOp.INNER_REDUCE_MAX,
            TensorOp.INNER_REDUCE_MIN,
            TensorOp.INNER_LOGSUMEXP,
            TensorOp.BATCH_REDUCE_SUM,
            TensorOp.BATCH_REDUCE_MAX,
            TensorOp.BATCH_REDUCE_MIN,
        ):
            assert isinstance(payload, ReducePayload)
            new_p = ReducePayload(
                axes=tuple(a + 1 for a in payload.axes),
                keepdims=payload.keepdims,
                batch_ndim=payload.batch_ndim + 1,
            )
            id_map[node.id] = em.add_node(
                op, (id_map[node.args[0]],), lifted_shape, node.dtype, new_p
            )
        elif op in (TensorOp.MATMUL, TensorOp.CHOLESKY, TensorOp.TRSM, TensorOp.LU_SOLVE):
            lifted_args = []
            out_b_rank = node.shape.ndim - 2
            for aid in node.args:
                if aid in mapped:
                    orig_a = graph.nodes[aid].shape
                    a_b_rank = (
                        orig_a.ndim - 2
                        if (op != TensorOp.MATMUL or orig_a.ndim >= 2)
                        else max(orig_a.ndim - 1, 0)
                    )
                    if out_b_rank > a_b_rank:
                        tgt_dims = (*node.shape.dims[:out_b_rank], *orig_a.dims[a_b_rank:])
                        tgt_arg = HybridShape(tgt_dims)
                        lifted_args.append(
                            _broadcast_mapped(em, id_map[aid], orig_a, tgt_arg, batch_dim)
                        )
                    else:
                        lifted_args.append(id_map[aid])
                else:
                    lifted_args.append(id_map[aid])
            id_map[node.id] = em.add_node(op, tuple(lifted_args), lifted_shape, node.dtype, payload)
        elif op == TensorOp.GATHER:
            tbl_id, idx_id = node.args
            if tbl_id in mapped:
                raise PDGCUnsupportedOpError(
                    "vmap over gathered table axis is not supported; pass table with in_axes=None"
                )
            id_map[node.id] = em.gather(id_map[tbl_id], id_map[idx_id], lifted_shape)
        elif op == TensorOp.GATHER_WINDOW:
            tbl_id, base_id = node.args
            if tbl_id in mapped:
                raise PDGCUnsupportedOpError(
                    "vmap over gathered table axis is not supported; pass table with in_axes=None"
                )
            assert isinstance(payload, GatherWindowPayload)
            id_map[node.id] = em.gather_window(
                id_map[tbl_id], id_map[base_id], payload.width, payload.offset, lifted_shape
            )
        elif op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW, TensorOp.SCATTER_ADD_2D):
            raise PDGCUnsupportedOpError(f"vmap does not support {op.value} over mapped inputs")
        elif op == TensorOp.OPAQUE_CALL:
            assert isinstance(payload, OpaqueCallPayload)
            raise PDGCUnsupportedOpError(
                f"vmap does not support custom_op {payload.custom_op.name!r} over mapped inputs"
            )
        else:
            raise PDGCCompileError(f"Unsupported TensorOp in vmap: {op}")

        mapped.add(node.id)

    new_outs = tuple(id_map[oid] for oid in output_ids)
    out_mapped = tuple(oid in mapped for oid in output_ids)
    return out, new_outs, out_mapped


__all__ = ["lift_graph_vmap"]
