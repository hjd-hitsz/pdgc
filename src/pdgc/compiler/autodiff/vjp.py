from __future__ import annotations

from dataclasses import dataclass

from ...exceptions import PDGCUnsupportedOpError
from ..ir.tensor_ir import (
    AffineScatterAddPayload,
    AffineSlicePayload,
    BatchPermutePayload,
    CondOutPayload,
    CustomADOutPayload,
    ElementwisePayload,
    GatherWindowPayload,
    OpaqueCallPayload,
    ReducePayload,
    ScalarOp,
    ScanOutPayload,
    ScatterAddWindowPayload,
    TensorGraph,
    TensorOp,
)
from ._custom_ad import (
    _accumulate,
    emit_custom_jvp_vjp,
    emit_custom_vjp_vjp,
)
from ._graph_ops import GraphEmitter
from ._linalg_vjp import (
    emit_cholesky_vjp,
    emit_lu_solve_vjp,
    emit_matmul_vjp,
    emit_trsm_vjp,
)
from ._scalar_vjp import emit_scalar_vjp
from ._scan_ad import emit_scan_vjp
from ._shape_ops import clone_tensor_graph, compute_active_nodes, expand_reduced, reduce_to_shape
from ._structural_ad import (
    emit_concat_inner_vjp,
    emit_opaque_vjp,
    emit_reduce_extremum_vjp,
    emit_scatter_2d_values_vjp,
    emit_slice_inner_vjp,
)
from ._vjp_cond import emit_cond_vjp


@dataclass(frozen=True)
class VJPResult:
    graph: TensorGraph
    output_ids: tuple[int, ...]
    cotangent_input_ids: tuple[int, ...]
    grad_output_ids: tuple[int, ...]


def run_vjp_sweep(
    em: GraphEmitter,
    fwd_count: int,
    seed_cotangents: dict[int, int],
    wrt_set: set[int],
) -> dict[int, int]:
    active = compute_active_nodes(em.graph, wrt_set, node_count=fwd_count)
    cotangents: dict[int, int] = dict(seed_cotangents)

    cond_groups: dict[int, dict[int, int]] = {}
    opaque_groups: dict[int, dict[int, int]] = {}
    custom_groups: dict[int, dict[int, int]] = {}
    scan_carry_groups: dict[int, dict[int, int]] = {}
    scan_y_groups: dict[int, dict[int, int]] = {}
    for idx in range(fwd_count):
        node = em.graph.nodes[idx]
        if node.op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            cond_groups.setdefault(node.payload.region_id, {})[node.payload.slot] = node.id
        elif node.op == TensorOp.OPAQUE_CALL:
            assert isinstance(node.payload, OpaqueCallPayload)
            opaque_groups.setdefault(node.payload.call_id, {})[node.payload.out_slot] = node.id
        elif node.op == TensorOp.CUSTOM_AD_OUT:
            assert isinstance(node.payload, CustomADOutPayload)
            custom_groups.setdefault(node.payload.region_id, {})[node.payload.slot] = node.id
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            if node.payload.is_carry:
                scan_carry_groups.setdefault(node.payload.region_id, {})[node.payload.slot] = (
                    node.id
                )
            else:
                scan_y_groups.setdefault(node.payload.region_id, {})[node.payload.slot] = node.id
    cond_trigger = {rid: min(slots.values()) for rid, slots in cond_groups.items()}
    opaque_trigger = {cid: min(slots.values()) for cid, slots in opaque_groups.items()}
    custom_trigger = {rid: min(slots.values()) for rid, slots in custom_groups.items()}
    scan_rids = set(scan_carry_groups) | set(scan_y_groups)
    scan_trigger = {
        rid: min(
            list(scan_carry_groups.get(rid, {}).values())
            + list(scan_y_groups.get(rid, {}).values())
        )
        for rid in scan_rids
    }

    for node_id in range(fwd_count - 1, -1, -1):
        node = em.graph.nodes[node_id]
        op = node.op

        if op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            rid = node.payload.region_id
            if node_id == cond_trigger[rid]:
                emit_cond_vjp(em, rid, cond_groups[rid], cotangents, active, run_vjp_sweep)
            continue

        if op == TensorOp.OPAQUE_CALL:
            assert isinstance(node.payload, OpaqueCallPayload)
            cid = node.payload.call_id
            if node_id == opaque_trigger[cid]:
                contribs = emit_opaque_vjp(em, opaque_groups[cid], cotangents, active)
                for target_id, contrib in contribs:
                    _accumulate(em, cotangents, target_id, contrib)
            continue

        if op == TensorOp.CUSTOM_AD_OUT:
            assert isinstance(node.payload, CustomADOutPayload)
            rid = node.payload.region_id
            if node_id == custom_trigger[rid]:
                region = em.graph.custom_ad_regions[rid]
                if region.kind == "custom_vjp":
                    emit_custom_vjp_vjp(em, rid, custom_groups[rid], cotangents, active)
                elif region.kind == "custom_jvp":
                    emit_custom_jvp_vjp(
                        em, rid, custom_groups[rid], cotangents, active, run_vjp_sweep
                    )
                else:
                    raise PDGCUnsupportedOpError(
                        f"Unsupported custom AD region kind: {region.kind!r}"
                    )
            continue

        if op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            rid = node.payload.region_id
            if node_id == scan_trigger[rid]:
                emit_scan_vjp(
                    em,
                    rid,
                    scan_carry_groups.get(rid, {}),
                    scan_y_groups.get(rid, {}),
                    cotangents,
                    active,
                    run_vjp_sweep,
                )
            continue

        if op == TensorOp.STOP_GRADIENT:
            continue

        dy = cotangents.get(node_id)
        if dy is None or node_id not in active:
            continue

        if op in (TensorOp.INPUT, TensorOp.CONST, TensorOp.ENV_ARG, TensorOp.DIM_SIZE):
            continue

        if op == TensorOp.ELEMENTWISE:
            assert isinstance(node.payload, ElementwisePayload)
            grads = emit_scalar_vjp(em, node, node.payload.scalar_op, dy, active)
            for arg_id, g_id in zip(node.args, grads):
                _accumulate(em, cotangents, arg_id, g_id)
            continue

        if op == TensorOp.BROADCAST:
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, reduce_to_shape(em, dy, em.node(x_id).shape))
            continue

        if op == TensorOp.SLICE_INNER:
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, emit_slice_inner_vjp(em, node, dy))
            continue

        if op == TensorOp.AFFINE_SLICE:
            x_id = node.args[0]
            if x_id in active:
                assert isinstance(node.payload, AffineSlicePayload)
                dx = em.affine_scatter_add(
                    dy,
                    node.payload.offset,
                    em.node(x_id).shape.inner_shape,
                    node.payload.strides,
                )
                _accumulate(em, cotangents, x_id, dx)
            continue

        if op == TensorOp.AFFINE_SCATTER_ADD:
            val_id = node.args[0]
            if val_id in active:
                assert isinstance(node.payload, AffineScatterAddPayload)
                dv = em.affine_slice(
                    dy,
                    node.payload.offset,
                    em.node(val_id).shape.inner_shape,
                    node.payload.strides,
                )
                _accumulate(em, cotangents, val_id, dv)
            continue

        if op == TensorOp.CONCAT_INNER:
            grads = emit_concat_inner_vjp(em, node, dy, active)
            for arg_id, g_id in zip(node.args, grads):
                _accumulate(em, cotangents, arg_id, g_id)
            continue

        if op == TensorOp.RESHAPE_INNER:
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, em.reshape_inner(dy, em.node(x_id).shape))
            continue

        if op == TensorOp.BATCH_PERMUTE:
            x_id = node.args[0]
            if x_id in active:
                assert isinstance(node.payload, BatchPermutePayload)
                inv = [0] * len(node.payload.perm)
                for out_pos, in_pos in enumerate(node.payload.perm):
                    inv[in_pos] = out_pos
                _accumulate(em, cotangents, x_id, em.batch_permute(dy, tuple(inv)))
            continue

        if op in (TensorOp.INNER_REDUCE_SUM, TensorOp.BATCH_REDUCE_SUM):
            x_id = node.args[0]
            if x_id in active:
                assert isinstance(node.payload, ReducePayload)
                dx = expand_reduced(em, dy, em.node(x_id).shape, node.payload)
                _accumulate(em, cotangents, x_id, dx)
            continue

        if op in (
            TensorOp.INNER_REDUCE_MAX,
            TensorOp.BATCH_REDUCE_MAX,
            TensorOp.INNER_REDUCE_MIN,
            TensorOp.BATCH_REDUCE_MIN,
        ):
            x_id = node.args[0]
            if x_id in active:
                _accumulate(em, cotangents, x_id, emit_reduce_extremum_vjp(em, node, dy))
            continue

        if op == TensorOp.INNER_LOGSUMEXP:
            x_id = node.args[0]
            if x_id in active:
                assert isinstance(node.payload, ReducePayload)
                x_shape = em.node(x_id).shape
                y_exp = expand_reduced(em, node.id, x_shape, node.payload)
                softmax = em.elem(ScalarOp.EXP, (em.elem(ScalarOp.SUB, (x_id, y_exp)),))
                dy_exp = expand_reduced(em, dy, x_shape, node.payload)
                _accumulate(em, cotangents, x_id, em.elem(ScalarOp.MUL, (dy_exp, softmax)))
            continue

        if op == TensorOp.MATMUL:
            da, db = emit_matmul_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            _accumulate(em, cotangents, node.args[1], db)
            continue

        if op == TensorOp.CHOLESKY:
            (da,) = emit_cholesky_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            continue

        if op == TensorOp.TRSM:
            da, db = emit_trsm_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            _accumulate(em, cotangents, node.args[1], db)
            continue

        if op == TensorOp.LU_SOLVE:
            da, db = emit_lu_solve_vjp(em, node, dy, active)
            _accumulate(em, cotangents, node.args[0], da)
            _accumulate(em, cotangents, node.args[1], db)
            continue

        if op == TensorOp.GATHER:
            table_id, idx_id = node.args
            if table_id in active:
                prev = cotangents.get(table_id)
                if prev is None:
                    tbl = em.node(table_id)
                    prev = em.const_fill(0.0, tbl.shape, tbl.dtype)
                cotangents[table_id] = em.scatter_add(prev, idx_id, dy)
            continue

        if op == TensorOp.GATHER_WINDOW:
            table_id, base_id = node.args
            if table_id in active:
                assert isinstance(node.payload, GatherWindowPayload)
                prev = cotangents.get(table_id)
                if prev is None:
                    tbl = em.node(table_id)
                    prev = em.const_fill(0.0, tbl.shape, tbl.dtype)
                cotangents[table_id] = em.scatter_add_window(
                    prev, base_id, dy, node.payload.width, node.payload.offset
                )
            continue

        if op == TensorOp.SCATTER_ADD:
            target_id, idx_id, values_id = node.args
            if target_id in active:
                _accumulate(em, cotangents, target_id, dy)
            if values_id in active:
                d_val = em.gather(dy, idx_id, em.node(values_id).shape)
                _accumulate(em, cotangents, values_id, d_val)
            continue

        if op == TensorOp.SCATTER_ADD_WINDOW:
            target_id, base_id, values_id = node.args
            assert isinstance(node.payload, ScatterAddWindowPayload)
            if target_id in active:
                _accumulate(em, cotangents, target_id, dy)
            if values_id in active:
                d_val = em.gather_window(
                    dy,
                    base_id,
                    node.payload.width,
                    node.payload.offset,
                    em.node(values_id).shape,
                )
                _accumulate(em, cotangents, values_id, d_val)
            continue

        if op == TensorOp.SCATTER_ADD_2D:
            target_id, _, _, values_id = node.args
            if target_id in active:
                _accumulate(em, cotangents, target_id, dy)
            if values_id in active:
                _accumulate(em, cotangents, values_id, emit_scatter_2d_values_vjp(em, node, dy))
            continue

        raise PDGCUnsupportedOpError(f"Unsupported TensorOp in VJP: {op}")

    return cotangents


def vjp_graph(
    graph: TensorGraph,
    output_ids: tuple[int, ...],
    wrt_node_ids: tuple[int, ...],
) -> VJPResult:
    cloned = clone_tensor_graph(graph)
    fwd_count = len(cloned.nodes)
    em = GraphEmitter(cloned)

    for oid in output_ids:
        em.require_float_node(oid, "VJP output")
    for wid in wrt_node_ids:
        em.require_float_node(wid, "VJP wrt")

    cotangent_input_ids: list[int] = []
    seed_cotangents: dict[int, int] = {}
    for oid in output_ids:
        out_node = em.node(oid)
        cot_id = em.add_input("__cotangent", out_node.shape, out_node.dtype)
        cotangent_input_ids.append(cot_id)
        _accumulate(em, seed_cotangents, oid, cot_id)

    cotangents = run_vjp_sweep(em, fwd_count, seed_cotangents, set(wrt_node_ids))

    grad_output_ids: list[int] = []
    for wid in wrt_node_ids:
        g_id = cotangents.get(wid)
        if g_id is None:
            wrt_node = em.node(wid)
            g_id = em.const_fill(0.0, wrt_node.shape, wrt_node.dtype)
        grad_output_ids.append(g_id)

    return VJPResult(
        graph=cloned,
        output_ids=tuple(output_ids),
        cotangent_input_ids=tuple(cotangent_input_ids),
        grad_output_ids=tuple(grad_output_ids),
    )


__all__ = ["VJPResult", "vjp_graph"]
