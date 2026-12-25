from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import Any

import numpy as np

from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape
from ..ir.tensor_ir import (
    AffineScatterAddPayload,
    AffineSlicePayload,
    BatchPermutePayload,
    BroadcastPayload,
    CondOutPayload,
    ConstPayload,
    ElementwisePayload,
    MatmulPayload,
    ReshapeInnerPayload,
    ScalarOp,
    ScanOutPayload,
    SliceInnerPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TensorScanRegion,
)
from ._const_fold import try_fold_scalar
from ._hoist import hoist_and_recognize_stencils, uniform_const


def _algebraic_simplify(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    new_nodes: list[TensorNode] = []
    new_regions: list[TensorCondRegion] = []
    new_scans: list[TensorScanRegion] = []
    id_map: dict[int, int] = {}
    region_map: dict[int, int] = {}
    scan_map: dict[int, int] = {}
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

    def ensure_shape(src_id: int, shape: HybridShape) -> int:
        src = new_nodes[src_id]
        if src.shape == shape:
            return src_id
        return emit(TensorOp.BROADCAST, (src_id,), shape, src.dtype, BroadcastPayload())

    for node in graph.nodes:
        remapped = tuple(id_map[a] for a in node.args)
        new_id: int | None = None

        if node.op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            rid = node.payload.region_id
            if rid not in scan_map:
                old_s = scans_by_id[rid]
                all_o = (*old_s.body_carry_outs, *old_s.body_y_outs)
                bg, bo = _algebraic_simplify(old_s.body_graph, all_o)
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
                tg, to = _algebraic_simplify(old_r.true_graph, old_r.true_outs)
                fg, fo = _algebraic_simplify(old_r.false_graph, old_r.false_outs)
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
        elif node.op == TensorOp.BROADCAST:
            src_id = remapped[0]
            src = new_nodes[src_id]
            ok_c, val_c = uniform_const(src)
            if src.shape == node.shape:
                new_id = src_id
            elif ok_c:
                new_id = emit(TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=val_c))
            elif src.op == TensorOp.BROADCAST:
                new_id = emit(
                    TensorOp.BROADCAST, (src.args[0],), node.shape, node.dtype, BroadcastPayload()
                )
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.RESHAPE_INNER:
            src_id = remapped[0]
            src = new_nodes[src_id]
            ok_c, val_c = uniform_const(src)
            if src.shape == node.shape:
                new_id = src_id
            elif ok_c:
                new_id = emit(TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=val_c))
            elif src.op == TensorOp.RESHAPE_INNER:
                new_id = emit(
                    TensorOp.RESHAPE_INNER,
                    (src.args[0],),
                    node.shape,
                    node.dtype,
                    ReshapeInnerPayload(),
                )
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.SLICE_INNER:
            assert isinstance(node.payload, SliceInnerPayload)
            src_id = remapped[0]
            src = new_nodes[src_id]
            ok_c, val_c = uniform_const(src)
            if (
                node.payload.out_inner == src.shape.inner_shape
                and node.payload.index_map == tuple(range(len(node.payload.index_map)))
            ):
                new_id = src_id
            elif ok_c:
                new_id = emit(TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=val_c))
            elif src.op == TensorOp.SLICE_INNER:
                assert isinstance(src.payload, SliceInnerPayload)
                fused_map = tuple(src.payload.index_map[k] for k in node.payload.index_map)
                new_id = emit(
                    TensorOp.SLICE_INNER,
                    (src.args[0],),
                    node.shape,
                    node.dtype,
                    SliceInnerPayload(fused_map, node.payload.out_inner),
                )
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.AFFINE_SLICE:
            assert isinstance(node.payload, AffineSlicePayload)
            src_id = remapped[0]
            src = new_nodes[src_id]
            ok_c, val_c = uniform_const(src)
            if ok_c:
                new_id = emit(TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=val_c))
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.AFFINE_SCATTER_ADD:
            assert isinstance(node.payload, AffineScatterAddPayload)
            src_id = remapped[0]
            src = new_nodes[src_id]
            ok_c, val_c = uniform_const(src)
            if (ok_c and val_c == 0) or prod(src.shape.inner_shape) == 0:
                zero_s: Any = 0.0 if is_float_dtype(node.dtype) else 0
                new_id = emit(
                    TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=zero_s)
                )
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.BATCH_PERMUTE:
            assert isinstance(node.payload, BatchPermutePayload)
            src_id = remapped[0]
            src = new_nodes[src_id]
            if node.payload.perm == tuple(range(len(node.payload.perm))):
                new_id = src_id
            elif (
                src.op == TensorOp.BATCH_PERMUTE
                and isinstance(src.payload, BatchPermutePayload)
                and len(src.payload.perm) == len(node.payload.perm)
            ):
                fused_perm = tuple(src.payload.perm[p] for p in node.payload.perm)
                if fused_perm == tuple(range(len(fused_perm))):
                    new_id = src.args[0]
                else:
                    new_id = emit(
                        TensorOp.BATCH_PERMUTE,
                        (src.args[0],),
                        node.shape,
                        node.dtype,
                        BatchPermutePayload(fused_perm),
                    )
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.MATMUL:
            assert isinstance(node.payload, MatmulPayload)
            cur_args = [remapped[0], remapped[1]]
            cur_flags = [node.payload.trans_a, node.payload.trans_b]
            for slot in (0, 1):
                op_node = new_nodes[cur_args[slot]]
                if op_node.shape.ndim < 2 or len(op_node.shape.inner_shape) != 2:
                    continue
                if op_node.op == TensorOp.BATCH_PERMUTE:
                    assert isinstance(op_node.payload, BatchPermutePayload)
                    src = new_nodes[op_node.args[0]]
                    ndim = op_node.shape.ndim
                    swap_last2 = (*range(ndim - 2), ndim - 1, ndim - 2)
                    if (
                        op_node.payload.perm == swap_last2
                        and src.shape.batch_dims == op_node.shape.batch_dims
                        and len(src.shape.inner_shape) == 2
                    ):
                        cur_args[slot] = src.id
                        cur_flags[slot] = not cur_flags[slot]
                elif op_node.op == TensorOp.SLICE_INNER:
                    assert isinstance(op_node.payload, SliceInnerPayload)
                    src = new_nodes[op_node.args[0]]
                    if (
                        src.shape.batch_dims == op_node.shape.batch_dims
                        and len(src.shape.inner_shape) == 2
                    ):
                        rows, cols = src.shape.inner_shape
                        imap = op_node.payload.index_map
                        if (
                            op_node.payload.out_inner == (cols, rows)
                            and len(imap) == rows * cols
                            and all(
                                imap[j * rows + i] == i * cols + j
                                for j in range(cols)
                                for i in range(rows)
                            )
                        ):
                            cur_args[slot] = src.id
                            cur_flags[slot] = not cur_flags[slot]
            new_id = emit(
                TensorOp.MATMUL,
                (cur_args[0], cur_args[1]),
                node.shape,
                node.dtype,
                MatmulPayload(trans_a=cur_flags[0], trans_b=cur_flags[1]),
            )
        elif node.op == TensorOp.ELEMENTWISE:
            assert isinstance(node.payload, ElementwisePayload)
            sop = node.payload.scalar_op
            consts = [uniform_const(new_nodes[aid]) for aid in remapped]
            if all(ok for ok, _ in consts):
                fok, fval = try_fold_scalar(sop, [v for _, v in consts], node.dtype)
                if fok:
                    new_id = emit(
                        TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=fval)
                    )
            if new_id is None and sop == ScalarOp.CAST:
                if new_nodes[remapped[0]].dtype == node.dtype:
                    new_id = ensure_shape(remapped[0], node.shape)
            elif new_id is None and sop in (ScalarOp.NEG, ScalarOp.NOT):
                src = new_nodes[remapped[0]]
                if (
                    src.op == TensorOp.ELEMENTWISE
                    and isinstance(src.payload, ElementwisePayload)
                    and src.payload.scalar_op == sop
                ):
                    new_id = ensure_shape(src.args[0], node.shape)
            elif new_id is None and sop == ScalarOp.ADD:
                a, b = remapped
                if consts[1][0] and consts[1][1] == 0:
                    new_id = ensure_shape(a, node.shape)
                elif consts[0][0] and consts[0][1] == 0:
                    new_id = ensure_shape(b, node.shape)
            elif new_id is None and sop == ScalarOp.SUB:
                a, b = remapped
                if consts[1][0] and consts[1][1] == 0:
                    new_id = ensure_shape(a, node.shape)
                elif consts[0][0] and consts[0][1] == 0:
                    new_id = emit(
                        TensorOp.ELEMENTWISE,
                        (ensure_shape(b, node.shape),),
                        node.shape,
                        node.dtype,
                        ElementwisePayload(ScalarOp.NEG),
                    )
            elif new_id is None and sop == ScalarOp.MUL:
                a, b = remapped
                if (consts[0][0] and consts[0][1] == 0) or (consts[1][0] and consts[1][1] == 0):
                    zero_v: Any = 0.0 if is_float_dtype(node.dtype) else 0
                    new_id = emit(
                        TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=zero_v)
                    )
                elif consts[1][0] and consts[1][1] == 1:
                    new_id = ensure_shape(a, node.shape)
                elif consts[0][0] and consts[0][1] == 1:
                    new_id = ensure_shape(b, node.shape)
                elif consts[1][0] and consts[1][1] == -1:
                    new_id = emit(
                        TensorOp.ELEMENTWISE,
                        (ensure_shape(a, node.shape),),
                        node.shape,
                        node.dtype,
                        ElementwisePayload(ScalarOp.NEG),
                    )
                elif consts[0][0] and consts[0][1] == -1:
                    new_id = emit(
                        TensorOp.ELEMENTWISE,
                        (ensure_shape(b, node.shape),),
                        node.shape,
                        node.dtype,
                        ElementwisePayload(ScalarOp.NEG),
                    )
            elif new_id is None and sop == ScalarOp.DIV:
                if consts[1][0] and consts[1][1] == 1:
                    new_id = ensure_shape(remapped[0], node.shape)
            elif new_id is None and sop == ScalarOp.POW:
                a, _ = remapped
                if consts[1][0] and consts[1][1] == 1:
                    new_id = ensure_shape(a, node.shape)
                elif consts[1][0] and consts[1][1] == 0:
                    one_v: Any = 1.0 if is_float_dtype(node.dtype) else 1
                    new_id = emit(
                        TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=one_v)
                    )
                elif consts[1][0] and consts[1][1] == 2:
                    ea = ensure_shape(a, node.shape)
                    new_id = emit(
                        TensorOp.ELEMENTWISE,
                        (ea, ea),
                        node.shape,
                        node.dtype,
                        ElementwisePayload(ScalarOp.MUL),
                    )
                elif consts[1][0] and is_float_dtype(node.dtype) and consts[1][1] == 0.5:
                    new_id = emit(
                        TensorOp.ELEMENTWISE,
                        (ensure_shape(a, node.shape),),
                        node.shape,
                        node.dtype,
                        ElementwisePayload(ScalarOp.SQRT),
                    )
            elif new_id is None and sop == ScalarOp.SELECT:
                _, t_id, f_id = remapped
                if consts[0][0]:
                    new_id = ensure_shape(t_id if consts[0][1] else f_id, node.shape)
                elif t_id == f_id:
                    new_id = ensure_shape(t_id, node.shape)
            elif new_id is None and sop == ScalarOp.AND:
                a, b = remapped
                if consts[0][0]:
                    new_id = (
                        ensure_shape(b, node.shape)
                        if consts[0][1]
                        else emit(
                            TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=False)
                        )
                    )
                elif consts[1][0]:
                    new_id = (
                        ensure_shape(a, node.shape)
                        if consts[1][1]
                        else emit(
                            TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=False)
                        )
                    )
            elif new_id is None and sop == ScalarOp.OR:
                a, b = remapped
                if consts[0][0]:
                    new_id = (
                        emit(TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=True))
                        if consts[0][1]
                        else ensure_shape(b, node.shape)
                    )
                elif consts[1][0]:
                    new_id = (
                        emit(TensorOp.CONST, (), node.shape, node.dtype, ConstPayload(fill=True))
                        if consts[1][1]
                        else ensure_shape(a, node.shape)
                    )
            if new_id is None:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        else:
            new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)

        id_map[node.id] = new_id

    return TensorGraph(nodes=new_nodes, regions=new_regions, scan_regions=new_scans), tuple(
        id_map[oid] for oid in output_ids
    )


def simplify_graph(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    g1, o1 = _algebraic_simplify(graph, output_ids)
    g2, o2 = hoist_and_recognize_stencils(g1, o1)
    return _algebraic_simplify(g2, o2)


__all__ = ["simplify_graph"]
