from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ...typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype
from ...typing.shapes import HybridShape
from ..ir.tensor_ir import (
    BatchPermutePayload,
    BroadcastPayload,
    CondOutPayload,
    ConstPayload,
    ElementwisePayload,
    ReshapeInnerPayload,
    ScalarOp,
    SliceInnerPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ._hoist import hoist_and_recognize_stencils, uniform_const


def _try_fold_scalar(op: ScalarOp, vals: list[Any], dtype: np.dtype) -> tuple[bool, Any]:
    if is_bool_dtype(dtype):
        if op == ScalarOp.NOT:
            return True, not bool(vals[0])
        if op == ScalarOp.AND:
            return True, bool(vals[0]) and bool(vals[1])
        if op == ScalarOp.OR:
            return True, bool(vals[0]) or bool(vals[1])
        if op == ScalarOp.SELECT:
            return True, bool(vals[1] if vals[0] else vals[2])
        if op == ScalarOp.EQ:
            return True, vals[0] == vals[1]
        if op == ScalarOp.NE:
            return True, vals[0] != vals[1]
        if op == ScalarOp.LT:
            return True, vals[0] < vals[1]
        if op == ScalarOp.LE:
            return True, vals[0] <= vals[1]
        if op == ScalarOp.GT:
            return True, vals[0] > vals[1]
        if op == ScalarOp.GE:
            return True, vals[0] >= vals[1]
        if op == ScalarOp.CAST:
            return True, bool(vals[0])
        return False, None
    if is_int_dtype(dtype):
        if op == ScalarOp.NEG:
            return True, int(-vals[0])
        if op == ScalarOp.ABS:
            return True, int(abs(vals[0]))
        if op == ScalarOp.ADD:
            return True, int(vals[0] + vals[1])
        if op == ScalarOp.SUB:
            return True, int(vals[0] - vals[1])
        if op == ScalarOp.MUL:
            return True, int(vals[0] * vals[1])
        if op == ScalarOp.MAX:
            return True, int(max(vals[0], vals[1]))
        if op == ScalarOp.MIN:
            return True, int(min(vals[0], vals[1]))
        if op == ScalarOp.SELECT:
            return True, int(vals[1] if vals[0] else vals[2])
        if op == ScalarOp.CAST:
            return True, int(vals[0])
        return False, None
    if is_float_dtype(dtype):
        a = float(vals[0])
        if op == ScalarOp.CAST:
            res = float(vals[0])
        elif op == ScalarOp.NEG:
            res = -a
        elif op == ScalarOp.ABS:
            res = abs(a)
        elif op == ScalarOp.ADD:
            res = a + float(vals[1])
        elif op == ScalarOp.SUB:
            res = a - float(vals[1])
        elif op == ScalarOp.MUL:
            res = a * float(vals[1])
        elif op == ScalarOp.DIV:
            b = float(vals[1])
            if b == 0.0:
                return False, None
            res = a / b
        elif op == ScalarOp.MAX:
            res = max(a, float(vals[1]))
        elif op == ScalarOp.MIN:
            res = min(a, float(vals[1]))
        elif op == ScalarOp.SELECT:
            res = float(vals[1] if vals[0] else vals[2])
        else:
            return False, None
        if not np.isfinite(res):
            return False, None
        return True, float(np.asarray(res, dtype=dtype).item())
    return False, None


def _algebraic_simplify(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    new_nodes: list[TensorNode] = []
    new_regions: list[TensorCondRegion] = []
    id_map: dict[int, int] = {}
    region_map: dict[int, int] = {}
    regions_by_id = {reg.id: reg for reg in graph.regions}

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

        if node.op == TensorOp.COND_OUT:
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
        elif node.op == TensorOp.BATCH_PERMUTE:
            assert isinstance(node.payload, BatchPermutePayload)
            if node.payload.perm == tuple(range(len(node.payload.perm))):
                new_id = remapped[0]
            else:
                new_id = emit(node.op, remapped, node.shape, node.dtype, node.payload)
        elif node.op == TensorOp.ELEMENTWISE:
            assert isinstance(node.payload, ElementwisePayload)
            sop = node.payload.scalar_op
            consts = [uniform_const(new_nodes[aid]) for aid in remapped]
            if all(ok for ok, _ in consts):
                fok, fval = _try_fold_scalar(sop, [v for _, v in consts], node.dtype)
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

    return TensorGraph(nodes=new_nodes, regions=new_regions), tuple(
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
