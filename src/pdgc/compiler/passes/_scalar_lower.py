from __future__ import annotations

from itertools import product
from math import prod
from typing import Any

import numpy as np

from ...exceptions import PDGCCompileError, PDGCShapeError
from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape
from ..ir.kernel_ir import (
    ReduceOpKind,
    ScalarCondRegion,
    ScalarGraph,
    ScalarNode,
)
from ..ir.tensor_ir import (
    ConcatInnerPayload,
    CondOutPayload,
    DimSizePayload,
    ElementwisePayload,
    EnvArgPayload,
    MatmulPayload,
    OpaqueCallPayload,
    ReducePayload,
    ScalarOp,
    SliceInnerPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ._lower_maps import (
    compute_dim_map,
    const_inner_scalars,
    inner_flat_index,
    reduce_out_dim_map,
    scalar_reduce_identity,
)


def emit_scalar_body(
    sgraph: ScalarGraph,
    node: TensorNode,
    arg_scalars: list[tuple[int, ...]],
    arg_shapes: list[HybridShape],
    out_inner: tuple[int, ...],
    arg_inners: list[tuple[int, ...]],
    regions_by_id: dict[int, TensorCondRegion],
    emitted_regions: dict[int, list[tuple[int, ...]]],
    resolve_env_node: Any,
    resolve_cond_region: Any,
) -> tuple[int, ...]:
    def emit_sn(op: ScalarOp, args: tuple[Any, ...], dtype: np.dtype) -> int:
        sid = len(sgraph.nodes)
        sgraph.nodes.append(ScalarNode(sid, op, args, dtype))
        return sid

    out_size = prod(out_inner)

    if node.op == TensorOp.CONST:
        return tuple(
            emit_sn(ScalarOp.CONST, (v,), node.dtype)
            for v in const_inner_scalars(node, out_inner)
        )
    if node.op == TensorOp.DIM_SIZE:
        assert isinstance(node.payload, DimSizePayload)
        return (emit_sn(ScalarOp.DIM_SIZE, (node.payload.sym,), node.dtype),)
    if node.op == TensorOp.ENV_ARG:
        assert isinstance(node.payload, EnvArgPayload)
        return resolve_env_node(node.payload.slot)
    if node.op == TensorOp.RESHAPE_INNER:
        return arg_scalars[0]
    if node.op == TensorOp.SLICE_INNER:
        assert isinstance(node.payload, SliceInnerPayload)
        src = arg_scalars[0]
        return tuple(src[k] for k in node.payload.index_map)
    if node.op == TensorOp.BROADCAST:
        src = arg_scalars[0]
        src_in = arg_inners[0]
        if out_size == 0:
            return ()
        return tuple(
            src[inner_flat_index(coord, out_inner, src_in)]
            for coord in product(*(range(d) for d in out_inner))
        )
    if node.op == TensorOp.ELEMENTWISE:
        assert isinstance(node.payload, ElementwisePayload)
        if out_size == 0:
            return ()
        res: list[int] = []
        for coord in product(*(range(d) for d in out_inner)):
            sargs = tuple(
                arg_scalars[i][inner_flat_index(coord, out_inner, arg_inners[i])]
                for i in range(len(arg_scalars))
            )
            res.append(emit_sn(node.payload.scalar_op, sargs, node.dtype))
        return tuple(res)
    if node.op == TensorOp.CONCAT_INNER:
        assert isinstance(node.payload, ConcatInnerPayload)
        prefix_ndim = node.shape.ndim - len(out_inner)
        in_ax = node.payload.axis - prefix_ndim
        if in_ax < 0 or in_ax >= len(out_inner):
            raise PDGCShapeError(
                f"Invalid CONCAT_INNER axis {node.payload.axis} for shape {node.shape.dims}"
            )
        if out_size == 0:
            return ()
        res = []
        if node.payload.stack:
            for coord in product(*(range(d) for d in out_inner)):
                inp_idx = coord[in_ax]
                sub_c = coord[:in_ax] + coord[in_ax + 1 :]
                flat = 0
                for c, dim in zip(sub_c, arg_inners[inp_idx]):
                    flat = flat * dim + c
                res.append(arg_scalars[inp_idx][flat])
            return tuple(res)
        cum: list[int] = []
        acc = 0
        for sh in arg_inners:
            acc += sh[in_ax]
            cum.append(acc)
        for coord in product(*(range(d) for d in out_inner)):
            pos = coord[in_ax]
            inp_idx = 0
            base = 0
            for k, bound in enumerate(cum):
                if pos < bound:
                    inp_idx = k
                    break
                base = bound
            sub_c = coord[:in_ax] + (pos - base,) + coord[in_ax + 1 :]
            flat = 0
            for c, dim in zip(sub_c, arg_inners[inp_idx]):
                flat = flat * dim + c
            res.append(arg_scalars[inp_idx][flat])
        return tuple(res)
    if node.op in (
        TensorOp.INNER_REDUCE_SUM,
        TensorOp.INNER_REDUCE_MAX,
        TensorOp.INNER_REDUCE_MIN,
        TensorOp.INNER_LOGSUMEXP,
    ):
        assert isinstance(node.payload, ReducePayload)
        src_in = arg_inners[0]
        src_s = arg_scalars[0]
        split_axis = arg_shapes[0].ndim - len(src_in)
        red_in_axes = {ax - split_axis for ax in node.payload.axes}
        groups: dict[tuple[int, ...], list[int]] = {
            oc: [] for oc in product(*(range(d) for d in out_inner))
        }
        for src_flat, src_c in enumerate(product(*(range(d) for d in src_in))):
            oc = (
                tuple(0 if i in red_in_axes else c for i, c in enumerate(src_c))
                if node.payload.keepdims
                else tuple(c for i, c in enumerate(src_c) if i not in red_in_axes)
            )
            groups[oc].append(src_s[src_flat])
        res = []
        for out_c in product(*(range(d) for d in out_inner)):
            items = groups[out_c]
            if node.op == TensorOp.INNER_LOGSUMEXP:
                if not items:
                    res.append(emit_sn(ScalarOp.CONST, (float("-inf"),), node.dtype))
                elif len(items) == 1:
                    res.append(items[0])
                else:
                    mx = items[0]
                    for it in items[1:]:
                        mx = emit_sn(ScalarOp.MAX, (mx, it), node.dtype)
                    exps = [
                        emit_sn(
                            ScalarOp.EXP,
                            (emit_sn(ScalarOp.SUB, (it, mx), node.dtype),),
                            node.dtype,
                        )
                        for it in items
                    ]
                    sm = exps[0]
                    for ex in exps[1:]:
                        sm = emit_sn(ScalarOp.ADD, (sm, ex), node.dtype)
                    res.append(
                        emit_sn(
                            ScalarOp.ADD, (mx, emit_sn(ScalarOp.LOG, (sm,), node.dtype)), node.dtype
                        )
                    )
            else:
                if node.op == TensorOp.INNER_REDUCE_SUM:
                    rkind, sop = ReduceOpKind.SUM, ScalarOp.ADD
                elif node.op == TensorOp.INNER_REDUCE_MAX:
                    rkind, sop = ReduceOpKind.MAX, ScalarOp.MAX
                else:
                    rkind, sop = ReduceOpKind.MIN, ScalarOp.MIN
                if not items:
                    res.append(
                        emit_sn(
                            ScalarOp.CONST,
                            (scalar_reduce_identity(rkind, node.dtype),),
                            node.dtype,
                        )
                    )
                else:
                    acc_id = items[0]
                    for it in items[1:]:
                        acc_id = emit_sn(sop, (acc_id, it), node.dtype)
                    res.append(acc_id)
        return tuple(res)
    if node.op == TensorOp.MATMUL:
        assert isinstance(node.payload, MatmulPayload)
        trans_a, trans_b = node.payload.trans_a, node.payload.trans_b
        a_in, b_in = arg_shapes[0].inner_shape, arg_shapes[1].inner_shape
        a_s, b_s = arg_scalars[0], arg_scalars[1]
        if len(a_in) == 2:
            m, k_dim = (a_in[1], a_in[0]) if trans_a else (a_in[0], a_in[1])
        else:
            m, k_dim = 1, a_in[0]
        n = (b_in[0] if trans_b else b_in[1]) if len(b_in) == 2 else 1
        res = []
        for i in range(m):
            for j in range(n):
                if k_dim == 0:
                    zero_v: Any = 0.0 if is_float_dtype(node.dtype) else 0
                    res.append(emit_sn(ScalarOp.CONST, (zero_v,), node.dtype))
                else:
                    a0 = a_s[i] if trans_a else a_s[i * k_dim]
                    b0 = b_s[j * k_dim] if trans_b else b_s[j]
                    acc_id = emit_sn(ScalarOp.MUL, (a0, b0), node.dtype)
                    for kk in range(1, k_dim):
                        ak = a_s[kk * m + i] if trans_a else a_s[i * k_dim + kk]
                        bk = b_s[j * k_dim + kk] if trans_b else b_s[kk * n + j]
                        p_id = emit_sn(ScalarOp.MUL, (ak, bk), node.dtype)
                        acc_id = emit_sn(ScalarOp.ADD, (acc_id, p_id), node.dtype)
                    res.append(acc_id)
        return tuple(res)
    if node.op == TensorOp.OPAQUE_CALL:
        assert isinstance(node.payload, OpaqueCallPayload)
        in_groups = tuple(arg_scalars)
        return tuple(
            emit_sn(
                ScalarOp.OPAQUE_CALL,
                (
                    node.payload.custom_op.name,
                    node.payload.call_id,
                    node.payload.out_slot,
                    elem_idx,
                    in_groups,
                ),
                node.dtype,
            )
            for elem_idx in range(out_size)
        )
    if node.op == TensorOp.COND_OUT:
        assert isinstance(node.payload, CondOutPayload)
        rid = node.payload.region_id
        if rid not in emitted_regions:
            emitted_regions[rid] = resolve_cond_region(regions_by_id[rid])
        return emitted_regions[rid][node.payload.slot]
    raise PDGCCompileError(f"Unsupported op inside ScalarGraph: {node.op}")


def _lower_branch_graph(
    branch: TensorGraph,
    branch_outs: tuple[int, ...],
    env_slot_slices: list[tuple[int, int]],
    env_dtypes: list[np.dtype],
) -> tuple[ScalarGraph, tuple[int, ...]]:
    sgraph = ScalarGraph()
    regions_by_id = {r.id: r for r in branch.regions}
    emitted_regions: dict[int, list[tuple[int, ...]]] = {}
    scalar_vals: dict[int, tuple[int, ...]] = {}
    env_cache: dict[int, tuple[int, ...]] = {}

    def resolve_env(slot: int) -> tuple[int, ...]:
        if slot not in env_cache:
            start, length = env_slot_slices[slot]
            dt = env_dtypes[slot]
            ids = []
            for flat_slot in range(start, start + length):
                sid = len(sgraph.nodes)
                sgraph.nodes.append(ScalarNode(sid, ScalarOp.ENV_ARG, (flat_slot,), dt))
                ids.append(sid)
            env_cache[slot] = tuple(ids)
        return env_cache[slot]

    def resolve_cond(reg: TensorCondRegion) -> list[tuple[int, ...]]:
        dtypes = [n.dtype for n in branch.nodes]
        return emit_cond_region(sgraph, reg, scalar_vals, dtypes)

    for node in branch.nodes:
        arg_s = [scalar_vals[a] for a in node.args]
        arg_sh = [branch.nodes[a].shape for a in node.args]
        arg_in = [s.inner_shape for s in arg_sh]
        scalar_vals[node.id] = emit_scalar_body(
            sgraph,
            node,
            arg_s,
            arg_sh,
            node.shape.inner_shape,
            arg_in,
            regions_by_id,
            emitted_regions,
            resolve_env,
            resolve_cond,
        )

    flat_outs: list[int] = []
    for oid in branch_outs:
        flat_outs.extend(scalar_vals[oid])
    return sgraph, tuple(flat_outs)


def emit_cond_region(
    sgraph: ScalarGraph,
    reg: TensorCondRegion,
    outer_scalar_vals: dict[int, tuple[int, ...]],
    outer_dtypes: list[np.dtype],
) -> list[tuple[int, ...]]:
    pred_ids = outer_scalar_vals[reg.pred_id]
    if len(pred_ids) != 1:
        raise PDGCShapeError("TensorCondRegion predicate must be scalar per batch item")
    flat_env: list[int] = []
    env_slices: list[tuple[int, int]] = []
    env_dtypes: list[np.dtype] = []
    for eid in reg.env_ids:
        vals = outer_scalar_vals[eid]
        env_slices.append((len(flat_env), len(vals)))
        env_dtypes.append(outer_dtypes[eid])
        flat_env.extend(vals)

    t_sg, t_outs = _lower_branch_graph(reg.true_graph, reg.true_outs, env_slices, env_dtypes)
    f_sg, f_outs = _lower_branch_graph(reg.false_graph, reg.false_outs, env_slices, env_dtypes)
    srid = len(sgraph.regions)
    sgraph.regions.append(
        ScalarCondRegion(srid, pred_ids[0], tuple(flat_env), t_sg, f_sg, t_outs, f_outs)
    )
    out_groups: list[tuple[int, ...]] = []
    cursor = 0
    for t_oid in reg.true_outs:
        out_node = reg.true_graph.nodes[t_oid]
        grp = []
        for _ in range(out_node.shape.inner_size):
            sid = len(sgraph.nodes)
            sgraph.nodes.append(ScalarNode(sid, ScalarOp.COND_OUT, (srid, cursor), out_node.dtype))
            grp.append(sid)
            cursor += 1
        out_groups.append(tuple(grp))
    return out_groups


__all__ = [
    "compute_dim_map",
    "reduce_out_dim_map",
    "const_inner_scalars",
    "emit_scalar_body",
    "emit_cond_region",
]
