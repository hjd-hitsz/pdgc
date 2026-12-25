from __future__ import annotations

from math import prod

import numpy as np

from ...exceptions import VectroCompileError
from ...typing.shapes import HybridShape, SymDim
from ..ir.kernel_ir import (
    BatchLoop,
    DirectLoad,
    DirectStore,
    GatherLoad,
    GatherWindowLoad,
    KernelStage,
    ReduceOpKind,
    ReduceStore,
    ScalarGraph,
    ScalarLoad,
    ScalarNode,
    ScatterAdd,
    ScatterAddWindow,
    SparseBlockAccum,
)
from ..ir.tensor_ir import (
    CondOutPayload,
    DimSizePayload,
    GatherWindowPayload,
    ReducePayload,
    ScalarOp,
    ScatterAddWindowPayload,
    TensorCondRegion,
    TensorNode,
    TensorOp,
)
from ._scalar_lower import (
    compute_dim_map,
    const_inner_scalars,
    emit_cond_region,
    emit_scalar_body,
    reduce_out_dim_map,
)
from .cluster import Cluster, is_zero_const


def emit_copy_stage(
    stage_id: int,
    src_buf: str | None,
    src_const_node: TensorNode | None,
    dst_buf: str,
    shape: HybridShape,
    dtype: np.dtype,
) -> BatchLoop:
    loop_dims = tuple(d for d in shape.batch_dims if isinstance(d, SymDim))
    sgraph = ScalarGraph()
    loads: list[DirectLoad | ScalarLoad] = []
    if src_buf is not None:
        nids = tuple(range(shape.inner_size))
        for sid in nids:
            sgraph.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dtype))
        if shape.is_static:
            loads.append(ScalarLoad(src_buf, shape.inner_shape, dtype, nids))
        else:
            dmap = compute_dim_map(shape, shape, loop_dims)
            loads.append(DirectLoad(src_buf, dmap, shape.inner_shape, dtype, nids))
    else:
        assert src_const_node is not None
        vals = const_inner_scalars(src_const_node)
        nids = tuple(range(len(vals)))
        for sid, v in enumerate(vals):
            sgraph.nodes.append(ScalarNode(sid, ScalarOp.CONST, (v,), dtype))
    store = DirectStore(
        dst_buf,
        compute_dim_map(shape, shape, loop_dims),
        shape.inner_shape,
        dtype,
        nids,
        accumulate=False,
    )
    return BatchLoop(
        stage_id,
        loop_dims,
        tuple(loads),
        (store,),
        body=sgraph,
        parallelizable=bool(loop_dims),
    )


def lower_batch_cluster(
    cl: Cluster,
    nodes: list[TensorNode],
    regions_by_id: dict[int, TensorCondRegion],
    buf_of_node: dict[int, str],
    materialized: set[int],
    out_positions: dict[int, list[int]],
    outer_dtypes: list[np.dtype],
    stages: list[KernelStage],
) -> None:
    scatter_ops = (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW, TensorOp.SCATTER_ADD_2D)
    batch_red_ops = (
        TensorOp.BATCH_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MIN,
    )
    for nid in cl.node_ids:
        node = nodes[nid]
        if node.op in scatter_ops:
            tgt = nodes[node.args[0]]
            if not is_zero_const(tgt):
                src_buf = buf_of_node.get(tgt.id)
                stages.append(
                    emit_copy_stage(
                        len(stages),
                        src_buf,
                        None if src_buf is not None else tgt,
                        buf_of_node[nid],
                        node.shape,
                        node.dtype,
                    )
                )

    loop_dims = cl.loop_dims
    cluster_set = set(cl.node_ids)
    sgraph = ScalarGraph()
    loads: list[DirectLoad | ScalarLoad | GatherLoad | GatherWindowLoad] = []
    stores: list[DirectStore] = []
    reductions: list[ReduceStore] = []
    scatters: list[ScatterAdd | ScatterAddWindow] = []
    sparse_accums: list[SparseBlockAccum] = []
    load_cache: dict[tuple[str, tuple[int | None, ...]], tuple[int, ...]] = {}
    scalar_vals: dict[int, tuple[int, ...]] = {}
    emitted_regions: dict[int, list[tuple[int, ...]]] = {}
    dup_out_copies: list[tuple[int, str]] = []

    def ensure_val(
        aid: int,
        consumer_shape: HybridShape,
        *,
        broadcast: bool = False,
    ) -> tuple[int, ...]:
        if aid in scalar_vals:
            return scalar_vals[aid]
        anode = nodes[aid]
        if aid not in cluster_set:
            if anode.op == TensorOp.CONST and aid not in buf_of_node:
                sids = []
                for v in const_inner_scalars(anode):
                    sid = len(sgraph.nodes)
                    sgraph.nodes.append(ScalarNode(sid, ScalarOp.CONST, (v,), anode.dtype))
                    sids.append(sid)
                scalar_vals[aid] = tuple(sids)
                return scalar_vals[aid]
            if anode.op == TensorOp.DIM_SIZE and aid not in buf_of_node:
                assert isinstance(anode.payload, DimSizePayload)
                sid = len(sgraph.nodes)
                sgraph.nodes.append(
                    ScalarNode(sid, ScalarOp.DIM_SIZE, (anode.payload.sym,), anode.dtype)
                )
                scalar_vals[aid] = (sid,)
                return scalar_vals[aid]
            bname = buf_of_node[aid]
            dmap = compute_dim_map(anode.shape, consumer_shape, loop_dims, broadcast=broadcast)
            cached = load_cache.get((bname, dmap))
            if cached is not None:
                return cached
            sids = []
            for _ in range(anode.shape.inner_size):
                sid = len(sgraph.nodes)
                sgraph.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), anode.dtype))
                sids.append(sid)
            res = tuple(sids)
            if anode.shape.is_static:
                loads.append(ScalarLoad(bname, anode.shape.inner_shape, anode.dtype, res))
            else:
                loads.append(DirectLoad(bname, dmap, anode.shape.inner_shape, anode.dtype, res))
            load_cache[(bname, dmap)] = res
            return res
        raise VectroCompileError(f"Unresolved intra-cluster dependency on node {aid}")

    def resolve_cond(reg: TensorCondRegion) -> list[tuple[int, ...]]:
        cond_shape = nodes[reg.pred_id].shape
        for n_id in cl.node_ids:
            cn = nodes[n_id]
            if cn.op == TensorOp.COND_OUT:
                assert isinstance(cn.payload, CondOutPayload)
                if cn.payload.region_id == reg.id:
                    cond_shape = cn.shape
                    break
        local_vals: dict[int, tuple[int, ...]] = {
            reg.pred_id: ensure_val(reg.pred_id, cond_shape)
        }
        for eid in reg.env_ids:
            local_vals[eid] = ensure_val(eid, cond_shape)
        return emit_cond_region(sgraph, reg, local_vals, outer_dtypes)

    def fail_env(slot: int) -> tuple[int, ...]:
        raise VectroCompileError(f"Unexpected ENV_ARG({slot}) in root BatchLoop")

    for nid in cl.node_ids:
        node = nodes[nid]
        if node.op == TensorOp.GATHER:
            tbl, idx = nodes[node.args[0]], nodes[node.args[1]]
            cnt = prod(idx.shape.inner_shape) * tbl.shape.inner_size
            sids = []
            for _ in range(cnt):
                sid = len(sgraph.nodes)
                sgraph.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), node.dtype))
                sids.append(sid)
            res = tuple(sids)
            loads.append(
                GatherLoad(
                    buf_of_node[tbl.id],
                    buf_of_node[idx.id],
                    compute_dim_map(idx.shape, idx.shape, loop_dims),
                    idx.shape.inner_shape,
                    tbl.shape.inner_shape,
                    node.dtype,
                    res,
                )
            )
            scalar_vals[nid] = res
        elif node.op == TensorOp.GATHER_WINDOW:
            assert isinstance(node.payload, GatherWindowPayload)
            tbl, base = nodes[node.args[0]], nodes[node.args[1]]
            cnt = node.payload.width * tbl.shape.inner_size
            sids = []
            for _ in range(cnt):
                sid = len(sgraph.nodes)
                sgraph.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), node.dtype))
                sids.append(sid)
            res = tuple(sids)
            loads.append(
                GatherWindowLoad(
                    buf_of_node[tbl.id],
                    buf_of_node[base.id],
                    compute_dim_map(base.shape, base.shape, loop_dims),
                    node.payload.width,
                    tbl.shape.inner_shape,
                    node.dtype,
                    res,
                    node.payload.offset,
                )
            )
            scalar_vals[nid] = res
        elif node.op in batch_red_ops:
            assert isinstance(node.payload, ReducePayload)
            src = nodes[node.args[0]]
            kind = (
                ReduceOpKind.SUM
                if node.op == TensorOp.BATCH_REDUCE_SUM
                else ReduceOpKind.MAX
                if node.op == TensorOp.BATCH_REDUCE_MAX
                else ReduceOpKind.MIN
            )
            dst_buf = buf_of_node[nid]
            reductions.append(
                ReduceStore(
                    dst_buf,
                    reduce_out_dim_map(
                        src.shape, node.shape, node.payload.axes, node.payload.keepdims
                    ),
                    node.shape.inner_shape,
                    node.dtype,
                    ensure_val(src.id, src.shape),
                    kind,
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                dup_out_copies.append((nid, dst_buf))
            continue
        elif node.op == TensorOp.SCATTER_ADD:
            idx, vals = nodes[node.args[1]], nodes[node.args[2]]
            dst_buf = buf_of_node[nid]
            scatters.append(
                ScatterAdd(
                    dst_buf,
                    buf_of_node[idx.id],
                    compute_dim_map(idx.shape, vals.shape, loop_dims),
                    idx.shape.inner_shape,
                    node.shape.inner_shape,
                    node.dtype,
                    ensure_val(vals.id, vals.shape),
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                dup_out_copies.append((nid, dst_buf))
            continue
        elif node.op == TensorOp.SCATTER_ADD_WINDOW:
            assert isinstance(node.payload, ScatterAddWindowPayload)
            base, vals = nodes[node.args[1]], nodes[node.args[2]]
            dst_buf = buf_of_node[nid]
            scatters.append(
                ScatterAddWindow(
                    dst_buf,
                    buf_of_node[base.id],
                    compute_dim_map(base.shape, vals.shape, loop_dims),
                    node.payload.width,
                    node.shape.inner_shape,
                    node.dtype,
                    ensure_val(vals.id, vals.shape),
                    node.payload.offset,
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                dup_out_copies.append((nid, dst_buf))
            continue
        elif node.op == TensorOp.SCATTER_ADD_2D:
            ridx, cidx, vals = nodes[node.args[1]], nodes[node.args[2]], nodes[node.args[3]]
            dst_buf = buf_of_node[nid]
            sparse_accums.append(
                SparseBlockAccum(
                    dst_buf,
                    buf_of_node[ridx.id],
                    buf_of_node[cidx.id],
                    compute_dim_map(ridx.shape, vals.shape, loop_dims),
                    (node.shape.inner_shape[0], node.shape.inner_shape[1]),
                    node.dtype,
                    ensure_val(vals.id, vals.shape),
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                dup_out_copies.append((nid, dst_buf))
            continue
        else:
            is_bc = node.op in (TensorOp.ELEMENTWISE, TensorOp.BROADCAST)
            arg_s = [ensure_val(a, node.shape, broadcast=is_bc) for a in node.args]
            arg_sh = [nodes[a].shape for a in node.args]
            scalar_vals[nid] = emit_scalar_body(
                sgraph, node, arg_s, arg_sh, regions_by_id, emitted_regions, fail_env, resolve_cond
            )

        if nid in materialized:
            dmap = compute_dim_map(node.shape, node.shape, loop_dims)
            targets = (
                [f"out_{pos}" for pos in out_positions[nid]]
                if nid in out_positions
                else [buf_of_node[nid]]
            )
            for tgt_buf in targets:
                stores.append(
                    DirectStore(tgt_buf, dmap, node.shape.inner_shape, node.dtype, scalar_vals[nid])
                )

    has_opaque = any(n.op == ScalarOp.OPAQUE_CALL for n in sgraph.nodes)
    pending_regions = list(sgraph.regions)
    while pending_regions and not has_opaque:
        reg = pending_regions.pop()
        if any(n.op == ScalarOp.OPAQUE_CALL for n in reg.true_graph.nodes) or any(
            n.op == ScalarOp.OPAQUE_CALL for n in reg.false_graph.nodes
        ):
            has_opaque = True
            break
        pending_regions.extend(reg.true_graph.regions)
        pending_regions.extend(reg.false_graph.regions)
    is_parallelizable = bool(
        loop_dims
        and not has_opaque
        and not scatters
        and not sparse_accums
        and not reductions
        and stores
        and all((not st.accumulate) and (0 in st.dim_map) for st in stores)
    )
    stages.append(
        BatchLoop(
            len(stages),
            loop_dims,
            tuple(loads),
            tuple(stores),
            tuple(reductions),
            tuple(scatters),
            tuple(sparse_accums),
            sgraph,
            parallelizable=is_parallelizable,
        )
    )
    for nid, src_buf in dup_out_copies:
        node = nodes[nid]
        for pos in out_positions[nid][1:]:
            stages.append(
                emit_copy_stage(len(stages), src_buf, None, f"out_{pos}", node.shape, node.dtype)
            )


__all__ = ["emit_copy_stage", "lower_batch_cluster"]
