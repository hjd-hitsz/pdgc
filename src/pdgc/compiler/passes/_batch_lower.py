from __future__ import annotations

from itertools import product
from math import prod

import numpy as np

from ...exceptions import PDGCCompileError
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
    StridedLoad,
    StridedStore,
)
from ..ir.tensor_ir import (
    AffineScatterAddPayload,
    AffineSlicePayload,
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
from ._axis_plan import (
    batch_sym_dims,
    const_varying_tail,
    is_split_inner_reduce,
    split_shape_axes,
    unroll_shape_for_loop,
)
from ._lower_maps import (
    compute_dim_map,
    const_inner_scalars,
    reduce_out_dim_map,
    scalar_reduce_identity,
)
from ._scalar_lower import emit_cond_region, emit_scalar_body
from .cluster import Cluster, is_zero_const


def emit_copy_stage(
    stage_id: int,
    src_buf: str | None,
    src_const_node: TensorNode | None,
    dst_buf: str,
    shape: HybridShape,
    dtype: np.dtype,
) -> BatchLoop:
    min_tail = const_varying_tail(src_const_node) if src_const_node is not None else 0
    static_loops, unroll_shape = split_shape_axes(shape, min_tail)
    loop_dims: tuple[SymDim | int, ...] = (*batch_sym_dims(shape), *static_loops)
    sgraph = ScalarGraph()
    loads: list[DirectLoad | ScalarLoad] = []
    if src_buf is not None:
        nids = tuple(range(prod(unroll_shape)))
        for sid in nids:
            sgraph.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dtype))
        dmap = compute_dim_map(shape, shape, loop_dims)
        if not dmap:
            loads.append(ScalarLoad(src_buf, unroll_shape, dtype, nids))
        else:
            loads.append(DirectLoad(src_buf, dmap, unroll_shape, dtype, nids))
    else:
        assert src_const_node is not None
        vals = const_inner_scalars(src_const_node, unroll_shape)
        nids = tuple(range(len(vals)))
        for sid, v in enumerate(vals):
            sgraph.nodes.append(ScalarNode(sid, ScalarOp.CONST, (v,), dtype))
    store_dmap = compute_dim_map(shape, shape, loop_dims)
    store = DirectStore(
        dst_buf,
        store_dmap,
        unroll_shape,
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
        parallelizable=bool(loop_dims and 0 in store_dmap),
    )


def emit_split_logsumexp_stages(
    node: TensorNode,
    src: TensorNode,
    src_buf: str,
    dst_buf: str,
    ws_max: str,
    ws_sum: str,
    loop_dims: tuple[SymDim | int, ...],
    stages: list[KernelStage],
) -> None:
    assert isinstance(node.payload, ReducePayload)
    dt = node.dtype
    bool_dt = np.dtype(np.bool_)
    n_static = sum(1 for d in loop_dims if isinstance(d, int))
    split_axis = src.shape.batch_ndim + n_static
    src_unroll = src.shape.inner_shape[n_static:]
    src_dmap = compute_dim_map(src.shape, src.shape, loop_dims)
    out_dmap = reduce_out_dim_map(src.shape, loop_dims, node.payload.axes, node.payload.keepdims)
    red_unroll_local = {ax - split_axis for ax in node.payload.axes if ax >= split_axis}
    red_inner_shape = (
        tuple(1 if i in red_unroll_local else d for i, d in enumerate(src_unroll))
        if node.payload.keepdims
        else tuple(d for i, d in enumerate(src_unroll) if i not in red_unroll_local)
    )
    src_coords = list(product(*(range(d) for d in src_unroll)))
    red_coords = list(product(*(range(d) for d in red_inner_shape)))
    red_idx = {c: idx for idx, c in enumerate(red_coords)}
    src_to_red = [
        red_idx[
            tuple(0 if i in red_unroll_local else c for i, c in enumerate(sc))
            if node.payload.keepdims
            else tuple(c for i, c in enumerate(sc) if i not in red_unroll_local)
        ]
        for sc in src_coords
    ]

    sg1 = ScalarGraph()
    src_nids1 = tuple(range(len(src_coords)))
    for sid in src_nids1:
        sg1.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dt))
    ld1: DirectLoad | ScalarLoad = (
        ScalarLoad(src_buf, src_unroll, dt, src_nids1)
        if not src_dmap
        else DirectLoad(src_buf, src_dmap, src_unroll, dt, src_nids1)
    )
    if red_unroll_local:
        buckets1: list[list[int]] = [[] for _ in range(len(red_coords))]
        for s_idx, sid in enumerate(src_nids1):
            buckets1[src_to_red[s_idx]].append(sid)
        max_list: list[int] = []
        for items in buckets1:
            if not items:
                sid = len(sg1.nodes)
                sg1.nodes.append(ScalarNode(sid, ScalarOp.CONST, (float("-inf"),), dt))
                max_list.append(sid)
            else:
                acc = items[0]
                for it in items[1:]:
                    sid = len(sg1.nodes)
                    sg1.nodes.append(ScalarNode(sid, ScalarOp.MAX, (acc, it), dt))
                    acc = sid
                max_list.append(acc)
        max_nids = tuple(max_list)
    else:
        max_nids = src_nids1
    stages.append(
        BatchLoop(
            len(stages),
            loop_dims,
            (ld1,),
            (),
            (ReduceStore(ws_max, out_dmap, red_inner_shape, dt, max_nids, ReduceOpKind.MAX),),
            body=sg1,
            parallelizable=False,
        )
    )

    sg2 = ScalarGraph()
    src_nids2 = tuple(range(len(src_coords)))
    for sid in src_nids2:
        sg2.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dt))
    m_start = len(sg2.nodes)
    m_nids = tuple(range(m_start, m_start + len(red_coords)))
    for sid in m_nids:
        sg2.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dt))
    ld2_src: DirectLoad | ScalarLoad = (
        ScalarLoad(src_buf, src_unroll, dt, src_nids2)
        if not src_dmap
        else DirectLoad(src_buf, src_dmap, src_unroll, dt, src_nids2)
    )
    ld2_max: DirectLoad | ScalarLoad = (
        ScalarLoad(ws_max, red_inner_shape, dt, m_nids)
        if not out_dmap
        else DirectLoad(ws_max, out_dmap, red_inner_shape, dt, m_nids)
    )
    c_inf = len(sg2.nodes)
    sg2.nodes.append(ScalarNode(c_inf, ScalarOp.CONST, (float("inf"),), dt))
    c_zero = len(sg2.nodes)
    sg2.nodes.append(ScalarNode(c_zero, ScalarOp.CONST, (0.0,), dt))
    fin_safe: list[tuple[int, int]] = []
    for m_id in m_nids:
        abs_m = len(sg2.nodes)
        sg2.nodes.append(ScalarNode(abs_m, ScalarOp.ABS, (m_id,), dt))
        is_fin = len(sg2.nodes)
        sg2.nodes.append(ScalarNode(is_fin, ScalarOp.LT, (abs_m, c_inf), bool_dt))
        safe_m = len(sg2.nodes)
        sg2.nodes.append(ScalarNode(safe_m, ScalarOp.SELECT, (is_fin, m_id, c_zero), dt))
        fin_safe.append((is_fin, safe_m))
    ex_nids: list[int] = []
    for s_idx, s_id in enumerate(src_nids2):
        is_fin, safe_m = fin_safe[src_to_red[s_idx]]
        safe_x = len(sg2.nodes)
        sg2.nodes.append(ScalarNode(safe_x, ScalarOp.SELECT, (is_fin, s_id, c_zero), dt))
        diff = len(sg2.nodes)
        sg2.nodes.append(ScalarNode(diff, ScalarOp.SUB, (safe_x, safe_m), dt))
        ex = len(sg2.nodes)
        sg2.nodes.append(ScalarNode(ex, ScalarOp.EXP, (diff,), dt))
        ex_nids.append(ex)
    if red_unroll_local:
        buckets2: list[list[int]] = [[] for _ in range(len(red_coords))]
        for s_idx, ex_id in enumerate(ex_nids):
            buckets2[src_to_red[s_idx]].append(ex_id)
        sum_list: list[int] = []
        for items in buckets2:
            if not items:
                sum_list.append(c_zero)
            else:
                acc = items[0]
                for it in items[1:]:
                    sid = len(sg2.nodes)
                    sg2.nodes.append(ScalarNode(sid, ScalarOp.ADD, (acc, it), dt))
                    acc = sid
                sum_list.append(acc)
        sum_nids = tuple(sum_list)
    else:
        sum_nids = tuple(ex_nids)
    stages.append(
        BatchLoop(
            len(stages),
            loop_dims,
            (ld2_src, ld2_max),
            (),
            (ReduceStore(ws_sum, out_dmap, red_inner_shape, dt, sum_nids, ReduceOpKind.SUM),),
            body=sg2,
            parallelizable=False,
        )
    )

    out_shape = node.shape
    out_static_loops, out_unroll = split_shape_axes(out_shape)
    out_loop_dims: tuple[SymDim | int, ...] = (*batch_sym_dims(out_shape), *out_static_loops)
    out_cnt = prod(out_unroll)
    s3_dmap = compute_dim_map(out_shape, out_shape, out_loop_dims)
    sg3 = ScalarGraph()
    m3_nids = tuple(range(out_cnt))
    for sid in m3_nids:
        sg3.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dt))
    s3_nids = tuple(range(out_cnt, 2 * out_cnt))
    for sid in s3_nids:
        sg3.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dt))
    ld3_max: DirectLoad | ScalarLoad = (
        ScalarLoad(ws_max, out_unroll, dt, m3_nids)
        if not s3_dmap
        else DirectLoad(ws_max, s3_dmap, out_unroll, dt, m3_nids)
    )
    ld3_sum: DirectLoad | ScalarLoad = (
        ScalarLoad(ws_sum, out_unroll, dt, s3_nids)
        if not s3_dmap
        else DirectLoad(ws_sum, s3_dmap, out_unroll, dt, s3_nids)
    )
    res_nids: list[int] = []
    if out_cnt > 0:
        c3_zero = len(sg3.nodes)
        sg3.nodes.append(ScalarNode(c3_zero, ScalarOp.CONST, (0.0,), dt))
        c3_one = len(sg3.nodes)
        sg3.nodes.append(ScalarNode(c3_one, ScalarOp.CONST, (1.0,), dt))
        for m_id, s_id in zip(m3_nids, s3_nids):
            pos = len(sg3.nodes)
            sg3.nodes.append(ScalarNode(pos, ScalarOp.GT, (s_id, c3_zero), bool_dt))
            safe_s = len(sg3.nodes)
            sg3.nodes.append(ScalarNode(safe_s, ScalarOp.SELECT, (pos, s_id, c3_one), dt))
            lg = len(sg3.nodes)
            sg3.nodes.append(ScalarNode(lg, ScalarOp.LOG, (safe_s,), dt))
            out_v = len(sg3.nodes)
            sg3.nodes.append(ScalarNode(out_v, ScalarOp.ADD, (m_id, lg), dt))
            res_nids.append(out_v)
    st3 = DirectStore(dst_buf, s3_dmap, out_unroll, dt, tuple(res_nids), accumulate=False)
    stages.append(
        BatchLoop(
            len(stages),
            out_loop_dims,
            (ld3_max, ld3_sum),
            (st3,),
            body=sg3,
            parallelizable=bool(out_loop_dims and 0 in s3_dmap),
        )
    )


def lower_batch_cluster(
    cl: Cluster,
    nodes: list[TensorNode],
    regions_by_id: dict[int, TensorCondRegion],
    buf_of_node: dict[int, str],
    materialized: set[int],
    out_positions: dict[int, list[tuple[int, int]]],
    reshape_roots: list[int],
    outer_dtypes: list[np.dtype],
    stages: list[KernelStage],
) -> None:
    scatter_ops = (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW, TensorOp.SCATTER_ADD_2D)
    batch_red_ops = (
        TensorOp.BATCH_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MIN,
    )
    inner_red_ops = (
        TensorOp.INNER_REDUCE_SUM,
        TensorOp.INNER_REDUCE_MAX,
        TensorOp.INNER_REDUCE_MIN,
    )
    for nid in cl.node_ids:
        node = nodes[nid]
        if node.op in scatter_ops:
            tgt = nodes[reshape_roots[node.args[0]]]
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
    loads: list[DirectLoad | ScalarLoad | GatherLoad | GatherWindowLoad | StridedLoad] = []
    stores: list[DirectStore] = []
    reductions: list[ReduceStore] = []
    scatters: list[ScatterAdd | ScatterAddWindow] = []
    sparse_accums: list[SparseBlockAccum] = []
    strided_stores: list[StridedStore] = []
    load_cache: dict[tuple[str, tuple[int | None, ...], tuple[int, ...]], tuple[int, ...]] = {}
    const_cache: dict[tuple[int, tuple[int, ...]], tuple[int, ...]] = {}
    scalar_vals: dict[int, tuple[int, ...]] = {}
    emitted_regions: dict[int, list[tuple[int, ...]]] = {}
    dup_out_copies: list[tuple[int, str]] = []

    def load_buf(
        bname: str,
        dmap: tuple[int | None, ...],
        unroll: tuple[int, ...],
        dtype: np.dtype,
    ) -> tuple[int, ...]:
        key = (bname, dmap, unroll)
        cached = load_cache.get(key)
        if cached is not None:
            return cached
        sids = []
        for _ in range(prod(unroll)):
            sid = len(sgraph.nodes)
            sgraph.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), dtype))
            sids.append(sid)
        res = tuple(sids)
        if not dmap:
            loads.append(ScalarLoad(bname, unroll, dtype, res))
        else:
            loads.append(DirectLoad(bname, dmap, unroll, dtype, res))
        load_cache[key] = res
        return res

    def ensure_val(
        aid: int,
        consumer_shape: HybridShape,
        *,
        broadcast: bool = False,
    ) -> tuple[int, ...]:
        rid = reshape_roots[aid]
        if rid in scalar_vals:
            return scalar_vals[rid]
        anode = nodes[aid]
        rnode = nodes[rid]
        if rid not in cluster_set:
            dmap = compute_dim_map(anode.shape, consumer_shape, loop_dims, broadcast=broadcast)
            read_unroll = tuple(d for d in anode.shape.dims[len(dmap) :] if isinstance(d, int))
            if rnode.op == TensorOp.CONST and rid not in buf_of_node:
                ckey = (rid, read_unroll)
                cached_c = const_cache.get(ckey)
                if cached_c is not None:
                    return cached_c
                sids = []
                for v in const_inner_scalars(rnode, read_unroll):
                    sid = len(sgraph.nodes)
                    sgraph.nodes.append(ScalarNode(sid, ScalarOp.CONST, (v,), anode.dtype))
                    sids.append(sid)
                res_c = tuple(sids)
                const_cache[ckey] = res_c
                return res_c
            if rnode.op == TensorOp.DIM_SIZE and rid not in buf_of_node:
                assert isinstance(rnode.payload, DimSizePayload)
                sid = len(sgraph.nodes)
                sgraph.nodes.append(
                    ScalarNode(sid, ScalarOp.DIM_SIZE, (rnode.payload.sym,), anode.dtype)
                )
                scalar_vals[rid] = (sid,)
                return scalar_vals[rid]
            return load_buf(buf_of_node[rid], dmap, read_unroll, anode.dtype)
        raise PDGCCompileError(f"Unresolved intra-cluster dependency on node {aid}")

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
        raise PDGCCompileError(f"Unexpected ENV_ARG({slot}) in root BatchLoop")

    for nid in cl.node_ids:
        node = nodes[nid]
        if node.op == TensorOp.GATHER:
            tbl, idx = nodes[node.args[0]], nodes[node.args[1]]
            tbl_inner = (
                tbl.shape.inner_shape[1:] if tbl.shape.is_static else tbl.shape.inner_shape
            )
            cnt = prod(idx.shape.inner_shape) * prod(tbl_inner)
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
                    tbl_inner,
                    node.dtype,
                    res,
                )
            )
            scalar_vals[nid] = res
        elif node.op == TensorOp.GATHER_WINDOW:
            assert isinstance(node.payload, GatherWindowPayload)
            tbl, base = nodes[node.args[0]], nodes[node.args[1]]
            tbl_inner = (
                tbl.shape.inner_shape[1:] if tbl.shape.is_static else tbl.shape.inner_shape
            )
            cnt = node.payload.width * prod(tbl_inner)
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
                    tbl_inner,
                    node.dtype,
                    res,
                    node.payload.offset,
                )
            )
            scalar_vals[nid] = res
        elif node.op == TensorOp.AFFINE_SLICE:
            assert isinstance(node.payload, AffineSlicePayload)
            src = nodes[node.args[0]]
            b_dmap: list[int | None] = []
            b_cur = 0
            for d in src.shape.batch_dims:
                if isinstance(d, SymDim):
                    b_dmap.append(b_cur)
                    b_cur += 1
                else:
                    b_dmap.append(None)
            n_static = len(loop_dims) - b_cur
            ax_strides = tuple(
                (b_cur + k, node.payload.strides[k])
                for k in range(n_static)
                if node.payload.strides[k] != 0
            )
            u_shape = node.payload.out_inner[n_static:]
            u_strides = node.payload.strides[n_static:]
            cnt = prod(u_shape)
            sids = []
            for _ in range(cnt):
                sid = len(sgraph.nodes)
                sgraph.nodes.append(ScalarNode(sid, ScalarOp.LOAD, (), node.dtype))
                sids.append(sid)
            res = tuple(sids)
            if cnt > 0:
                loads.append(
                    StridedLoad(
                        buf_of_node[src.id],
                        tuple(b_dmap),
                        src.shape.inner_size,
                        node.payload.offset,
                        ax_strides,
                        u_shape,
                        u_strides,
                        node.dtype,
                        res,
                    )
                )
            scalar_vals[nid] = res
        elif node.op in batch_red_ops or (
            node.op in inner_red_ops and is_split_inner_reduce(node, nodes)
        ):
            assert isinstance(node.payload, ReducePayload)
            src = nodes[node.args[0]]
            if node.op in (TensorOp.BATCH_REDUCE_SUM, TensorOp.INNER_REDUCE_SUM):
                kind, sop = ReduceOpKind.SUM, ScalarOp.ADD
            elif node.op in (TensorOp.BATCH_REDUCE_MAX, TensorOp.INNER_REDUCE_MAX):
                kind, sop = ReduceOpKind.MAX, ScalarOp.MAX
            else:
                kind, sop = ReduceOpKind.MIN, ScalarOp.MIN
            dst_buf = buf_of_node[nid]
            src_vals = ensure_val(src.id, src.shape)
            n_static = sum(1 for d in loop_dims if isinstance(d, int))
            split_axis = src.shape.batch_ndim + n_static
            src_unroll = src.shape.inner_shape[n_static:]
            red_unroll_local = {ax - split_axis for ax in node.payload.axes if ax >= split_axis}
            if red_unroll_local:
                red_inner_shape = (
                    tuple(1 if i in red_unroll_local else d for i, d in enumerate(src_unroll))
                    if node.payload.keepdims
                    else tuple(d for i, d in enumerate(src_unroll) if i not in red_unroll_local)
                )
                groups: dict[tuple[int, ...], list[int]] = {
                    oc: [] for oc in product(*(range(d) for d in red_inner_shape))
                }
                for s_flat, s_c in enumerate(product(*(range(d) for d in src_unroll))):
                    oc = (
                        tuple(0 if i in red_unroll_local else c for i, c in enumerate(s_c))
                        if node.payload.keepdims
                        else tuple(c for i, c in enumerate(s_c) if i not in red_unroll_local)
                    )
                    groups[oc].append(src_vals[s_flat])
                red_list: list[int] = []
                for out_c in product(*(range(d) for d in red_inner_shape)):
                    items = groups[out_c]
                    if not items:
                        sid = len(sgraph.nodes)
                        sgraph.nodes.append(
                            ScalarNode(
                                sid,
                                ScalarOp.CONST,
                                (scalar_reduce_identity(kind, node.dtype),),
                                node.dtype,
                            )
                        )
                        red_list.append(sid)
                    else:
                        acc_id = items[0]
                        for it in items[1:]:
                            sid = len(sgraph.nodes)
                            sgraph.nodes.append(ScalarNode(sid, sop, (acc_id, it), node.dtype))
                            acc_id = sid
                        red_list.append(acc_id)
                red_vals: tuple[int, ...] = tuple(red_list)
            else:
                red_inner_shape = src_unroll
                red_vals = src_vals
            reductions.append(
                ReduceStore(
                    dst_buf,
                    reduce_out_dim_map(
                        src.shape, loop_dims, node.payload.axes, node.payload.keepdims
                    ),
                    red_inner_shape,
                    node.dtype,
                    red_vals,
                    kind,
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                dup_out_copies.append((nid, dst_buf))
            continue
        elif node.op == TensorOp.SCATTER_ADD:
            idx, vals = nodes[node.args[1]], nodes[node.args[2]]
            dst_buf = buf_of_node[nid]
            tbl_inner = (
                node.shape.inner_shape[1:] if node.shape.is_static else node.shape.inner_shape
            )
            scatters.append(
                ScatterAdd(
                    dst_buf,
                    buf_of_node[idx.id],
                    compute_dim_map(idx.shape, vals.shape, loop_dims),
                    idx.shape.inner_shape,
                    tbl_inner,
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
            tbl_inner = (
                node.shape.inner_shape[1:] if node.shape.is_static else node.shape.inner_shape
            )
            scatters.append(
                ScatterAddWindow(
                    dst_buf,
                    buf_of_node[base.id],
                    compute_dim_map(base.shape, vals.shape, loop_dims),
                    node.payload.width,
                    tbl_inner,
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
        elif node.op == TensorOp.AFFINE_SCATTER_ADD:
            assert isinstance(node.payload, AffineScatterAddPayload)
            vals = nodes[node.args[0]]
            dst_buf = buf_of_node[nid]
            b_dmap = []
            b_cur = 0
            for d in node.shape.batch_dims:
                if isinstance(d, SymDim):
                    b_dmap.append(b_cur)
                    b_cur += 1
                else:
                    b_dmap.append(None)
            n_static = len(loop_dims) - b_cur
            ax_strides = tuple(
                (b_cur + k, node.payload.strides[k])
                for k in range(n_static)
                if node.payload.strides[k] != 0
            )
            val_unroll = vals.shape.inner_shape[n_static:]
            u_strides = node.payload.strides[n_static:]
            strided_stores.append(
                StridedStore(
                    dst_buf,
                    tuple(b_dmap),
                    node.shape.inner_size,
                    node.payload.offset,
                    ax_strides,
                    val_unroll,
                    u_strides,
                    node.dtype,
                    ensure_val(vals.id, vals.shape),
                    accumulate=True,
                )
            )
            if nid in out_positions and len(out_positions[nid]) > 1:
                dup_out_copies.append((nid, dst_buf))
            continue
        elif node.op == TensorOp.RESHAPE_INNER:
            aid = node.args[0]
            rid = reshape_roots[aid]
            if rid in scalar_vals:
                scalar_vals[nid] = scalar_vals[rid]
            else:
                rnode = nodes[rid]
                out_unroll = unroll_shape_for_loop(node.shape, loop_dims)
                if rnode.op == TensorOp.CONST and rid not in buf_of_node:
                    ckey = (rid, out_unroll)
                    cached_c = const_cache.get(ckey)
                    if cached_c is None:
                        sids = []
                        for v in const_inner_scalars(rnode, out_unroll):
                            sid = len(sgraph.nodes)
                            sgraph.nodes.append(ScalarNode(sid, ScalarOp.CONST, (v,), node.dtype))
                            sids.append(sid)
                        cached_c = tuple(sids)
                        const_cache[ckey] = cached_c
                    scalar_vals[nid] = cached_c
                else:
                    dmap = compute_dim_map(node.shape, node.shape, loop_dims)
                    scalar_vals[nid] = load_buf(buf_of_node[rid], dmap, out_unroll, node.dtype)
        else:
            is_bc = node.op in (TensorOp.ELEMENTWISE, TensorOp.BROADCAST)
            use_self_sh = node.op in (
                TensorOp.CONCAT_INNER,
                TensorOp.INNER_REDUCE_SUM,
                TensorOp.INNER_REDUCE_MAX,
                TensorOp.INNER_REDUCE_MIN,
                TensorOp.INNER_LOGSUMEXP,
            )
            out_unroll = unroll_shape_for_loop(node.shape, loop_dims)
            arg_s: list[tuple[int, ...]] = []
            arg_sh: list[HybridShape] = []
            arg_in: list[tuple[int, ...]] = []
            for a in node.args:
                ash = nodes[a].shape
                c_sh = ash if use_self_sh else node.shape
                arg_s.append(ensure_val(a, c_sh, broadcast=is_bc))
                arg_sh.append(ash)
                a_dmap = compute_dim_map(ash, c_sh, loop_dims, broadcast=is_bc)
                arg_in.append(tuple(d for d in ash.dims[len(a_dmap) :] if isinstance(d, int)))
            scalar_vals[nid] = emit_scalar_body(
                sgraph,
                node,
                arg_s,
                arg_sh,
                out_unroll,
                arg_in,
                regions_by_id,
                emitted_regions,
                fail_env,
                resolve_cond,
            )

        if nid in materialized:
            dmap = compute_dim_map(node.shape, node.shape, loop_dims)
            out_unroll = unroll_shape_for_loop(node.shape, loop_dims)
            if nid in out_positions:
                for pos, _ in out_positions[nid]:
                    stores.append(
                        DirectStore(
                            f"out_{pos}",
                            dmap,
                            out_unroll,
                            node.dtype,
                            scalar_vals[nid],
                        )
                    )
            else:
                stores.append(
                    DirectStore(
                        buf_of_node[nid], dmap, out_unroll, node.dtype, scalar_vals[nid]
                    )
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
        and not strided_stores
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
            strided_stores=tuple(strided_stores),
            parallelizable=is_parallelizable,
        )
    )
    for nid, src_buf in dup_out_copies:
        node = nodes[nid]
        for pos, oid in out_positions[nid][1:]:
            stages.append(
                emit_copy_stage(
                    len(stages), src_buf, None, f"out_{pos}", nodes[oid].shape, node.dtype
                )
            )


__all__ = ["emit_copy_stage", "emit_split_logsumexp_stages", "lower_batch_cluster"]
