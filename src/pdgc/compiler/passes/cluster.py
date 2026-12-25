from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod

import numpy as np

from ...typing.shapes import SymDim
from ..ir.tensor_ir import (
    CondOutPayload,
    ConstPayload,
    OpaqueCallPayload,
    ScanOutPayload,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ._axis_plan import (
    const_varying_tail,
    is_split_inner_reduce,
    plan_node_loop_dims,
    unroll_shape_for_loop,
)
from ._cond_fuse import fuse_cond_regions
from ._lower_maps import compute_dim_map


@dataclass(frozen=True)
class Cluster:
    kind: str
    loop_dims: tuple[SymDim | int, ...]
    node_ids: tuple[int, ...]


def is_zero_const(node: TensorNode) -> bool:
    if node.op != TensorOp.CONST:
        return False
    assert isinstance(node.payload, ConstPayload)
    if node.payload.fill is not None:
        return bool(node.payload.fill == 0)
    if node.payload.value is not None:
        return bool(np.all(np.asarray(node.payload.value) == 0))
    return False


def reshape_alias_roots(graph: TensorGraph) -> list[int]:
    nodes = graph.nodes
    raw_root = list(range(len(nodes)))
    for node in nodes:
        if (
            node.op == TensorOp.RESHAPE_INNER
            and nodes[node.args[0]].shape.batch_dims == node.shape.batch_dims
        ):
            raw_root[node.id] = raw_root[node.args[0]]

    pinned: set[int] = set()
    scans_by_id = {r.id: r for r in graph.scan_regions}
    for node in nodes:
        if node.op == TensorOp.RESHAPE_INNER and raw_root[node.id] != node.id:
            rnode = nodes[raw_root[node.id]]
            if rnode.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
                if rnode.shape.ndim == 0 or rnode.shape.dims[0] != node.shape.dims[0]:
                    pinned.add(node.id)
            elif rnode.op == TensorOp.SCATTER_ADD_2D:
                if rnode.shape.ndim < 2 or rnode.shape.dims[:2] != node.shape.dims[:2]:
                    pinned.add(node.id)
            elif rnode.op == TensorOp.SCAN_OUT:
                assert isinstance(rnode.payload, ScanOutPayload)
                if not rnode.payload.is_carry and (
                    rnode.shape.ndim == 0 or rnode.shape.dims[0] != node.shape.dims[0]
                ):
                    pinned.add(node.id)
        if node.op in (
            TensorOp.GATHER,
            TensorOp.GATHER_WINDOW,
            TensorOp.SCATTER_ADD,
            TensorOp.SCATTER_ADD_WINDOW,
        ):
            aid = node.args[0]
            rid = raw_root[aid]
            if rid != aid and (
                nodes[rid].shape.ndim == 0
                or nodes[rid].shape.dims[0] != nodes[aid].shape.dims[0]
            ):
                pinned.add(aid)
        elif node.op == TensorOp.SCATTER_ADD_2D:
            aid = node.args[0]
            rid = raw_root[aid]
            if rid != aid and (
                nodes[rid].shape.ndim < 2
                or nodes[rid].shape.dims[:2] != nodes[aid].shape.dims[:2]
            ):
                pinned.add(aid)
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            sreg = scans_by_id[node.payload.region_id]
            for aid in sreg.xs_ids:
                rid = raw_root[aid]
                if rid != aid and (
                    nodes[rid].shape.ndim == 0
                    or nodes[rid].shape.dims[0] != nodes[aid].shape.dims[0]
                ):
                    pinned.add(aid)

    if not pinned:
        return raw_root
    roots = list(range(len(nodes)))
    for node in nodes:
        if (
            node.id not in pinned
            and node.op == TensorOp.RESHAPE_INNER
            and nodes[node.args[0]].shape.batch_dims == node.shape.batch_dims
        ):
            roots[node.id] = roots[node.args[0]]
    return roots


def cluster_graph(graph: TensorGraph, output_ids: Sequence[int]) -> list[Cluster]:
    nodes = graph.nodes
    regions_by_id = {r.id: r for r in graph.regions}
    scans_by_id = {r.id: r for r in graph.scan_regions}
    out_set = set(output_ids)
    roots = reshape_alias_roots(graph)

    linalg_ops = (TensorOp.MATMUL, TensorOp.CHOLESKY, TensorOp.TRSM, TensorOp.LU_SOLVE)
    sink_ops = (
        TensorOp.BATCH_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MIN,
        TensorOp.SCATTER_ADD,
        TensorOp.SCATTER_ADD_WINDOW,
        TensorOp.SCATTER_ADD_2D,
        TensorOp.AFFINE_SCATTER_ADD,
    )
    red_ops = (
        TensorOp.INNER_REDUCE_SUM,
        TensorOp.INNER_REDUCE_MAX,
        TensorOp.INNER_REDUCE_MIN,
        TensorOp.INNER_LOGSUMEXP,
        TensorOp.BATCH_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MIN,
    )

    planned_dims = [plan_node_loop_dims(n, nodes) for n in nodes]
    split_reduce_sinks: set[int] = set()
    split_lse: set[int] = set()
    for node in nodes:
        if is_split_inner_reduce(node, nodes):
            if node.op == TensorOp.INNER_LOGSUMEXP:
                split_lse.add(node.id)
            else:
                split_reduce_sinks.add(node.id)

    must_materialize: set[int] = {roots[oid] for oid in out_set}
    for node in nodes:
        if node.op in linalg_ops or node.op == TensorOp.BATCH_PERMUTE or node.id in split_lse:
            must_materialize.update(roots[a] for a in node.args)
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            sreg = scans_by_id[node.payload.region_id]
            must_materialize.add(node.id)
            must_materialize.update(roots[i] for i in sreg.init_ids)
            must_materialize.update(roots[x] for x in sreg.xs_ids)
            must_materialize.update(roots[e] for e in sreg.env_ids)
        elif node.op in (TensorOp.GATHER, TensorOp.GATHER_WINDOW):
            must_materialize.add(roots[node.args[0]])
            must_materialize.add(roots[node.args[1]])
        elif node.op == TensorOp.AFFINE_SLICE:
            must_materialize.add(roots[node.args[0]])
        elif node.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
            if not is_zero_const(nodes[roots[node.args[0]]]):
                must_materialize.add(roots[node.args[0]])
            must_materialize.add(roots[node.args[1]])
        elif node.op == TensorOp.SCATTER_ADD_2D:
            if not is_zero_const(nodes[roots[node.args[0]]]):
                must_materialize.add(roots[node.args[0]])
            must_materialize.add(roots[node.args[1]])
            must_materialize.add(roots[node.args[2]])
        elif roots[node.id] == node.id and any(isinstance(d, int) for d in planned_dims[node.id]):
            domain = planned_dims[node.id]
            is_bc = node.op in (TensorOp.ELEMENTWISE, TensorOp.BROADCAST)
            for aid in node.args:
                rid = roots[aid]
                rnode = nodes[rid]
                if rnode.op != TensorOp.CONST:
                    continue
                vtail = const_varying_tail(rnode)
                if vtail == 0:
                    continue
                anode = nodes[aid]
                if node.op == TensorOp.RESHAPE_INNER:
                    read_unroll = unroll_shape_for_loop(node.shape, domain)
                else:
                    c_sh = (
                        anode.shape
                        if (
                            node.op in red_ops
                            or node.op in (TensorOp.CONCAT_INNER, TensorOp.AFFINE_SCATTER_ADD)
                        )
                        else node.shape
                    )
                    dmap = compute_dim_map(anode.shape, c_sh, domain, broadcast=is_bc)
                    read_unroll = tuple(
                        d for d in anode.shape.dims[len(dmap) :] if isinstance(d, int)
                    )
                if anode.shape.inner_shape != rnode.shape.inner_shape or vtail > len(read_unroll):
                    must_materialize.add(rid)

    node_to_unit: dict[int, int] = {}
    unit_nodes: list[list[int]] = []
    unit_kind: list[str] = []
    unit_dims: list[tuple[SymDim | int, ...]] = []
    cond_unit: dict[int, int] = {}
    opaque_unit: dict[int, int] = {}
    scan_unit: dict[int, int] = {}

    for node in nodes:
        if node.op == TensorOp.INPUT:
            continue
        if roots[node.id] != node.id:
            continue
        if node.op in (TensorOp.CONST, TensorOp.DIM_SIZE) and node.id not in must_materialize:
            continue
        if node.op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            rid = node.payload.region_id
            if rid not in cond_unit:
                cond_unit[rid] = len(unit_nodes)
                unit_nodes.append([])
                unit_kind.append("batch_loop")
                unit_dims.append(planned_dims[node.id])
            uid = cond_unit[rid]
            unit_nodes[uid].append(node.id)
            node_to_unit[node.id] = uid
        elif node.op == TensorOp.OPAQUE_CALL:
            assert isinstance(node.payload, OpaqueCallPayload)
            cid = node.payload.call_id
            if cid not in opaque_unit:
                opaque_unit[cid] = len(unit_nodes)
                unit_nodes.append([])
                unit_kind.append("batch_loop")
                unit_dims.append(planned_dims[node.id])
            uid = opaque_unit[cid]
            unit_nodes[uid].append(node.id)
            node_to_unit[node.id] = uid
        elif node.op in linalg_ops:
            uid = len(unit_nodes)
            unit_nodes.append([node.id])
            unit_kind.append("linalg")
            unit_dims.append(planned_dims[node.id])
            node_to_unit[node.id] = uid
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            rid = node.payload.region_id
            if rid not in scan_unit:
                scan_unit[rid] = len(unit_nodes)
                unit_nodes.append([])
                unit_kind.append("scan")
                unit_dims.append(())
            uid = scan_unit[rid]
            unit_nodes[uid].append(node.id)
            node_to_unit[node.id] = uid
        elif node.op == TensorOp.BATCH_PERMUTE:
            uid = len(unit_nodes)
            unit_nodes.append([node.id])
            unit_kind.append("permute")
            unit_dims.append(planned_dims[node.id])
            node_to_unit[node.id] = uid
        elif node.id in split_lse:
            uid = len(unit_nodes)
            unit_nodes.append([node.id])
            unit_kind.append("logsumexp")
            unit_dims.append(planned_dims[node.id])
            node_to_unit[node.id] = uid
        else:
            uid = len(unit_nodes)
            unit_nodes.append([node.id])
            unit_kind.append("batch_loop")
            unit_dims.append(planned_dims[node.id])
            node_to_unit[node.id] = uid

    n_units = len(unit_nodes)
    succs: list[set[int]] = [set() for _ in range(n_units)]
    preds: list[set[int]] = [set() for _ in range(n_units)]
    barrier_edges: set[tuple[int, int]] = set()

    def add_edge(src_nid: int, dst_uid: int, dst_node: TensorNode, is_barrier: bool) -> None:
        rid = roots[src_nid]
        src_uid = node_to_unit.get(rid)
        if src_uid is None or src_uid == dst_uid:
            return
        succs[src_uid].add(dst_uid)
        preds[dst_uid].add(src_uid)
        src_node = nodes[rid]
        if (
            is_barrier
            or unit_kind[src_uid] != "batch_loop"
            or unit_kind[dst_uid] != "batch_loop"
            or src_node.op in sink_ops
            or src_node.id in split_reduce_sinks
            or unit_dims[src_uid] != unit_dims[dst_uid]
        ):
            barrier_edges.add((src_uid, dst_uid))
            return
        domain = unit_dims[dst_uid]
        if any(isinstance(d, int) for d in domain):
            own_dmap = compute_dim_map(src_node.shape, src_node.shape, domain)
            own_unroll = unroll_shape_for_loop(src_node.shape, domain)
            anode = nodes[src_nid]
            if dst_node.op == TensorOp.RESHAPE_INNER:
                read_dmap = compute_dim_map(dst_node.shape, dst_node.shape, domain)
                read_unroll = unroll_shape_for_loop(dst_node.shape, domain)
            else:
                is_bc = dst_node.op in (TensorOp.ELEMENTWISE, TensorOp.BROADCAST)
                c_sh = (
                    anode.shape
                    if (
                        dst_node.op in red_ops
                        or dst_node.op in (TensorOp.CONCAT_INNER, TensorOp.AFFINE_SCATTER_ADD)
                    )
                    else dst_node.shape
                )
                read_dmap = compute_dim_map(anode.shape, c_sh, domain, broadcast=is_bc)
                read_unroll = tuple(
                    d for d in anode.shape.dims[len(read_dmap) :] if isinstance(d, int)
                )
            if read_dmap != own_dmap or prod(read_unroll) != prod(own_unroll):
                barrier_edges.add((src_uid, dst_uid))

    for uid, nids in enumerate(unit_nodes):
        for nid in nids:
            node = nodes[nid]
            if node.op == TensorOp.SCAN_OUT:
                assert isinstance(node.payload, ScanOutPayload)
                sreg = scans_by_id[node.payload.region_id]
                for dep in (*sreg.init_ids, *sreg.xs_ids, *sreg.env_ids):
                    add_edge(dep, uid, node, True)
            elif node.op == TensorOp.COND_OUT:
                assert isinstance(node.payload, CondOutPayload)
                reg = regions_by_id[node.payload.region_id]
                add_edge(reg.pred_id, uid, node, False)
                for eid in reg.env_ids:
                    add_edge(eid, uid, node, False)
            elif node.op in (TensorOp.GATHER, TensorOp.GATHER_WINDOW):
                add_edge(node.args[0], uid, node, True)
                add_edge(node.args[1], uid, node, True)
            elif node.op == TensorOp.AFFINE_SLICE:
                add_edge(node.args[0], uid, node, True)
            elif node.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
                add_edge(node.args[0], uid, node, True)
                add_edge(node.args[1], uid, node, True)
                add_edge(node.args[2], uid, node, False)
            elif node.op == TensorOp.SCATTER_ADD_2D:
                add_edge(node.args[0], uid, node, True)
                add_edge(node.args[1], uid, node, True)
                add_edge(node.args[2], uid, node, True)
                add_edge(node.args[3], uid, node, False)
            else:
                for aid in node.args:
                    add_edge(aid, uid, node, False)

    in_deg = [len(preds[u]) for u in range(n_units)]
    ready: list[int] = [u for u in range(n_units) if in_deg[u] == 0]
    scheduled: set[int] = set()
    clusters: list[Cluster] = []

    while ready:
        ready.sort()
        seed = ready[0]
        if unit_kind[seed] != "batch_loop":
            ready.remove(seed)
            scheduled.add(seed)
            for v in succs[seed]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    ready.append(v)
            clusters.append(Cluster(unit_kind[seed], unit_dims[seed], tuple(unit_nodes[seed])))
            continue

        domain = unit_dims[seed]
        cluster_units: list[int] = []
        cluster_set: set[int] = set()
        q: deque[int] = deque()
        for u in list(ready):
            if unit_kind[u] == "batch_loop" and unit_dims[u] == domain:
                q.append(u)
                ready.remove(u)

        while q:
            u = q.popleft()
            if u in scheduled:
                continue
            if any((p, u) in barrier_edges for p in preds[u] if p in cluster_set):
                ready.append(u)
                continue
            scheduled.add(u)
            cluster_units.append(u)
            cluster_set.add(u)
            for v in sorted(succs[u]):
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    if (
                        unit_kind[v] == "batch_loop"
                        and unit_dims[v] == domain
                        and not any((p, v) in barrier_edges for p in preds[v] if p in cluster_set)
                    ):
                        q.append(v)
                    else:
                        ready.append(v)

        c_nodes: list[int] = []
        for u in cluster_units:
            c_nodes.extend(unit_nodes[u])
        if c_nodes:
            clusters.append(Cluster("batch_loop", domain, tuple(c_nodes)))

    for oid in dict.fromkeys(output_ids):
        if nodes[roots[oid]].op == TensorOp.INPUT:
            clusters.append(Cluster("copy_input", planned_dims[oid], (oid,)))

    return clusters


__all__ = ["Cluster", "is_zero_const", "reshape_alias_roots", "fuse_cond_regions", "cluster_graph"]
