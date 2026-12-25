from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ...typing.shapes import HybridShape, SymDim
from ..ir.tensor_ir import (
    CondOutPayload,
    ConstPayload,
    OpaqueCallPayload,
    ScanOutPayload,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ._cond_fuse import fuse_cond_regions


@dataclass(frozen=True)
class Cluster:
    kind: str
    loop_dims: tuple[SymDim, ...]
    node_ids: tuple[int, ...]


def _batch_sym_dims(shape: HybridShape) -> tuple[SymDim, ...]:
    return tuple(d for d in shape.batch_dims if isinstance(d, SymDim))


def is_zero_const(node: TensorNode) -> bool:
    if node.op != TensorOp.CONST:
        return False
    assert isinstance(node.payload, ConstPayload)
    if node.payload.fill is not None:
        return bool(node.payload.fill == 0)
    if node.payload.value is not None:
        return bool(np.all(np.asarray(node.payload.value) == 0))
    return False


def cluster_graph(graph: TensorGraph, output_ids: Sequence[int]) -> list[Cluster]:
    nodes = graph.nodes
    regions_by_id = {r.id: r for r in graph.regions}
    scans_by_id = {r.id: r for r in graph.scan_regions}
    out_set = set(output_ids)

    linalg_ops = (TensorOp.MATMUL, TensorOp.CHOLESKY, TensorOp.TRSM, TensorOp.LU_SOLVE)
    sink_ops = (
        TensorOp.BATCH_REDUCE_SUM,
        TensorOp.BATCH_REDUCE_MAX,
        TensorOp.BATCH_REDUCE_MIN,
        TensorOp.SCATTER_ADD,
        TensorOp.SCATTER_ADD_WINDOW,
        TensorOp.SCATTER_ADD_2D,
    )

    must_materialize: set[int] = set(out_set)
    for node in nodes:
        if node.op in linalg_ops or node.op == TensorOp.BATCH_PERMUTE:
            must_materialize.update(node.args)
        elif node.op == TensorOp.SCAN_OUT:
            assert isinstance(node.payload, ScanOutPayload)
            sreg = scans_by_id[node.payload.region_id]
            must_materialize.add(node.id)
            must_materialize.update(sreg.init_ids)
            must_materialize.update(sreg.xs_ids)
            must_materialize.update(sreg.env_ids)
        elif node.op in (TensorOp.GATHER, TensorOp.GATHER_WINDOW):
            must_materialize.add(node.args[0])
            must_materialize.add(node.args[1])
        elif node.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
            if not is_zero_const(nodes[node.args[0]]):
                must_materialize.add(node.args[0])
            must_materialize.add(node.args[1])
        elif node.op == TensorOp.SCATTER_ADD_2D:
            if not is_zero_const(nodes[node.args[0]]):
                must_materialize.add(node.args[0])
            must_materialize.add(node.args[1])
            must_materialize.add(node.args[2])

    node_to_unit: dict[int, int] = {}
    unit_nodes: list[list[int]] = []
    unit_kind: list[str] = []
    unit_dims: list[tuple[SymDim, ...]] = []
    cond_unit: dict[int, int] = {}
    opaque_unit: dict[int, int] = {}
    scan_unit: dict[int, int] = {}

    for node in nodes:
        if node.op == TensorOp.INPUT:
            continue
        if (
            node.op == TensorOp.RESHAPE_INNER
            and node.id not in must_materialize
            and nodes[node.args[0]].op == TensorOp.INPUT
            and nodes[node.args[0]].shape.batch_dims == node.shape.batch_dims
        ):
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
                unit_dims.append(_batch_sym_dims(node.shape))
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
                unit_dims.append(_batch_sym_dims(node.shape))
            uid = opaque_unit[cid]
            unit_nodes[uid].append(node.id)
            node_to_unit[node.id] = uid
        elif node.op in linalg_ops:
            uid = len(unit_nodes)
            unit_nodes.append([node.id])
            unit_kind.append("linalg")
            unit_dims.append(_batch_sym_dims(node.shape))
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
            unit_dims.append(_batch_sym_dims(node.shape))
            node_to_unit[node.id] = uid
        else:
            uid = len(unit_nodes)
            unit_nodes.append([node.id])
            unit_kind.append("batch_loop")
            if node.op in (
                TensorOp.BATCH_REDUCE_SUM,
                TensorOp.BATCH_REDUCE_MAX,
                TensorOp.BATCH_REDUCE_MIN,
            ):
                loop_d = _batch_sym_dims(nodes[node.args[0]].shape)
            elif node.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
                loop_d = _batch_sym_dims(nodes[node.args[2]].shape)
            elif node.op == TensorOp.SCATTER_ADD_2D:
                loop_d = _batch_sym_dims(nodes[node.args[3]].shape)
            else:
                loop_d = _batch_sym_dims(node.shape)
            unit_dims.append(loop_d)
            node_to_unit[node.id] = uid

    n_units = len(unit_nodes)
    succs: list[set[int]] = [set() for _ in range(n_units)]
    preds: list[set[int]] = [set() for _ in range(n_units)]
    barrier_edges: set[tuple[int, int]] = set()

    def add_edge(src_nid: int, dst_uid: int, is_barrier: bool) -> None:
        src_uid = node_to_unit.get(src_nid)
        if src_uid is None or src_uid == dst_uid:
            return
        succs[src_uid].add(dst_uid)
        preds[dst_uid].add(src_uid)
        src_node = nodes[unit_nodes[src_uid][0]]
        if (
            is_barrier
            or unit_kind[src_uid] != "batch_loop"
            or unit_kind[dst_uid] != "batch_loop"
            or src_node.op in sink_ops
            or unit_dims[src_uid] != unit_dims[dst_uid]
        ):
            barrier_edges.add((src_uid, dst_uid))

    for uid, nids in enumerate(unit_nodes):
        for nid in nids:
            node = nodes[nid]
            if node.op == TensorOp.SCAN_OUT:
                assert isinstance(node.payload, ScanOutPayload)
                sreg = scans_by_id[node.payload.region_id]
                for dep in (*sreg.init_ids, *sreg.xs_ids, *sreg.env_ids):
                    add_edge(dep, uid, True)
            elif node.op == TensorOp.COND_OUT:
                assert isinstance(node.payload, CondOutPayload)
                reg = regions_by_id[node.payload.region_id]
                add_edge(reg.pred_id, uid, False)
                for eid in reg.env_ids:
                    add_edge(eid, uid, False)
            elif node.op in (TensorOp.GATHER, TensorOp.GATHER_WINDOW):
                add_edge(node.args[0], uid, True)
                add_edge(node.args[1], uid, True)
            elif node.op in (TensorOp.SCATTER_ADD, TensorOp.SCATTER_ADD_WINDOW):
                add_edge(node.args[0], uid, True)
                add_edge(node.args[1], uid, True)
                add_edge(node.args[2], uid, False)
            elif node.op == TensorOp.SCATTER_ADD_2D:
                add_edge(node.args[0], uid, True)
                add_edge(node.args[1], uid, True)
                add_edge(node.args[2], uid, True)
                add_edge(node.args[3], uid, False)
            else:
                for aid in node.args:
                    add_edge(aid, uid, False)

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

    for oid in out_set:
        if nodes[oid].op == TensorOp.INPUT:
            clusters.append(Cluster("copy_input", _batch_sym_dims(nodes[oid].shape), (oid,)))

    return clusters


__all__ = ["Cluster", "is_zero_const", "fuse_cond_regions", "cluster_graph"]
