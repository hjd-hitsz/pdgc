from __future__ import annotations

from collections.abc import Sequence

from ..ir.tensor_ir import (
    CondOutPayload,
    EnvArgPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
    TensorScanRegion,
)


def _append_branch_graph(
    dst_nodes: list[TensorNode],
    dst_regions: list[TensorCondRegion],
    src_graph: TensorGraph,
    src_outs: tuple[int, ...],
    env_remap: dict[int, int],
    direct_replace: dict[int, int],
) -> tuple[int, ...]:
    id_map: dict[int, int] = {}
    reg_map: dict[int, int] = {}
    src_regs = {r.id: r for r in src_graph.regions}

    for node in src_graph.nodes:
        if node.op == TensorOp.ENV_ARG:
            assert isinstance(node.payload, EnvArgPayload)
            if node.payload.slot in direct_replace:
                id_map[node.id] = direct_replace[node.payload.slot]
                continue
            new_id = len(dst_nodes)
            dst_nodes.append(
                TensorNode(
                    new_id,
                    node.op,
                    (),
                    node.shape,
                    node.dtype,
                    EnvArgPayload(env_remap[node.payload.slot]),
                )
            )
            id_map[node.id] = new_id
            continue

        remapped = tuple(id_map[a] for a in node.args)
        payload = node.payload
        if node.op == TensorOp.COND_OUT:
            assert isinstance(payload, CondOutPayload)
            if payload.region_id not in reg_map:
                old_r = src_regs[payload.region_id]
                new_rid = len(dst_regions)
                dst_regions.append(
                    TensorCondRegion(
                        new_rid,
                        id_map[old_r.pred_id],
                        tuple(id_map[e] for e in old_r.env_ids),
                        old_r.true_graph,
                        old_r.false_graph,
                        old_r.true_outs,
                        old_r.false_outs,
                    )
                )
                reg_map[payload.region_id] = new_rid
            payload = CondOutPayload(reg_map[payload.region_id], payload.slot)

        new_id = len(dst_nodes)
        dst_nodes.append(TensorNode(new_id, node.op, remapped, node.shape, node.dtype, payload))
        id_map[node.id] = new_id

    return tuple(id_map[o] for o in src_outs)


def fuse_cond_regions(
    graph: TensorGraph,
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    rec_regions: list[TensorCondRegion] = []
    for reg in graph.regions:
        tg, to = fuse_cond_regions(reg.true_graph, reg.true_outs)
        fg, fo = fuse_cond_regions(reg.false_graph, reg.false_outs)
        rec_regions.append(TensorCondRegion(reg.id, reg.pred_id, reg.env_ids, tg, fg, to, fo))
    rec_scans: list[TensorScanRegion] = []
    for sreg in graph.scan_regions:
        all_o = (*sreg.body_carry_outs, *sreg.body_y_outs)
        bg, bo = fuse_cond_regions(sreg.body_graph, all_o)
        n_c = len(sreg.body_carry_outs)
        rec_scans.append(
            TensorScanRegion(
                sreg.id,
                sreg.length_dim,
                sreg.reverse,
                sreg.init_ids,
                sreg.xs_ids,
                sreg.env_ids,
                bg,
                bo[:n_c],
                bo[n_c:],
            )
        )
    if len(rec_regions) <= 1 or rec_scans:
        return TensorGraph(
            nodes=list(graph.nodes), regions=rec_regions, scan_regions=rec_scans
        ), tuple(output_ids)

    cur_nodes = list(graph.nodes)
    cur_regions = list(rec_regions)
    merged = True
    while merged:
        merged = False
        reg_by_id = {r.id: r for r in cur_regions}
        cond_owner: dict[int, tuple[int, int]] = {}
        for n in cur_nodes:
            if n.op == TensorOp.COND_OUT:
                assert isinstance(n.payload, CondOutPayload)
                cond_owner[n.id] = (n.payload.region_id, n.payload.slot)

        ancestors: list[set[int]] = [set() for _ in range(len(cur_nodes))]
        for n in cur_nodes:
            deps: set[int] = set(n.args)
            if n.op == TensorOp.COND_OUT:
                assert isinstance(n.payload, CondOutPayload)
                r = reg_by_id[n.payload.region_id]
                deps.add(r.pred_id)
                deps.update(r.env_ids)
            acc = set(deps)
            for d in deps:
                acc.update(ancestors[d])
            ancestors[n.id] = acc

        reg_outs: dict[int, set[int]] = {r.id: set() for r in cur_regions}
        for nid, (rid, _) in cond_owner.items():
            reg_outs[rid].add(nid)

        for i in range(len(cur_regions)):
            r1 = cur_regions[i]
            for j in range(i + 1, len(cur_regions)):
                r2 = cur_regions[j]
                if r1.pred_id != r2.pred_id:
                    continue
                if (
                    r1.true_graph.scan_regions
                    or r1.false_graph.scan_regions
                    or r2.true_graph.scan_regions
                    or r2.false_graph.scan_regions
                ):
                    continue
                r1_deps = {r1.pred_id, *r1.env_ids}
                r1_anc = set(r1_deps)
                for d in r1_deps:
                    r1_anc.update(ancestors[d])
                if r1_anc & reg_outs[r2.id]:
                    continue
                if any(
                    eid not in reg_outs[r1.id] and (ancestors[eid] & reg_outs[r1.id])
                    for eid in r2.env_ids
                ):
                    continue

                t_nodes = list(r1.true_graph.nodes)
                t_regs = list(r1.true_graph.regions)
                f_nodes = list(r1.false_graph.nodes)
                f_regs = list(r1.false_graph.regions)
                new_env = list(r1.env_ids)
                env_lookup = {eid: idx for idx, eid in enumerate(new_env)}
                env_remap: dict[int, int] = {}
                t_direct: dict[int, int] = {}
                f_direct: dict[int, int] = {}
                for old_s, eid in enumerate(r2.env_ids):
                    if eid in cond_owner and cond_owner[eid][0] == r1.id:
                        r1_slot = cond_owner[eid][1]
                        t_direct[old_s] = r1.true_outs[r1_slot]
                        f_direct[old_s] = r1.false_outs[r1_slot]
                    else:
                        if eid not in env_lookup:
                            env_lookup[eid] = len(new_env)
                            new_env.append(eid)
                        env_remap[old_s] = env_lookup[eid]

                t2_outs = _append_branch_graph(
                    t_nodes, t_regs, r2.true_graph, r2.true_outs, env_remap, t_direct
                )
                f2_outs = _append_branch_graph(
                    f_nodes, f_regs, r2.false_graph, r2.false_outs, env_remap, f_direct
                )
                slot_offset = len(r1.true_outs)
                fused = TensorCondRegion(
                    r1.id,
                    r1.pred_id,
                    tuple(new_env),
                    TensorGraph(nodes=t_nodes, regions=t_regs),
                    TensorGraph(nodes=f_nodes, regions=f_regs),
                    r1.true_outs + t2_outs,
                    r1.false_outs + f2_outs,
                )
                updated_nodes: list[TensorNode] = []
                for n in cur_nodes:
                    if n.op == TensorOp.COND_OUT:
                        assert isinstance(n.payload, CondOutPayload)
                        if n.payload.region_id == r2.id:
                            updated_nodes.append(
                                TensorNode(
                                    n.id,
                                    n.op,
                                    n.args,
                                    n.shape,
                                    n.dtype,
                                    CondOutPayload(r1.id, slot_offset + n.payload.slot),
                                )
                            )
                            continue
                    updated_nodes.append(n)
                cur_nodes = updated_nodes
                cur_regions[i] = fused
                del cur_regions[j]
                merged = True
                break
            if merged:
                break

    rid_compact = {r.id: idx for idx, r in enumerate(cur_regions)}
    final_regions = [
        TensorCondRegion(
            rid_compact[r.id],
            r.pred_id,
            r.env_ids,
            r.true_graph,
            r.false_graph,
            r.true_outs,
            r.false_outs,
        )
        for r in cur_regions
    ]
    final_nodes: list[TensorNode] = []
    for n in cur_nodes:
        if n.op == TensorOp.COND_OUT:
            assert isinstance(n.payload, CondOutPayload)
            final_nodes.append(
                TensorNode(
                    n.id,
                    n.op,
                    n.args,
                    n.shape,
                    n.dtype,
                    CondOutPayload(rid_compact[n.payload.region_id], n.payload.slot),
                )
            )
        else:
            final_nodes.append(n)
    return _toposort_graph(final_nodes, final_regions, output_ids)


def _toposort_graph(
    nodes: list[TensorNode],
    regions: list[TensorCondRegion],
    output_ids: Sequence[int],
) -> tuple[TensorGraph, tuple[int, ...]]:
    reg_by_id = {r.id: r for r in regions}
    visited: set[int] = set()
    order: list[int] = []

    def visit(nid: int) -> None:
        if nid in visited:
            return
        visited.add(nid)
        node = nodes[nid]
        for aid in node.args:
            visit(aid)
        if node.op == TensorOp.COND_OUT:
            assert isinstance(node.payload, CondOutPayload)
            reg = reg_by_id[node.payload.region_id]
            visit(reg.pred_id)
            for eid in reg.env_ids:
                visit(eid)
        order.append(nid)

    for node in nodes:
        if node.op == TensorOp.INPUT:
            visit(node.id)
    for node in nodes:
        visit(node.id)

    old_to_new = {old_id: new_id for new_id, old_id in enumerate(order)}
    sorted_nodes = [
        TensorNode(
            old_to_new[old_id],
            nodes[old_id].op,
            tuple(old_to_new[a] for a in nodes[old_id].args),
            nodes[old_id].shape,
            nodes[old_id].dtype,
            nodes[old_id].payload,
        )
        for old_id in order
    ]
    sorted_regions = [
        TensorCondRegion(
            r.id,
            old_to_new[r.pred_id],
            tuple(old_to_new[e] for e in r.env_ids),
            r.true_graph,
            r.false_graph,
            r.true_outs,
            r.false_outs,
        )
        for r in regions
    ]
    return TensorGraph(nodes=sorted_nodes, regions=sorted_regions), tuple(
        old_to_new[oid] for oid in output_ids
    )


__all__ = ["fuse_cond_regions"]
