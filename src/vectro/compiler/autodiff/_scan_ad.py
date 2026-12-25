from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape
from ..ir.tensor_ir import (
    EnvArgPayload,
    ScalarOp,
    ScanOutPayload,
    TensorGraph,
    TensorNode,
    TensorOp,
    TensorScanRegion,
)
from ._custom_ad import _accumulate, _zero
from ._graph_ops import GraphEmitter
from ._shape_ops import clone_tensor_graph


def _remap_env_slots(graph: TensorGraph, slot_map: dict[int, int]) -> TensorGraph:
    new_nodes = [
        TensorNode(
            n.id, n.op, n.args, n.shape, n.dtype, EnvArgPayload(slot_map[n.payload.slot])
        )
        if n.op == TensorOp.ENV_ARG and isinstance(n.payload, EnvArgPayload)
        else n
        for n in graph.nodes
    ]
    return TensorGraph(
        nodes=new_nodes,
        regions=list(graph.regions),
        custom_ad_regions=list(graph.custom_ad_regions),
        scan_regions=list(graph.scan_regions),
    )


def _env_nodes_by_slot(graph: TensorGraph, limit: int) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for idx in range(limit):
        node = graph.nodes[idx]
        if node.op == TensorOp.ENV_ARG and isinstance(node.payload, EnvArgPayload):
            out.setdefault(node.payload.slot, []).append(node.id)
    return out


def _sum_cotangents(
    em: GraphEmitter,
    nids: list[int],
    cots: dict[int, int],
    shape: HybridShape,
    dtype: np.dtype,
) -> int:
    acc: int | None = None
    for nid in nids:
        gid = cots.get(nid)
        if gid is not None:
            acc = gid if acc is None else em.elem(ScalarOp.ADD, (acc, gid))
    return em.const_fill(0.0, shape, dtype) if acc is None else acc


def emit_scan_jvp(
    em: GraphEmitter,
    region_id: int,
    carry_nodes: dict[int, int],
    y_nodes: dict[int, int],
    tangents: dict[int, int],
    run_jvp: Callable[..., dict[int, int]],
) -> None:
    region = em.graph.scan_regions[region_id]
    n_c, n_x, n_e = len(region.init_ids), len(region.xs_ids), len(region.env_ids)
    if not (
        any(iid in tangents for iid in region.init_ids)
        or any(xid in tangents for xid in region.xs_ids)
        or any(eid in tangents for eid in region.env_ids)
    ):
        return

    tan_carries = [k for k in range(n_c) if is_float_dtype(em.node(region.init_ids[k]).dtype)]
    tan_xs = [
        k
        for k in range(n_x)
        if region.xs_ids[k] in tangents and is_float_dtype(em.node(region.xs_ids[k]).dtype)
    ]
    tan_envs = [
        k
        for k in range(n_e)
        if region.env_ids[k] in tangents and is_float_dtype(em.node(region.env_ids[k]).dtype)
    ]
    n_tc, n_tx = len(tan_carries), len(tan_xs)

    slot_map: dict[int, int] = {}
    for k in range(n_c):
        slot_map[k] = k
    for k in range(n_x):
        slot_map[n_c + k] = n_c + n_tc + k
    for k in range(n_e):
        slot_map[n_c + n_x + k] = n_c + n_tc + n_x + n_tx + k

    cloned = _remap_env_slots(clone_tensor_graph(region.body_graph), slot_map)
    orig_fwd_count = len(cloned.nodes)
    b_em = GraphEmitter(cloned)
    by_slot = _env_nodes_by_slot(cloned, orig_fwd_count)

    branch_seeds: dict[int, int] = {}
    for pos, k in enumerate(tan_carries):
        cn = em.node(region.init_ids[k])
        t_env = b_em.add_env_arg(n_c + pos, cn.shape, cn.dtype)
        for nid in by_slot.get(k, ()):
            branch_seeds[nid] = t_env
    for pos, k in enumerate(tan_xs):
        xn = em.node(region.xs_ids[k])
        t_env = b_em.add_env_arg(n_c + n_tc + n_x + pos, HybridShape(xn.shape.dims[1:]), xn.dtype)
        for nid in by_slot.get(n_c + n_tc + k, ()):
            branch_seeds[nid] = t_env
    for pos, k in enumerate(tan_envs):
        en = em.node(region.env_ids[k])
        t_env = b_em.add_env_arg(n_c + n_tc + n_x + n_tx + n_e + pos, en.shape, en.dtype)
        for nid in by_slot.get(n_c + n_tc + n_x + n_tx + k, ()):
            branch_seeds[nid] = t_env

    all_outs = (*region.body_carry_outs, *region.body_y_outs)
    b_tans = run_jvp(b_em, orig_fwd_count, branch_seeds, output_ids=all_outs)

    tan_carry_outs = [
        b_tans[cid]
        if cid in b_tans
        else b_em.const_fill(0.0, b_em.node(cid).shape, b_em.node(cid).dtype)
        for k in tan_carries
        for cid in (region.body_carry_outs[k],)
    ]
    active_y_slots = [
        j for j, yid in enumerate(region.body_y_outs) if j in y_nodes and yid in b_tans
    ]
    tan_y_outs = [b_tans[region.body_y_outs[j]] for j in active_y_slots]

    jvp_inits = region.init_ids + tuple(
        tangents[region.init_ids[k]]
        if region.init_ids[k] in tangents
        else _zero(em, region.init_ids[k])
        for k in tan_carries
    )
    jvp_xs = region.xs_ids + tuple(tangents[region.xs_ids[k]] for k in tan_xs)
    jvp_envs = region.env_ids + tuple(tangents[region.env_ids[k]] for k in tan_envs)

    new_rid = len(em.graph.scan_regions)
    em.graph.scan_regions.append(
        TensorScanRegion(
            id=new_rid,
            length_dim=region.length_dim,
            reverse=region.reverse,
            init_ids=jvp_inits,
            xs_ids=jvp_xs,
            env_ids=jvp_envs,
            body_graph=cloned,
            body_carry_outs=(*region.body_carry_outs, *tan_carry_outs),
            body_y_outs=tuple(tan_y_outs),
        )
    )
    for pos, k in enumerate(tan_carries):
        if k in carry_nodes:
            cn = em.node(carry_nodes[k])
            tangents[carry_nodes[k]] = em.add_node(
                TensorOp.SCAN_OUT, (), cn.shape, cn.dtype, ScanOutPayload(new_rid, True, n_c + pos)
            )
    for pos, j in enumerate(active_y_slots):
        yn = em.node(y_nodes[j])
        tangents[y_nodes[j]] = em.add_node(
            TensorOp.SCAN_OUT, (), yn.shape, yn.dtype, ScanOutPayload(new_rid, False, pos)
        )


def emit_scan_vjp(
    em: GraphEmitter,
    region_id: int,
    carry_nodes: dict[int, int],
    y_nodes: dict[int, int],
    cotangents: dict[int, int],
    active: set[int],
    run_vjp: Callable[[GraphEmitter, int, dict[int, int], set[int]], dict[int, int]],
) -> None:
    region = em.graph.scan_regions[region_id]
    n_c, n_x, n_e = len(region.init_ids), len(region.xs_ids), len(region.env_ids)
    any_in_active = (
        any(iid in active for iid in region.init_ids)
        or any(xid in active for xid in region.xs_ids)
        or any(eid in active for eid in region.env_ids)
    )
    any_out_cot = any(nid in cotangents for nid in carry_nodes.values()) or any(
        nid in cotangents for nid in y_nodes.values()
    )
    if not any_in_active or not any_out_cot:
        return

    saved_carries: list[int] = []
    if n_c > 0:
        aug_body = clone_tensor_graph(region.body_graph)
        aug_em = GraphEmitter(aug_body)
        aug_by_slot = _env_nodes_by_slot(aug_body, len(aug_body.nodes))
        aug_carry_y_outs = [
            aug_by_slot[k][0]
            if aug_by_slot.get(k)
            else aug_em.add_env_arg(
                k, em.node(region.init_ids[k]).shape, em.node(region.init_ids[k]).dtype
            )
            for k in range(n_c)
        ]
        aug_rid = len(em.graph.scan_regions)
        em.graph.scan_regions.append(
            TensorScanRegion(
                id=aug_rid,
                length_dim=region.length_dim,
                reverse=region.reverse,
                init_ids=region.init_ids,
                xs_ids=region.xs_ids,
                env_ids=region.env_ids,
                body_graph=aug_body,
                body_carry_outs=region.body_carry_outs,
                body_y_outs=tuple(aug_carry_y_outs),
            )
        )
        for k in range(n_c):
            cn = em.node(region.init_ids[k])
            traj_sh = HybridShape((region.length_dim, *cn.shape.dims))
            saved_carries.append(
                em.add_node(
                    TensorOp.SCAN_OUT, (), traj_sh, cn.dtype, ScanOutPayload(aug_rid, False, k)
                )
            )

    active_carries = [k for k in range(n_c) if is_float_dtype(em.node(region.init_ids[k]).dtype)]
    active_envs = [
        k
        for k in range(n_e)
        if region.env_ids[k] in active and is_float_dtype(em.node(region.env_ids[k]).dtype)
    ]
    active_xs = [
        k
        for k in range(n_x)
        if region.xs_ids[k] in active and is_float_dtype(em.node(region.xs_ids[k]).dtype)
    ]
    present_ys = [
        j
        for j in range(len(region.body_y_outs))
        if j in y_nodes
        and y_nodes[j] in cotangents
        and is_float_dtype(em.node(y_nodes[j]).dtype)
    ]

    n_ac, n_ae, n_py = len(active_carries), len(active_envs), len(present_ys)
    n_rc, n_rxs = n_ac + n_ae, n_c + n_x + n_py

    slot_map: dict[int, int] = {}
    for k in range(n_c):
        slot_map[k] = n_rc + k
    for k in range(n_x):
        slot_map[n_c + k] = n_rc + n_c + k
    for k in range(n_e):
        slot_map[n_c + n_x + k] = n_rc + n_rxs + k

    bwd_body = _remap_env_slots(clone_tensor_graph(region.body_graph), slot_map)
    orig_fwd_count = len(bwd_body.nodes)
    b_em = GraphEmitter(bwd_body)
    by_slot = _env_nodes_by_slot(bwd_body, orig_fwd_count)

    seeds: dict[int, int] = {}
    for pos, k in enumerate(active_carries):
        out_id = region.body_carry_outs[k]
        on = b_em.node(out_id)
        cot_env = b_em.add_env_arg(pos, on.shape, on.dtype)
        prev = seeds.get(out_id)
        seeds[out_id] = cot_env if prev is None else b_em.elem(ScalarOp.ADD, (prev, cot_env))
    env_acc_in = [
        b_em.add_env_arg(
            n_ac + pos, em.node(region.env_ids[k]).shape, em.node(region.env_ids[k]).dtype
        )
        for pos, k in enumerate(active_envs)
    ]
    for pos, j in enumerate(present_ys):
        out_id = region.body_y_outs[j]
        on = b_em.node(out_id)
        cot_env = b_em.add_env_arg(n_rc + n_c + n_x + pos, on.shape, on.dtype)
        prev = seeds.get(out_id)
        seeds[out_id] = cot_env if prev is None else b_em.elem(ScalarOp.ADD, (prev, cot_env))

    branch_wrt: set[int] = set()
    for k in active_carries:
        branch_wrt.update(by_slot.get(n_rc + k, ()))
    for k in active_xs:
        branch_wrt.update(by_slot.get(n_rc + n_c + k, ()))
    for k in active_envs:
        branch_wrt.update(by_slot.get(n_rc + n_rxs + k, ()))

    branch_cots = run_vjp(b_em, orig_fwd_count, seeds, branch_wrt)

    rev_carry_outs = [
        _sum_cotangents(
            b_em,
            by_slot.get(n_rc + k, []),
            branch_cots,
            em.node(region.init_ids[k]).shape,
            em.node(region.init_ids[k]).dtype,
        )
        for k in active_carries
    ]
    for pos, k in enumerate(active_envs):
        en = em.node(region.env_ids[k])
        step_g = _sum_cotangents(
            b_em, by_slot.get(n_rc + n_rxs + k, []), branch_cots, en.shape, en.dtype
        )
        rev_carry_outs.append(b_em.elem(ScalarOp.ADD, (env_acc_in[pos], step_g)))

    rev_y_outs = [
        _sum_cotangents(
            b_em,
            by_slot.get(n_rc + n_c + k, []),
            branch_cots,
            HybridShape(em.node(region.xs_ids[k]).shape.dims[1:]),
            em.node(region.xs_ids[k]).dtype,
        )
        for k in active_xs
    ]

    rev_inits = [
        cotangents[carry_nodes[k]]
        if k in carry_nodes and carry_nodes[k] in cotangents
        else _zero(em, region.init_ids[k])
        for k in active_carries
    ] + [_zero(em, region.env_ids[k]) for k in active_envs]

    rev_xs = (*saved_carries, *region.xs_ids, *(cotangents[y_nodes[j]] for j in present_ys))
    rev_rid = len(em.graph.scan_regions)
    em.graph.scan_regions.append(
        TensorScanRegion(
            id=rev_rid,
            length_dim=region.length_dim,
            reverse=not region.reverse,
            init_ids=tuple(rev_inits),
            xs_ids=rev_xs,
            env_ids=region.env_ids,
            body_graph=bwd_body,
            body_carry_outs=tuple(rev_carry_outs),
            body_y_outs=tuple(rev_y_outs),
        )
    )

    for pos, k in enumerate(active_carries):
        tid = region.init_ids[k]
        if tid in active:
            cn = em.node(tid)
            _accumulate(
                em,
                cotangents,
                tid,
                em.add_node(
                    TensorOp.SCAN_OUT, (), cn.shape, cn.dtype, ScanOutPayload(rev_rid, True, pos)
                ),
            )
    for pos, k in enumerate(active_envs):
        tid = region.env_ids[k]
        en = em.node(tid)
        _accumulate(
            em,
            cotangents,
            tid,
            em.add_node(
                TensorOp.SCAN_OUT, (), en.shape, en.dtype, ScanOutPayload(rev_rid, True, n_ac + pos)
            ),
        )
    for pos, k in enumerate(active_xs):
        tid = region.xs_ids[k]
        xn = em.node(tid)
        _accumulate(
            em,
            cotangents,
            tid,
            em.add_node(
                TensorOp.SCAN_OUT, (), xn.shape, xn.dtype, ScanOutPayload(rev_rid, False, pos)
            ),
        )


__all__ = ["emit_scan_jvp", "emit_scan_vjp"]
