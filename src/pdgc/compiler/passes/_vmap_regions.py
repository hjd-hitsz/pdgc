from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from math import prod

from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape, SymDim
from ..autodiff._custom_ad import splice_subgraph
from ..autodiff._graph_ops import GraphEmitter
from ..ir.tensor_ir import (
    TensorCondRegion,
    TensorCustomADRegion,
    TensorGraph,
    TensorOp,
    TensorScanRegion,
)

LiftGraphFn = Callable[
    [TensorGraph, Sequence[int], int | SymDim, set[int]],
    tuple[TensorGraph, tuple[int, ...], tuple[bool, ...]],
]


def prepend_batch(batch_dim: int | SymDim, shape: HybridShape) -> HybridShape:
    return HybridShape((batch_dim, *shape.dims))


def _ensure_out_mapped(
    em: GraphEmitter,
    outs: tuple[int, ...],
    flags: tuple[bool, ...],
    batch_dim: int | SymDim,
) -> tuple[int, ...]:
    return tuple(
        oid if m else em.broadcast(oid, prepend_batch(batch_dim, em.node(oid).shape))
        for oid, m in zip(outs, flags)
    )


def swap_leading_two(em: GraphEmitter, node_id: int) -> int:
    src_sh = em.node(node_id).shape
    p_ndim = max(2, src_sh.batch_ndim)
    perm = (1, 0, *range(2, p_ndim))
    return em.batch_permute(node_id, perm)


def lift_cond_region(
    em: GraphEmitter,
    old: TensorCondRegion,
    id_map: dict[int, int],
    mapped: set[int],
    batch_dim: int | SymDim,
    lift_fn: LiftGraphFn,
) -> tuple[int, tuple[bool, ...]]:
    pred_m = old.pred_id in mapped
    env_m = {slot for slot, eid in enumerate(old.env_ids) if eid in mapped}
    if not (pred_m or env_m):
        new_rid = em.add_region(
            id_map[old.pred_id],
            tuple(id_map[eid] for eid in old.env_ids),
            old.true_graph,
            old.false_graph,
            old.true_outs,
            old.false_outs,
        )
        return new_rid, tuple(False for _ in old.true_outs)
    t_g, t_outs, t_m = lift_fn(old.true_graph, old.true_outs, batch_dim, env_m)
    f_g, f_outs, f_m = lift_fn(old.false_graph, old.false_outs, batch_dim, env_m)
    t_em, f_em = GraphEmitter(t_g), GraphEmitter(f_g)
    slot_m = tuple(pred_m or tm or fm for tm, fm in zip(t_m, f_m))
    final_t = tuple(
        t_em.broadcast(to, prepend_batch(batch_dim, t_em.node(to).shape))
        if (want_m and not tm)
        else to
        for to, tm, want_m in zip(t_outs, t_m, slot_m)
    )
    final_f = tuple(
        f_em.broadcast(fo, prepend_batch(batch_dim, f_em.node(fo).shape))
        if (want_m and not fm)
        else fo
        for fo, fm, want_m in zip(f_outs, f_m, slot_m)
    )
    new_rid = em.add_region(
        id_map[old.pred_id],
        tuple(id_map[eid] for eid in old.env_ids),
        t_g,
        f_g,
        final_t,
        final_f,
    )
    return new_rid, slot_m


def lift_custom_region(
    reg: TensorCustomADRegion,
    new_rid: int,
    new_input_ids: tuple[int, ...],
    in_mapped: set[int],
    batch_dim: int | SymDim,
    lift_fn: LiftGraphFn,
) -> TensorCustomADRegion:
    p_graph, p_outs, p_mapped = lift_fn(reg.primal_graph, reg.primal_outs, batch_dim, in_mapped)
    final_p_outs = _ensure_out_mapped(GraphEmitter(p_graph), p_outs, p_mapped, batch_dim)

    new_fwd: TensorGraph | None = None
    new_fwd_p: tuple[int, ...] = ()
    new_fwd_r: tuple[int, ...] = ()
    new_bwd: TensorGraph | None = None
    new_bwd_outs: tuple[int | None, ...] = ()
    new_jvp: TensorGraph | None = None
    new_jvp_p: tuple[int, ...] = ()
    new_jvp_t: tuple[int, ...] = ()
    res_mapped_slots: set[int] = set()
    if reg.fwd_graph is not None:
        all_fwd_outs = (*reg.fwd_primal_outs, *reg.fwd_res_outs)
        f_graph, f_outs, f_mapped = lift_fn(reg.fwd_graph, all_fwd_outs, batch_dim, in_mapped)
        n_p = len(reg.fwd_primal_outs)
        new_fwd_p = _ensure_out_mapped(
            GraphEmitter(f_graph), f_outs[:n_p], f_mapped[:n_p], batch_dim
        )
        new_fwd_r = f_outs[n_p:]
        res_mapped_slots = {idx for idx, m in enumerate(f_mapped[n_p:]) if m}
        new_fwd = f_graph
    if reg.bwd_graph is not None:
        n_res, n_out = len(reg.fwd_res_outs), len(reg.primal_outs)
        bwd_mapped_envs = set(res_mapped_slots) | set(range(n_res, n_res + n_out))
        present_pairs = [(i, oid) for i, oid in enumerate(reg.bwd_outs) if oid is not None]
        b_graph, b_outs, b_mapped = lift_fn(
            reg.bwd_graph, tuple(oid for _, oid in present_pairs), batch_dim, bwd_mapped_envs
        )
        b_em = GraphEmitter(b_graph)
        mapped_out_by_pos: dict[int, int] = {}
        for (pos, _), oid, is_m in zip(present_pairs, b_outs, b_mapped):
            if pos in in_mapped:
                mapped_out_by_pos[pos] = (
                    oid
                    if is_m
                    else b_em.broadcast(oid, prepend_batch(batch_dim, b_em.node(oid).shape))
                )
            else:
                mapped_out_by_pos[pos] = (
                    b_em.reduce(TensorOp.BATCH_REDUCE_SUM, oid, (0,), keepdims=False)
                    if is_m
                    else oid
                )
        new_bwd = b_graph
        new_bwd_outs = tuple(mapped_out_by_pos.get(i) for i in range(len(reg.bwd_outs)))
    if reg.jvp_graph is not None:
        n_in, n_p = len(reg.input_ids), len(reg.jvp_primal_outs)
        jvp_mapped_envs = set(in_mapped) | {n_in + i for i in in_mapped}
        j_graph, j_outs, j_mapped = lift_fn(
            reg.jvp_graph, (*reg.jvp_primal_outs, *reg.jvp_tan_outs), batch_dim, jvp_mapped_envs
        )
        j_em = GraphEmitter(j_graph)
        new_jvp_p = _ensure_out_mapped(j_em, j_outs[:n_p], j_mapped[:n_p], batch_dim)
        new_jvp_t = _ensure_out_mapped(j_em, j_outs[n_p:], j_mapped[n_p:], batch_dim)
        new_jvp = j_graph

    return replace(
        reg,
        id=new_rid,
        input_ids=new_input_ids,
        primal_graph=p_graph,
        primal_outs=final_p_outs,
        fwd_graph=new_fwd,
        fwd_primal_outs=new_fwd_p,
        fwd_res_outs=new_fwd_r,
        bwd_graph=new_bwd,
        bwd_outs=new_bwd_outs,
        jvp_graph=new_jvp,
        jvp_primal_outs=new_jvp_p,
        jvp_tan_outs=new_jvp_t,
    )


def lift_scan_region(
    em: GraphEmitter,
    old: TensorScanRegion,
    id_map: dict[int, int],
    mapped: set[int],
    batch_dim: int | SymDim,
    lift_fn: LiftGraphFn,
) -> tuple[
    int | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    tuple[bool, ...],
    tuple[bool, ...],
]:
    n_c, n_x = len(old.init_ids), len(old.xs_ids)
    init_m = {k for k, iid in enumerate(old.init_ids) if iid in mapped}
    xs_m = {k for k, xid in enumerate(old.xs_ids) if xid in mapped}
    env_m = {k for k, eid in enumerate(old.env_ids) if eid in mapped}
    if not (init_m or xs_m or env_m):
        new_rid = len(em.graph.scan_regions)
        em.graph.scan_regions.append(
            TensorScanRegion(
                id=new_rid,
                length_dim=old.length_dim,
                reverse=old.reverse,
                init_ids=tuple(id_map[i] for i in old.init_ids),
                xs_ids=tuple(id_map[x] for x in old.xs_ids),
                env_ids=tuple(id_map[e] for e in old.env_ids),
                body_graph=old.body_graph,
                body_carry_outs=old.body_carry_outs,
                body_y_outs=old.body_y_outs,
            )
        )
        return (
            new_rid,
            None,
            None,
            tuple(False for _ in old.init_ids),
            tuple(False for _ in old.body_y_outs),
        )

    carry_m = set(init_m)
    all_b_outs = (*old.body_carry_outs, *old.body_y_outs)
    while True:
        body_slots = set(carry_m) | {n_c + k for k in xs_m} | {n_c + n_x + k for k in env_m}
        l_body, l_outs, l_flags = lift_fn(old.body_graph, all_b_outs, batch_dim, body_slots)
        next_carry_m = carry_m | {k for k in range(n_c) if l_flags[k]}
        if next_carry_m == carry_m:
            break
        carry_m = next_carry_m

    b_em = GraphEmitter(l_body)
    final_c_outs = tuple(
        l_outs[k]
        if (k not in carry_m or l_flags[k])
        else b_em.broadcast(l_outs[k], prepend_batch(batch_dim, b_em.node(l_outs[k]).shape))
        for k in range(n_c)
    )
    final_y_outs = l_outs[n_c:]
    y_flags = l_flags[n_c:]
    c_flags = tuple(k in carry_m for k in range(n_c))

    new_inits = tuple(
        id_map[iid]
        if (k not in carry_m or iid in mapped)
        else em.broadcast(id_map[iid], prepend_batch(batch_dim, em.node(id_map[iid]).shape))
        for k, iid in enumerate(old.init_ids)
    )
    new_envs = tuple(id_map[eid] for eid in old.env_ids)

    if isinstance(batch_dim, SymDim) and isinstance(old.length_dim, int) and old.length_dim != 1:
        t_len = old.length_dim
        if t_len == 0:
            y_empty: list[int] = []
            for yid, is_ym in zip(final_y_outs, y_flags):
                yn = l_body.nodes[yid]
                fill = 0.0 if is_float_dtype(yn.dtype) else 0
                y_sh = (
                    HybridShape((batch_dim, 0, *yn.shape.dims[1:]))
                    if is_ym
                    else HybridShape((0, *yn.shape.dims))
                )
                y_empty.append(em.const_fill(fill, y_sh, yn.dtype))
            return None, new_inits, tuple(y_empty), c_flags, y_flags

        cur_carries = list(new_inits)
        y_steps: list[list[int]] = [[0] * t_len for _ in range(len(final_y_outs))]
        for step in range(t_len):
            idx = (t_len - 1 - step) if old.reverse else step
            step_xs: list[int] = []
            for xid in old.xs_ids:
                x_nid = id_map[xid]
                x_sh = em.node(x_nid).shape
                step_inner = x_sh.inner_shape[1:]
                step_sz = prod(step_inner)
                idx_map = tuple(range(idx * step_sz, (idx + 1) * step_sz))
                step_xs.append(em.slice_inner(x_nid, idx_map, step_inner))
            smap = splice_subgraph(em, l_body, (*cur_carries, *step_xs, *new_envs))
            cur_carries = [smap[cid] for cid in final_c_outs]
            for j, yid in enumerate(final_y_outs):
                y_steps[j][idx] = smap[yid]
        y_stacked: list[int] = []
        for j, is_ym in enumerate(y_flags):
            s0 = em.node(y_steps[j][0]).shape
            if is_ym:
                out_sh = HybridShape((batch_dim, t_len, *s0.dims[1:]))
                y_stacked.append(em.concat_inner(tuple(y_steps[j]), 1, True, out_sh))
            else:
                out_sh = HybridShape((t_len, *s0.dims))
                y_stacked.append(em.concat_inner(tuple(y_steps[j]), 0, True, out_sh))
        return None, tuple(cur_carries), tuple(y_stacked), c_flags, y_flags

    new_rid = len(em.graph.scan_regions)
    new_xs = tuple(
        swap_leading_two(em, id_map[xid]) if k in xs_m else id_map[xid]
        for k, xid in enumerate(old.xs_ids)
    )
    em.graph.scan_regions.append(
        TensorScanRegion(
            id=new_rid,
            length_dim=old.length_dim,
            reverse=old.reverse,
            init_ids=new_inits,
            xs_ids=new_xs,
            env_ids=new_envs,
            body_graph=l_body,
            body_carry_outs=final_c_outs,
            body_y_outs=final_y_outs,
        )
    )
    return new_rid, None, None, c_flags, y_flags


__all__ = [
    "prepend_batch",
    "swap_leading_two",
    "lift_cond_region",
    "lift_custom_region",
    "lift_scan_region",
]
