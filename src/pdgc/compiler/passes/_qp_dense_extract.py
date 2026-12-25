from __future__ import annotations

import numpy as np

from ...exceptions import PDGCCompileError
from ...typing.shapes import DimExpr, HybridShape, SymDim
from ..autodiff import jacfwd_graph, value_and_grad_graph
from ..autodiff._graph_ops import GraphEmitter
from ..autodiff._shape_ops import clone_tensor_graph
from ..ir import kernel_ir as kir
from ..ir import tensor_ir as tir
from ._dce import run_dce
from ._qp_extract_common import (
    assert_no_x_dep,
    depends_on_any,
    substitute_inputs_zero,
    symmetrize_square_inner,
)
from ._qp_plan_types import QPChannelSpec, QPDensePlan
from .lower import lower_to_kernel_ir
from .pipeline import optimize_graph


def _lower_const_output(graph: tir.TensorGraph, out_id: int, name: str) -> kir.KernelIR:
    cg, (c_out,) = run_dce(graph, (out_id,), keep_inputs=False)
    return lower_to_kernel_ir(cg, (c_out,), name=name)


def _pack_flat_bounds_nodes(
    em: GraphEmitter,
    bound_ids: tuple[int, ...] | None,
    x_shapes: tuple[HybridShape, ...],
    n: int,
    dtype: np.dtype,
    default_fill: float,
) -> int | None:
    if bound_ids is None:
        return None
    if n == 0:
        return em.const_fill(default_fill, HybridShape((0,)), dtype)
    if len(bound_ids) == 1 and len(x_shapes) > 1:
        b0 = em.node(bound_ids[0])
        if b0.shape == HybridShape(()):
            return em.broadcast(bound_ids[0], HybridShape((n,)))
        if b0.shape == HybridShape((n,)):
            return bound_ids[0]
        raise PDGCCompileError(
            f"Callable box bound shape {b0.shape.dims} incompatible with decision size {n}"
        )
    if len(bound_ids) != len(x_shapes):
        raise PDGCCompileError(
            f"Callable box bound leaf count {len(bound_ids)} != decision leaves {len(x_shapes)}"
        )
    parts: list[int] = []
    for bid, xsh in zip(bound_ids, x_shapes):
        bnode = em.node(bid)
        cur = bid
        if bnode.dtype != dtype:
            cur = em.elem(tir.ScalarOp.CAST, (cur,), dtype=dtype)
        if em.node(cur).shape != xsh:
            cur = em.broadcast(cur, xsh)
        parts.append(em.reshape_inner(cur, HybridShape((xsh.inner_size,))))
    if len(parts) == 1:
        return parts[0]
    return em.concat_inner(tuple(parts), axis=0, stack=False, out_shape=HybridShape((n,)))


def _align_ineq_bound_nodes(
    em: GraphEmitter,
    raw_ids: tuple[int, ...] | None,
    ineq_shapes: tuple[HybridShape, ...],
    dtype: np.dtype,
) -> list[int | None]:
    if raw_ids is None:
        return [None] * len(ineq_shapes)
    if len(raw_ids) == 1 and len(ineq_shapes) > 1 and em.node(raw_ids[0]).shape == HybridShape(()):
        raw_list = [raw_ids[0]] * len(ineq_shapes)
    elif len(raw_ids) == len(ineq_shapes):
        raw_list = list(raw_ids)
    else:
        raise PDGCCompileError(
            f"Callable ineq_bounds leaf count {len(raw_ids)} != ineq_fun leaves {len(ineq_shapes)}"
        )
    aligned: list[int | None] = []
    for bid, csh in zip(raw_list, ineq_shapes):
        cur = bid
        if em.node(cur).dtype != dtype:
            cur = em.elem(tir.ScalarOp.CAST, (cur,), dtype=dtype)
        target_sh = HybridShape((1,)) if csh.ndim == 0 else csh
        if em.node(cur).shape != target_sh:
            cur = em.broadcast(cur, target_sh)
        aligned.append(cur)
    return aligned


def extract_dense_qp_plan(
    graph: tir.TensorGraph,
    x_ids: tuple[int, ...],
    theta_ids: tuple[int, ...],
    f_id: int,
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    l_in_ids: tuple[int, ...] | None,
    u_in_ids: tuple[int, ...] | None,
    lx_ids: tuple[int, ...] | None,
    ux_ids: tuple[int, ...] | None,
    dtype: np.dtype,
) -> QPDensePlan:
    x_shapes = tuple(graph.nodes[wid].shape for wid in x_ids)
    n = sum(sh.inner_size for sh in x_shapes)

    work = clone_tensor_graph(graph)
    if n == 0:
        em0 = GraphEmitter(work)
        c0_id = f_id
        q_id = em0.const_fill(0.0, HybridShape((0,)), dtype)
        p_id = em0.const_fill(0.0, HybridShape((0, 0)), dtype)
        cur_g = work
    else:
        vg = value_and_grad_graph(work, f_id, x_ids)
        c0_id = vg.value_id
        em_g = GraphEmitter(vg.graph)
        flat_g = tuple(
            em_g.reshape_inner(gid, HybridShape((em_g.node(gid).shape.inner_size,)))
            for gid in vg.grad_ids
        )
        q_id = (
            flat_g[0]
            if len(flat_g) == 1
            else em_g.concat_inner(flat_g, axis=0, stack=False, out_shape=HybridShape((n,)))
        )
        jf_h = jacfwd_graph(vg.graph, q_id, x_ids)
        em_h = GraphEmitter(jf_h.graph)
        h_cols = tuple(
            em_h.reshape_inner(jid, HybridShape((n, em_h.node(wid).shape.inner_size)))
            for jid, wid in zip(jf_h.jac_ids, x_ids)
        )
        h_raw = (
            h_cols[0]
            if len(h_cols) == 1
            else em_h.concat_inner(h_cols, axis=1, stack=False, out_shape=HybridShape((n, n)))
        )
        p_id = symmetrize_square_inner(em_h, h_raw, n)
        cur_g = jf_h.graph

    con_specs_raw: list[tuple[bool, int, HybridShape]] = [
        (True, cid, cur_g.nodes[cid].shape) for cid in eq_ids
    ] + [(False, cid, cur_g.nodes[cid].shape) for cid in ineq_ids]
    ineq_shapes = tuple(cur_g.nodes[cid].shape for cid in ineq_ids)

    em_c = GraphEmitter(cur_g)
    l_aligned = _align_ineq_bound_nodes(em_c, l_in_ids, ineq_shapes, dtype)
    u_aligned = _align_ineq_bound_nodes(em_c, u_in_ids, ineq_shapes, dtype)
    lx_flat_id = _pack_flat_bounds_nodes(em_c, lx_ids, x_shapes, n, dtype, float("-inf"))
    ux_flat_id = _pack_flat_bounds_nodes(em_c, ux_ids, x_shapes, n, dtype, float("inf"))

    a_ids: list[int] = []
    b_ids: list[int] = []
    for _is_eq, cid, csh in con_specs_raw:
        em_i = GraphEmitter(cur_g)
        c_node = em_i.node(cid)
        if c_node.dtype != dtype:
            cid = em_i.elem(tir.ScalarOp.CAST, (cid,), dtype=dtype)
        b_sh = (
            HybridShape((1,))
            if csh.ndim == 0
            else HybridShape((*csh.batch_dims, csh.inner_size))
        )
        b_flat = em_i.reshape_inner(cid, b_sh)
        b_ids.append(b_flat)
        if n == 0:
            a_ids.append(
                em_i.const_fill(0.0, HybridShape((*b_sh.batch_dims, b_sh.inner_size, 0)), dtype)
            )
            continue
        jf_c = jacfwd_graph(cur_g, b_flat, x_ids)
        cur_g = jf_c.graph
        em_j = GraphEmitter(cur_g)
        b_dims = b_sh.batch_dims
        r_in = b_sh.inner_size
        j_parts = tuple(
            em_j.reshape_inner(jid, HybridShape((*b_dims, r_in, em_j.node(wid).shape.inner_size)))
            for jid, wid in zip(jf_c.jac_ids, x_ids)
        )
        if len(j_parts) == 1:
            a_ids.append(j_parts[0])
        else:
            a_sh = HybridShape((*b_dims, r_in, n))
            a_ids.append(
                em_j.concat_inner(j_parts, axis=len(b_dims) + 1, stack=False, out_shape=a_sh)
            )

    all_outs: list[int] = [c0_id, q_id, p_id, *b_ids, *a_ids]
    l_slot_base = len(all_outs)
    for lid in l_aligned:
        if lid is not None:
            all_outs.append(lid)
    u_slot_base = len(all_outs)
    for uid in u_aligned:
        if uid is not None:
            all_outs.append(uid)
    lx_slot = len(all_outs) if lx_flat_id is not None else None
    if lx_flat_id is not None:
        all_outs.append(lx_flat_id)
    ux_slot = len(all_outs) if ux_flat_id is not None else None
    if ux_flat_id is not None:
        all_outs.append(ux_flat_id)

    pre_g, pre_outs = optimize_graph(cur_g, all_outs)
    pre_in_by_pos = {
        getattr(nd.payload, "index"): nd.id for nd in pre_g.nodes if nd.op == tir.TensorOp.INPUT
    }
    orig_x_pos = [getattr(graph.nodes[wid].payload, "index") for wid in x_ids]
    pre_x_ids = [pre_in_by_pos[idx] for idx in orig_x_pos if idx in pre_in_by_pos]

    assert_no_x_dep(
        pre_g, pre_outs[2], pre_x_ids, "ParametricQP objective must be quadratic in x"
    )
    n_ch = len(con_specs_raw)
    for k in range(n_ch):
        assert_no_x_dep(
            pre_g,
            pre_outs[3 + n_ch + k],
            pre_x_ids,
            "ParametricQP constraints must be affine in x",
        )

    z_g = substitute_inputs_zero(pre_g, pre_x_ids)
    opt_g, opt_outs = optimize_graph(z_g, pre_outs)
    opt_theta_ids = [nd.id for nd in opt_g.nodes if nd.op == tir.TensorOp.INPUT]

    p_opt = opt_outs[2]
    p_is_const = n > 0 and not depends_on_any(opt_g, p_opt, opt_theta_ids)
    const_p_ir = _lower_const_output(opt_g, p_opt, "qp_dense_const_p") if p_is_const else None

    eval_out_ids: list[int] = [opt_outs[0], opt_outs[1]]
    c0_out_idx, q_out_idx = 0, 1
    p_out_idx: int | None = None
    if not p_is_const and n > 0:
        p_out_idx = len(eval_out_ids)
        eval_out_ids.append(p_opt)

    channels: list[QPChannelSpec] = []
    eq_expr = DimExpr.const(0)
    in_expr = DimExpr.const(0)
    l_cursor = l_slot_base
    u_cursor = u_slot_base
    all_a_const = True

    for k, (is_eq, _cid, csh) in enumerate(con_specs_raw):
        b_opt = opt_outs[3 + k]
        a_opt = opt_outs[3 + n_ch + k]
        b_shape = opt_g.nodes[b_opt].shape
        rows_expr = b_shape.total_size_expr()
        if is_eq:
            eq_expr = eq_expr + rows_expr
        else:
            in_expr = in_expr + rows_expr
        ch_a_const = (
            n > 0
            and opt_g.nodes[a_opt].shape.is_static
            and not depends_on_any(opt_g, a_opt, opt_theta_ids)
        )
        if not ch_a_const:
            all_a_const = False
        const_a_ir = (
            _lower_const_output(opt_g, a_opt, f"qp_dense_const_a_{k}") if ch_a_const else None
        )
        b_out_i = len(eval_out_ids)
        eval_out_ids.append(b_opt)
        a_out_i: int | None = None
        if not ch_a_const and n > 0:
            a_out_i = len(eval_out_ids)
            eval_out_ids.append(a_opt)
        l_out_i: int | None = None
        u_out_i: int | None = None
        if not is_eq:
            ineq_i = k - len(eq_ids)
            if l_aligned[ineq_i] is not None:
                l_out_i = len(eval_out_ids)
                eval_out_ids.append(opt_outs[l_cursor])
                l_cursor += 1
            if u_aligned[ineq_i] is not None:
                u_out_i = len(eval_out_ids)
                eval_out_ids.append(opt_outs[u_cursor])
                u_cursor += 1
        channels.append(
            QPChannelSpec(
                name=f"eq_{k}" if is_eq else f"ineq_{k - len(eq_ids)}",
                is_eq=is_eq,
                shape=b_shape,
                rows_expr=rows_expr,
                a_is_const=ch_a_const,
                const_a_ir=const_a_ir,
                a_out_idx=a_out_i,
                b_out_idx=b_out_i,
                l_out_idx=l_out_i,
                u_out_idx=u_out_i,
            )
        )

    lx_out_i: int | None = None
    if lx_slot is not None:
        lx_out_i = len(eval_out_ids)
        eval_out_ids.append(opt_outs[lx_slot])
    ux_out_i: int | None = None
    if ux_slot is not None:
        ux_out_i = len(eval_out_ids)
        eval_out_ids.append(opt_outs[ux_slot])

    eval_ir = lower_to_kernel_ir(opt_g, eval_out_ids, name="qp_dense_eval")
    syms: list[SymDim] = list(eval_ir.sym_dims)
    for ch in channels:
        for s in ch.shape.sym_dims:
            if s not in syms:
                syms.append(s)

    return QPDensePlan(
        structure_kind="dense_fused",
        n=n,
        dtype=dtype,
        eval_ir=eval_ir,
        const_p_ir=const_p_ir,
        p_is_const=p_is_const,
        a_is_const=all_a_const and n_ch > 0,
        p_out_idx=p_out_idx,
        q_out_idx=q_out_idx,
        c0_out_idx=c0_out_idx,
        channels=tuple(channels),
        eq_count_expr=eq_expr,
        in_count_expr=in_expr,
        lx_out_idx=lx_out_i,
        ux_out_idx=ux_out_i,
        has_dyn_ineq_l=l_in_ids is not None,
        has_dyn_ineq_u=u_in_ids is not None,
        sym_dims=tuple(syms),
        n_theta=len(theta_ids),
    )


__all__ = ["extract_dense_qp_plan"]
