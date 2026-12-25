from __future__ import annotations

import numpy as np

from ...typing.shapes import HybridShape
from ..autodiff import jacfwd_graph, jacrev_graph
from ..autodiff._graph_ops import GraphEmitter
from ..autodiff._shape_ops import clone_tensor_graph
from ..ir import kernel_ir as kir
from ..ir import tensor_ir as tir
from ._qp_extract_common import (
    assert_no_x_dep,
    depends_on_any,
    substitute_inputs_zero,
    symmetrize_square_inner,
)
from ._qp_plan_types import QPLocalConTerm, QPObjTerm
from ._sparse_symbolic import SparseVarAccess
from .lower import lower_to_kernel_ir
from .pipeline import optimize_graph


def localize_graph_for_term(
    graph: tir.TensorGraph,
    x_id: int,
    accesses: tuple[SparseVarAccess, ...],
) -> tuple[tir.TensorGraph, tuple[int, ...]]:
    lg = clone_tensor_graph(graph)
    next_in = max(
        (getattr(n.payload, "index") for n in lg.nodes if n.op == tir.TensorOp.INPUT), default=-1
    ) + 1
    u_ids: list[int] = []
    replaced_x = False
    for pos, acc in enumerate(accesses):
        old = lg.nodes[acc.orig_node_id]
        if acc.orig_node_id == x_id:
            replaced_x = True
        idx = next_in
        next_in += 1
        lg.nodes[acc.orig_node_id] = tir.TensorNode(
            acc.orig_node_id,
            tir.TensorOp.INPUT,
            (),
            old.shape,
            old.dtype,
            tir.InputPayload(f"__local_u_{pos}", idx, idx, True),
        )
        u_ids.append(acc.orig_node_id)
    if not replaced_x:
        old_x = lg.nodes[x_id]
        lg.nodes[x_id] = tir.TensorNode(
            x_id, tir.TensorOp.CONST, (), old_x.shape, old_x.dtype, tir.ConstPayload(fill=0.0)
        )
    return lg, tuple(u_ids)


def extract_obj_term_ir(
    graph: tir.TensorGraph,
    x_id: int,
    term: QPObjTerm,
    dtype: np.dtype,
) -> tuple[kir.KernelIR, bool]:
    lg, u_ids = localize_graph_for_term(graph, x_id, term.accesses)
    b_dims = (term.batch_dim,) if term.batch_dim is not None else ()
    if term.local_dim == 0:
        opt_g, (c0_o,) = optimize_graph(lg, (term.body_id,))
        em = GraphEmitter(opt_g)
        g_z = em.const_fill(0.0, HybridShape((*b_dims, 0)), dtype)
        h_z = em.const_fill(0.0, HybridShape((*b_dims, 0, 0)), dtype)
        return lower_to_kernel_ir(opt_g, (c0_o, g_z, h_z), name=f"__obj_{term.term_index}"), True

    jg = jacrev_graph(lg, term.body_id, u_ids)
    em_g = GraphEmitter(jg.graph)
    g_parts = tuple(
        em_g.reshape_inner(gid, HybridShape((*b_dims, em_g.node(gid).shape.inner_size)))
        for gid in jg.jac_ids
    )
    g_flat = (
        g_parts[0]
        if len(g_parts) == 1
        else em_g.concat_inner(
            g_parts, axis=len(b_dims), stack=False, out_shape=HybridShape((*b_dims, term.local_dim))
        )
    )
    jh = jacfwd_graph(jg.graph, g_flat, u_ids)
    em_h = GraphEmitter(jh.graph)
    h_parts = tuple(
        em_h.reshape_inner(
            hid, HybridShape((*b_dims, term.local_dim, em_h.node(uid).shape.inner_size))
        )
        for hid, uid in zip(jh.jac_ids, u_ids)
    )
    h_raw = (
        h_parts[0]
        if len(h_parts) == 1
        else em_h.concat_inner(
            h_parts,
            axis=len(b_dims) + 1,
            stack=False,
            out_shape=HybridShape((*b_dims, term.local_dim, term.local_dim)),
        )
    )
    h_sym = symmetrize_square_inner(em_h, h_raw, term.local_dim)
    pre_g, (c0_p, g_p, h_p) = optimize_graph(jh.graph, (term.body_id, g_flat, h_sym))
    pre_in_by_name = {
        getattr(nd.payload, "name"): nd.id for nd in pre_g.nodes if nd.op == tir.TensorOp.INPUT
    }
    pre_u_ids = [pre_in_by_name[f"__local_u_{i}"] for i in range(len(u_ids))]
    assert_no_x_dep(pre_g, h_p, pre_u_ids, "ParametricQP objective must be quadratic in x")
    z_g = substitute_inputs_zero(pre_g, pre_u_ids)
    opt_g, (c0_o, g_o, h_o) = optimize_graph(z_g, (c0_p, g_p, h_p))
    opt_in_ids = [nd.id for nd in opt_g.nodes if nd.op == tir.TensorOp.INPUT]
    h_const = not depends_on_any(opt_g, h_o, opt_in_ids)
    return lower_to_kernel_ir(opt_g, (c0_o, g_o, h_o), name=f"__obj_{term.term_index}"), h_const


def extract_con_term_ir(
    graph: tir.TensorGraph,
    x_id: int,
    term: QPLocalConTerm,
    d_x: int,
    dtype: np.dtype,
) -> tuple[kir.KernelIR, bool]:
    if term.is_global:
        g_cl = clone_tensor_graph(graph)
        em0 = GraphEmitter(g_cl)
        cid = term.output_id
        if em0.node(cid).dtype != dtype:
            cid = em0.elem(tir.ScalarOp.CAST, (cid,), dtype=dtype)
        b_flat = em0.reshape_inner(cid, HybridShape((term.res_dim,)))
        jr = jacrev_graph(g_cl, b_flat, (x_id,))
        em_j = GraphEmitter(jr.graph)
        v_dim = em_j.node(x_id).shape.batch_dims[0]
        a_flat = em_j.reshape_inner(jr.jac_ids[0], HybridShape((v_dim, term.res_dim, d_x)))
        out_list = [a_flat, b_flat]
        for bid in (term.l_id, term.u_id):
            if bid is not None:
                cur = bid
                if em_j.node(cur).dtype != dtype:
                    cur = em_j.elem(tir.ScalarOp.CAST, (cur,), dtype=dtype)
                if em_j.node(cur).shape != HybridShape((term.res_dim,)):
                    cur = em_j.broadcast(cur, HybridShape((term.res_dim,)))
                out_list.append(cur)
        pre_g, pre_outs = optimize_graph(jr.graph, out_list)
        pre_in = {
            getattr(nd.payload, "index"): nd.id for nd in pre_g.nodes if nd.op == tir.TensorOp.INPUT
        }
        x_pos = getattr(graph.nodes[x_id].payload, "index")
        pre_x = [pre_in[x_pos]] if x_pos in pre_in else []
        assert_no_x_dep(pre_g, pre_outs[0], pre_x, "ParametricQP constraints must be affine in x")
        z_g = substitute_inputs_zero(pre_g, pre_x)
        opt_g, opt_outs = optimize_graph(z_g, pre_outs)
        in_ids = [nd.id for nd in opt_g.nodes if nd.op == tir.TensorOp.INPUT]
        a_const = not depends_on_any(opt_g, opt_outs[0], in_ids)
        return lower_to_kernel_ir(opt_g, opt_outs, name=f"__con_glob_{term.term_index}"), a_const

    lg, u_ids = localize_graph_for_term(graph, x_id, term.accesses)
    em0 = GraphEmitter(lg)
    b_dims = (term.batch_dim,) if term.batch_dim is not None else ()
    cid = term.output_id
    if em0.node(cid).dtype != dtype:
        cid = em0.elem(tir.ScalarOp.CAST, (cid,), dtype=dtype)
    b_sh = HybridShape((*b_dims, term.res_dim))
    b_flat = em0.reshape_inner(cid, b_sh)
    if term.local_dim > 0:
        j_fn = jacrev_graph if term.res_dim <= term.local_dim else jacfwd_graph
        jr = j_fn(lg, b_flat, u_ids)
        em_j = GraphEmitter(jr.graph)
        j_parts = tuple(
            em_j.reshape_inner(
                jid, HybridShape((*b_dims, term.res_dim, em_j.node(uid).shape.inner_size))
            )
            for jid, uid in zip(jr.jac_ids, u_ids)
        )
        a_flat = (
            j_parts[0]
            if len(j_parts) == 1
            else em_j.concat_inner(
                j_parts,
                axis=len(b_dims) + 1,
                stack=False,
                out_shape=HybridShape((*b_dims, term.res_dim, term.local_dim)),
            )
        )
        work_g = jr.graph
    else:
        a_flat = em0.const_fill(0.0, HybridShape((*b_dims, term.res_dim, 0)), dtype)
        work_g = lg
    em_o = GraphEmitter(work_g)
    out_list = [a_flat, b_flat]
    for bid in (term.l_id, term.u_id):
        if bid is not None:
            cur = bid
            if em_o.node(cur).dtype != dtype:
                cur = em_o.elem(tir.ScalarOp.CAST, (cur,), dtype=dtype)
            if em_o.node(cur).shape != b_sh:
                cur = em_o.broadcast(cur, b_sh)
            out_list.append(cur)
    pre_g, pre_outs = optimize_graph(work_g, out_list)
    pre_in_by_name = {
        getattr(nd.payload, "name"): nd.id for nd in pre_g.nodes if nd.op == tir.TensorOp.INPUT
    }
    pre_u_ids = [pre_in_by_name[f"__local_u_{i}"] for i in range(len(u_ids))]
    assert_no_x_dep(pre_g, pre_outs[0], pre_u_ids, "ParametricQP constraints must be affine in x")
    z_g = substitute_inputs_zero(pre_g, pre_u_ids)
    opt_g, opt_outs = optimize_graph(z_g, pre_outs)
    in_ids = [nd.id for nd in opt_g.nodes if nd.op == tir.TensorOp.INPUT]
    a_const = not depends_on_any(opt_g, opt_outs[0], in_ids)
    return lower_to_kernel_ir(opt_g, opt_outs, name=f"__con_{term.term_index}"), a_const


__all__ = ["localize_graph_for_term", "extract_obj_term_ir", "extract_con_term_ir"]
