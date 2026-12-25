from __future__ import annotations

import numpy as np

from ...typing.shapes import HybridShape, SymDim
from ..autodiff import jacrev_graph
from ..autodiff._graph_ops import GraphEmitter
from ..ir import tensor_ir as tir
from ._qp_chain_match import discover_chain_accesses, localize_chain_term, splice_graph
from ._qp_extract_common import assert_no_x_dep, substitute_inputs_zero
from ._qp_plan_types import QPChainConChannel
from .pipeline import optimize_graph


def extract_chain_ineqs(
    graph: tir.TensorGraph,
    out_g: tir.TensorGraph,
    em: GraphEmitter,
    theta_in_map: dict[int, int],
    z_id: int,
    w_id: int,
    tp1_dim: SymDim,
    t_dim: SymDim,
    d_z: int,
    d_w: int,
    idx_in_pos: int,
    idx_t_out: int,
    last_i32: int,
    dep_all: set[int],
    ineq_ids: tuple[int, ...],
    l_in_ids: tuple[int | None, ...],
    u_in_ids: tuple[int | None, ...],
    dtype: np.dtype,
) -> tuple[list[int], int, int, int, tuple[QPChainConChannel, ...]] | None:
    st_c_l: list[int] = []
    st_d_l: list[int] = []
    st_b_l: list[int] = []
    st_l_l: list[int] = []
    st_u_l: list[int] = []
    tm_c_l: list[int] = []
    tm_b_l: list[int] = []
    tm_l_l: list[int] = []
    tm_u_l: list[int] = []
    in_c_l: list[int] = []
    in_b_l: list[int] = []
    in_l_l: list[int] = []
    in_u_l: list[int] = []
    channels: list[QPChainConChannel] = []
    stage_m = term_m = init_m = 0

    for idx_i, cid in enumerate(ineq_ids):
        cnode = graph.nodes[cid]
        if cnode.shape.batch_ndim > 1 or cnode.shape.inner_size <= 0:
            return None
        b_dim = cnode.shape.batch_dims[0] if cnode.shape.batch_ndim == 1 else None
        if b_dim not in (None, t_dim, tp1_dim):
            return None
        r_dim = cnode.shape.inner_size
        accs = discover_chain_accesses(graph, cid, z_id, w_id, tp1_dim, t_dim, b_dim, dep_all)
        if accs is None:
            return None
        kinds = [k for k, _, _, _ in accs]
        if any(k in ("z_next", "z_win2") for k in kinds):
            return None
        if b_dim == t_dim and any(ip is not None and ip != idx_in_pos for _, _, ip, _ in accs):
            return None
        lg_c, u_con, c_map = localize_chain_term(graph, z_id, w_id, accs)
        em_c0 = GraphEmitter(lg_c)
        b_tup = (b_dim,) if b_dim is not None else ()
        c_sh = HybridShape((*b_tup, r_dim))
        c_flat = em_c0.reshape_inner(c_map[cid], c_sh)
        u_cids = tuple(uid for _, uid in u_con)
        if u_cids:
            jr_c = jacrev_graph(lg_c, c_flat, u_cids)
            work_c, j_cids = jr_c.graph, jr_c.jac_ids
        else:
            work_c, j_cids = lg_c, ()
        em_co = GraphEmitter(work_c)
        outs_c = [c_flat, *j_cids]
        lid, uid_b = l_in_ids[idx_i], u_in_ids[idx_i]
        for bid in (lid, uid_b):
            if bid is not None:
                cur_b = c_map[bid]
                if em_co.node(cur_b).dtype != dtype:
                    cur_b = em_co.elem(tir.ScalarOp.CAST, (cur_b,), dtype=dtype)
                if em_co.node(cur_b).shape != c_sh:
                    cur_b = em_co.broadcast(cur_b, c_sh)
                outs_c.append(cur_b)
        pre_c, pre_c_outs = optimize_graph(work_c, outs_c)
        pre_c_u = [
            nd.id
            for nd in pre_c.nodes
            if nd.op == tir.TensorOp.INPUT and getattr(nd.payload, "name").startswith("__cu_")
        ]
        for jo in pre_c_outs[1 : 1 + len(j_cids)]:
            assert_no_x_dep(pre_c, jo, pre_c_u, "ParametricQP inequality must be affine")
        zc_g = substitute_inputs_zero(pre_c, pre_c_u)
        opt_c, opt_c_outs = optimize_graph(zc_g, pre_c_outs)
        sp_c = splice_graph(out_g, opt_c, opt_c_outs, theta_in_map)
        b_sp = sp_c[0]
        c_mat = em.const_fill(0.0, HybridShape((*b_tup, r_dim, d_z)), dtype)
        d_mat = em.const_fill(0.0, HybridShape((*b_tup, r_dim, d_w)), dtype)
        for slot, (kind, _) in enumerate(u_con):
            jm = sp_c[1 + slot]
            if kind == "w_direct":
                jr_sh = HybridShape((*b_tup, r_dim, d_w))
                d_mat = em.elem(tir.ScalarOp.ADD, (d_mat, em.reshape_inner(jm, jr_sh)))
            else:
                jr_sh = HybridShape((*b_tup, r_dim, d_z))
                c_mat = em.elem(tir.ScalarOp.ADD, (c_mat, em.reshape_inner(jm, jr_sh)))
        cur_p = 1 + len(u_con)
        l_sp = sp_c[cur_p] if lid is not None else em.const_fill(float("-inf"), c_sh, dtype)
        cur_p += 1 if lid is not None else 0
        u_sp = sp_c[cur_p] if uid_b is not None else em.const_fill(0.0, c_sh, dtype)

        if b_dim == t_dim:
            st_c_l.append(c_mat)
            st_d_l.append(d_mat)
            st_b_l.append(b_sp)
            st_l_l.append(l_sp)
            st_u_l.append(u_sp)
            stage_m += r_dim
            has_l, has_u = lid is not None, uid_b is not None
            channels.append(
                QPChainConChannel(idx_i, "stage", r_dim, c_sh.total_size_expr(), has_l, has_u)
            )
        elif b_dim == tp1_dim:
            gp = tir.GatherPayload()
            sh_sc = HybridShape((t_dim, r_dim, d_z))
            sh_sb = HybridShape((t_dim, r_dim))
            sh_tc = HybridShape((r_dim, d_z))
            sh_tb = HybridShape((r_dim,))
            st_c_l.append(em.add_node(tir.TensorOp.GATHER, (c_mat, idx_t_out), sh_sc, dtype, gp))
            st_d_l.append(em.const_fill(0.0, HybridShape((t_dim, r_dim, d_w)), dtype))
            st_b_l.append(em.add_node(tir.TensorOp.GATHER, (b_sp, idx_t_out), sh_sb, dtype, gp))
            st_l_l.append(em.add_node(tir.TensorOp.GATHER, (l_sp, idx_t_out), sh_sb, dtype, gp))
            st_u_l.append(em.add_node(tir.TensorOp.GATHER, (u_sp, idx_t_out), sh_sb, dtype, gp))
            tm_c_l.append(em.add_node(tir.TensorOp.GATHER, (c_mat, last_i32), sh_tc, dtype, gp))
            tm_b_l.append(em.add_node(tir.TensorOp.GATHER, (b_sp, last_i32), sh_tb, dtype, gp))
            tm_l_l.append(em.add_node(tir.TensorOp.GATHER, (l_sp, last_i32), sh_tb, dtype, gp))
            tm_u_l.append(em.add_node(tir.TensorOp.GATHER, (u_sp, last_i32), sh_tb, dtype, gp))
            stage_m += r_dim
            term_m += r_dim
            has_l, has_u = lid is not None, uid_b is not None
            channels.append(
                QPChainConChannel(idx_i, "vertex_z", r_dim, c_sh.total_size_expr(), has_l, has_u)
            )
        elif all(k == "z_init" for k in kinds):
            in_c_l.append(c_mat)
            in_b_l.append(b_sp)
            in_l_l.append(l_sp)
            in_u_l.append(u_sp)
            init_m += r_dim
            has_l, has_u = lid is not None, uid_b is not None
            channels.append(
                QPChainConChannel(idx_i, "init_z", r_dim, c_sh.total_size_expr(), has_l, has_u)
            )
        elif all(k == "z_term" for k in kinds):
            tm_c_l.append(c_mat)
            tm_b_l.append(b_sp)
            tm_l_l.append(l_sp)
            tm_u_l.append(u_sp)
            term_m += r_dim
            has_l, has_u = lid is not None, uid_b is not None
            channels.append(
                QPChainConChannel(idx_i, "term_z", r_dim, c_sh.total_size_expr(), has_l, has_u)
            )
        else:
            return None

    def cat(parts: list[int], axis: int, sh: HybridShape) -> int:
        if len(parts) == 1:
            return parts[0]
        return em.concat_inner(tuple(parts), axis=axis, stack=False, out_shape=sh)

    extra_outs: list[int] = []
    if stage_m > 0:
        st_c = cat(st_c_l, 1, HybridShape((t_dim, stage_m, d_z)))
        st_d = cat(st_d_l, 1, HybridShape((t_dim, stage_m, d_w)))
        st_b = cat(st_b_l, 1, HybridShape((t_dim, stage_m)))
        st_l = cat(st_l_l, 1, HybridShape((t_dim, stage_m)))
        st_u = cat(st_u_l, 1, HybridShape((t_dim, stage_m)))
        st_le = em.elem(tir.ScalarOp.SUB, (st_l, st_b))
        st_ue = em.elem(tir.ScalarOp.SUB, (st_u, st_b))
        extra_outs.extend((st_c, st_d, st_le, st_ue))
    if term_m > 0:
        tm_c = cat(tm_c_l, 0, HybridShape((term_m, d_z)))
        tm_b = cat(tm_b_l, 0, HybridShape((term_m,)))
        tm_l = cat(tm_l_l, 0, HybridShape((term_m,)))
        tm_u = cat(tm_u_l, 0, HybridShape((term_m,)))
        extra_outs.extend(
            (tm_c, em.elem(tir.ScalarOp.SUB, (tm_l, tm_b)), em.elem(tir.ScalarOp.SUB, (tm_u, tm_b)))
        )
    if init_m > 0:
        in_c = cat(in_c_l, 0, HybridShape((init_m, d_z)))
        in_b = cat(in_b_l, 0, HybridShape((init_m,)))
        in_l = cat(in_l_l, 0, HybridShape((init_m,)))
        in_u = cat(in_u_l, 0, HybridShape((init_m,)))
        extra_outs.extend(
            (in_c, em.elem(tir.ScalarOp.SUB, (in_l, in_b)), em.elem(tir.ScalarOp.SUB, (in_u, in_b)))
        )
    return extra_outs, stage_m, term_m, init_m, tuple(channels)


__all__ = ["extract_chain_ineqs"]
