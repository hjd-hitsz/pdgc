from __future__ import annotations

import numpy as np

from ...typing.shapes import HybridShape, SymDim
from ..autodiff import jacfwd_graph, jacrev_graph
from ..autodiff._graph_ops import GraphEmitter
from ..ir import tensor_ir as tir
from ._qp_chain_ineq import extract_chain_ineqs
from ._qp_chain_match import (
    check_identity_sign,
    compute_dep_set,
    discover_chain_accesses,
    localize_chain_term,
    splice_graph,
)
from ._qp_extract_common import (
    assert_no_x_dep,
    decompose_additive_objective,
    depends_on_any,
    substitute_inputs_zero,
    symmetrize_square_inner,
)
from ._qp_plan_types import QPChainPlan
from .lower import lower_to_kernel_ir
from .pipeline import optimize_graph


def _try_extract_chain_orientation(
    graph: tir.TensorGraph,
    z_id: int,
    w_id: int,
    z_leaf_idx: int,
    theta_ids: tuple[int, ...],
    f_id: int,
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    l_in_ids: tuple[int | None, ...],
    u_in_ids: tuple[int | None, ...],
    lx_ids: tuple[int | None, int | None],
    ux_ids: tuple[int | None, int | None],
    dtype: np.dtype,
) -> QPChainPlan | None:
    z_nd, w_nd = graph.nodes[z_id], graph.nodes[w_id]
    if len(z_nd.shape.batch_dims) != 1 or len(w_nd.shape.batch_dims) != 1:
        return None
    tp1_dim, t_dim = z_nd.shape.batch_dims[0], w_nd.shape.batch_dims[0]
    if not isinstance(tp1_dim, SymDim) or not isinstance(t_dim, SymDim) or tp1_dim == t_dim:
        return None
    d_z, d_w = z_nd.shape.inner_size, w_nd.shape.inner_size
    if d_z <= 0 or d_w <= 0 or len(eq_ids) not in (1, 2):
        return None

    dep_all = compute_dep_set(graph, (z_id, w_id))
    dyn_eq_idx: int | None = None
    init_eq_idx: int | None = None
    for idx, eid in enumerate(eq_ids):
        sh = graph.nodes[eid].shape
        if sh.batch_dims == (t_dim,) and sh.inner_size == d_z:
            if dyn_eq_idx is not None:
                return None
            dyn_eq_idx = idx
        elif sh.is_static and sh.inner_size == d_z:
            if init_eq_idx is not None:
                return None
            init_eq_idx = idx
        else:
            return None
    if dyn_eq_idx is None:
        return None

    dyn_id = eq_ids[dyn_eq_idx]
    dyn_accs = discover_chain_accesses(graph, dyn_id, z_id, w_id, tp1_dim, t_dim, t_dim, dep_all)
    if not dyn_accs:
        return None
    idx_in_positions = {ip for _k, _n, ip, _iid in dyn_accs if ip is not None}
    if len(idx_in_positions) != 1:
        return None
    idx_in_pos = next(iter(idx_in_positions))
    theta_pos_by_idx = {
        getattr(graph.nodes[tid].payload, "index"): pos for pos, tid in enumerate(theta_ids)
    }
    idx_theta_pos = theta_pos_by_idx[idx_in_pos]
    idx_dtype = graph.nodes[theta_ids[idx_theta_pos]].dtype

    out_g = tir.TensorGraph()
    theta_in_map: dict[int, int] = {}
    for tid in theta_ids:
        tnd = graph.nodes[tid]
        assert isinstance(tnd.payload, tir.InputPayload)
        nid = len(out_g.nodes)
        out_g.nodes.append(tir.TensorNode(nid, tnd.op, (), tnd.shape, tnd.dtype, tnd.payload))
        theta_in_map[tnd.payload.index] = nid
    em = GraphEmitter(out_g)
    idx_t_out = theta_in_map[idx_in_pos]
    zero_i32 = em.const_fill(0, HybridShape(()), np.dtype(np.int32))
    tp1_sz = em.add_node(
        tir.TensorOp.DIM_SIZE, (), HybridShape(()), np.dtype(np.int32), tir.DimSizePayload(tp1_dim)
    )
    last_i32 = em.elem(
        tir.ScalarOp.ADD, (tp1_sz, em.const_fill(-1, HybridShape(()), np.dtype(np.int32)))
    )

    lg_d, u_dyn, d_map = localize_chain_term(graph, z_id, w_id, dyn_accs)
    em_d0 = GraphEmitter(lg_d)
    d_flat = em_d0.reshape_inner(d_map[dyn_id], HybridShape((t_dim, d_z)))
    jr_d = jacrev_graph(lg_d, d_flat, tuple(uid for _, uid in u_dyn))
    pre_d, pre_d_outs = optimize_graph(jr_d.graph, (d_flat, *jr_d.jac_ids))
    pre_d_u = [
        nd.id
        for nd in pre_d.nodes
        if nd.op == tir.TensorOp.INPUT and getattr(nd.payload, "name").startswith("__cu_")
    ]
    for j_o in pre_d_outs[1:]:
        assert_no_x_dep(pre_d, j_o, pre_d_u, "ParametricQP dynamics must be affine in x")
    zd_g = substitute_inputs_zero(pre_d, pre_d_u)
    opt_d, opt_d_outs = optimize_graph(zd_g, pre_d_outs)
    sp_d = splice_graph(out_g, opt_d, opt_d_outs, theta_in_map)

    def _add_opt(prev: int | None, cur: int) -> int:
        return cur if prev is None else em.elem(tir.ScalarOp.ADD, (prev, cur))

    j_next_id = j_curr_id = j_w_id = None
    for slot, (kind, _) in enumerate(u_dyn):
        jid = sp_d[1 + slot]
        if kind == "z_next":
            j_next_id = _add_opt(j_next_id, em.reshape_inner(jid, HybridShape((t_dim, d_z, d_z))))
        elif kind == "z_curr":
            j_curr_id = _add_opt(j_curr_id, em.reshape_inner(jid, HybridShape((t_dim, d_z, d_z))))
        elif kind == "w_direct":
            j_w_id = _add_opt(j_w_id, em.reshape_inner(jid, HybridShape((t_dim, d_z, d_w))))
        else:
            return None
    if j_next_id is None:
        return None
    chk_g, (chk_jn,) = optimize_graph(out_g, (j_next_id,))
    sign_dyn = check_identity_sign(chk_g, chk_jn, d_z)
    if sign_dyn is None:
        return None

    def scale_sign(nid: int, sgn: int) -> int:
        return nid if sgn > 0 else em.elem(tir.ScalarOp.NEG, (nid,))

    f_mat_id = (
        scale_sign(j_curr_id, -sign_dyn)
        if j_curr_id is not None
        else em.const_fill(0.0, HybridShape((t_dim, d_z, d_z)), dtype)
    )
    g_mat_id = (
        scale_sign(j_w_id, -sign_dyn)
        if j_w_id is not None
        else em.const_fill(0.0, HybridShape((t_dim, d_z, d_w)), dtype)
    )
    c_vec_id = scale_sign(sp_d[0], -sign_dyn)

    fix_z0 = init_eq_idx is not None
    sign_init = 1
    if init_eq_idx is not None:
        init_id = eq_ids[init_eq_idx]
        init_accs = discover_chain_accesses(
            graph, init_id, z_id, w_id, tp1_dim, t_dim, None, dep_all
        )
        if not init_accs or len(init_accs) != 1 or init_accs[0][0] != "z_init":
            return None
        lg_i, u_init, i_map = localize_chain_term(graph, z_id, w_id, init_accs)
        em_i0 = GraphEmitter(lg_i)
        i_flat = em_i0.reshape_inner(i_map[init_id], HybridShape((d_z,)))
        jr_i = jacrev_graph(lg_i, i_flat, (u_init[0][1],))
        pre_i, pre_i_outs = optimize_graph(jr_i.graph, (i_flat, jr_i.jac_ids[0]))
        pre_i_u = [
            nd.id
            for nd in pre_i.nodes
            if nd.op == tir.TensorOp.INPUT and getattr(nd.payload, "name").startswith("__cu_")
        ]
        assert_no_x_dep(pre_i, pre_i_outs[1], pre_i_u, "ParametricQP initial eq must be affine")
        zi_g = substitute_inputs_zero(pre_i, pre_i_u)
        opt_i, opt_i_outs = optimize_graph(zi_g, pre_i_outs)
        sign_init_opt = check_identity_sign(opt_i, opt_i_outs[1], d_z)
        if sign_init_opt is None:
            return None
        sign_init = sign_init_opt
        sp_i = splice_graph(out_g, opt_i, (opt_i_outs[0],), theta_in_map)
        z_init_id = scale_sign(sp_i[0], -sign_init)
    else:
        z_init_id = em.const_fill(0.0, HybridShape((d_z,)), dtype)

    decomp = decompose_additive_objective(graph, f_id, (z_id, w_id))
    if decomp is None:
        return None
    obj_g, raw_obj_terms, const_terms = decomp
    dep_obj = compute_dep_set(obj_g, (z_id, w_id))

    q_mat_id = em.const_fill(0.0, HybridShape((tp1_dim, d_z, d_z)), dtype)
    s_mat_id = em.const_fill(0.0, HybridShape((t_dim, d_w, d_z)), dtype)
    r_mat_id = em.const_fill(0.0, HybridShape((t_dim, d_w, d_w)), dtype)
    q_vec_id = em.const_fill(0.0, HybridShape((tp1_dim, d_z)), dtype)
    r_vec_id = em.const_fill(0.0, HybridShape((t_dim, d_w)), dtype)
    c0_id = em.const_fill(0.0, HybridShape(()), dtype)

    for cid in const_terms:
        cg = substitute_inputs_zero(obj_g, (z_id, w_id))
        opt_c, (co,) = optimize_graph(cg, (cid,))
        (sc,) = splice_graph(out_g, opt_c, (co,), theta_in_map)
        c0_id = em.elem(tir.ScalarOp.ADD, (c0_id, sc))

    for body_id, b_dim in raw_obj_terms:
        accs = discover_chain_accesses(obj_g, body_id, z_id, w_id, tp1_dim, t_dim, b_dim, dep_obj)
        if accs is None:
            return None
        if any(k in ("z_next", "z_win2") for k, _, _, _ in accs):
            return None
        if b_dim == t_dim and any(ip is not None and ip != idx_in_pos for _, _, ip, _ in accs):
            return None
        lg_o, u_obj, o_map = localize_chain_term(obj_g, z_id, w_id, accs)
        m_body = o_map[body_id]
        u_ids = tuple(uid for _, uid in u_obj)
        b_tup = (b_dim,) if b_dim is not None else ()
        if not u_ids:
            opt_o, (co,) = optimize_graph(lg_o, (m_body,))
            (sc,) = splice_graph(out_g, opt_o, (co,), theta_in_map)
            if b_dim is not None:
                sc = em.reduce(tir.TensorOp.BATCH_REDUCE_SUM, sc, (0,), False)
            c0_id = em.elem(tir.ScalarOp.ADD, (c0_id, sc))
            continue
        jg = jacrev_graph(lg_o, m_body, u_ids)
        em_g = GraphEmitter(jg.graph)
        loc_dim = sum(em_g.node(uid).shape.inner_size for uid in u_ids)
        g_parts = tuple(
            em_g.reshape_inner(gid, HybridShape((*b_tup, em_g.node(gid).shape.inner_size)))
            for gid in jg.jac_ids
        )
        g_sh = HybridShape((*b_tup, loc_dim))
        g_flat = (
            g_parts[0]
            if len(g_parts) == 1
            else em_g.concat_inner(g_parts, axis=len(b_tup), stack=False, out_shape=g_sh)
        )
        jh = jacfwd_graph(jg.graph, g_flat, u_ids)
        em_h = GraphEmitter(jh.graph)
        h_parts = tuple(
            em_h.reshape_inner(hid, HybridShape((*b_tup, loc_dim, em_h.node(uid).shape.inner_size)))
            for hid, uid in zip(jh.jac_ids, u_ids)
        )
        h_sh = HybridShape((*b_tup, loc_dim, loc_dim))
        h_raw = (
            h_parts[0]
            if len(h_parts) == 1
            else em_h.concat_inner(h_parts, axis=len(b_tup) + 1, stack=False, out_shape=h_sh)
        )
        h_sym = symmetrize_square_inner(em_h, h_raw, loc_dim)
        pre_o, pre_o_outs = optimize_graph(jh.graph, (m_body, g_flat, h_sym))
        pre_o_u = [
            nd.id
            for nd in pre_o.nodes
            if nd.op == tir.TensorOp.INPUT and getattr(nd.payload, "name").startswith("__cu_")
        ]
        assert_no_x_dep(pre_o, pre_o_outs[2], pre_o_u, "ParametricQP objective must be quadratic")
        zo_g = substitute_inputs_zero(pre_o, pre_o_u)
        opt_o, opt_o_outs = optimize_graph(zo_g, pre_o_outs)
        sp_c0, sp_g, sp_h = splice_graph(out_g, opt_o, opt_o_outs, theta_in_map)
        if b_dim is not None:
            sp_c0 = em.reduce(tir.TensorOp.BATCH_REDUCE_SUM, sp_c0, (0,), False)
        c0_id = em.elem(tir.ScalarOp.ADD, (c0_id, sp_c0))

        spans: list[tuple[str, int, int]] = []
        cur_off = 0
        for kind, _uid in u_obj:
            sz = d_w if kind == "w_direct" else d_z
            spans.append((kind, cur_off, sz))
            cur_off += sz

        sc_p = tir.ScatterAddPayload()
        sh_qv = HybridShape((tp1_dim, d_z))
        sh_qm = HybridShape((tp1_dim, d_z, d_z))
        idx_map_k = {"z_curr": idx_t_out, "z_init": zero_i32, "z_term": last_i32}
        for k1, o1, s1 in spans:
            g_sl = em.add_node(
                tir.TensorOp.SLICE_INNER,
                (sp_g,),
                HybridShape((*b_tup, s1)),
                dtype,
                tir.SliceInnerPayload(tuple(range(o1, o1 + s1)), (s1,)),
            )
            if k1 == "z_direct":
                q_vec_id = em.elem(tir.ScalarOp.ADD, (q_vec_id, g_sl))
            elif k1 == "w_direct":
                r_vec_id = em.elem(tir.ScalarOp.ADD, (r_vec_id, g_sl))
            elif k1 in idx_map_k:
                q_vec_id = em.add_node(
                    tir.TensorOp.SCATTER_ADD, (q_vec_id, idx_map_k[k1], g_sl), sh_qv, dtype, sc_p
                )
            for k2, o2, s2 in spans:
                imap = tuple((o1 + r) * loc_dim + (o2 + c) for r in range(s1) for c in range(s2))
                h_blk = em.add_node(
                    tir.TensorOp.SLICE_INNER,
                    (sp_h,),
                    HybridShape((*b_tup, s1, s2)),
                    dtype,
                    tir.SliceInnerPayload(imap, (s1, s2)),
                )
                if k1 == "z_direct" and k2 == "z_direct":
                    q_mat_id = em.elem(tir.ScalarOp.ADD, (q_mat_id, h_blk))
                elif k1 == "w_direct" and k2 == "w_direct":
                    r_mat_id = em.elem(tir.ScalarOp.ADD, (r_mat_id, h_blk))
                elif k1 == "w_direct" and k2 == "z_curr":
                    s_mat_id = em.elem(tir.ScalarOp.ADD, (s_mat_id, h_blk))
                elif k1 == k2 and k1 in idx_map_k:
                    q_mat_id = em.add_node(
                        tir.TensorOp.SCATTER_ADD,
                        (q_mat_id, idx_map_k[k1], h_blk),
                        sh_qm,
                        dtype,
                        sc_p,
                    )
                elif k1 == "z_curr" and k2 == "w_direct":
                    continue
                else:
                    return None

    ineq_res = extract_chain_ineqs(
        graph, out_g, em, theta_in_map, z_id, w_id, tp1_dim, t_dim, d_z, d_w, idx_in_pos,
        idx_t_out, last_i32, dep_all, ineq_ids, l_in_ids, u_in_ids, dtype,
    )
    if ineq_res is None:
        return None
    ineq_outs, stage_m, term_m, init_m, ineq_channels = ineq_res

    eval_outs: list[int] = [
        c0_id, q_mat_id, s_mat_id, r_mat_id, q_vec_id, r_vec_id,
        f_mat_id, g_mat_id, c_vec_id, z_init_id, *ineq_outs,
    ]
    has_dyn_lx = lx_ids[0] is not None or lx_ids[1] is not None
    has_dyn_ux = ux_ids[0] is not None or ux_ids[1] is not None
    for has_b, b_pair, default_v in (
        (has_dyn_lx, lx_ids, float("-inf")),
        (has_dyn_ux, ux_ids, float("inf")),
    ):
        if not has_b:
            continue
        bz_raw, bw_raw = b_pair[z_leaf_idx], b_pair[1 - z_leaf_idx]
        for raw_b, sh_b in (
            (bz_raw, HybridShape((tp1_dim, d_z))),
            (bw_raw, HybridShape((t_dim, d_w))),
        ):
            if raw_b is None:
                eval_outs.append(em.const_fill(default_v, sh_b, dtype))
            else:
                bg = substitute_inputs_zero(graph, (z_id, w_id))
                opt_b, (bo,) = optimize_graph(bg, (raw_b,))
                (sb,) = splice_graph(out_g, opt_b, (bo,), theta_in_map)
                if em.node(sb).dtype != dtype:
                    sb = em.elem(tir.ScalarOp.CAST, (sb,), dtype=dtype)
                if em.node(sb).shape != sh_b:
                    sb = em.broadcast(sb, sh_b)
                eval_outs.append(sb)

    opt_final, opt_final_outs = optimize_graph(out_g, eval_outs)
    in_ids_f = [nd.id for nd in opt_final.nodes if nd.op == tir.TensorOp.INPUT]
    p_const = all(not depends_on_any(opt_final, opt_final_outs[k], in_ids_f) for k in (1, 2, 3))
    a_const = all(not depends_on_any(opt_final, opt_final_outs[k], in_ids_f) for k in (6, 7))
    eval_ir = lower_to_kernel_ir(opt_final, opt_final_outs, name="qp_chain_eval")
    syms = list(eval_ir.sym_dims)
    for sd in (t_dim, tp1_dim):
        if sd not in syms:
            syms.append(sd)

    return QPChainPlan(
        "chain_fused", t_dim, tp1_dim, d_z, d_w, z_leaf_idx, 1 - z_leaf_idx, fix_z0,
        sign_dyn, sign_init, dyn_eq_idx == 0, idx_theta_pos, idx_dtype, dtype, eval_ir,
        stage_m, term_m, init_m, ineq_channels, has_dyn_lx, has_dyn_ux, p_const, a_const,
        tuple(syms), len(theta_ids),
    )


def extract_chain_qp_plan(
    graph: tir.TensorGraph, x_ids: tuple[int, int], theta_ids: tuple[int, ...],
    f_id: int, eq_ids: tuple[int, ...], ineq_ids: tuple[int, ...],
    l_in_ids: tuple[int | None, ...], u_in_ids: tuple[int | None, ...],
    lx_ids: tuple[int | None, int | None], ux_ids: tuple[int | None, int | None],
    dtype: np.dtype,
) -> QPChainPlan | None:
    for z_idx in (0, 1):
        plan = _try_extract_chain_orientation(
            graph, x_ids[z_idx], x_ids[1 - z_idx], z_idx, theta_ids, f_id, eq_ids, ineq_ids,
            l_in_ids, u_in_ids, lx_ids, ux_ids, dtype,
        )
        if plan is not None:
            return plan
    return None


__all__ = ["extract_chain_qp_plan"]
