from __future__ import annotations

import numpy as np

from ...exceptions import PDGCCompileError
from ...typing.shapes import HybridShape, SymDim
from ..autodiff._graph_ops import GraphEmitter
from ..ir import kernel_ir as kir
from ..ir import tensor_ir as tir
from ._qp_extract_common import (
    decompose_additive_objective,
    match_qp_index_expr,
    substitute_inputs_zero,
)
from ._qp_plan_types import QPBandedPlan, QPLocalConTerm, QPObjTerm, QPSparsePlan
from ._qp_sparse_base_ir import build_base_eval_ir
from ._qp_sparse_terms import extract_con_term_ir, extract_obj_term_ir
from ._sparse_symbolic import SparseVarAccess
from .pipeline import optimize_and_lower


def _compute_depends_x(graph: tir.TensorGraph, x_id: int) -> set[int]:
    regs = {r.id: r for r in graph.regions}
    dep: set[int] = {x_id}
    for nd in graph.nodes:
        if nd.op == tir.TensorOp.COND_OUT:
            assert isinstance(nd.payload, tir.CondOutPayload)
            r = regs[nd.payload.region_id]
            if r.pred_id in dep or any(e in dep for e in r.env_ids):
                dep.add(nd.id)
        elif any(a in dep for a in nd.args):
            dep.add(nd.id)
    return dep


def _discover_term_accesses(
    graph: tir.TensorGraph,
    root_id: int,
    x_id: int,
    v_dim: SymDim,
    t_batch: SymDim | None,
    dep_x: set[int],
) -> tuple[SparseVarAccess, ...] | None:
    nodes = graph.nodes
    regs = {r.id: r for r in graph.regions}
    bad_ops = {
        tir.TensorOp.BATCH_REDUCE_SUM,
        tir.TensorOp.BATCH_REDUCE_MAX,
        tir.TensorOp.BATCH_REDUCE_MIN,
        tir.TensorOp.SCATTER_ADD,
        tir.TensorOp.SCATTER_ADD_WINDOW,
        tir.TensorOp.SCATTER_ADD_2D,
        tir.TensorOp.AFFINE_SLICE,
        tir.TensorOp.AFFINE_SCATTER_ADD,
        tir.TensorOp.BATCH_PERMUTE,
        tir.TensorOp.SCAN_OUT,
    }
    visited: set[int] = set()
    acc_map: dict[int, SparseVarAccess] = {}
    stack = [root_id]
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        node = nodes[nid]
        if node.op in bad_ops:
            return None
        if nid == x_id:
            if t_batch != v_dim:
                return None
            acc_map[nid] = SparseVarAccess("direct", nid, 1, "direct", None, None, (), 0, 1, 0)
        elif nid in dep_x and node.op in (tir.TensorOp.GATHER, tir.TensorOp.GATHER_WINDOW):
            tbl_id, idx_id = node.args
            if tbl_id != x_id or idx_id in dep_x:
                return None
            m = match_qp_index_expr(nodes, idx_id, v_dim, t_batch)
            if m is None:
                return None
            if node.op == tir.TensorOp.GATHER:
                if m[0] == "window_shift":
                    acc_map[nid] = SparseVarAccess(
                        "gather_window", nid, 1, "input", m[1], m[2], (), 0, 1, m[4]
                    )
                else:
                    acc_map[nid] = SparseVarAccess(
                        "gather", nid, m[5], m[0], m[1], m[2], m[3], m[4], 1, 0
                    )
            else:
                assert isinstance(node.payload, tir.GatherWindowPayload)
                if m[0] not in ("input", "window_shift") or m[5] != 1:
                    return None
                extra_off = m[4] if m[0] == "window_shift" else 0
                acc_map[nid] = SparseVarAccess(
                    "gather_window",
                    nid,
                    node.payload.width,
                    "input",
                    m[1],
                    m[2],
                    (),
                    0,
                    node.payload.width,
                    node.payload.offset + extra_off,
                )
        elif node.op == tir.TensorOp.COND_OUT:
            assert isinstance(node.payload, tir.CondOutPayload)
            r = regs[node.payload.region_id]
            stack.extend((r.pred_id, *r.env_ids))
        else:
            stack.extend(node.args)
    return tuple(acc_map[k] for k in sorted(acc_map))


def _banded_offsets(
    accesses: tuple[SparseVarAccess, ...],
    theta_pos_by_in_idx: dict[int, int],
    in_dtype_by_in_idx: dict[int, np.dtype],
) -> tuple[tuple[int, ...] | None, int | None, np.dtype | None, int | None]:
    if not accesses:
        return (), None, None, 0
    if len(accesses) == 1:
        a0 = accesses[0]
        if a0.kind == "direct":
            return (0,), None, None, 0
        if a0.kind == "gather" and a0.idx_kind in ("const", "from_end"):
            return (a0.const_index,), None, None, 0
        if a0.kind == "gather" and a0.idx_kind == "input" and a0.num_blocks == 1:
            assert a0.idx_input_pos is not None
            return (
                (0,),
                theta_pos_by_in_idx[a0.idx_input_pos],
                in_dtype_by_in_idx[a0.idx_input_pos],
                0,
            )
        if a0.kind == "gather_window":
            assert a0.idx_input_pos is not None
            offs = tuple(a0.offset + w for w in range(a0.width))
            return (
                offs,
                theta_pos_by_in_idx[a0.idx_input_pos],
                in_dtype_by_in_idx[a0.idx_input_pos],
                a0.width - 1,
            )
        return None, None, None, None
    if all(a.kind == "gather" and a.idx_kind == "const" and a.const_index >= 0 for a in accesses):
        offs = tuple(a.const_index for a in accesses)
        return offs, None, None, max(offs) - min(offs)
    if all(a.kind == "gather" and a.idx_kind == "from_end" for a in accesses):
        offs = tuple(a.const_index for a in accesses)
        return offs, None, None, max(offs) - min(offs)
    idx_positions: set[int] = set()
    offs_list: list[int] = []
    for a in accesses:
        if a.kind == "gather_window" and a.idx_input_pos is not None:
            idx_positions.add(a.idx_input_pos)
            offs_list.extend(a.offset + w for w in range(a.width))
        elif a.kind == "gather" and a.idx_kind == "input" and a.num_blocks == 1:
            assert a.idx_input_pos is not None
            idx_positions.add(a.idx_input_pos)
            offs_list.append(0)
        else:
            return None, None, None, None
    if len(idx_positions) != 1:
        return None, None, None, None
    pos = next(iter(idx_positions))
    return (
        tuple(offs_list),
        theta_pos_by_in_idx[pos],
        in_dtype_by_in_idx[pos],
        max(offs_list) - min(offs_list),
    )


def _self_loop_pairs(
    accesses: tuple[SparseVarAccess, ...], d_x: int
) -> tuple[tuple[int, int], ...]:
    orig = [(ai, a.kind) for ai, a in enumerate(accesses) for _ in range(a.num_blocks)]
    return tuple(
        (b1 * d_x + c, b2 * d_x + c)
        for b1 in range(len(orig))
        for b2 in range(b1 + 1, len(orig))
        if not (orig[b1] == orig[b2] and orig[b1][1] == "gather_window")
        for c in range(d_x)
    )


def extract_sparse_or_banded_qp_plan(
    graph: tir.TensorGraph,
    x_id: int,
    theta_ids: tuple[int, ...],
    f_id: int,
    eq_ids: tuple[int, ...],
    ineq_ids: tuple[int, ...],
    l_in_ids: tuple[int | None, ...],
    u_in_ids: tuple[int | None, ...],
    lx_id: int | None,
    ux_id: int | None,
    dtype: np.dtype,
    *,
    normal_fold_max_dim: int = 16,
    linear_solver: str = "auto",
) -> QPBandedPlan | QPSparsePlan | None:
    x_node = graph.nodes[x_id]
    if len(x_node.shape.batch_dims) != 1 or not isinstance(x_node.shape.batch_dims[0], SymDim):
        return None
    v_dim, d_x = x_node.shape.batch_dims[0], x_node.shape.inner_size
    if d_x <= 0:
        return None

    theta_specs = tuple(
        kir.BufferSpec(
            getattr(graph.nodes[tid].payload, "name"),
            graph.nodes[tid].shape,
            graph.nodes[tid].dtype,
        )
        for tid in theta_ids
    )
    theta_pos_by_in_idx = {
        getattr(graph.nodes[tid].payload, "index"): pos for pos, tid in enumerate(theta_ids)
    }
    in_dtype_by_in_idx = {
        getattr(graph.nodes[tid].payload, "index"): graph.nodes[tid].dtype for tid in theta_ids
    }

    decomp = decompose_additive_objective(graph, f_id, (x_id,))
    if decomp is None:
        return None
    obj_g, raw_obj_terms, const_terms = decomp
    dep_x_obj = _compute_depends_x(obj_g, x_id)

    obj_terms: list[QPObjTerm] = []
    obj_term_irs: list[kir.KernelIR] = []
    can_banded = linear_solver != "qdldl"
    max_bw = 0
    all_p_const = True

    for t_i, (body_id, b_dim) in enumerate(raw_obj_terms):
        accs = _discover_term_accesses(obj_g, body_id, x_id, v_dim, b_dim, dep_x_obj)
        if accs is None:
            return None
        loc_dim = sum(a.num_blocks for a in accs) * d_x
        sl = _self_loop_pairs(accs, d_x)
        blk_nnz = loc_dim * (loc_dim + 1) // 2 + len(sl)
        rel_offs, _bpos, _bdt, term_bw = _banded_offsets(
            accs, theta_pos_by_in_idx, in_dtype_by_in_idx
        )
        if term_bw is None:
            can_banded = False
        else:
            max_bw = max(max_bw, term_bw)
        ot = QPObjTerm(
            t_i, body_id, b_dim, accs, loc_dim, sl, blk_nnz, f"__p_smap_{t_i}", rel_offs
        )
        t_ir, h_c = extract_obj_term_ir(obj_g, x_id, ot, dtype)
        if not h_c:
            all_p_const = False
        obj_terms.append(ot)
        obj_term_irs.append(t_ir)

    const_c0_ir: kir.KernelIR | None = None
    if const_terms:
        cg = substitute_inputs_zero(obj_g, (x_id,))
        em_c = GraphEmitter(cg)
        c_sum = const_terms[0]
        for cid in const_terms[1:]:
            c_sum = em_c.elem(tir.ScalarOp.ADD, (c_sum, cid))
        const_c0_ir = optimize_and_lower(cg, (c_sum,), name="__qp_const_c0")

    dep_x_con = _compute_depends_x(graph, x_id)
    local_terms: list[QPLocalConTerm] = []
    local_irs: list[kir.KernelIR] = []
    saddle_terms: list[QPLocalConTerm] = []
    saddle_irs: list[kir.KernelIR] = []
    all_a_const = True
    con_entries = [
        (idx, True, cid, None, None) for idx, cid in enumerate(eq_ids)
    ] + [
        (len(eq_ids) + idx, False, cid, l_in_ids[idx], u_in_ids[idx])
        for idx, cid in enumerate(ineq_ids)
    ]

    for orig_idx, is_eq, cid, lid, uid in con_entries:
        cnode = graph.nodes[cid]
        if cnode.shape.batch_ndim > 1 or cnode.shape.inner_size <= 0:
            return None
        b_dim = cnode.shape.batch_dims[0] if cnode.shape.batch_ndim == 1 else None
        if b_dim is not None and not isinstance(b_dim, SymDim):
            return None
        res_dim = cnode.shape.inner_size
        rows_expr = cnode.shape.total_size_expr()
        accs = _discover_term_accesses(graph, cid, x_id, v_dim, b_dim, dep_x_con)
        is_global = False
        if accs is None:
            if b_dim is not None:
                return None
            is_global = True
            accs = ()
            loc_dim = 0
            sl = ()
            blk_nnz = 0
            rel_offs, bpos, bdt, term_bw = None, None, None, None
            is_saddle = True
        else:
            loc_dim = sum(a.num_blocks for a in accs) * d_x
            sl = _self_loop_pairs(accs, d_x)
            blk_nnz = loc_dim * (loc_dim + 1) // 2 + len(sl)
            rel_offs, bpos, bdt, term_bw = _banded_offsets(
                accs, theta_pos_by_in_idx, in_dtype_by_in_idx
            )
            is_saddle = is_eq or loc_dim > normal_fold_max_dim or loc_dim == 0
        if is_saddle or term_bw is None:
            can_banded = False
        else:
            max_bw = max(max_bw, term_bw)
        acc_info = tuple(
            (
                theta_pos_by_in_idx[a.idx_input_pos],
                in_dtype_by_in_idx[a.idx_input_pos],
            )
            if a.idx_input_pos is not None
            else (None, None)
            for a in accs
        )
        t_idx = len(saddle_terms) if is_saddle else len(local_terms)
        ct = QPLocalConTerm(
            t_idx, orig_idx, is_eq, is_saddle, is_global, cid, lid, uid, b_dim, res_dim, rows_expr,
            accs, loc_dim, sl, blk_nnz,
            f"__s_smap_{t_idx}" if is_saddle else f"__l_smap_{t_idx}", rel_offs, bpos, bdt,
            acc_info,
        )
        c_ir, a_c = extract_con_term_ir(graph, x_id, ct, d_x, dtype)
        if not a_c:
            all_a_const = False
        if is_saddle:
            saddle_terms.append(ct)
            saddle_irs.append(c_ir)
        else:
            local_terms.append(ct)
            local_irs.append(c_ir)

    bounds_eval_ir: kir.KernelIR | None = None
    if lx_id is not None or ux_id is not None:
        bg = substitute_inputs_zero(graph, (x_id,))
        em_b = GraphEmitter(bg)
        b_outs: list[int] = []
        x_sh = HybridShape((v_dim, d_x))
        for bid in (lx_id, ux_id):
            if bid is not None:
                cur = bid
                if em_b.node(cur).dtype != dtype:
                    cur = em_b.elem(tir.ScalarOp.CAST, (cur,), dtype=dtype)
                if em_b.node(cur).shape != x_sh:
                    cur = em_b.broadcast(cur, x_sh)
                b_outs.append(cur)
        bounds_eval_ir = optimize_and_lower(bg, b_outs, name="qp_sparse_bounds_eval")

    if linear_solver == "banded" and not can_banded:
        raise PDGCCompileError("Problem is not eligible for zero-symbolic banded block-LDL")
    if can_banded and max_bw <= 16:
        base_ir = build_base_eval_ir(
            theta_specs, v_dim, d_x, dtype, obj_terms, obj_term_irs, const_c0_ir,
            banded_bw=max_bw, h_len_sym=None,
        )
        syms = list(base_ir.sym_dims)
        for kir_i in local_irs:
            syms.extend(s for s in kir_i.sym_dims if s not in syms)
        if bounds_eval_ir is not None:
            syms.extend(s for s in bounds_eval_ir.sym_dims if s not in syms)
        return QPBandedPlan(
            "banded_fused", v_dim, d_x, max_bw, dtype, base_ir, tuple(local_terms),
            tuple(local_irs), bounds_eval_ir, lx_id is not None, ux_id is not None,
            all_p_const, all_a_const and len(local_terms) > 0, tuple(syms), len(theta_ids),
        )

    h_len_sym, a_nnz_sym = SymDim("__QP_P_LEN"), SymDim("__QP_A_NNZ")
    base_ir = build_base_eval_ir(
        theta_specs, v_dim, d_x, dtype, obj_terms, obj_term_irs, const_c0_ir,
        banded_bw=None, h_len_sym=h_len_sym,
    )
    syms = list(base_ir.sym_dims)
    for kir_i in (*local_irs, *saddle_irs):
        syms.extend(s for s in kir_i.sym_dims if s not in syms)
    if bounds_eval_ir is not None:
        syms.extend(s for s in bounds_eval_ir.sym_dims if s not in syms)
    return QPSparsePlan(
        "sparse_fused", v_dim, d_x, dtype, base_ir, tuple(obj_terms), tuple(local_terms),
        tuple(local_irs), tuple(saddle_terms), tuple(saddle_irs), bounds_eval_ir,
        lx_id is not None, ux_id is not None, all_p_const,
        all_a_const and (len(local_terms) + len(saddle_terms) > 0), h_len_sym, a_nnz_sym,
        any(len(t.self_loop_pairs) > 0 for t in obj_terms), tuple(syms), len(theta_ids),
    )


__all__ = ["extract_sparse_or_banded_qp_plan"]
