from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPSparsePlan
from ..abi import WorkspacePlan
from ._ir_kit import WorkspaceLayoutBuilder, emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_fill
from ._solver_qp_fused_ops import emit_term_block_indices, emit_validate_bounds_loop
from ._solver_qp_fused_sparse_kkt import SparseFusedSymbolic
from .scalar_emit import dtype_to_llvm, llvm_const


def build_sparse_fused_ws(
    plan: QPSparsePlan,
    n_c: Any,
    ms_c: Any,
    mt_c: Any,
    nt_c: Any,
    p_c: Any,
    a_c: Any,
    kn_c: Any,
    kl_c: Any,
    loc_a_counts: Sequence[Any],
    sad_a_counts: Sequence[Any],
) -> WorkspaceLayoutBuilder:
    dt = plan.dtype
    wb = WorkspaceLayoutBuilder(64)
    wb.add("c0", 1, dt)
    wb.add("q_base", n_c, dt)
    wb.add("p_ax", p_c, dt)
    wb.add("a_ax", a_c, dt)
    for i, cnt in enumerate(loc_a_counts):
        wb.add(f"a_loc_{i}", cnt, dt)
    for i, cnt in enumerate(sad_a_counts):
        wb.add(f"a_sad_{i}", cnt, dt)
    for nm, cnt in (
        ("b_all", mt_c), ("l_all", mt_c), ("u_all", mt_c), ("l_raw", mt_c), ("u_raw", mt_c),
        ("ey_sc", mt_c), ("xs", n_c), ("xbar", n_c), ("zs", n_c), ("zbar", n_c),
        ("px", n_c), ("aty", n_c), ("rx", n_c), ("dx", n_c), ("pdx", n_c),
        ("wn1", n_c), ("wn2", n_c), ("ys", mt_c), ("ybar", mt_c), ("ax", mt_c), ("dax", mt_c),
        ("wm1", mt_c), ("ry", ms_c), ("dnu", ms_c), ("kkt_ax", kn_c), ("dshift", nt_c),
        ("rhsp", nt_c), ("lx_out", kl_c), ("d_ws", nt_c), ("dinv_out", nt_c), ("yw_ws", nt_c),
    ):
        wb.add(nm, cnt, dt)
    if plan.has_dyn_lx:
        wb.add("lx", n_c, dt)
    if plan.has_dyn_ux:
        wb.add("ux", n_c, dt)
    i64_dt, u8_dt = np.dtype(np.int64), np.dtype(np.uint8)
    for nm, cnt in (("li_ws", kl_c), ("iw_ws", nt_c), ("lnx_ws", nt_c)):
        wb.add(nm, cnt, i64_dt)
    for nm, cnt in (
        ("bw_ws", nt_c), ("is_eq", mt_c), ("act_all", mt_c), ("p_act_all", mt_c), ("p_act_bx", n_c)
    ):
        wb.add(nm, cnt, u8_dt)
    return wb


def qp_fused_sparse_workspace_bytes(
    plan: QPSparsePlan,
    sym: SparseFusedSymbolic,
    dim_values: dict[Any, int],
) -> int:
    v_n = int(dim_values[plan.vertex_dim])
    d_x = plan.block_size
    n = v_n * d_x
    e_loc = [1 if t.batch_dim is None else int(dim_values[t.batch_dim]) for t in plan.local_terms]
    e_sad = [1 if t.batch_dim is None else int(dim_values[t.batch_dim]) for t in plan.saddle_terms]
    m_loc = sum(e * t.res_dim for e, t in zip(e_loc, plan.local_terms))
    m_sad = sum(e * t.res_dim for e, t in zip(e_sad, plan.saddle_terms))
    m_tot = m_sad + m_loc
    loc_ac = [max(e * t.res_dim * t.local_dim, 1) for e, t in zip(e_loc, plan.local_terms)]
    sad_ac = [
        max((v_n * t.res_dim * d_x) if t.is_global else (e * t.res_dim * t.local_dim), 1)
        for e, t in zip(e_sad, plan.saddle_terms)
    ]
    wb = build_sparse_fused_ws(
        plan, max(n, 1), max(m_sad, 1), max(m_tot, 1), max(n + m_sad, 1),
        max(sym.p_buf_size, 1), max(sym.a_nnz, 1), max(sym.kkt.kkt_nnz + 1, 1),
        max(sym.kkt.kkt_lnnz, 1), loc_ac, sad_ac,
    )
    fdims = {**dim_values, plan.h_len_sym: sym.p_buf_size}
    tail_req = 0
    for kir_i in (plan.base_eval_ir, *plan.local_eval_irs, *plan.saddle_eval_irs):
        _, ws_k = WorkspacePlan(kir_i.workspaces).resolve(fdims)
        tail_req = max(tail_req, ws_k)
    if plan.bounds_eval_ir is not None:
        _, ws_b = WorkspacePlan(plan.bounds_eval_ir.workspaces).resolve(fdims)
        tail_req = max(tail_req, ws_b)
    return wb.total_bytes(extra_tail_bytes=tail_req)


def emit_sparse_saddle_active(
    b: Any,
    mod: ir.Module,
    m_sad: Any,
    ws: dict[str, Any],
    rho_v: Any,
    inv_rho: Any,
    dtype: np.dtype,
    tag: str,
) -> None:
    ty, i8, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    zf = llvm_const(dtype, 0.0)
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = mod.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    with emit_counted_loop(b, z0, m_sad, 1, tag) as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(ws["is_eq"], [iv])), ir.Constant(i8, 0))
        wi = b.fadd(
            b.load(b.gep(ws["ax"], [iv])), b.fmul(inv_rho, b.load(b.gep(ws["ybar"], [iv])))
        )
        lv, uv = b.load(b.gep(ws["l_all"], [iv])), b.load(b.gep(ws["u_all"], [iv]))
        act = b.or_(b.fcmp_ordered("<", wi, lv), b.fcmp_ordered(">", wi, uv))
        pi = b.call(min_fn, [b.call(max_fn, [wi, lv]), uv])
        yp = b.gep(ws["ys"], [iv])
        yn = b.select(eq_f, b.load(yp), b.select(act, b.fmul(rho_v, b.fsub(wi, pi)), zf))
        b.store(yn, yp)
        a_v = b.select(b.or_(eq_f, act), ir.Constant(i8, 1), ir.Constant(i8, 0))
        b.store(a_v, b.gep(ws["act_all"], [iv]))


def emit_sparse_fused_eval_and_init(
    b: Any,
    mod: ir.Module,
    plan: QPSparsePlan,
    sym_vals: dict[Any, Any],
    v_val: Any,
    n_v: Any,
    m_tot: Any,
    a_nnz: Any,
    e_sad: Sequence[Any],
    e_loc: Sequence[Any],
    base_fn: ir.Function,
    sad_fns: Sequence[ir.Function],
    loc_fns: Sequence[ir.Function],
    bnd_fn: ir.Function | None,
    base_in_ptrs: Any,
    theta_ptrs: Any,
    sad_smap_ptrs: Any,
    lx_const: Any,
    ux_const: Any,
    x_io: Any,
    y_io: Any,
    z_io: Any,
    ws: dict[str, Any],
    tail_ws: Any,
    tail_b: Any,
    rc_a: Any,
    obj_a: Any,
    fin_bb: ir.Block,
    err_b_bb: ir.Block,
) -> tuple[Any, Any, list[tuple[int, Any, Any]]]:
    dt, d_x = plan.dtype, plan.block_size
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p = i8.as_pointer()
    z0 = ir.Constant(i64, 0)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    neg_inf_f = llvm_const(dt, float("-inf"))
    fn = b.function

    def _call_sub(sub_fn: ir.Function, sub_ir: Any, in_p: Any, outs: list[Any], tag: str) -> None:
        s_arr = b.alloca(i64, size=max(len(sub_ir.sym_dims), 1))
        for i, s in enumerate(sub_ir.sym_dims):
            b.store(sym_vals[s], b.gep(s_arr, [ir.Constant(i64, i)]))
        o_arr = b.alloca(i8p, size=max(len(outs), 1))
        for i, op in enumerate(outs):
            b.store(b.bitcast(op, i8p), b.gep(o_arr, [ir.Constant(i64, i)]))
        st = b.call(sub_fn, [s_arr, in_p, o_arr, tail_ws, tail_b])
        ok_b = fn.append_basic_block(f"ev_{tag}")
        b.cbranch(b.icmp_signed("==", st, ir.Constant(i32, 0)), ok_b, fin_bb)
        b.position_at_end(ok_b)

    base_outs = [ws["c0"], ws["q_base"], ws["p_ax"]]
    _call_sub(base_fn, plan.base_eval_ir, base_in_ptrs, base_outs, "base")
    emit_vec_fill(b, ws["a_ax"], zf, a_nnz, "za_ax")
    emit_vec_fill(b, ws["is_eq"], ir.Constant(i8, 0), m_tot, "z_ieq")
    emit_vec_fill(b, ws["ey_sc"], one_f, m_tot, "o_ey")

    s_smap_i32 = [
        b.bitcast(b.load(b.gep(sad_smap_ptrs, [ir.Constant(i64, i)])), i32.as_pointer())
        for i in range(len(plan.saddle_terms))
    ]
    sad_offsets: list[tuple[int, Any, Any]] = []
    row_cur: Any = z0
    for i, (t, ec, sfn, sir) in enumerate(
        zip(plan.saddle_terms, e_sad, sad_fns, plan.saddle_eval_irs)
    ):
        a_sad_i = ws[f"a_sad_{i}"]
        outs_s: list[Any] = [a_sad_i, b.gep(ws["b_all"], [row_cur])]
        if t.l_id is not None:
            outs_s.append(b.gep(ws["l_raw"], [row_cur]))
        if t.u_id is not None:
            outs_s.append(b.gep(ws["u_raw"], [row_cur]))
        _call_sub(sfn, sir, theta_ptrs, outs_s, f"sad{i}")
        m_t = b.mul(ec, ir.Constant(i64, t.res_dim))
        sad_offsets.append((t.orig_leaf_idx, row_cur, m_t))
        cnt_a = (
            b.mul(v_val, ir.Constant(i64, t.res_dim * d_x))
            if t.is_global
            else b.mul(ec, ir.Constant(i64, t.res_dim * t.local_dim))
        )
        with emit_counted_loop(b, z0, cnt_a, 1, f"sc_s{i}") as k:
            pos = b.sext(b.load(b.gep(s_smap_i32[i], [k])), i64)
            ap = b.gep(ws["a_ax"], [pos])
            b.store(b.fadd(b.load(ap), b.load(b.gep(a_sad_i, [k]))), ap)
        with emit_counted_loop(b, z0, m_t, 1, f"slu_{i}") as iv:
            ri = b.add(row_cur, iv)
            bv = b.load(b.gep(ws["b_all"], [ri]))
            if t.is_eq:
                nb = b.fneg(bv)
                b.store(nb, b.gep(ws["l_all"], [ri]))
                b.store(nb, b.gep(ws["u_all"], [ri]))
                b.store(ir.Constant(i8, 1), b.gep(ws["is_eq"], [ri]))
            else:
                lv = b.load(b.gep(ws["l_raw"], [ri])) if t.l_id is not None else neg_inf_f
                uv = b.load(b.gep(ws["u_raw"], [ri])) if t.u_id is not None else zf
                b.store(b.fsub(lv, bv), b.gep(ws["l_all"], [ri]))
                b.store(b.fsub(uv, bv), b.gep(ws["u_all"], [ri]))
        row_cur = b.add(row_cur, m_t)

    loc_offsets: list[tuple[int, Any, Any]] = []
    for i, (t, ec, lfn, lir) in enumerate(
        zip(plan.local_terms, e_loc, loc_fns, plan.local_eval_irs)
    ):
        outs_l: list[Any] = [ws[f"a_loc_{i}"], b.gep(ws["b_all"], [row_cur])]
        if t.l_id is not None:
            outs_l.append(b.gep(ws["l_raw"], [row_cur]))
        if t.u_id is not None:
            outs_l.append(b.gep(ws["u_raw"], [row_cur]))
        _call_sub(lfn, lir, theta_ptrs, outs_l, f"loc{i}")
        m_t = b.mul(ec, ir.Constant(i64, t.res_dim))
        loc_offsets.append((t.orig_leaf_idx, row_cur, m_t))
        with emit_counted_loop(b, z0, m_t, 1, f"llu_{i}") as iv:
            ri = b.add(row_cur, iv)
            bv = b.load(b.gep(ws["b_all"], [ri]))
            lv = b.load(b.gep(ws["l_raw"], [ri])) if t.l_id is not None else neg_inf_f
            uv = b.load(b.gep(ws["u_raw"], [ri])) if t.u_id is not None else zf
            b.store(b.fsub(lv, bv), b.gep(ws["l_all"], [ri]))
            b.store(b.fsub(uv, bv), b.gep(ws["u_all"], [ri]))
        with emit_counted_loop(b, z0, ec, 1, f"lck_{i}") as ev:
            for blk in emit_term_block_indices(b, t, ev, v_val, theta_ptrs):
                bad = b.or_(b.icmp_signed("<", blk, z0), b.icmp_signed(">=", blk, v_val))
                ok_i = fn.append_basic_block(f"lck_{i}_ok")
                b.cbranch(bad, fin_bb, ok_i)
                b.position_at_end(ok_i)
        row_cur = b.add(row_cur, m_t)

    if bnd_fn is not None and plan.bounds_eval_ir is not None:
        b_outs = ([ws["lx"]] if plan.has_dyn_lx else []) + ([ws["ux"]] if plan.has_dyn_ux else [])
        _call_sub(bnd_fn, plan.bounds_eval_ir, theta_ptrs, b_outs, "bnd")
    lx_p = ws["lx"] if plan.has_dyn_lx else lx_const
    ux_p = ws["ux"] if plan.has_dyn_ux else ux_const
    emit_validate_bounds_loop(
        b, mod, n_v, m_tot, ws["l_all"], ws["u_all"], lx_p, ux_p, dt, err_b_bb, "vb"
    )

    n0_bb, main_bb = fn.append_basic_block("n0"), fn.append_basic_block("main")
    b.cbranch(b.icmp_signed("<=", n_v, z0), n0_bb, main_bb)
    b.position_at_end(n0_bb)
    b.store(b.load(ws["c0"]), obj_a)
    b.store(ir.Constant(i32, 0), rc_a)
    with emit_counted_loop(b, z0, m_tot, 1, "n0_ck") as iv:
        bad0 = b.or_(
            b.fcmp_ordered(">", b.load(b.gep(ws["l_all"], [iv])), zf),
            b.fcmp_ordered("<", b.load(b.gep(ws["u_all"], [iv])), zf),
        )
        b.store(b.select(bad0, ir.Constant(i32, 2), b.load(rc_a)), rc_a)
    b.branch(fin_bb)

    b.position_at_end(main_bb)
    with emit_counted_loop(b, z0, n_v, 1, "ws_xz") as jv:
        xv, zv = b.load(b.gep(x_io, [jv])), b.load(b.gep(z_io, [jv]))
        xs_v = b.select(emit_is_finite(b, mod, xv, dt), xv, zf)
        zs_v = b.select(emit_is_finite(b, mod, zv, dt), zv, zf)
        for nm, val in (("xs", xs_v), ("xbar", xs_v), ("zs", zs_v), ("zbar", zs_v)):
            b.store(val, b.gep(ws[nm], [jv]))

    all_leaves = sorted(sad_offsets + loc_offsets, key=lambda item: item[0])
    u_off: Any = z0
    for idx_lf, (_orig_i, int_off, m_lf) in enumerate(all_leaves):
        with emit_counted_loop(b, z0, m_lf, 1, f"ws_y_{idx_lf}") as iv:
            yv = b.load(b.gep(y_io, [b.add(u_off, iv)]))
            ys_v = b.select(emit_is_finite(b, mod, yv, dt), yv, zf)
            dst_i = b.add(int_off, iv)
            b.store(ys_v, b.gep(ws["ys"], [dst_i]))
            b.store(ys_v, b.gep(ws["ybar"], [dst_i]))
        u_off = b.add(u_off, m_lf)
    return lx_p, ux_p, all_leaves


__all__ = [
    "build_sparse_fused_ws",
    "qp_fused_sparse_workspace_bytes",
    "emit_sparse_saddle_active",
    "emit_sparse_fused_eval_and_init",
]
