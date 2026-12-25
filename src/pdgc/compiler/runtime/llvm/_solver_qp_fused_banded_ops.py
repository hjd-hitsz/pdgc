from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPBandedPlan
from ..abi import WorkspacePlan
from ._banded_ldl_emit import banded_block_ldl_workspace_bytes
from ._ir_kit import WorkspaceLayoutBuilder, emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_copy, emit_vec_fill, emit_vec_scale
from ._solver_qp_fused_ops import emit_term_block_indices, emit_validate_bounds_loop
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_banded_spmv_fn(
    module: ir.Module,
    d_x: int,
    half_bw: int,
    dtype: np.dtype,
    fn_name: str = "__qp_band_spmv",
) -> ir.Function:
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(module, ir.FunctionType(ir.VoidType(), [i64, tp, tp, tp]), name=fn_name)
    fn.linkage = "internal"
    v_val, band_p, x_p, y_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_d, c_dd = ir.Constant(i64, d_x), ir.Constant(i64, d_x * d_x)
    c_b = ir.Constant(i64, half_bw)
    c_cs = ir.Constant(i64, (half_bw + 1) * d_x * d_x)
    emit_vec_fill(b, y_p, llvm_const(dtype, 0.0), b.mul(v_val, c_d), "bsp_z")
    vm1 = b.sub(v_val, z1)
    with emit_counted_loop(b, z0, v_val, 1, "bsp_k") as kv:
        col_base = b.mul(kv, c_cs)
        xk_p = b.gep(x_p, [b.mul(kv, c_d)])
        yk_p = b.gep(y_p, [b.mul(kv, c_d)])
        for r in range(d_x):
            acc: Any = b.load(b.gep(yk_p, [ir.Constant(i64, r)]))
            for c in range(d_x):
                a_off = b.add(col_base, ir.Constant(i64, r * d_x + c))
                av = b.load(b.gep(band_p, [a_off]))
                acc = b.fadd(acc, b.fmul(av, b.load(b.gep(xk_p, [ir.Constant(i64, c)]))))
            b.store(acc, b.gep(yk_p, [ir.Constant(i64, r)]))
        if half_bw > 0:
            rem = b.sub(vm1, kv)
            mk_p1 = b.add(b.select(b.icmp_signed("<", rem, c_b), rem, c_b), z1)
            with emit_counted_loop(b, z1, mk_p1, 1, "bsp_s") as sv:
                blk_off = b.add(col_base, b.mul(sv, c_dd))
                xr_p = b.gep(x_p, [b.mul(b.add(kv, sv), c_d)])
                yr_p = b.gep(y_p, [b.mul(b.add(kv, sv), c_d)])
                for r in range(d_x):
                    yr_i = b.gep(yr_p, [ir.Constant(i64, r)])
                    xrv = b.load(b.gep(xr_p, [ir.Constant(i64, r)]))
                    acc_r = b.load(yr_i)
                    for c in range(d_x):
                        a_off = b.add(blk_off, ir.Constant(i64, r * d_x + c))
                        av = b.load(b.gep(band_p, [a_off]))
                        acc_r = b.fadd(
                            acc_r, b.fmul(av, b.load(b.gep(xk_p, [ir.Constant(i64, c)])))
                        )
                        yk_c = b.gep(yk_p, [ir.Constant(i64, c)])
                        b.store(b.fadd(b.load(yk_c), b.fmul(av, xrv)), yk_c)
                    b.store(acc_r, yr_i)
    b.ret_void()
    return fn


def emit_banded_active_kkt(
    b: Any,
    plan: QPBandedPlan,
    e_counts: Sequence[Any],
    a_ptrs: Sequence[Any],
    act_in: Any,
    rho_v: Any,
    band_base: Any,
    band_work: Any,
    v_val: Any,
    theta_ptrs: Any,
) -> None:
    i8, i64 = ir.IntType(8), ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    d_x = plan.block_size
    c_cs = ir.Constant(i64, (plan.half_bandwidth + 1) * d_x * d_x)
    emit_vec_copy(b, band_base, band_work, b.mul(v_val, c_cs), "bka_cp")
    fn = b.function
    row_base: Any = z0
    for term, e_cnt, a_p in zip(plan.local_terms, e_counts, a_ptrs):
        assert term.rel_offsets is not None
        offs = term.rel_offsets
        c_r = ir.Constant(i64, term.res_dim)
        c_rld = ir.Constant(i64, term.res_dim * term.local_dim)
        with emit_counted_loop(b, z0, e_cnt, 1, f"bka_t{term.term_index}") as ev:
            blks = emit_term_block_indices(b, term, ev, v_val, theta_ptrs)
            ae_base = b.mul(ev, c_rld)
            re_base = b.add(row_base, b.mul(ev, c_r))
            for r in range(term.res_dim):
                r_idx = b.add(re_base, ir.Constant(i64, r))
                is_act = b.icmp_signed("!=", b.load(b.gep(act_in, [r_idx])), ir.Constant(i8, 0))
                do_bb = fn.append_basic_block(f"bka_d_{term.term_index}_{r}")
                nx_bb = fn.append_basic_block(f"bka_n_{term.term_index}_{r}")
                b.cbranch(is_act, do_bb, nx_bb)
                b.position_at_end(do_bb)
                ar_off = b.add(ae_base, ir.Constant(i64, r * term.local_dim))
                a_vals = [
                    b.load(b.gep(a_p, [b.add(ar_off, ir.Constant(i64, u))]))
                    for u in range(term.local_dim)
                ]
                ra_vals = [b.fmul(rho_v, v) for v in a_vals]
                for p1, o1 in enumerate(offs):
                    for p2, o2 in enumerate(offs):
                        if o1 < o2:
                            continue
                        s_rel = o1 - o2
                        blk_off = b.add(
                            b.mul(blks[p2], c_cs), ir.Constant(i64, s_rel * d_x * d_x)
                        )
                        for rr in range(d_x):
                            c_lim = rr + 1 if s_rel == 0 else d_x
                            rav = ra_vals[p1 * d_x + rr]
                            for cc in range(c_lim):
                                d_off = b.add(blk_off, ir.Constant(i64, rr * d_x + cc))
                                dst = b.gep(band_work, [d_off])
                                prod = b.fmul(rav, a_vals[p2 * d_x + cc])
                                b.store(b.fadd(b.load(dst), prod), dst)
                b.branch(nx_bb)
                b.position_at_end(nx_bb)
        row_base = b.add(row_base, b.mul(e_cnt, c_r))


def emit_banded_scaling(
    b: Any,
    mod: ir.Module,
    plan: QPBandedPlan,
    v_val: Any,
    n_v: Any,
    band_raw: Any,
    e_counts: Sequence[Any],
    a_ptrs: Sequence[Any],
    ws: dict[str, Any],
    ruiz_it: Any,
    c_sc_a: Any,
) -> None:
    dt, d_x = plan.dtype, plan.block_size
    ty, i32, i64 = dtype_to_llvm(dt), ir.IntType(32), ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    band_stride = (plan.half_bandwidth + 1) * d_x * d_x
    fabs_fn = mod.declare_intrinsic("llvm.fabs", [ty])
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = mod.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    fn = b.function
    sc_bb, sc_dn = fn.append_basic_block("sc_go"), fn.append_basic_block("sc_dn")
    b.cbranch(b.icmp_signed(">", ruiz_it, ir.Constant(i32, 0)), sc_bb, sc_dn)
    b.position_at_end(sc_bb)
    p_sum_a, q_inf_a = b.alloca(ty), b.alloca(ty)
    b.store(zf, p_sum_a)
    b.store(zf, q_inf_a)
    with emit_counted_loop(b, z0, v_val, 1, "sc_p") as kv:
        cb = b.mul(kv, ir.Constant(i64, band_stride))
        for r in range(d_x):
            d_off = b.add(cb, ir.Constant(i64, r * d_x + r))
            dv = b.call(fabs_fn, [b.load(b.gep(ws["band_base"], [d_off]))])
            b.store(b.fadd(b.load(p_sum_a), dv), p_sum_a)
    with emit_counted_loop(b, z0, n_v, 1, "sc_q") as jv:
        qv = b.call(fabs_fn, [b.load(b.gep(ws["q_base"], [jv]))])
        b.store(b.call(max_fn, [b.load(q_inf_a), qv]), q_inf_a)
    cnorm = b.call(max_fn, [b.fdiv(b.load(p_sum_a), b.sitofp(n_v, ty)), b.load(q_inf_a)])
    c_raw = b.select(
        b.fcmp_ordered("<=", cnorm, llvm_const(dt, 1e-4)), one_f, b.fdiv(one_f, cnorm)
    )
    c_cl = b.call(min_fn, [b.call(max_fn, [c_raw, llvm_const(dt, 1e-6)]), llvm_const(dt, 1e6)])
    b.store(c_cl, c_sc_a)
    emit_vec_scale(b, ws["band_base"], ws["band_base"], c_cl, band_raw, "sc_bb")
    emit_vec_scale(b, ws["q_base"], ws["q_base"], c_cl, n_v, "sc_qb")
    rb_sc: Any = z0
    for t, ec, a_p in zip(plan.local_terms, e_counts, a_ptrs):
        c_r = ir.Constant(i64, t.res_dim)
        c_rld = ir.Constant(i64, t.res_dim * t.local_dim)
        with emit_counted_loop(b, z0, ec, 1, f"scr_{t.term_index}") as ev:
            ae_b = b.mul(ev, c_rld)
            re_b = b.add(rb_sc, b.mul(ev, c_r))
            for r in range(t.res_dim):
                ri = b.add(re_b, ir.Constant(i64, r))
                ar_o = b.add(ae_b, ir.Constant(i64, r * t.local_dim))
                rmax: Any = zf
                for u in range(t.local_dim):
                    av = b.load(b.gep(a_p, [b.add(ar_o, ir.Constant(i64, u))]))
                    rmax = b.call(max_fn, [rmax, b.call(fabs_fn, [av])])
                inv_rm = b.fdiv(one_f, rmax)
                si_cl = b.call(
                    min_fn, [b.call(max_fn, [inv_rm, llvm_const(dt, 1e-4)]), llvm_const(dt, 1e4)]
                )
                si = b.select(b.fcmp_ordered("<=", rmax, llvm_const(dt, 1e-12)), one_f, si_cl)
                b.store(si, b.gep(ws["ey_sc"], [ri]))
                for u in range(t.local_dim):
                    ap = b.gep(a_p, [b.add(ar_o, ir.Constant(i64, u))])
                    b.store(b.fmul(b.load(ap), si), ap)
                for bp in (ws["l_loc"], ws["u_loc"]):
                    p0 = b.gep(bp, [ri])
                    v0 = b.load(p0)
                    fin = emit_is_finite(b, mod, v0, dt)
                    b.store(b.select(fin, b.fmul(v0, si), v0), p0)
        rb_sc = b.add(rb_sc, b.mul(ec, c_r))
    b.branch(sc_dn)
    b.position_at_end(sc_dn)


def build_banded_ws(
    plan: QPBandedPlan,
    v_c: Any,
    n_c: Any,
    m_c: Any,
    band_c: Any,
    a_counts: Sequence[Any],
) -> WorkspaceLayoutBuilder:
    dt = plan.dtype
    wb = WorkspaceLayoutBuilder(64)
    wb.add("c0", 1, dt)
    wb.add("q_base", n_c, dt)
    wb.add("band_base", band_c, dt)
    wb.add("band_work", band_c, dt)
    for t_i, cnt in enumerate(a_counts):
        wb.add(f"a_loc_{t_i}", cnt, dt)
    for nm, cnt in (
        ("b_loc", m_c), ("l_loc", m_c), ("u_loc", m_c), ("l_raw", m_c), ("u_raw", m_c),
        ("ey_sc", m_c), ("xs", n_c), ("xbar", n_c), ("zs", n_c), ("zbar", n_c),
        ("px", n_c), ("aty", n_c), ("rx", n_c), ("dx", n_c), ("pdx", n_c), ("dshift", n_c),
        ("wn1", n_c), ("wn2", n_c), ("ys", m_c), ("ybar", m_c), ("ax", m_c), ("dax", m_c),
        ("wm1", m_c),
    ):
        wb.add(nm, cnt, dt)
    if plan.has_dyn_lx:
        wb.add("lx", n_c, dt)
    if plan.has_dyn_ux:
        wb.add("ux", n_c, dt)
    u8 = np.dtype(np.uint8)
    for nm, cnt in (("p_act_in", m_c), ("is_eq_z", m_c), ("p_act_bx", n_c), ("blk_sgn", v_c)):
        wb.add(nm, cnt, u8)
    return wb


def qp_fused_banded_workspace_bytes(
    plan: QPBandedPlan,
    dim_values: dict[Any, int],
) -> int:
    v_n = int(dim_values[plan.vertex_dim])
    d_x = plan.block_size
    n = v_n * d_x
    stride = (plan.half_bandwidth + 1) * d_x * d_x
    e_counts = [
        1 if t.batch_dim is None else int(dim_values[t.batch_dim]) for t in plan.local_terms
    ]
    m_tot = sum(e * t.res_dim for e, t in zip(e_counts, plan.local_terms))
    a_counts = [max(e * t.res_dim * t.local_dim, 1) for e, t in zip(e_counts, plan.local_terms)]
    wb = build_banded_ws(
        plan, max(v_n, 1), max(n, 1), max(m_tot, 1), max(v_n * stride, 1), a_counts
    )
    tail_req = banded_block_ldl_workspace_bytes(v_n, d_x, plan.half_bandwidth, plan.dtype)
    for kir_i in (plan.base_eval_ir, *plan.local_eval_irs):
        _, ws_k = WorkspacePlan(kir_i.workspaces).resolve(dim_values)
        tail_req = max(tail_req, ws_k)
    if plan.bounds_eval_ir is not None:
        _, ws_b = WorkspacePlan(plan.bounds_eval_ir.workspaces).resolve(dim_values)
        tail_req = max(tail_req, ws_b)
    return wb.total_bytes(extra_tail_bytes=tail_req)


def emit_banded_eval_and_init(
    b: Any,
    mod: ir.Module,
    plan: QPBandedPlan,
    sym_vals: dict[Any, Any],
    v_val: Any,
    n_v: Any,
    m_tot: Any,
    band_raw: Any,
    e_counts: Sequence[Any],
    base_fn: ir.Function,
    loc_fns: Sequence[ir.Function],
    bnd_fn: ir.Function | None,
    theta_ptrs: Any,
    lx_const: Any,
    ux_const: Any,
    x_io: Any,
    y_io: Any,
    z_io: Any,
    ws: dict[str, Any],
    tail_ws: Any,
    tail_b: Any,
    ruiz_it: Any,
    c_sc_a: Any,
    rc_a: Any,
    obj_a: Any,
    fin_bb: ir.Block,
    err_b_bb: ir.Block,
) -> tuple[Any, Any, list[Any]]:
    dt = plan.dtype
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p = i8.as_pointer()
    z0 = ir.Constant(i64, 0)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    neg_inf_f = llvm_const(dt, float("-inf"))
    fn = b.function

    def _call_sub_ir(sub_fn: ir.Function, sub_ir: Any, outs: list[Any], tag: str) -> None:
        s_arr = b.alloca(i64, size=max(len(sub_ir.sym_dims), 1))
        for i, s in enumerate(sub_ir.sym_dims):
            b.store(sym_vals[s], b.gep(s_arr, [ir.Constant(i64, i)]))
        o_arr = b.alloca(i8p, size=max(len(outs), 1))
        for i, op in enumerate(outs):
            b.store(b.bitcast(op, i8p), b.gep(o_arr, [ir.Constant(i64, i)]))
        st = b.call(sub_fn, [s_arr, theta_ptrs, o_arr, tail_ws, tail_b])
        ok_b = fn.append_basic_block(f"ev_{tag}")
        b.cbranch(b.icmp_signed("==", st, ir.Constant(i32, 0)), ok_b, fin_bb)
        b.position_at_end(ok_b)

    _call_sub_ir(base_fn, plan.base_eval_ir, [ws["c0"], ws["q_base"], ws["band_base"]], "base")
    a_ptrs = [ws[f"a_loc_{i}"] for i in range(len(plan.local_terms))]
    row_off: Any = z0
    for i, (t, ec, lfn, lir) in enumerate(
        zip(plan.local_terms, e_counts, loc_fns, plan.local_eval_irs)
    ):
        outs_l: list[Any] = [a_ptrs[i], b.gep(ws["b_loc"], [row_off])]
        if t.l_id is not None:
            outs_l.append(b.gep(ws["l_raw"], [row_off]))
        if t.u_id is not None:
            outs_l.append(b.gep(ws["u_raw"], [row_off]))
        _call_sub_ir(lfn, lir, outs_l, f"loc{i}")
        m_t = b.mul(ec, ir.Constant(i64, t.res_dim))
        with emit_counted_loop(b, z0, m_t, 1, f"blu_{i}") as iv:
            ri = b.add(row_off, iv)
            bv = b.load(b.gep(ws["b_loc"], [ri]))
            lv = b.load(b.gep(ws["l_raw"], [ri])) if t.l_id is not None else neg_inf_f
            uv = b.load(b.gep(ws["u_raw"], [ri])) if t.u_id is not None else zf
            b.store(b.fsub(lv, bv), b.gep(ws["l_loc"], [ri]))
            b.store(b.fsub(uv, bv), b.gep(ws["u_loc"], [ri]))
        with emit_counted_loop(b, z0, ec, 1, f"bck_{i}") as ev:
            for blk in emit_term_block_indices(b, t, ev, v_val, theta_ptrs):
                bad = b.or_(b.icmp_signed("<", blk, z0), b.icmp_signed(">=", blk, v_val))
                ok_i = fn.append_basic_block(f"bck_{i}_ok")
                b.cbranch(bad, fin_bb, ok_i)
                b.position_at_end(ok_i)
        row_off = b.add(row_off, m_t)

    if bnd_fn is not None and plan.bounds_eval_ir is not None:
        b_outs = ([ws["lx"]] if plan.has_dyn_lx else []) + ([ws["ux"]] if plan.has_dyn_ux else [])
        _call_sub_ir(bnd_fn, plan.bounds_eval_ir, b_outs, "bnd")

    lx_p = ws["lx"] if plan.has_dyn_lx else lx_const
    ux_p = ws["ux"] if plan.has_dyn_ux else ux_const
    emit_validate_bounds_loop(
        b, mod, n_v, m_tot, ws["l_loc"], ws["u_loc"], lx_p, ux_p, dt, err_b_bb, "vb"
    )
    n0_bb, main_bb = fn.append_basic_block("n0"), fn.append_basic_block("main")
    b.cbranch(b.icmp_signed("<=", n_v, z0), n0_bb, main_bb)
    b.position_at_end(n0_bb)
    b.store(b.load(ws["c0"]), obj_a)
    b.store(ir.Constant(i32, 0), rc_a)
    with emit_counted_loop(b, z0, m_tot, 1, "n0_ck") as iv:
        bad0 = b.or_(
            b.fcmp_ordered(">", b.load(b.gep(ws["l_loc"], [iv])), zf),
            b.fcmp_ordered("<", b.load(b.gep(ws["u_loc"], [iv])), zf),
        )
        b.store(b.select(bad0, ir.Constant(i32, 2), b.load(rc_a)), rc_a)
    b.branch(fin_bb)

    b.position_at_end(main_bb)
    emit_vec_fill(b, ws["is_eq_z"], ir.Constant(i8, 0), m_tot, "z_eq")
    emit_vec_fill(b, ws["blk_sgn"], ir.Constant(i8, 1), v_val, "o_sg")
    emit_vec_fill(b, ws["ey_sc"], one_f, m_tot, "o_ey")
    emit_banded_scaling(b, mod, plan, v_val, n_v, band_raw, e_counts, a_ptrs, ws, ruiz_it, c_sc_a)

    c_sc = b.load(c_sc_a)
    with emit_counted_loop(b, z0, n_v, 1, "ws_xz") as jv:
        xv, zv = b.load(b.gep(x_io, [jv])), b.load(b.gep(z_io, [jv]))
        xs_v = b.select(emit_is_finite(b, mod, xv, dt), xv, zf)
        zs_v = b.select(emit_is_finite(b, mod, zv, dt), b.fmul(c_sc, zv), zf)
        for nm, val in (("xs", xs_v), ("xbar", xs_v), ("zs", zs_v), ("zbar", zs_v)):
            b.store(val, b.gep(ws[nm], [jv]))
    with emit_counted_loop(b, z0, m_tot, 1, "ws_y") as iv:
        yv, ei = b.load(b.gep(y_io, [iv])), b.load(b.gep(ws["ey_sc"], [iv]))
        ys_v = b.select(emit_is_finite(b, mod, yv, dt), b.fmul(c_sc, b.fdiv(yv, ei)), zf)
        b.store(ys_v, b.gep(ws["ys"], [iv]))
        b.store(ys_v, b.gep(ws["ybar"], [iv]))
    return lx_p, ux_p, a_ptrs


__all__ = [
    "emit_banded_spmv_fn",
    "emit_banded_active_kkt",
    "emit_banded_scaling",
    "build_banded_ws",
    "qp_fused_banded_workspace_bytes",
    "emit_banded_eval_and_init",
]
