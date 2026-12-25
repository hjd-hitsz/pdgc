from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import llvmlite.ir as ir

from ...passes._qp_plan_types import QPSparsePlan
from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_axpy, emit_vec_copy, emit_vec_dot
from ._solver_qp_fused_ops import emit_box_active_update, emit_local_ineqs_active_grad
from ._solver_qp_fused_sparse_kkt import emit_sparse_fused_kkt_assemble
from ._solver_qp_fused_sparse_setup import emit_sparse_saddle_active
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_sparse_fused_inner_loop(
    b: Any,
    mod: ir.Module,
    plan: QPSparsePlan,
    v_val: Any,
    n_v: Any,
    m_sad: Any,
    m_tot: Any,
    n_tot: Any,
    p_nnz: Any,
    a_nnz: Any,
    kkt_nnz: Any,
    p_ap: Any,
    p_ai: Any,
    a_ap: Any,
    a_ai: Any,
    kkt_ap: Any,
    kkt_ai: Any,
    kkt_et: Any,
    kkt_lnz: Any,
    kkt_lp: Any,
    kkt_perm: Any,
    kkt_sgn: Any,
    p_to_k: Any,
    a_to_k: Any,
    a_row: Any,
    e_loc: Sequence[Any],
    loc_a_ptrs: Sequence[Any],
    l_smap_i32: Sequence[Any],
    theta_ptrs: Any,
    lx_p: Any,
    ux_p: Any,
    act_bx_out: Any,
    ws: dict[str, Any],
    sym_spmv: ir.Function,
    spmv_t: ir.Function,
    sqd_fac: ir.Function,
    qd_sol: ir.Function,
    ls_fn: ir.Function,
    eval_ax: Callable[[Any, Any, str], None],
    sig_v: Any,
    rho_v: Any,
    del_v: Any,
    inv_rho: Any,
    in_tol: Any,
    max_in: Any,
    eps_reg: Any,
    fac_ok_a: Any,
    prev_par: Any,
    iit_a: Any,
    fin_bb: ir.Block,
) -> None:
    dt, d_x = plan.dtype, plan.block_size
    ty, i8, i32, i64 = dtype_to_llvm(dt), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    fabs_fn = mod.declare_intrinsic("llvm.fabs", [ty])
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    fn = b.function
    out_b = b.block

    ax_loc_p, ys_loc_p = b.gep(ws["ax"], [m_sad]), b.gep(ws["ys"], [m_sad])
    ybar_loc_p = b.gep(ws["ybar"], [m_sad])
    l_loc_p, u_loc_p = b.gep(ws["l_all"], [m_sad]), b.gep(ws["u_all"], [m_sad])
    act_loc_p = b.gep(ws["act_all"], [m_sad])

    in_c, in_b, in_ck, in_fc, in_sl, in_up, in_d = (
        fn.append_basic_block(s) for s in ("ic", "ib", "ik", "if", "is", "iu", "id")
    )
    b.branch(in_c)
    b.position_at_end(in_c)
    ii = b.phi(i64)
    ii.add_incoming(z0, out_b)
    b.cbranch(b.icmp_signed("<", ii, b.sext(max_in, i64)), in_b, in_d)

    b.position_at_end(in_b)
    emit_sparse_saddle_active(b, mod, m_sad, ws, rho_v, inv_rho, dt, "am_s")
    b.call(spmv_t, [m_sad, n_v, a_ap, a_ai, ws["a_ax"], ws["ys"], ws["aty"]])
    emit_local_ineqs_active_grad(
        b, plan.local_terms, e_loc, loc_a_ptrs, ax_loc_p, ybar_loc_p, l_loc_p, u_loc_p,
        ys_loc_p, act_loc_p, ws["aty"], rho_v, d_x, v_val, theta_ptrs, dt, "agl", zero_aty=False,
    )
    emit_box_active_update(
        b, n_v, ws["xs"], ws["zbar"], lx_p, ux_p, ws["zs"], act_bx_out, rho_v, dt, "bx"
    )
    serr_a, mry_a = b.alloca(ty), b.alloca(ty)
    b.store(zf, serr_a)
    b.store(zf, mry_a)
    with emit_counted_loop(b, z0, n_v, 1, "rx_l") as jv:
        pv = b.fadd(b.load(b.gep(ws["px"], [jv])), b.load(b.gep(ws["q_base"], [jv])))
        dx_b = b.fsub(b.load(b.gep(ws["xs"], [jv])), b.load(b.gep(ws["xbar"], [jv])))
        az = b.fadd(b.load(b.gep(ws["aty"], [jv])), b.load(b.gep(ws["zs"], [jv])))
        rv = b.fadd(b.fadd(pv, b.fmul(sig_v, dx_b)), az)
        b.store(rv, b.gep(ws["rx"], [jv]))
        b.store(b.call(max_fn, [b.load(serr_a), b.call(fabs_fn, [rv])]), serr_a)
    with emit_counted_loop(b, z0, m_sad, 1, "ry_l") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(ws["is_eq"], [iv])), ir.Constant(i8, 0))
        dy_b = b.fsub(b.load(b.gep(ws["ys"], [iv])), b.load(b.gep(ws["ybar"], [iv])))
        dv = b.fsub(
            b.fsub(b.load(b.gep(ws["ax"], [iv])), b.load(b.gep(ws["l_all"], [iv]))),
            b.fmul(del_v, dy_b),
        )
        rv = b.select(eq_f, dv, zf)
        b.store(rv, b.gep(ws["ry"], [iv]))
        av = b.call(fabs_fn, [rv])
        b.store(b.call(max_fn, [b.load(serr_a), av]), serr_a)
        b.store(b.call(max_fn, [b.load(mry_a), av]), mry_a)
    b.cbranch(b.fcmp_ordered("<=", b.load(serr_a), in_tol), in_d, in_ck)

    b.position_at_end(in_ck)
    nf_a = b.alloca(ir.IntType(1))
    same_p = b.and_(
        b.icmp_signed("!=", b.load(fac_ok_a), ir.Constant(i32, 0)),
        b.and_(
            b.fcmp_ordered("==", sig_v, b.load(b.gep(prev_par, [z0]))),
            b.and_(
                b.fcmp_ordered("==", rho_v, b.load(b.gep(prev_par, [z1]))),
                b.fcmp_ordered("==", del_v, b.load(b.gep(prev_par, [ir.Constant(i64, 2)]))),
            ),
        ),
    )
    b.store(b.not_(same_p), nf_a)
    with emit_counted_loop(b, z0, m_tot, 1, "cm_a") as iv:
        dm = b.icmp_signed(
            "!=", b.load(b.gep(ws["act_all"], [iv])), b.load(b.gep(ws["p_act_all"], [iv]))
        )
        b.store(b.or_(b.load(nf_a), dm), nf_a)
    with emit_counted_loop(b, z0, n_v, 1, "cn_a") as jv:
        dn = b.icmp_signed(
            "!=", b.load(b.gep(act_bx_out, [jv])), b.load(b.gep(ws["p_act_bx"], [jv]))
        )
        b.store(b.or_(b.load(nf_a), dn), nf_a)
    b.cbranch(b.load(nf_a), in_fc, in_sl)

    b.position_at_end(in_fc)
    emit_sparse_fused_kkt_assemble(
        b, plan, n_v, m_sad, p_nnz, a_nnz, kkt_nnz, ws["p_ax"], ws["a_ax"], p_to_k, a_to_k,
        a_row, kkt_perm, ws["act_all"], act_loc_p, act_bx_out, ws["is_eq"], e_loc, loc_a_ptrs,
        l_smap_i32, sig_v, del_v, rho_v, ws["kkt_ax"], ws["dshift"],
    )
    fst = b.call(sqd_fac, [
        n_tot, kkt_ap, kkt_ai, ws["kkt_ax"], ws["dshift"], kkt_sgn, eps_reg, kkt_et, kkt_lnz,
        kkt_lp, ws["li_ws"], ws["lx_out"], ws["d_ws"], ws["dinv_out"], ws["yw_ws"], ws["iw_ws"],
        ws["lnx_ws"], ws["bw_ws"],
    ])
    fok_b = fn.append_basic_block("fok")
    b.cbranch(b.icmp_signed("==", fst, ir.Constant(i32, 0)), fok_b, fin_bb)
    b.position_at_end(fok_b)
    emit_vec_copy(b, ws["act_all"], ws["p_act_all"], m_tot, "sai")
    emit_vec_copy(b, act_bx_out, ws["p_act_bx"], n_v, "sab")
    for idx_p, pv in ((0, sig_v), (1, rho_v), (2, del_v)):
        b.store(pv, b.gep(prev_par, [ir.Constant(i64, idx_p)]))
    b.store(ir.Constant(i32, 1), fac_ok_a)
    b.branch(in_sl)

    b.position_at_end(in_sl)
    with emit_counted_loop(b, z0, n_tot, 1, "prhs") as k:
        orig = b.load(b.gep(kkt_perm, [k]))
        pb, db, sb = (fn.append_basic_block(s) for s in ("sp_p", "sp_d", "sp_s"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pb, db)
        b.position_at_end(pb)
        b.store(b.fneg(b.load(b.gep(ws["rx"], [orig]))), b.gep(ws["rhsp"], [k]))
        b.branch(sb)
        b.position_at_end(db)
        b.store(b.fneg(b.load(b.gep(ws["ry"], [b.sub(orig, n_v)]))), b.gep(ws["rhsp"], [k]))
        b.branch(sb)
        b.position_at_end(sb)
    b.call(qd_sol, [n_tot, kkt_lp, ws["li_ws"], ws["lx_out"], ws["dinv_out"], ws["rhsp"]])
    b.store(b.add(b.load(iit_a), z1), iit_a)
    with emit_counted_loop(b, z0, n_tot, 1, "up_s") as k:
        orig, val = b.load(b.gep(kkt_perm, [k])), b.load(b.gep(ws["rhsp"], [k]))
        pb, db, sb = (fn.append_basic_block(s) for s in ("su_p", "su_d", "su_s"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pb, db)
        b.position_at_end(pb)
        b.store(val, b.gep(ws["dx"], [orig]))
        b.branch(sb)
        b.position_at_end(db)
        b.store(val, b.gep(ws["dnu"], [b.sub(orig, n_v)]))
        b.branch(sb)
        b.position_at_end(sb)
    b.call(sym_spmv, [n_v, p_ap, p_ai, ws["p_ax"], zf, ws["dx"], ws["pdx"]])
    eval_ax(ws["dx"], ws["dax"], "adx")
    c0_a, e0_a, e1_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    for sl in (c0_a, e0_a, e1_a):
        b.store(zf, sl)
    with emit_counted_loop(b, z0, n_v, 1, "lc0") as jv:
        dx_b = b.fsub(b.load(b.gep(ws["xs"], [jv])), b.load(b.gep(ws["xbar"], [jv])))
        gj = b.fadd(
            b.fadd(b.load(b.gep(ws["px"], [jv])), b.load(b.gep(ws["q_base"], [jv]))),
            b.fmul(sig_v, dx_b),
        )
        b.store(b.fadd(b.load(c0_a), b.fmul(b.load(b.gep(ws["dx"], [jv])), gj)), c0_a)
    c1_v = b.fadd(
        emit_vec_dot(b, ws["dx"], ws["pdx"], n_v, dt, "lpp"),
        b.fmul(sig_v, emit_vec_dot(b, ws["dx"], ws["dx"], n_v, dt, "lxx")),
    )
    has_ry = b.fcmp_ordered(">", b.load(mry_a), zf)
    with emit_counted_loop(b, z0, m_sad, 1, "leq") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(ws["is_eq"], [iv])), ir.Constant(i8, 0))
        nu_i = b.load(b.gep(ws["ys"], [iv]))
        dnu_i, ry_i = b.load(b.gep(ws["dnu"], [iv])), b.load(b.gep(ws["ry"], [iv]))
        d_i = b.fsub(b.fmul(del_v, dnu_i), ry_i)
        e0_a1 = b.fmul(d_i, b.fadd(b.fmul(del_v, nu_i), ry_i))
        e0_v = b.select(has_ry, e0_a1, b.fmul(del_v, b.fmul(nu_i, dnu_i)))
        e1_v = b.select(has_ry, b.fmul(d_i, d_i), b.fmul(del_v, b.fmul(dnu_i, dnu_i)))
        b.store(b.fadd(b.load(e0_a), b.select(eq_f, e0_v, zf)), e0_a)
        b.store(b.fadd(b.load(e1_a), b.select(eq_f, e1_v, zf)), e1_a)
    wp_v = b.select(has_ry, del_v, one_f)
    b0_v = b.fadd(b.fmul(wp_v, b.load(c0_a)), b.load(e0_a))
    a0_v = b.fadd(b.fmul(wp_v, c1_v), b.load(e1_a))
    ls_go = fn.append_basic_block("lsg")
    b.cbranch(b.and_(emit_is_finite(b, mod, a0_v, dt), b.fcmp_ordered(">", a0_v, zf)), ls_go, in_d)
    b.position_at_end(ls_go)
    alp = b.call(ls_fn, [
        n_v, m_tot, b0_v, a0_v, wp_v, rho_v, rho_v, ws["xs"], ws["dx"], ws["zbar"],
        lx_p, ux_p, ws["ax"], ws["dax"], ws["ybar"], ws["l_all"], ws["u_all"], ws["is_eq"],
    ])
    b.cbranch(b.and_(emit_is_finite(b, mod, alp, dt), b.fcmp_ordered(">", alp, zf)), in_up, in_d)

    b.position_at_end(in_up)
    emit_vec_axpy(b, ws["xs"], alp, ws["dx"], n_v, "ux")
    emit_vec_axpy(b, ws["px"], alp, ws["pdx"], n_v, "upx")
    emit_vec_axpy(b, ws["ax"], alp, ws["dax"], m_tot, "uax")
    with emit_counted_loop(b, z0, m_sad, 1, "ueq") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(ws["is_eq"], [iv])), ir.Constant(i8, 0))
        yp = b.gep(ws["ys"], [iv])
        y_n = b.fadd(b.load(yp), b.fmul(alp, b.load(b.gep(ws["dnu"], [iv]))))
        b.store(b.select(eq_f, y_n, b.load(yp)), yp)
    ii.add_incoming(b.add(ii, z1), b.block)
    b.branch(in_c)
    b.position_at_end(in_d)


__all__ = ["emit_sparse_fused_inner_loop"]
