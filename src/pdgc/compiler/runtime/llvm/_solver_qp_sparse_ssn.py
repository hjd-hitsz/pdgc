from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_axpy, emit_vec_copy, emit_vec_dot
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_ssn_inner_fn(
    module: ir.Module,
    dtype: np.dtype,
    kkt_asm_fn: ir.Function,
    sqd_fac_fn: ir.Function,
    qdldl_sol_fn: ir.Function,
    sym_spmv_fn: ir.Function,
    spmv_fn: ir.Function,
    spmv_t_fn: ir.Function,
    ls_fn: ir.Function,
    fn_name: str = "__qp_ssn_inner",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64, i64, i64, i64, i64p, i64p, tp, tp, i64p, i64p, tp, tp, tp, tp, tp,
         i64p, i64p, i64p, i64p, i64p, i64p, i8p, i64p, i64p, i64p, i8p,
         tp, tp, tp, tp, tp, tp, tp, tp, tp, i8p, i8p, tp, tp,
         tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, i64p, i64p, i64p, i8p,
         i8p, i8p, tp, i32.as_pointer(), i64p, ty, ty, ty, ty, i32],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, p_ap, p_ai, ps_ax, qs, a_ap, a_ai, as_ax,
        ls, us, lxs, uxs, kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_perm, kkt_sgn,
        p_to_k, a_to_k, a_row, is_eq,
        xs, ys, zs, xbar, ybar, zbar, px_s, ax_s, aty_s, act_in, act_bx, lx_out, dinv_out,
        rx, ry, dx, dnu, pdx, dax, kkt_ax, dshift, rhsp, d_ws, yw_ws, li_ws, iw_ws, lnx_ws, bw_ws,
        p_act_in, p_act_bx, prev_par, fac_ok_p, iit_p, sig_v, rho_v, del_v, in_tol, max_in,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dtype == np.dtype(np.float32)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    z_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    inv_rho = b.fdiv(one_f, rho_v)
    eps_reg = llvm_const(dtype, 1e-7 if f32 else 1e-13)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    n_tot, max_in64 = b.add(n_v, m_v), b.sext(max_in, i64)

    in_c, in_b, chg_chk, in_fac, f_ok, f_er, in_sol, in_ls, in_upd, in_d = (
        fn.append_basic_block(s)
        for s in ("sc", "sb", "sg", "sf", "sfo", "sfe", "ss", "sl", "su", "sd")
    )
    pre = b.block
    b.branch(in_c)
    b.position_at_end(in_c)
    in_i = b.phi(i64)
    in_i.add_incoming(z0, pre)
    b.cbranch(b.icmp_signed("<", in_i, max_in64), in_b, in_d)

    b.position_at_end(in_b)
    with emit_counted_loop(b, 0, m_v, 1, "am_m") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        wi = b.fadd(b.load(b.gep(ax_s, [iv])), b.fmul(inv_rho, b.load(b.gep(ybar, [iv]))))
        lv, uv = b.load(b.gep(ls, [iv])), b.load(b.gep(us, [iv]))
        act = b.or_(b.fcmp_ordered("<", wi, lv), b.fcmp_ordered(">", wi, uv))
        pi = b.call(min_fn, [b.call(max_fn, [wi, lv]), uv])
        yn = b.select(act, b.fmul(rho_v, b.fsub(wi, pi)), z_f)
        yp = b.gep(ys, [iv])
        b.store(b.select(eq_f, b.load(yp), yn), yp)
        a_i8 = b.select(b.or_(eq_f, act), ir.Constant(i8, 1), ir.Constant(i8, 0))
        b.store(a_i8, b.gep(act_in, [iv]))
    with emit_counted_loop(b, 0, n_v, 1, "am_n") as jv:
        wj = b.fadd(b.load(b.gep(xs, [jv])), b.fmul(inv_rho, b.load(b.gep(zbar, [jv]))))
        lv, uv = b.load(b.gep(lxs, [jv])), b.load(b.gep(uxs, [jv]))
        act = b.or_(b.fcmp_ordered("<", wj, lv), b.fcmp_ordered(">", wj, uv))
        pj = b.call(min_fn, [b.call(max_fn, [wj, lv]), uv])
        b.store(b.select(act, ir.Constant(i8, 1), ir.Constant(i8, 0)), b.gep(act_bx, [jv]))
        b.store(b.select(act, b.fmul(rho_v, b.fsub(wj, pj)), z_f), b.gep(zs, [jv]))
    b.call(spmv_t_fn, [m_v, n_v, a_ap, a_ai, as_ax, ys, aty_s])
    serr_a, mry_a = b.alloca(ty), b.alloca(ty)
    b.store(z_f, serr_a)
    b.store(z_f, mry_a)
    with emit_counted_loop(b, 0, n_v, 1, "rx_l") as jv:
        px_v = b.fadd(b.load(b.gep(px_s, [jv])), b.load(b.gep(qs, [jv])))
        prx = b.fmul(sig_v, b.fsub(b.load(b.gep(xs, [jv])), b.load(b.gep(xbar, [jv]))))
        rv = b.fadd(b.fadd(px_v, prx), b.fadd(b.load(b.gep(aty_s, [jv])), b.load(b.gep(zs, [jv]))))
        b.store(rv, b.gep(rx, [jv]))
        b.store(b.call(max_fn, [b.load(serr_a), b.call(fabs_fn, [rv])]), serr_a)
    with emit_counted_loop(b, 0, m_v, 1, "ry_l") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        dv = b.fsub(
            b.fsub(b.load(b.gep(ax_s, [iv])), b.load(b.gep(ls, [iv]))),
            b.fmul(del_v, b.fsub(b.load(b.gep(ys, [iv])), b.load(b.gep(ybar, [iv])))),
        )
        rv = b.select(eq_f, dv, z_f)
        b.store(rv, b.gep(ry, [iv]))
        av = b.call(fabs_fn, [rv])
        b.store(b.call(max_fn, [b.load(serr_a), av]), serr_a)
        b.store(b.call(max_fn, [b.load(mry_a), av]), mry_a)
    b.cbranch(b.fcmp_ordered("<=", b.load(serr_a), in_tol), in_d, chg_chk)

    b.position_at_end(chg_chk)
    nf_a = b.alloca(ir.IntType(1))
    ps0 = b.fcmp_ordered("==", sig_v, b.load(b.gep(prev_par, [z0])))
    ps1 = b.fcmp_ordered("==", rho_v, b.load(b.gep(prev_par, [z1])))
    ps2 = b.fcmp_ordered("==", del_v, b.load(b.gep(prev_par, [ir.Constant(i64, 2)])))
    f_ok_v = b.icmp_signed("!=", b.load(fac_ok_p), ir.Constant(i32, 0))
    same_p = b.and_(f_ok_v, b.and_(ps0, b.and_(ps1, ps2)))
    b.store(b.not_(same_p), nf_a)
    with emit_counted_loop(b, 0, m_v, 1, "cm_a") as iv:
        dm = b.icmp_signed("!=", b.load(b.gep(act_in, [iv])), b.load(b.gep(p_act_in, [iv])))
        b.store(b.or_(b.load(nf_a), dm), nf_a)
    with emit_counted_loop(b, 0, n_v, 1, "cn_a") as jv:
        dn = b.icmp_signed("!=", b.load(b.gep(act_bx, [jv])), b.load(b.gep(p_act_bx, [jv])))
        b.store(b.or_(b.load(nf_a), dn), nf_a)
    b.cbranch(b.load(nf_a), in_fac, in_sol)

    b.position_at_end(in_fac)
    b.call(kkt_asm_fn, [
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, ps_ax, as_ax, p_to_k, a_to_k, a_row, kkt_perm,
        act_in, act_bx, is_eq, sig_v, del_v, rho_v, rho_v, ir.Constant(i32, 0), kkt_ax, dshift,
    ])
    fst = b.call(sqd_fac_fn, [
        n_tot, kkt_ap, kkt_ai, kkt_ax, dshift, kkt_sgn, eps_reg, kkt_et, kkt_lnz, kkt_lp,
        li_ws, lx_out, d_ws, dinv_out, yw_ws, iw_ws, lnx_ws, bw_ws,
    ])
    b.cbranch(b.icmp_signed("==", fst, ir.Constant(i32, 0)), f_ok, f_er)
    b.position_at_end(f_er)
    b.ret(ir.Constant(i32, 4))
    b.position_at_end(f_ok)
    emit_vec_copy(b, act_in, p_act_in, m_v, "sv_ai")
    emit_vec_copy(b, act_bx, p_act_bx, n_v, "sv_ab")
    for idx_p, pv in ((0, sig_v), (1, rho_v), (2, del_v)):
        b.store(pv, b.gep(prev_par, [ir.Constant(i64, idx_p)]))
    b.store(ir.Constant(i32, 1), fac_ok_p)
    b.branch(in_sol)

    b.position_at_end(in_sol)
    with emit_counted_loop(b, 0, n_tot, 1, "sp_rhs") as k:
        orig = b.load(b.gep(kkt_perm, [k]))
        pr_b, du_b, st_b = (fn.append_basic_block(s) for s in ("sr_p", "sr_d", "sr_s"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pr_b, du_b)
        b.position_at_end(pr_b)
        b.store(b.fneg(b.load(b.gep(rx, [orig]))), b.gep(rhsp, [k]))
        b.branch(st_b)
        b.position_at_end(du_b)
        b.store(b.fneg(b.load(b.gep(ry, [b.sub(orig, n_v)]))), b.gep(rhsp, [k]))
        b.branch(st_b)
        b.position_at_end(st_b)
    b.call(qdldl_sol_fn, [n_tot, kkt_lp, li_ws, lx_out, dinv_out, rhsp])
    b.store(b.add(b.load(iit_p), z1), iit_p)
    with emit_counted_loop(b, 0, n_tot, 1, "sp_unp") as k:
        orig, val = b.load(b.gep(kkt_perm, [k])), b.load(b.gep(rhsp, [k]))
        pr_b, du_b, st_b = (fn.append_basic_block(s) for s in ("su_p", "su_d", "su_s"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pr_b, du_b)
        b.position_at_end(pr_b)
        b.store(val, b.gep(dx, [orig]))
        b.branch(st_b)
        b.position_at_end(du_b)
        b.store(val, b.gep(dnu, [b.sub(orig, n_v)]))
        b.branch(st_b)
        b.position_at_end(st_b)
    b.call(sym_spmv_fn, [n_v, p_ap, p_ai, ps_ax, z_f, dx, pdx])
    b.call(spmv_fn, [m_v, n_v, a_ap, a_ai, as_ax, dx, dax])
    c0_a, e0_a, e1_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    for slot in (c0_a, e0_a, e1_a):
        b.store(z_f, slot)
    with emit_counted_loop(b, 0, n_v, 1, "ls_c0") as jv:
        gj = b.fadd(
            b.fadd(b.load(b.gep(px_s, [jv])), b.load(b.gep(qs, [jv]))),
            b.fmul(sig_v, b.fsub(b.load(b.gep(xs, [jv])), b.load(b.gep(xbar, [jv])))),
        )
        b.store(b.fadd(b.load(c0_a), b.fmul(b.load(b.gep(dx, [jv])), gj)), c0_a)
    c1_v = b.fadd(
        emit_vec_dot(b, dx, pdx, n_v, dtype, "lsc1"),
        b.fmul(sig_v, emit_vec_dot(b, dx, dx, n_v, dtype, "lsdx2")),
    )
    has_ry = b.fcmp_ordered(">", b.load(mry_a), z_f)
    with emit_counted_loop(b, 0, m_v, 1, "ls_eq") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        nu_i, dnu_i, ry_i = (
            b.load(b.gep(ys, [iv])), b.load(b.gep(dnu, [iv])), b.load(b.gep(ry, [iv]))
        )
        d_i = b.fsub(b.fmul(del_v, dnu_i), ry_i)
        e0_1 = b.fmul(del_v, b.fmul(nu_i, dnu_i))
        e0_2 = b.fmul(d_i, b.fadd(b.fmul(del_v, nu_i), ry_i))
        e0_v = b.select(has_ry, e0_2, e0_1)
        e1_v = b.select(has_ry, b.fmul(d_i, d_i), b.fmul(del_v, b.fmul(dnu_i, dnu_i)))
        b.store(b.fadd(b.load(e0_a), b.select(eq_f, e0_v, z_f)), e0_a)
        b.store(b.fadd(b.load(e1_a), b.select(eq_f, e1_v, z_f)), e1_a)
    wp_v = b.select(has_ry, del_v, one_f)
    b0_v = b.fadd(b.fmul(wp_v, b.load(c0_a)), b.load(e0_a))
    a0_v = b.fadd(b.fmul(wp_v, c1_v), b.load(e1_a))
    b.cbranch(
        b.and_(emit_is_finite(b, module, a0_v, dtype), b.fcmp_ordered(">", a0_v, z_f)), in_ls, in_d
    )

    b.position_at_end(in_ls)
    alp = b.call(ls_fn, [
        n_v, m_v, b0_v, a0_v, wp_v, rho_v, rho_v, xs, dx, zbar, lxs, uxs,
        ax_s, dax, ybar, ls, us, is_eq,
    ])
    b.cbranch(
        b.and_(emit_is_finite(b, module, alp, dtype), b.fcmp_ordered(">", alp, z_f)), in_upd, in_d
    )

    b.position_at_end(in_upd)
    emit_vec_axpy(b, xs, alp, dx, n_v, "ux")
    emit_vec_axpy(b, px_s, alp, pdx, n_v, "upx")
    emit_vec_axpy(b, ax_s, alp, dax, m_v, "uax")
    with emit_counted_loop(b, 0, m_v, 1, "ueq") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        yp = b.gep(ys, [iv])
        yn = b.fadd(b.load(yp), b.fmul(alp, b.load(b.gep(dnu, [iv]))))
        b.store(b.select(eq_f, yn, b.load(yp)), yp)
    in_i.add_incoming(b.add(in_i, z1), b.block)
    b.branch(in_c)

    b.position_at_end(in_d)
    b.call(sym_spmv_fn, [n_v, p_ap, p_ai, ps_ax, z_f, xs, px_s])
    b.call(spmv_fn, [m_v, n_v, a_ap, a_ai, as_ax, xs, ax_s])
    with emit_counted_loop(b, 0, m_v, 1, "sd_m") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        wi = b.fadd(b.load(b.gep(ax_s, [iv])), b.fmul(inv_rho, b.load(b.gep(ybar, [iv]))))
        lv, uv = b.load(b.gep(ls, [iv])), b.load(b.gep(us, [iv]))
        act = b.or_(b.fcmp_ordered("<", wi, lv), b.fcmp_ordered(">", wi, uv))
        pi = b.call(min_fn, [b.call(max_fn, [wi, lv]), uv])
        yp = b.gep(ys, [iv])
        b.store(b.select(eq_f, b.load(yp), b.select(act, b.fmul(rho_v, b.fsub(wi, pi)), z_f)), yp)
        a_i8 = b.select(b.or_(eq_f, act), ir.Constant(i8, 1), ir.Constant(i8, 0))
        b.store(a_i8, b.gep(act_in, [iv]))
    with emit_counted_loop(b, 0, n_v, 1, "sd_n") as jv:
        wj = b.fadd(b.load(b.gep(xs, [jv])), b.fmul(inv_rho, b.load(b.gep(zbar, [jv]))))
        lv, uv = b.load(b.gep(lxs, [jv])), b.load(b.gep(uxs, [jv]))
        act = b.or_(b.fcmp_ordered("<", wj, lv), b.fcmp_ordered(">", wj, uv))
        pj = b.call(min_fn, [b.call(max_fn, [wj, lv]), uv])
        b.store(b.select(act, b.fmul(rho_v, b.fsub(wj, pj)), z_f), b.gep(zs, [jv]))
        b.store(b.select(act, ir.Constant(i8, 1), ir.Constant(i8, 0)), b.gep(act_bx, [jv]))
    b.call(spmv_t_fn, [m_v, n_v, a_ap, a_ai, as_ax, ys, aty_s])
    b.ret(ir.Constant(i32, 0))
    return fn


__all__ = ["emit_qp_ssn_inner_fn"]
