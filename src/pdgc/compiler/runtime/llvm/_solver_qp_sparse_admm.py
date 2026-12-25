from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_copy, emit_vec_fill
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_admm_warmup_fn(
    module: ir.Module,
    dtype: np.dtype,
    kkt_asm_fn: ir.Function,
    sqd_fac_fn: ir.Function,
    qdldl_sol_fn: ir.Function,
    sym_spmv_fn: ir.Function,
    spmv_fn: ir.Function,
    spmv_t_fn: ir.Function,
    res_fn: ir.Function,
    fn_name: str = "__qp_admm_warmup",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64, i64, i64, i64, i64p, i64p, tp, tp, i64p, i64p, tp, tp, tp, tp, tp,
         i64p, i64p, i64p, i64p, i64p, i64p, i64p, i8p, i64p, i64p, i64p, i8p,
         tp, tp, tp, tp, tp, i32, i32, ty, ty, ty, ty,
         tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, i64p, i64p, i64p, i8p, i64p],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, p_ap, p_ai, p_ax, q_p, a_ap, a_ai, a_ax,
        l_p, u_p, lx_p, ux_p, kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_li, kkt_perm,
        kkt_sgn, p_to_k, a_to_k, a_row, is_eq, x_p, y_p, z_p, lx_c, dinv_c, fac_val, admm_max,
        eps_abs, eps_rel, sigma_a, rho_a,
        kkt_ax, dshift, rhsp, d_ws, yw_ws, dx_w, dnu_w, wn1, wm1, px_w, ax_w, aty_w,
        dx1_p, ey1_p, li_ws, iw_ws, lnx_ws, bw_ws, solves_out,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dtype == np.dtype(np.float32)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    z_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    alp_r, one_ma = llvm_const(dtype, 1.6), llvm_const(dtype, -0.6)
    eps_reg = llvm_const(dtype, 1e-7 if f32 else 1e-13)
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    rho_eq = b.call(
        min_fn,
        [b.fmul(rho_a, llvm_const(dtype, 100.0 if f32 else 1000.0)),
         llvm_const(dtype, 1e4 if f32 else 1e6)],
    )
    inv_ra, inv_req = b.fdiv(one_f, rho_a), b.fdiv(one_f, rho_eq)
    n_tot = b.add(n_v, m_v)
    emit_vec_fill(b, dx1_p, one_f, n_v, "ad_d1")
    emit_vec_fill(b, ey1_p, one_f, m_v, "ad_e1")
    b.store(z0, solves_out)

    li_a = b.alloca(i64p)
    b.store(kkt_li, li_a)
    fac_bb, run_bb, err_bb, conv_bb, hand_bb = (
        fn.append_basic_block(s) for s in ("ad_fc", "ad_rn", "ad_er", "ad_cv", "ad_hd")
    )
    b.cbranch(b.icmp_signed("==", fac_val, ir.Constant(i32, 0)), fac_bb, run_bb)

    b.position_at_end(fac_bb)
    b.call(kkt_asm_fn, [
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, p_ax, a_ax, p_to_k, a_to_k, a_row, kkt_perm,
        is_eq, is_eq, is_eq, sigma_a, inv_req, rho_a, rho_a, ir.Constant(i32, 1), kkt_ax, dshift,
    ])
    fst = b.call(sqd_fac_fn, [
        n_tot, kkt_ap, kkt_ai, kkt_ax, dshift, kkt_sgn, eps_reg, kkt_et, kkt_lnz, kkt_lp,
        li_ws, lx_c, d_ws, dinv_c, yw_ws, iw_ws, lnx_ws, bw_ws,
    ])
    b.store(li_ws, li_a)
    b.cbranch(b.icmp_signed("==", fst, ir.Constant(i32, 0)), run_bb, err_bb)

    b.position_at_end(run_bb)
    emit_vec_copy(b, x_p, wn1, n_v, "ad_v0")
    with emit_counted_loop(b, 0, n_v, 1, "ad_vc") as jv:
        vp = b.gep(wn1, [jv])
        lo, hi = b.load(b.gep(lx_p, [jv])), b.load(b.gep(ux_p, [jv]))
        b.store(b.call(min_fn, [b.call(max_fn, [b.load(vp), lo]), hi]), vp)
    b.call(spmv_fn, [m_v, n_v, a_ap, a_ai, a_ax, x_p, wm1])
    with emit_counted_loop(b, 0, m_v, 1, "ad_sc") as iv:
        sp = b.gep(wm1, [iv])
        lo, hi = b.load(b.gep(l_p, [iv])), b.load(b.gep(u_p, [iv]))
        b.store(b.call(min_fn, [b.call(max_fn, [b.load(sp), lo]), hi]), sp)
    res_buf = b.alloca(ty, size=5)
    loose_t = b.call(max_fn, [llvm_const(dtype, 1e-2), b.fmul(llvm_const(dtype, 100.0), eps_abs)])
    li_use, max64 = b.load(li_a), b.sext(admm_max, i64)
    lc, lb, lchk, l_rst, lnext = (
        fn.append_basic_block(s) for s in ("ad_lc", "ad_lb", "ad_ck", "ad_rs", "ad_nx")
    )
    pre_lc = b.block
    b.branch(lc)
    b.position_at_end(lc)
    it = b.phi(i64)
    it.add_incoming(z0, pre_lc)
    b.cbranch(b.icmp_signed("<", it, max64), lb, hand_bb)

    b.position_at_end(lb)
    with emit_counted_loop(b, 0, n_tot, 1, "ad_rhs") as k:
        orig = b.load(b.gep(kkt_perm, [k]))
        pr_b, du_b, st_b = (fn.append_basic_block(s) for s in ("ar_p", "ar_d", "ar_s"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pr_b, du_b)
        b.position_at_end(pr_b)
        t1 = b.fmul(sigma_a, b.load(b.gep(x_p, [orig])))
        t2 = b.fmul(rho_a, b.load(b.gep(wn1, [orig])))
        t3 = b.fadd(b.load(b.gep(q_p, [orig])), b.load(b.gep(z_p, [orig])))
        b.store(b.fsub(b.fadd(t1, t2), t3), b.gep(rhsp, [k]))
        b.branch(st_b)
        b.position_at_end(du_b)
        row = b.sub(orig, n_v)
        eq_on = b.icmp_signed("!=", b.load(b.gep(is_eq, [row])), ir.Constant(i8, 0))
        irho = b.select(eq_on, inv_req, inv_ra)
        rv_d = b.fsub(b.load(b.gep(wm1, [row])), b.fmul(irho, b.load(b.gep(y_p, [row]))))
        b.store(rv_d, b.gep(rhsp, [k]))
        b.branch(st_b)
        b.position_at_end(st_b)
    b.call(qdldl_sol_fn, [n_tot, kkt_lp, li_use, lx_c, dinv_c, rhsp])
    b.store(b.add(b.load(solves_out), z1), solves_out)
    with emit_counted_loop(b, 0, n_tot, 1, "ad_unp") as k:
        orig, val = b.load(b.gep(kkt_perm, [k])), b.load(b.gep(rhsp, [k]))
        pr_b, du_b, st_b = (fn.append_basic_block(s) for s in ("au_p", "au_d", "au_s"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pr_b, du_b)
        b.position_at_end(pr_b)
        b.store(val, b.gep(dx_w, [orig]))
        b.branch(st_b)
        b.position_at_end(du_b)
        b.store(val, b.gep(dnu_w, [b.sub(orig, n_v)]))
        b.branch(st_b)
        b.position_at_end(st_b)
    with emit_counted_loop(b, 0, n_v, 1, "ad_ux") as jv:
        xt, vo, zo = b.load(b.gep(dx_w, [jv])), b.load(b.gep(wn1, [jv])), b.load(b.gep(z_p, [jv]))
        xhat = b.fadd(b.fmul(alp_r, xt), b.fmul(one_ma, vo))
        vraw = b.fadd(xhat, b.fmul(inv_ra, zo))
        lo, hi = b.load(b.gep(lx_p, [jv])), b.load(b.gep(ux_p, [jv]))
        vn = b.call(min_fn, [b.call(max_fn, [vraw, lo]), hi])
        b.store(b.fadd(zo, b.fmul(rho_a, b.fsub(xhat, vn))), b.gep(z_p, [jv]))
        b.store(vn, b.gep(wn1, [jv]))
        xp = b.gep(x_p, [jv])
        b.store(b.fadd(b.fmul(alp_r, xt), b.fmul(one_ma, b.load(xp))), xp)
    with emit_counted_loop(b, 0, m_v, 1, "ad_us") as iv:
        eq_on = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        ri_v, iri_v = b.select(eq_on, rho_eq, rho_a), b.select(eq_on, inv_req, inv_ra)
        so, yo = b.load(b.gep(wm1, [iv])), b.load(b.gep(y_p, [iv]))
        st = b.fadd(so, b.fmul(iri_v, b.fsub(b.load(b.gep(dnu_w, [iv])), yo)))
        shat = b.fadd(b.fmul(alp_r, st), b.fmul(one_ma, so))
        sraw = b.fadd(shat, b.fmul(iri_v, yo))
        lo, hi = b.load(b.gep(l_p, [iv])), b.load(b.gep(u_p, [iv]))
        sn = b.call(min_fn, [b.call(max_fn, [sraw, lo]), hi])
        b.store(b.fadd(yo, b.fmul(ri_v, b.fsub(shat, sn))), b.gep(y_p, [iv]))
        b.store(sn, b.gep(wm1, [iv]))

    it1 = b.add(it, z1)
    do_chk = b.or_(
        b.icmp_signed("==", b.srem(it1, ir.Constant(i64, 10)), z0),
        b.icmp_signed("==", it1, max64),
    )
    b.cbranch(do_chk, lchk, lnext)
    b.position_at_end(lchk)
    b.call(sym_spmv_fn, [n_v, p_ap, p_ai, p_ax, z_f, x_p, px_w])
    b.call(spmv_fn, [m_v, n_v, a_ap, a_ai, a_ax, x_p, ax_w])
    b.call(spmv_t_fn, [m_v, n_v, a_ap, a_ai, a_ax, y_p, aty_w])
    b.call(res_fn, [
        n_v, m_v, x_p, y_p, z_p, px_w, ax_w, aty_w, q_p, l_p, u_p, lx_p, ux_p,
        dx1_p, ey1_p, one_f, res_buf,
    ])
    pr_v, cp_v = b.load(b.gep(res_buf, [z0])), b.load(b.gep(res_buf, [z1]))
    dr_v = b.load(b.gep(res_buf, [ir.Constant(i64, 2)]))
    ps_v = b.load(b.gep(res_buf, [ir.Constant(i64, 3)]))
    ds_v = b.load(b.gep(res_buf, [ir.Constant(i64, 4)]))
    fin_ok = b.and_(emit_is_finite(b, module, pr_v, dtype), emit_is_finite(b, module, dr_v, dtype))
    l_ck1, l_ck2 = fn.append_basic_block("ad_k1"), fn.append_basic_block("ad_k2")
    b.cbranch(fin_ok, l_ck1, l_rst)
    b.position_at_end(l_rst)
    emit_vec_fill(b, x_p, z_f, n_v, "ad_zx")
    emit_vec_fill(b, y_p, z_f, m_v, "ad_zy")
    emit_vec_fill(b, z_p, z_f, n_v, "ad_zz")
    b.branch(hand_bb)
    b.position_at_end(l_ck1)
    pc_v = b.call(max_fn, [pr_v, cp_v])
    ptol, dtol = b.fadd(eps_abs, b.fmul(eps_rel, ps_v)), b.fadd(eps_abs, b.fmul(eps_rel, ds_v))
    ex_ok = b.and_(b.fcmp_ordered("<=", pc_v, ptol), b.fcmp_ordered("<=", dr_v, dtol))
    b.cbranch(ex_ok, conv_bb, l_ck2)
    b.position_at_end(l_ck2)
    lp_t = b.fmul(loose_t, b.call(max_fn, [one_f, ps_v]))
    ld_t = b.fmul(loose_t, b.call(max_fn, [one_f, ds_v]))
    loose_ok = b.and_(
        b.icmp_signed(">=", it1, ir.Constant(i64, 20)),
        b.and_(b.fcmp_ordered("<=", pc_v, lp_t), b.fcmp_ordered("<=", dr_v, ld_t)),
    )
    b.cbranch(loose_ok, hand_bb, lnext)
    b.position_at_end(lnext)
    it.add_incoming(it1, lnext)
    b.branch(lc)
    for bb, code in ((conv_bb, 1), (hand_bb, 0), (err_bb, 4)):
        b.position_at_end(bb)
        b.ret(ir.Constant(i32, code))
    return fn


__all__ = ["emit_qp_admm_warmup_fn"]
