from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import (
    emit_is_finite,
    emit_vec_axpy,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_fill,
    emit_vec_scale,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_kkt_assemble_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_kkt_assemble",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(64)
    tp, i8p, i64p = ty.as_pointer(), i8.as_pointer(), i64.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(
            ir.VoidType(),
            [i64, i64, i64, tp, tp, ty, ty, ty, i8p, i8p, i64p, tp, tp, tp, tp],
        ),
        name=fn_name,
    )
    fn.linkage = "internal"
    (
        n_v, m_v, meq_v, p_s, a_s, sig, rho, dlt, act_in, act_box, eq_idx, rp_p, rd_p, k_p, rhs_p
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0 = ir.Constant(i64, 0)
    zf, neg1 = llvm_const(dtype, 0.0), llvm_const(dtype, -1.0)
    tot_n = b.add(n_v, meq_v)

    with emit_counted_loop(b, z0, n_v, 1, "ka_p") as rv:
        kr = b.gep(k_p, [b.mul(rv, tot_n)])
        emit_vec_copy(b, b.gep(p_s, [b.mul(rv, n_v)]), kr, n_v, "ka_cp")
        is_ab = b.icmp_signed("!=", b.load(b.gep(act_box, [rv])), ir.Constant(i8, 0))
        dp = b.gep(kr, [rv])
        b.store(b.fadd(b.load(dp), b.fadd(sig, b.select(is_ab, rho, zf))), dp)

    with emit_counted_loop(b, z0, m_v, 1, "ka_in") as iv:
        av = b.load(b.gep(act_in, [iv]))
        is_act_in = b.or_(
            b.icmp_signed("==", av, ir.Constant(i8, 1)),
            b.icmp_signed("==", av, ir.Constant(i8, -1)),
        )
        do_bb, nx_bb = fn.append_basic_block("ka_do"), fn.append_basic_block("ka_nx")
        b.cbranch(is_act_in, do_bb, nx_bb)
        b.position_at_end(do_bb)
        ai_p = b.gep(a_s, [b.mul(iv, n_v)])
        with emit_counted_loop(b, z0, n_v, 1, "ka_r1") as rv:
            sc = b.fmul(rho, b.load(b.gep(ai_p, [rv])))
            emit_vec_axpy(b, b.gep(k_p, [b.mul(rv, tot_n)]), sc, ai_p, n_v, "ka_ax")
        b.branch(nx_bb)
        b.position_at_end(nx_bb)

    neg_dlt = b.fneg(dlt)
    with emit_counted_loop(b, z0, meq_v, 1, "ka_eq") as kv:
        row_i = b.load(b.gep(eq_idx, [kv]))
        nk = b.add(n_v, kv)
        ai_p = b.gep(a_s, [b.mul(row_i, n_v)])
        nk_row = b.gep(k_p, [b.mul(nk, tot_n)])
        with emit_counted_loop(b, z0, n_v, 1, "ka_ec") as jv:
            val = b.load(b.gep(ai_p, [jv]))
            b.store(val, b.gep(nk_row, [jv]))
            b.store(val, b.gep(k_p, [b.add(b.mul(jv, tot_n), nk)]))
        emit_vec_fill(b, b.gep(nk_row, [n_v]), zf, meq_v, "ka_ez")
        b.store(neg_dlt, b.gep(nk_row, [nk]))

    emit_vec_scale(b, rhs_p, rp_p, neg1, n_v, "ka_rp")
    emit_vec_scale(b, b.gep(rhs_p, [n_v]), rd_p, neg1, meq_v, "ka_rd")
    b.ret_void()
    return fn


def emit_qp_residuals_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_residuals",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(64)
    tp, i8p = ty.as_pointer(), i8.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(
            ir.VoidType(),
            [i64, i64, *([tp] * 12), i8p, tp, tp, ty, ty, ty, tp],
        ),
        name=fn_name,
    )
    fn.linkage = "internal"
    (
        n_v, m_v, q_s, a_s, l_o, u_o, lx_o, ux_o, x_c, y_v, z_v, px_p, ax_p, work_n,
        is_eq, dx_sc, dy_sc, c_sc, eps_a, eps_r, out_p,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0 = ir.Constant(i64, 0)
    zf, half_f, one_f = (llvm_const(dtype, v) for v in (0.0, 0.5, 1.0))
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    inv_c = b.fdiv(one_f, c_sc)

    xpx = emit_vec_dot(b, x_c, px_p, n_v, dtype, "rs_xp")
    qx = emit_vec_dot(b, q_s, x_c, n_v, dtype, "rs_qx")
    obj = b.fmul(inv_c, b.fadd(b.fmul(half_f, xpx), qx))

    pr_a, eq_a, dr_a, cp_a, pn_a, dn_a = (b.alloca(ty) for _ in range(6))
    for sl in (pr_a, eq_a, dr_a, cp_a, pn_a, dn_a):
        b.store(zf, sl)

    with emit_counted_loop(b, z0, m_v, 1, "rs_m") as iv:
        dyi = b.load(b.gep(dy_sc, [iv]))
        ax_u = b.fdiv(b.load(b.gep(ax_p, [iv])), dyi)
        y_u = b.fmul(inv_c, b.fmul(dyi, b.load(b.gep(y_v, [iv]))))
        li, ui = b.load(b.gep(l_o, [iv])), b.load(b.gep(u_o, [iv]))
        prj = b.select(
            b.fcmp_ordered("<", ax_u, li), li, b.select(b.fcmp_ordered(">", ax_u, ui), ui, ax_u)
        )
        vl = b.call(fabs_fn, [b.fsub(ax_u, prj)])
        b.store(b.call(max_fn, [b.load(pr_a), vl]), pr_a)
        ap_m = b.call(max_fn, [b.call(fabs_fn, [ax_u]), b.call(fabs_fn, [prj])])
        b.store(b.call(max_fn, [b.load(pn_a), ap_m]), pn_a)
        ieq = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        b.store(b.select(ieq, b.call(max_fn, [b.load(eq_a), vl]), b.load(eq_a)), eq_a)
        cin_b, cpos_b, ck_n, cneg_b, cnx_b = (
            fn.append_basic_block(s) for s in ("r_ci", "r_cp", "r_ck", "r_cn", "r_cx")
        )
        b.cbranch(ieq, cnx_b, cin_b)
        b.position_at_end(cin_b)
        b.cbranch(b.fcmp_ordered(">", y_u, zf), cpos_b, ck_n)
        b.position_at_end(cpos_b)
        gp_u = b.select(
            emit_is_finite(b, module, ui, dtype), b.call(fabs_fn, [b.fsub(ui, ax_u)]), y_u
        )
        b.store(b.call(max_fn, [b.load(cp_a), b.call(min_fn, [y_u, gp_u])]), cp_a)
        b.branch(cnx_b)
        b.position_at_end(ck_n)
        b.cbranch(b.fcmp_ordered("<", y_u, zf), cneg_b, cnx_b)
        b.position_at_end(cneg_b)
        ay = b.fneg(y_u)
        gp_l = b.select(
            emit_is_finite(b, module, li, dtype), b.call(fabs_fn, [b.fsub(ax_u, li)]), ay
        )
        b.store(b.call(max_fn, [b.load(cp_a), b.call(min_fn, [ay, gp_l])]), cp_a)
        b.branch(cnx_b)
        b.position_at_end(cnx_b)

    emit_vec_fill(b, work_n, zf, n_v, "rs_az")
    with emit_counted_loop(b, z0, m_v, 1, "rs_at") as iv:
        ai_r = b.gep(a_s, [b.mul(iv, n_v)])
        emit_vec_axpy(b, work_n, b.load(b.gep(y_v, [iv])), ai_r, n_v, "rs_aa")

    with emit_counted_loop(b, z0, n_v, 1, "rs_n") as jv:
        dxj = b.load(b.gep(dx_sc, [jv]))
        sc_j = b.fdiv(inv_c, dxj)
        x_u = b.fmul(dxj, b.load(b.gep(x_c, [jv])))
        z_u = b.fmul(sc_j, b.load(b.gep(z_v, [jv])))
        lxj, uxj = b.load(b.gep(lx_o, [jv])), b.load(b.gep(ux_o, [jv]))
        prj_x = b.select(
            b.fcmp_ordered("<", x_u, lxj), lxj, b.select(b.fcmp_ordered(">", x_u, uxj), uxj, x_u)
        )
        b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [b.fsub(x_u, prj_x)])]), pr_a)
        xp_m = b.call(max_fn, [b.call(fabs_fn, [x_u]), b.call(fabs_fn, [prj_x])])
        b.store(b.call(max_fn, [b.load(pn_a), xp_m]), pn_a)
        px_u = b.fmul(sc_j, b.load(b.gep(px_p, [jv])))
        q_u = b.fmul(sc_j, b.load(b.gep(q_s, [jv])))
        at_u = b.fmul(sc_j, b.load(b.gep(work_n, [jv])))
        r_j = b.call(fabs_fn, [b.fadd(b.fadd(px_u, q_u), b.fadd(at_u, z_u))])
        b.store(b.call(max_fn, [b.load(dr_a), r_j]), dr_a)
        m1 = b.call(max_fn, [b.call(fabs_fn, [px_u]), b.call(fabs_fn, [q_u])])
        m2 = b.call(max_fn, [b.call(fabs_fn, [at_u]), b.call(fabs_fn, [z_u])])
        b.store(b.call(max_fn, [b.load(dn_a), b.call(max_fn, [m1, m2])]), dn_a)

        b_in, b_p, b_kn, b_n, b_x = (
            fn.append_basic_block(s) for s in ("rb_i", "rb_p", "rb_k", "rb_n", "rb_x")
        )
        b.cbranch(b.fcmp_ordered("<", lxj, uxj), b_in, b_x)
        b.position_at_end(b_in)
        b.cbranch(b.fcmp_ordered(">", z_u, zf), b_p, b_kn)
        b.position_at_end(b_p)
        gu = b.select(
            emit_is_finite(b, module, uxj, dtype), b.call(fabs_fn, [b.fsub(uxj, x_u)]), z_u
        )
        b.store(b.call(max_fn, [b.load(cp_a), b.call(min_fn, [z_u, gu])]), cp_a)
        b.branch(b_x)
        b.position_at_end(b_kn)
        b.cbranch(b.fcmp_ordered("<", z_u, zf), b_n, b_x)
        b.position_at_end(b_n)
        az = b.fneg(z_u)
        gl = b.select(
            emit_is_finite(b, module, lxj, dtype), b.call(fabs_fn, [b.fsub(x_u, lxj)]), az
        )
        b.store(b.call(max_fn, [b.load(cp_a), b.call(min_fn, [az, gl])]), cp_a)
        b.branch(b_x)
        b.position_at_end(b_x)

    vals = (
        obj, b.load(pr_a), b.load(eq_a), b.load(dr_a), b.load(cp_a),
        b.fadd(eps_a, b.fmul(eps_r, b.load(pn_a))),
        b.fadd(eps_a, b.fmul(eps_r, b.load(dn_a))),
    )
    for idx, v in enumerate(vals):
        b.store(v, b.gep(out_p, [ir.Constant(i64, idx)]))
    b.ret_void()
    return fn


def emit_qp_export_factors_fn(
    module: ir.Module,
    dtype: np.dtype,
    kkt_asm_fn: ir.Function,
    ldl_fac_fn: ir.Function,
    fn_name: str = "__qp_export_factors",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, i64p = ty.as_pointer(), i8.as_pointer(), i64.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(
            ir.VoidType(),
            [
                i64, i64, i64, i32, tp, tp, ty, ty, ty, i8p, i8p, i64p,
                tp, tp, ty, tp, tp, tp, tp, tp, tp, tp, tp, tp,
                tp, tp, tp, tp, tp, tp, i8p, i8p,
            ],
        ),
        name=fn_name,
    )
    fn.linkage = "internal"
    (
        n_v, m_v, meq_v, last_k, p_s, a_s, sig, rho, dlt, act_in, act_box, eq_idx,
        dx_sc, dy_sc, c_sc, rp_p, rd_p, k_p, l_p, dinv_p, vrow_p, rhs_p, l_out, dinv_out,
        x_cur, y_hat, z_hat, x_out, y_out, z_out, act_in_out, act_box_out,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    tot_n = b.add(n_v, meq_v)
    inv_c = b.fdiv(one_f, c_sc)

    with emit_counted_loop(b, z0, n_v, 1, "ex_ux") as jv:
        dxj = b.load(b.gep(dx_sc, [jv]))
        b.store(b.fmul(dxj, b.load(b.gep(x_cur, [jv]))), b.gep(x_out, [jv]))
        b.store(b.fmul(b.fdiv(inv_c, dxj), b.load(b.gep(z_hat, [jv]))), b.gep(z_out, [jv]))
    with emit_counted_loop(b, z0, m_v, 1, "ex_uy") as iv:
        dyi = b.load(b.gep(dy_sc, [iv]))
        b.store(b.fmul(b.fmul(inv_c, dyi), b.load(b.gep(y_hat, [iv]))), b.gep(y_out, [iv]))
    ai_cp, ab_ck, ab_cp, kkt_ck = (
        fn.append_basic_block(s) for s in ("ex_ai", "ex_abk", "ex_ab", "ex_kc")
    )
    b.cbranch(b.icmp_unsigned("!=", act_in_out, ir.Constant(i8p, None)), ai_cp, ab_ck)
    b.position_at_end(ai_cp)
    emit_vec_copy(b, act_in, act_in_out, m_v, "cp_ai")
    b.branch(ab_ck)
    b.position_at_end(ab_ck)
    b.cbranch(b.icmp_unsigned("!=", act_box_out, ir.Constant(i8p, None)), ab_cp, kkt_ck)
    b.position_at_end(ab_cp)
    emit_vec_copy(b, act_box, act_box_out, n_v, "cp_ab")
    b.branch(kkt_ck)

    b.position_at_end(kkt_ck)
    go_bb, done_bb = fn.append_basic_block("ex_go"), fn.append_basic_block("ex_dn")
    has_out = b.and_(
        b.and_(b.icmp_signed(">", tot_n, z0), b.icmp_unsigned("!=", l_out, ir.Constant(tp, None))),
        b.icmp_unsigned("!=", dinv_out, ir.Constant(tp, None)),
    )
    b.cbranch(has_out, go_bb, done_bb)
    b.position_at_end(go_bb)
    pot_bb, ref_bb, usc_bb, ck_p = (
        fn.append_basic_block(s) for s in ("ex_p", "ex_r", "ex_u", "ex_cp")
    )
    b.cbranch(b.icmp_signed("==", last_k, ir.Constant(i32, 1)), usc_bb, ck_p)
    b.position_at_end(ck_p)
    b.cbranch(b.icmp_signed("==", last_k, ir.Constant(i32, 2)), pot_bb, ref_bb)

    b.position_at_end(pot_bb)
    with emit_counted_loop(b, z0, n_v, 1, "ex_pd") as iv:
        inv_d = b.fdiv(one_f, b.load(b.gep(l_p, [b.add(b.mul(iv, n_v), iv)])))
        b.store(inv_d, b.gep(vrow_p, [iv]))
        b.store(b.fmul(inv_d, inv_d), b.gep(dinv_p, [iv]))
    with emit_counted_loop(b, z0, n_v, 1, "ex_pl") as iv:
        li = b.gep(l_p, [b.mul(iv, n_v)])
        with emit_counted_loop(b, z0, iv, 1, "ex_pj") as jv:
            p0 = b.gep(li, [jv])
            b.store(b.fmul(b.load(p0), b.load(b.gep(vrow_p, [jv]))), p0)
        b.store(one_f, b.gep(li, [iv]))
        with emit_counted_loop(b, b.add(iv, z1), n_v, 1, "ex_pu") as uv:
            b.store(zf, b.gep(li, [uv]))
    b.branch(usc_bb)

    b.position_at_end(ref_bb)
    b.call(
        kkt_asm_fn,
        [n_v, m_v, meq_v, p_s, a_s, sig, rho, dlt, act_in, act_box, eq_idx, rp_p, rd_p, k_p, rhs_p],
    )
    b.call(ldl_fac_fn, [n_v, meq_v, k_p, l_p, dinv_p, vrow_p])
    b.branch(usc_bb)

    b.position_at_end(usc_bb)
    sq_c = b.call(sqrt_fn, [c_sc])
    inv_sq_c = b.fdiv(one_f, sq_c)
    with emit_counted_loop(b, z0, n_v, 1, "ex_sn") as jv:
        b.store(b.fmul(sq_c, b.load(b.gep(dx_sc, [jv]))), b.gep(vrow_p, [jv]))
    with emit_counted_loop(b, z0, meq_v, 1, "ex_sm") as kv:
        ri = b.load(b.gep(eq_idx, [kv]))
        b.store(b.fmul(inv_sq_c, b.load(b.gep(dy_sc, [ri]))), b.gep(vrow_p, [b.add(n_v, kv)]))
    with emit_counted_loop(b, z0, tot_n, 1, "ex_ui") as iv:
        si = b.load(b.gep(vrow_p, [iv]))
        inv_si = b.fdiv(one_f, si)
        b.store(b.fmul(b.load(b.gep(dinv_p, [iv])), b.fmul(si, si)), b.gep(dinv_out, [iv]))
        irw = b.mul(iv, tot_n)
        with emit_counted_loop(b, z0, iv, 1, "ex_uj") as jv:
            idx = b.add(irw, jv)
            val = b.fmul(b.load(b.gep(l_p, [idx])), b.fmul(b.load(b.gep(vrow_p, [jv])), inv_si))
            b.store(val, b.gep(l_out, [idx]))
        b.store(one_f, b.gep(l_out, [b.add(irw, iv)]))
        with emit_counted_loop(b, b.add(iv, z1), tot_n, 1, "ex_uz") as uv:
            b.store(zf, b.gep(l_out, [b.add(irw, uv)]))
    b.branch(done_bb)

    b.position_at_end(done_bb)
    b.ret_void()
    return fn


__all__ = [
    "emit_qp_kkt_assemble_fn",
    "emit_qp_residuals_fn",
    "emit_qp_export_factors_fn",
]
