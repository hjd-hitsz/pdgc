from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_dot, emit_vec_fill, emit_vec_sub
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_kkt_assemble_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_kkt_assemble",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        ir.VoidType(),
        [i64, i64, i64, i64, i64, tp, tp, i64p, i64p, i64p, i64p, i8p, i8p, i8p,
         ty, ty, ty, ty, i32, tp, tp],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, p_ax, a_ax, p_to_k, a_to_k, a_row, perm_p,
        act_in, act_bx, is_eq, sigma, delta, rho_y, rho_x, all_act, kkt_ax, dshift,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z_f, one_f, neg1 = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, -1.0)
    neg_inv_ry, neg_delta = b.fneg(b.fdiv(one_f, rho_y)), b.fneg(delta)
    all_on = b.icmp_signed("!=", all_act, ir.Constant(i32, 0))
    emit_vec_fill(b, kkt_ax, z_f, kkt_nnz, "ka_z")
    with emit_counted_loop(b, 0, p_nnz, 1, "ka_p") as idx:
        b.store(b.load(b.gep(p_ax, [idx])), b.gep(kkt_ax, [b.load(b.gep(p_to_k, [idx]))]))
    with emit_counted_loop(b, 0, a_nnz, 1, "ka_a") as idx:
        row = b.load(b.gep(a_row, [idx]))
        a_act = b.icmp_signed("!=", b.load(b.gep(act_in, [row])), ir.Constant(i8, 0))
        val = b.select(b.or_(all_on, a_act), b.load(b.gep(a_ax, [idx])), z_f)
        b.store(val, b.gep(kkt_ax, [b.load(b.gep(a_to_k, [idx]))]))
    with emit_counted_loop(b, 0, b.add(n_v, m_v), 1, "ka_d") as k:
        orig = b.load(b.gep(perm_p, [k]))
        pr_bb, du_bb, nx_bb = (fn.append_basic_block(s) for s in ("ka_pr", "ka_du", "ka_nx"))
        b.cbranch(b.icmp_signed("<", orig, n_v), pr_bb, du_bb)
        b.position_at_end(pr_bb)
        b_act = b.icmp_signed("!=", b.load(b.gep(act_bx, [orig])), ir.Constant(i8, 0))
        b.store(b.fadd(sigma, b.select(b.or_(all_on, b_act), rho_x, z_f)), b.gep(dshift, [k]))
        b.branch(nx_bb)
        b.position_at_end(du_bb)
        row = b.sub(orig, n_v)
        eq_on = b.icmp_signed("!=", b.load(b.gep(is_eq, [row])), ir.Constant(i8, 0))
        in_on = b.or_(all_on, b.icmp_signed("!=", b.load(b.gep(act_in, [row])), ir.Constant(i8, 0)))
        b.store(b.select(eq_on, neg_delta, b.select(in_on, neg_inv_ry, neg1)), b.gep(dshift, [k]))
        b.branch(nx_bb)
        b.position_at_end(nx_bb)
    b.ret_void()
    return fn


def emit_qp_residuals_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_residuals",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fnty = ir.FunctionType(
        ir.VoidType(),
        [i64, i64, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, ty, tp],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_v, m_v, xs, ys, zs, px_s, ax_s, aty_s, qs, ls, us, lxs, uxs,
        dx_sc, ey_sc, c_sc, res_out,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    inv_c = b.fdiv(one_f, c_sc)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    pr_a, cp_a, dr_a, ps_a, ds_a = (b.alloca(ty) for _ in range(5))
    for slot in (pr_a, cp_a, dr_a, ps_a, ds_a):
        b.store(z_f, slot)

    with emit_counted_loop(b, 0, m_v, 1, "qr_m") as iv:
        ei = b.load(b.gep(ey_sc, [iv]))
        inv_e = b.fdiv(one_f, ei)
        ax_u = b.fmul(b.load(b.gep(ax_s, [iv])), inv_e)
        ls_v, us_v = b.load(b.gep(ls, [iv])), b.load(b.gep(us, [iv]))
        l_u = b.select(emit_is_finite(b, module, ls_v, dtype), b.fmul(ls_v, inv_e), ls_v)
        u_u = b.select(emit_is_finite(b, module, us_v, dtype), b.fmul(us_v, inv_e), us_v)
        p_ax = b.call(min_fn, [b.call(max_fn, [ax_u, l_u]), u_u])
        b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [b.fsub(ax_u, p_ax)])]), pr_a)
        sc_m = b.call(max_fn, [b.call(fabs_fn, [ax_u]), b.call(fabs_fn, [p_ax])])
        b.store(b.call(max_fn, [b.load(ps_a), sc_m]), ps_a)
        y_u = b.fmul(b.load(b.gep(ys, [iv])), b.fmul(ei, inv_c))
        p_ay = b.call(min_fn, [b.call(max_fn, [b.fadd(ax_u, y_u), l_u]), u_u])
        b.store(b.call(max_fn, [b.load(cp_a), b.call(fabs_fn, [b.fsub(ax_u, p_ay)])]), cp_a)

    with emit_counted_loop(b, 0, n_v, 1, "qr_n") as jv:
        dj = b.load(b.gep(dx_sc, [jv]))
        x_u = b.fmul(b.load(b.gep(xs, [jv])), dj)
        lx_s, ux_s = b.load(b.gep(lxs, [jv])), b.load(b.gep(uxs, [jv]))
        lx_u = b.select(emit_is_finite(b, module, lx_s, dtype), b.fmul(lx_s, dj), lx_s)
        ux_u = b.select(emit_is_finite(b, module, ux_s, dtype), b.fmul(ux_s, dj), ux_s)
        p_x = b.call(min_fn, [b.call(max_fn, [x_u, lx_u]), ux_u])
        b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [b.fsub(x_u, p_x)])]), pr_a)
        sc_n = b.call(max_fn, [b.call(fabs_fn, [x_u]), b.call(fabs_fn, [p_x])])
        b.store(b.call(max_fn, [b.load(ps_a), sc_n]), ps_a)
        inv_cd = b.fdiv(inv_c, dj)
        z_u = b.fmul(b.load(b.gep(zs, [jv])), inv_cd)
        p_xz = b.call(min_fn, [b.call(max_fn, [b.fadd(x_u, z_u), lx_u]), ux_u])
        b.store(b.call(max_fn, [b.load(cp_a), b.call(fabs_fn, [b.fsub(x_u, p_xz)])]), cp_a)
        px_u = b.fmul(b.load(b.gep(px_s, [jv])), inv_cd)
        q_u = b.fmul(b.load(b.gep(qs, [jv])), inv_cd)
        aty_u = b.fmul(b.load(b.gep(aty_s, [jv])), inv_cd)
        rd = b.fadd(b.fadd(px_u, q_u), b.fadd(aty_u, z_u))
        b.store(b.call(max_fn, [b.load(dr_a), b.call(fabs_fn, [rd])]), dr_a)
        ds_j = b.call(
            max_fn,
            [
                b.call(max_fn, [b.call(fabs_fn, [px_u]), b.call(fabs_fn, [q_u])]),
                b.call(max_fn, [b.call(fabs_fn, [aty_u]), b.call(fabs_fn, [z_u])]),
            ],
        )
        b.store(b.call(max_fn, [b.load(ds_a), ds_j]), ds_a)

    for idx, slot in enumerate((pr_a, cp_a, dr_a, ps_a, ds_a)):
        b.store(b.load(slot), b.gep(res_out, [ir.Constant(i64, idx)]))
    b.ret_void()
    return fn


def emit_qp_infeas_check_fn(
    module: ir.Module,
    dtype: np.dtype,
    sym_spmv_fn: ir.Function,
    spmv_fn: ir.Function,
    spmv_t_fn: ir.Function,
    fn_name: str = "__qp_infeas_check",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i32, i64 = dtype_to_llvm(dtype), ir.IntType(32), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64, i64p, i64p, tp, i64p, i64p, tp, tp, tp, tp, tp, tp,
         tp, tp, tp, tp, tp, tp, tp, tp, ty, tp, tp, tp],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_v, m_v, p_ap, p_ai, ps_ax, a_ap, a_ai, as_ax, qs, l_orig, u_orig, lx_orig, ux_orig,
        xs, ys, zs, xbar, ybar, zbar, dx_sc, ey_sc, c_sc, wn1, wn2, wm1,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dtype == np.dtype(np.float32)
    z_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    eps_inf = llvm_const(dtype, 1e-4 if f32 else 1e-7)
    tiny = llvm_const(dtype, 1e-7 if f32 else 1e-12)
    nz_rel = llvm_const(dtype, 1e-6 if f32 else 1e-11)
    inv_c = b.fdiv(one_f, c_sc)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    emit_vec_sub(b, wm1, ys, ybar, m_v, "ic_dy")
    emit_vec_sub(b, wn1, zs, zbar, n_v, "ic_dz")
    dyn_a, atn_a, sup_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    bad_a = b.alloca(ir.IntType(1))
    b.store(z_f, dyn_a)
    with emit_counted_loop(b, 0, m_v, 1, "ic_dynm") as iv:
        vy = b.fmul(b.load(b.gep(wm1, [iv])), b.fmul(b.load(b.gep(ey_sc, [iv])), inv_c))
        b.store(b.call(max_fn, [b.load(dyn_a), b.call(fabs_fn, [vy])]), dyn_a)
    with emit_counted_loop(b, 0, n_v, 1, "ic_dynn") as jv:
        vz = b.fmul(b.load(b.gep(wn1, [jv])), b.fdiv(inv_c, b.load(b.gep(dx_sc, [jv]))))
        b.store(b.call(max_fn, [b.load(dyn_a), b.call(fabs_fn, [vz])]), dyn_a)
    dyn = b.load(dyn_a)
    p_chk, p_sup, d_start, ret_p, ret_d, ret_0 = (
        fn.append_basic_block(s) for s in ("ic_pc", "ic_ps", "ic_ds", "ic_rp", "ic_rd", "ic_r0")
    )
    b.cbranch(b.fcmp_ordered(">", dyn, tiny), p_chk, d_start)

    b.position_at_end(p_chk)
    b.call(spmv_t_fn, [m_v, n_v, a_ap, a_ai, as_ax, wm1, wn2])
    b.store(z_f, atn_a)
    with emit_counted_loop(b, 0, n_v, 1, "ic_atn") as jv:
        v = b.fadd(b.load(b.gep(wn2, [jv])), b.load(b.gep(wn1, [jv])))
        vu = b.fmul(v, b.fdiv(inv_c, b.load(b.gep(dx_sc, [jv]))))
        b.store(b.call(max_fn, [b.load(atn_a), b.call(fabs_fn, [vu])]), atn_a)
    b.cbranch(b.fcmp_ordered("<=", b.load(atn_a), b.fmul(eps_inf, dyn)), p_sup, d_start)

    b.position_at_end(p_sup)
    b.store(z_f, sup_a)
    b.store(ir.Constant(ir.IntType(1), 0), bad_a)
    noise = b.fmul(nz_rel, dyn)
    neg_noise = b.fneg(noise)
    for cnt, vec_p, sc_p, is_y, lo_p, hi_p, tag in (
        (m_v, wm1, ey_sc, True, l_orig, u_orig, "sy"),
        (n_v, wn1, dx_sc, False, lx_orig, ux_orig, "sz"),
    ):
        with emit_counted_loop(b, 0, cnt, 1, f"ic_{tag}") as kv:
            sc_v = b.load(b.gep(sc_p, [kv]))
            fac = b.fmul(sc_v, inv_c) if is_y else b.fdiv(inv_c, sc_v)
            v = b.fmul(b.load(b.gep(vec_p, [kv])), fac)
            gt_b, lt_c, lt_b, nx_b = (
                fn.append_basic_block(f"{tag}_{s}") for s in ("g", "lc", "l", "n")
            )
            b.cbranch(b.fcmp_ordered(">", v, noise), gt_b, lt_c)
            b.position_at_end(gt_b)
            uv = b.load(b.gep(hi_p, [kv]))
            fin_u = emit_is_finite(b, module, uv, dtype)
            b.store(b.select(fin_u, b.fadd(b.load(sup_a), b.fmul(uv, v)), b.load(sup_a)), sup_a)
            b.store(b.select(fin_u, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
            b.branch(nx_b)
            b.position_at_end(lt_c)
            b.cbranch(b.fcmp_ordered("<", v, neg_noise), lt_b, nx_b)
            b.position_at_end(lt_b)
            lv = b.load(b.gep(lo_p, [kv]))
            fin_l = emit_is_finite(b, module, lv, dtype)
            b.store(b.select(fin_l, b.fadd(b.load(sup_a), b.fmul(lv, v)), b.load(sup_a)), sup_a)
            b.store(b.select(fin_l, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
            b.branch(nx_b)
            b.position_at_end(nx_b)
    p_inf_ok = b.and_(
        b.not_(b.load(bad_a)), b.fcmp_ordered("<", b.load(sup_a), b.fneg(b.fmul(eps_inf, dyn)))
    )
    b.cbranch(p_inf_ok, ret_p, d_start)

    b.position_at_end(d_start)
    emit_vec_sub(b, wn1, xs, xbar, n_v, "ic_dx")
    dxn_a, pdn_a = b.alloca(ty), b.alloca(ty)
    b.store(z_f, dxn_a)
    with emit_counted_loop(b, 0, n_v, 1, "ic_dxn") as jv:
        vx = b.fmul(b.load(b.gep(wn1, [jv])), b.load(b.gep(dx_sc, [jv])))
        b.store(b.call(max_fn, [b.load(dxn_a), b.call(fabs_fn, [vx])]), dxn_a)
    dxn = b.load(dxn_a)
    d_chk, d_rec = fn.append_basic_block("ic_dc"), fn.append_basic_block("ic_dr")
    b.cbranch(b.fcmp_ordered(">", dxn, tiny), d_chk, ret_0)

    b.position_at_end(d_chk)
    b.call(sym_spmv_fn, [n_v, p_ap, p_ai, ps_ax, z_f, wn1, wn2])
    b.store(z_f, pdn_a)
    with emit_counted_loop(b, 0, n_v, 1, "ic_pdn") as jv:
        vp = b.fmul(b.load(b.gep(wn2, [jv])), b.fdiv(inv_c, b.load(b.gep(dx_sc, [jv]))))
        b.store(b.call(max_fn, [b.load(pdn_a), b.call(fabs_fn, [vp])]), pdn_a)
    qdx = b.fmul(emit_vec_dot(b, qs, wn1, n_v, dtype, "ic_qdx"), inv_c)
    d_tol = b.fmul(eps_inf, dxn)
    d_ok1 = b.and_(
        b.fcmp_ordered("<=", b.load(pdn_a), d_tol), b.fcmp_ordered("<", qdx, b.fneg(d_tol))
    )
    b.cbranch(d_ok1, d_rec, ret_0)

    b.position_at_end(d_rec)
    b.call(spmv_fn, [m_v, n_v, a_ap, a_ai, as_ax, wn1, wm1])
    b.store(ir.Constant(ir.IntType(1), 0), bad_a)
    neg_dtol = b.fneg(d_tol)
    with emit_counted_loop(b, 0, m_v, 1, "ic_rm") as iv:
        ad = b.fdiv(b.load(b.gep(wm1, [iv])), b.load(b.gep(ey_sc, [iv])))
        bad_u = b.and_(
            emit_is_finite(b, module, b.load(b.gep(u_orig, [iv])), dtype),
            b.fcmp_ordered(">", ad, d_tol),
        )
        bad_l = b.and_(
            emit_is_finite(b, module, b.load(b.gep(l_orig, [iv])), dtype),
            b.fcmp_ordered("<", ad, neg_dtol),
        )
        b.store(b.or_(b.load(bad_a), b.or_(bad_u, bad_l)), bad_a)
    with emit_counted_loop(b, 0, n_v, 1, "ic_rn") as jv:
        xd = b.fmul(b.load(b.gep(wn1, [jv])), b.load(b.gep(dx_sc, [jv])))
        bad_u = b.and_(
            emit_is_finite(b, module, b.load(b.gep(ux_orig, [jv])), dtype),
            b.fcmp_ordered(">", xd, d_tol),
        )
        bad_l = b.and_(
            emit_is_finite(b, module, b.load(b.gep(lx_orig, [jv])), dtype),
            b.fcmp_ordered("<", xd, neg_dtol),
        )
        b.store(b.or_(b.load(bad_a), b.or_(bad_u, bad_l)), bad_a)
    b.cbranch(b.not_(b.load(bad_a)), ret_d, ret_0)

    for bb, code in ((ret_p, 2), (ret_d, 3), (ret_0, 0)):
        b.position_at_end(bb)
        b.ret(ir.Constant(i32, code))
    return fn


__all__ = [
    "emit_qp_kkt_assemble_fn",
    "emit_qp_residuals_fn",
    "emit_qp_infeas_check_fn",
]
