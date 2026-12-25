from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_axpy, emit_vec_dot, emit_vec_fill
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_validate_bounds_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_validate_bounds",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, i64p = ty.as_pointer(), i8.as_pointer(), i64.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(i32, [i64, i64, tp, tp, tp, tp, i8p, i64p, i64p]),
        name=fn_name,
    )
    fn.linkage = "internal"
    n_v, m_v, l_p, u_p, lx_p, ux_p, is_eq, eq_idx, meq_out = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    bad_bb = fn.append_basic_block("vb_bad")
    b.store(z0, meq_out)

    with emit_counted_loop(b, z0, m_v, 1, "vb_m") as iv:
        li, ui = b.load(b.gep(l_p, [iv])), b.load(b.gep(u_p, [iv]))
        eq_lu = b.fcmp_ordered("==", li, ui)
        inf_eq = b.and_(eq_lu, b.not_(emit_is_finite(b, module, li, dtype)))
        bad_i = b.or_(b.or_(b.fcmp_unordered("uno", li, ui), b.fcmp_ordered(">", li, ui)), inf_eq)
        ok_b = fn.append_basic_block("vbm_ok")
        b.cbranch(bad_i, bad_bb, ok_b)
        b.position_at_end(ok_b)
        b.store(b.select(eq_lu, ir.Constant(i8, 1), ir.Constant(i8, 0)), b.gep(is_eq, [iv]))
        eq_b, nx_b = fn.append_basic_block("vbm_eq"), fn.append_basic_block("vbm_nx")
        b.cbranch(eq_lu, eq_b, nx_b)
        b.position_at_end(eq_b)
        mk = b.load(meq_out)
        b.store(iv, b.gep(eq_idx, [mk]))
        b.store(b.add(mk, z1), meq_out)
        b.branch(nx_b)
        b.position_at_end(nx_b)

    with emit_counted_loop(b, z0, n_v, 1, "vb_n") as jv:
        lxj, uxj = b.load(b.gep(lx_p, [jv])), b.load(b.gep(ux_p, [jv]))
        inf_bx = b.and_(
            b.fcmp_ordered("==", lxj, uxj), b.not_(emit_is_finite(b, module, lxj, dtype))
        )
        bad_j = b.or_(
            b.or_(b.fcmp_unordered("uno", lxj, uxj), b.fcmp_ordered(">", lxj, uxj)), inf_bx
        )
        ok_b = fn.append_basic_block("vbn_ok")
        b.cbranch(bad_j, bad_bb, ok_b)
        b.position_at_end(ok_b)

    b.ret(ir.Constant(i32, 0))
    b.position_at_end(bad_bb)
    b.ret(ir.Constant(i32, 5))
    return fn


def emit_qp_inner_ssn_fn(
    module: ir.Module,
    dtype: np.dtype,
    dual_act_fn: ir.Function,
    asm_fn: ir.Function,
    kkt_slv: ir.Function,
    ls_fn: ir.Function,
    fn_name: str = "__qp_inner_ssn",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, i32p, i64p = ty.as_pointer(), i8.as_pointer(), i32.as_pointer(), i64.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(
            i32,
            [
                i64, i64, i64, i32, ty, ty, ty, ty, *([tp] * 27),
                i64p, i32p, i8p, i8p, i8p, i64p, i32p,
            ],
        ),
        name=fn_name,
    )
    fn.linkage = "internal"
    (
        n_v, m_v, meq_v, max_in, sig, rho_v, dlt_v, in_tol,
        p_s, q_s, a_s, l_s, u_s, lx_s, ux_s, x_bar, y_bar, z_bar,
        x_cur, nu_cur, y_hat, z_hat, px_p, ax_p, rp_p, rd_p, rhs_p, sol_p,
        p_dx, a_dx, k_mat, l_mat, dinv_p, v_row, work_n,
        eq_idx, ipiv_p, is_eq, act_in, act_box, tot_in_p, last_k_p,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    f32 = dtype == np.dtype(np.float32)
    eps_rd = llvm_const(dtype, 1e-12 if f32 else 1e-24)
    in_zero = llvm_const(dtype, 1e-6 if f32 else 1e-14)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    in_res_a, in_g_a, eq_dx_a, rd_adx_a = (b.alloca(ty) for _ in range(4))

    in_c, in_b, in_go, in_nf, in_ok, in_nx, in_d = (
        fn.append_basic_block(s) for s in ("sn_c", "sn_b", "sn_g", "sn_f", "sn_o", "sn_x", "sn_d")
    )
    b.branch(in_c)
    b.position_at_end(in_c)
    ii_p = b.phi(i64)
    ii_p.add_incoming(z0, fn.entry_basic_block)
    b.cbranch(b.icmp_signed("<", ii_p, b.sext(max_in, i64)), in_b, in_d)

    b.position_at_end(in_b)
    b.call(
        dual_act_fn,
        [
            n_v, m_v, meq_v, rho_v, x_cur, ax_p, nu_cur, y_bar, z_bar, l_s, u_s, lx_s, ux_s,
            y_hat, z_hat, is_eq, eq_idx, act_in, act_box,
        ],
    )
    emit_vec_fill(b, work_n, zf, n_v, "sn_az")
    with emit_counted_loop(b, z0, m_v, 1, "sn_at") as iv:
        ai_r = b.gep(a_s, [b.mul(iv, n_v)])
        emit_vec_axpy(b, work_n, b.load(b.gep(y_hat, [iv])), ai_r, n_v, "sn_aa")
    b.store(zf, in_res_a)
    with emit_counted_loop(b, z0, n_v, 1, "sn_rp") as jv:
        dif = b.fsub(b.load(b.gep(x_cur, [jv])), b.load(b.gep(x_bar, [jv])))
        s1 = b.fadd(b.load(b.gep(px_p, [jv])), b.load(b.gep(q_s, [jv])))
        s2 = b.fadd(b.load(b.gep(work_n, [jv])), b.load(b.gep(z_hat, [jv])))
        rp_j = b.fadd(s1, b.fadd(b.fmul(sig, dif), s2))
        b.store(rp_j, b.gep(rp_p, [jv]))
        b.store(b.call(max_fn, [b.load(in_res_a), b.call(fabs_fn, [rp_j])]), in_res_a)
    with emit_counted_loop(b, z0, meq_v, 1, "sn_rd") as kv:
        ri = b.load(b.gep(eq_idx, [kv]))
        d_nu = b.fsub(b.load(b.gep(nu_cur, [kv])), b.load(b.gep(y_bar, [ri])))
        ax_m_l = b.fsub(b.load(b.gep(ax_p, [ri])), b.load(b.gep(l_s, [ri])))
        rd_k = b.fsub(ax_m_l, b.fmul(dlt_v, d_nu))
        b.store(rd_k, b.gep(rd_p, [kv]))
        b.store(b.call(max_fn, [b.load(in_res_a), b.call(fabs_fn, [rd_k])]), in_res_a)
    ir_v = b.load(in_res_a)
    done_in = b.or_(
        b.fcmp_ordered("<=", ir_v, in_zero),
        b.and_(b.icmp_signed(">", ii_p, z0), b.fcmp_ordered("<=", ir_v, in_tol)),
    )
    b.cbranch(done_in, in_d, in_go)

    b.position_at_end(in_go)
    b.call(
        asm_fn,
        [
            n_v, m_v, meq_v, p_s, a_s, sig, rho_v, dlt_v, act_in, act_box, eq_idx,
            rp_p, rd_p, k_mat, rhs_p,
        ],
    )
    kind_v = b.call(kkt_slv, [n_v, meq_v, k_mat, l_mat, dinv_p, v_row, ipiv_p, rhs_p, sol_p])
    b.store(b.add(b.load(tot_in_p), z1), tot_in_p)
    b.cbranch(b.icmp_signed("==", kind_v, ir.Constant(i32, 0)), in_nf, in_ok)
    b.position_at_end(in_nf)
    b.ret(ir.Constant(i32, 4))

    b.position_at_end(in_ok)
    b.store(kind_v, last_k_p)
    dx_p, dnu_p = sol_p, b.gep(sol_p, [n_v])
    with emit_counted_loop(b, z0, n_v, 1, "sn_pd") as rv:
        dv = emit_vec_dot(b, b.gep(p_s, [b.mul(rv, n_v)]), dx_p, n_v, dtype, "snpd")
        b.store(dv, b.gep(p_dx, [rv]))
    with emit_counted_loop(b, z0, m_v, 1, "sn_ad") as rv:
        dv = emit_vec_dot(b, b.gep(a_s, [b.mul(rv, n_v)]), dx_p, n_v, dtype, "snad")
        b.store(dv, b.gep(a_dx, [rv]))

    b.store(zf, in_g_a)
    with emit_counted_loop(b, z0, m_v, 1, "sn_ig") as iv:
        is_in = b.icmp_signed("==", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        term = b.fmul(b.load(b.gep(a_dx, [iv])), b.load(b.gep(y_hat, [iv])))
        b.store(b.fadd(b.load(in_g_a), b.select(is_in, term, zf)), in_g_a)
    dx_gb = b.fsub(
        b.fsub(emit_vec_dot(b, dx_p, rp_p, n_v, dtype, "sn_dr"), b.load(in_g_a)),
        emit_vec_dot(b, dx_p, z_hat, n_v, dtype, "sn_dz"),
    )
    dx_p_dx = b.fadd(
        emit_vec_dot(b, dx_p, p_dx, n_v, dtype, "sn_pp"),
        b.fmul(sig, emit_vec_dot(b, dx_p, dx_p, n_v, dtype, "sn_xx")),
    )
    dnu_sq = emit_vec_dot(b, dnu_p, dnu_p, meq_v, dtype, "sn_nn")
    rd_sq = emit_vec_dot(b, rd_p, rd_p, meq_v, dtype, "sn_rr")
    b.store(zf, eq_dx_a)
    b.store(zf, rd_adx_a)
    with emit_counted_loop(b, z0, meq_v, 1, "sn_ae") as kv:
        av = b.load(b.gep(a_dx, [b.load(b.gep(eq_idx, [kv]))]))
        b.store(b.fadd(b.load(eq_dx_a), b.fmul(av, av)), eq_dx_a)
        b.store(b.fadd(b.load(rd_adx_a), b.fmul(b.load(b.gep(rd_p, [kv])), av)), rd_adx_a)
    curv_u = b.fadd(dx_p_dx, b.fmul(dlt_v, dnu_sq))
    use_u = b.or_(
        b.icmp_signed("==", meq_v, z0),
        b.fcmp_ordered("<=", rd_sq, b.fmul(eps_rd, b.fmul(dlt_v, curv_u))),
    )
    sc_s = b.select(use_u, one_f, dlt_v)
    c0_ls = b.select(use_u, dx_gb, b.fadd(b.fmul(dlt_v, dx_gb), b.load(rd_adx_a)))
    c1_ls = b.select(use_u, curv_u, b.fadd(b.fmul(dlt_v, dx_p_dx), b.load(eq_dx_a)))
    alpha = b.call(
        ls_fn,
        [
            n_v, m_v, c0_ls, c1_ls, sc_s, rho_v, x_cur, dx_p, ax_p, a_dx,
            y_bar, z_bar, l_s, u_s, lx_s, ux_s, is_eq,
        ],
    )
    emit_vec_axpy(b, x_cur, alpha, dx_p, n_v, "sn_ux")
    emit_vec_axpy(b, nu_cur, alpha, dnu_p, meq_v, "sn_un")
    emit_vec_axpy(b, px_p, alpha, p_dx, n_v, "sn_up")
    emit_vec_axpy(b, ax_p, alpha, a_dx, m_v, "sn_ua")
    b.cbranch(b.fcmp_ordered("<=", alpha, zf), in_d, in_nx)
    b.position_at_end(in_nx)
    ii_p.add_incoming(b.add(ii_p, z1), in_nx)
    b.branch(in_c)

    b.position_at_end(in_d)
    b.ret(ir.Constant(i32, 0))
    return fn


def emit_qp_infeas_check_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_infeas_check",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(module, ir.FunctionType(i32, [i64, i64, *([tp] * 16), ty]), name=fn_name)
    fn.linkage = "internal"
    (
        n_v, m_v, p_s, q_s, a_s, l_o, u_o, lx_o, ux_o, x_c, dx_o, dy_o, dz_o,
        dx_sc, dy_sc, p_dx, a_dx, at_dy, c_sc,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, f32 = ir.Constant(i64, 0), dtype == np.dtype(np.float32)
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    eps_i = llvm_const(dtype, 1e-4 if f32 else 1e-7)
    min_s = llvm_const(dtype, 1e-8 if f32 else 1e-12)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    inv_c = b.fdiv(one_f, c_sc)

    emit_vec_fill(b, at_dy, zf, n_v, "if_az")
    with emit_counted_loop(b, z0, m_v, 1, "if_at") as iv:
        ai_r = b.gep(a_s, [b.mul(iv, n_v)])
        emit_vec_axpy(b, at_dy, b.load(b.gep(dy_o, [iv])), ai_r, n_v, "if_aa")

    ny_a, at_a, xi_a, sup_a, nx_a, pd_a = (b.alloca(ty) for _ in range(6))
    bad_a = b.alloca(i8)
    for sl, iv0 in ((ny_a, zf), (at_a, zf), (xi_a, one_f), (nx_a, zf), (pd_a, zf)):
        b.store(iv0, sl)
    with emit_counted_loop(b, z0, m_v, 1, "if_ny") as iv:
        du = b.fmul(inv_c, b.fmul(b.load(b.gep(dy_sc, [iv])), b.load(b.gep(dy_o, [iv]))))
        b.store(b.call(max_fn, [b.load(ny_a), b.call(fabs_fn, [du])]), ny_a)
    with emit_counted_loop(b, z0, n_v, 1, "if_nz") as jv:
        dxj = b.load(b.gep(dx_sc, [jv]))
        sc = b.fdiv(inv_c, dxj)
        dz_u = b.fmul(sc, b.load(b.gep(dz_o, [jv])))
        res_u = b.fmul(sc, b.fadd(b.load(b.gep(at_dy, [jv])), b.load(b.gep(dz_o, [jv]))))
        xu_abs = b.call(fabs_fn, [b.fmul(dxj, b.load(b.gep(x_c, [jv])))])
        dx_abs = b.call(fabs_fn, [b.fmul(dxj, b.load(b.gep(dx_o, [jv])))])
        b.store(b.call(max_fn, [b.load(ny_a), b.call(fabs_fn, [dz_u])]), ny_a)
        b.store(b.call(max_fn, [b.load(at_a), b.call(fabs_fn, [res_u])]), at_a)
        b.store(b.call(max_fn, [b.load(xi_a), xu_abs]), xi_a)
        b.store(b.call(max_fn, [b.load(nx_a), dx_abs]), nx_a)

    ny_v, at_v, xi_v = b.load(ny_a), b.load(at_a), b.load(xi_a)
    p_bb, d_bb, ret2, ret3 = (fn.append_basic_block(s) for s in ("if_p", "if_d", "if_r2", "if_r3"))
    p_pre = b.and_(
        b.fcmp_ordered(">", ny_v, min_s), b.fcmp_ordered("<=", at_v, b.fmul(eps_i, ny_v))
    )
    b.cbranch(p_pre, p_bb, d_bb)

    b.position_at_end(p_bb)
    b.store(zf, sup_a)
    b.store(ir.Constant(i8, 0), bad_a)
    tny = b.fmul(eps_i, ny_v)
    neg_tny = b.fneg(tny)
    for is_box, cnt in ((False, m_v), (True, n_v)):
        tg = "ipb" if is_box else "ipm"
        with emit_counted_loop(b, z0, cnt, 1, tg) as iv:
            if is_box:
                du = b.fmul(b.fdiv(inv_c, b.load(b.gep(dx_sc, [iv]))), b.load(b.gep(dz_o, [iv])))
            else:
                du = b.fmul(inv_c, b.fmul(b.load(b.gep(dy_sc, [iv])), b.load(b.gep(dy_o, [iv]))))
            hi_v = b.load(b.gep(ux_o if is_box else u_o, [iv]))
            lo_v = b.load(b.gep(lx_o if is_box else l_o, [iv]))
            pb, cl, nb, nx = (fn.append_basic_block(f"{tg}_{s}") for s in ("p", "c", "n", "x"))
            b.cbranch(b.fcmp_ordered(">", du, tny), pb, cl)
            b.position_at_end(pb)
            fin_u = emit_is_finite(b, module, hi_v, dtype)
            b.store(b.select(fin_u, b.fadd(b.load(sup_a), b.fmul(hi_v, du)), b.load(sup_a)), sup_a)
            b.store(b.select(fin_u, b.load(bad_a), ir.Constant(i8, 1)), bad_a)
            b.branch(nx)
            b.position_at_end(cl)
            b.cbranch(b.fcmp_ordered("<", du, neg_tny), nb, nx)
            b.position_at_end(nb)
            fin_l = emit_is_finite(b, module, lo_v, dtype)
            b.store(b.select(fin_l, b.fadd(b.load(sup_a), b.fmul(lo_v, du)), b.load(sup_a)), sup_a)
            b.store(b.select(fin_l, b.load(bad_a), ir.Constant(i8, 1)), bad_a)
            b.branch(nx)
            b.position_at_end(nx)
    thr = b.call(max_fn, [tny, b.fmul(llvm_const(dtype, 10.0), b.fmul(at_v, xi_v))])
    p_hit = b.and_(
        b.icmp_signed("==", b.load(bad_a), ir.Constant(i8, 0)),
        b.fcmp_ordered("<", b.load(sup_a), b.fneg(thr)),
    )
    b.cbranch(p_hit, ret2, d_bb)
    b.position_at_end(ret2)
    b.ret(ir.Constant(i32, 2))

    b.position_at_end(d_bb)
    nx_v = b.load(nx_a)
    d_go, d_end = fn.append_basic_block("if_dg"), fn.append_basic_block("if_de")
    b.cbranch(b.fcmp_ordered(">", nx_v, min_s), d_go, d_end)
    b.position_at_end(d_go)
    with emit_counted_loop(b, z0, n_v, 1, "if_pd") as jv:
        pv = emit_vec_dot(b, b.gep(p_s, [b.mul(jv, n_v)]), dx_o, n_v, dtype, "ifp")
        b.store(pv, b.gep(p_dx, [jv]))
        pu = b.fmul(b.fdiv(inv_c, b.load(b.gep(dx_sc, [jv]))), pv)
        b.store(b.call(max_fn, [b.load(pd_a), b.call(fabs_fn, [pu])]), pd_a)
    qdx = b.fmul(inv_c, emit_vec_dot(b, q_s, dx_o, n_v, dtype, "ifq"))
    enx, pd_v = b.fmul(eps_i, nx_v), b.load(pd_a)
    d_ok_q = b.and_(
        b.and_(b.fcmp_ordered("<=", pd_v, enx), b.fcmp_ordered("<", qdx, b.fneg(enx))),
        b.fcmp_ordered("<", b.fmul(pd_v, xi_v), b.fmul(llvm_const(dtype, 0.1), b.fneg(qdx))),
    )
    d_rc = fn.append_basic_block("if_drc")
    b.cbranch(d_ok_q, d_rc, d_end)
    b.position_at_end(d_rc)
    b.store(ir.Constant(i8, 0), bad_a)
    neg_enx = b.fneg(enx)
    with emit_counted_loop(b, z0, m_v, 1, "if_am") as iv:
        av = emit_vec_dot(b, b.gep(a_s, [b.mul(iv, n_v)]), dx_o, n_v, dtype, "ifa")
        b.store(av, b.gep(a_dx, [iv]))
        au = b.fdiv(av, b.load(b.gep(dy_sc, [iv])))
        fu = emit_is_finite(b, module, b.load(b.gep(u_o, [iv])), dtype)
        fl = emit_is_finite(b, module, b.load(b.gep(l_o, [iv])), dtype)
        v_hi = b.and_(fu, b.fcmp_ordered(">", au, enx))
        v_lo = b.and_(fl, b.fcmp_ordered("<", au, neg_enx))
        b.store(b.select(b.or_(v_hi, v_lo), ir.Constant(i8, 1), b.load(bad_a)), bad_a)
    with emit_counted_loop(b, z0, n_v, 1, "if_an") as jv:
        du = b.fmul(b.load(b.gep(dx_sc, [jv])), b.load(b.gep(dx_o, [jv])))
        fu = emit_is_finite(b, module, b.load(b.gep(ux_o, [jv])), dtype)
        fl = emit_is_finite(b, module, b.load(b.gep(lx_o, [jv])), dtype)
        v_hi = b.and_(fu, b.fcmp_ordered(">", du, enx))
        v_lo = b.and_(fl, b.fcmp_ordered("<", du, neg_enx))
        b.store(b.select(b.or_(v_hi, v_lo), ir.Constant(i8, 1), b.load(bad_a)), bad_a)
    b.cbranch(b.icmp_signed("==", b.load(bad_a), ir.Constant(i8, 0)), ret3, d_end)
    b.position_at_end(ret3)
    b.ret(ir.Constant(i32, 3))

    b.position_at_end(d_end)
    b.ret(ir.Constant(i32, 0))
    return fn


__all__ = [
    "emit_qp_validate_bounds_fn",
    "emit_qp_inner_ssn_fn",
    "emit_qp_infeas_check_fn",
]
