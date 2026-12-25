from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPChainPlan
from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_axpy, emit_vec_dot, emit_vec_fill, emit_vec_sub
from ._solver_qp_fused_chain_ops import (
    emit_chain_active_grad_and_fold,
    emit_chain_assemble_hessian,
    emit_chain_ineq_ax,
    emit_chain_p_matvec,
)
from ._solver_qp_fused_chain_res import emit_chain_kkt_residuals
from ._solver_qp_fused_ops import emit_box_active_update
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_chain_fused_inner_loop(
    b: Any,
    mod: ir.Module,
    plan: QPChainPlan,
    t_val: Any,
    tp1_val: Any,
    nz_v: Any,
    n_v: Any,
    m_in: Any,
    st_c_p: Any,
    st_d_p: Any,
    tm_c_p: Any,
    in_c_p: Any,
    ws: dict[str, Any],
    ric_fn: ir.Function,
    ls_fn: ir.Function,
    sig_v: Any,
    rho_v: Any,
    del_v: Any,
    in_tol: Any,
    max_in: Any,
    iit_a: Any,
    tail_ws: Any,
    tail_b: Any,
    fin_bb: ir.Block,
) -> None:
    dt, dz, dw = plan.dtype, plan.d_z, plan.d_w
    ty, i32, i64 = dtype_to_llvm(dt), ir.IntType(32), ir.IntType(64)
    z0, z1, c_dz = ir.Constant(i64, 0), ir.Constant(i64, 1), ir.Constant(i64, dz)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    fn = b.function
    out_b = b.block

    aty_z, aty_w = ws["aty"], b.gep(ws["aty"], [nz_v])
    rz_p, rw_p = ws["rx"], b.gep(ws["rx"], [nz_v])
    dz_p, dw_p = ws["dx"], b.gep(ws["dx"], [nz_v])
    pdz_p, pdw_p = ws["pdx"], b.gep(ws["pdx"], [nz_v])
    act_bx_z, act_bx_w = ws["act_bx"], b.gep(ws["act_bx"], [nz_v])

    in_c, in_b, in_sl, in_up, in_d = (
        fn.append_basic_block(s) for s in ("ic", "ib", "is", "iu", "id")
    )
    b.branch(in_c)
    b.position_at_end(in_c)
    ii = b.phi(i64)
    ii.add_incoming(z0, out_b)
    b.cbranch(b.icmp_signed("<", ii, b.sext(max_in, i64)), in_b, in_d)

    b.position_at_end(in_b)
    emit_chain_active_grad_and_fold(
        b, plan, t_val, tp1_val, st_c_p, st_d_p, tm_c_p, in_c_p, ws["ax_in"], ws["ybar_in"],
        ws["l_in"], ws["u_in"], ws["y_in"], ws["act_in"], aty_z, aty_w, rho_v, "agi",
    )
    emit_box_active_update(
        b, n_v, ws["xs"], ws["zbar"], ws["lx_all"], ws["ux_all"], ws["zs"], ws["act_bx"],
        rho_v, dt, "bxi",
    )
    mry_v, _, mrx_v, _, _ = emit_chain_kkt_residuals(
        b, mod, plan, t_val, nz_v, n_v, m_in, ws, sig_v, del_v, True, "ri"
    )
    b.cbranch(b.fcmp_ordered("<=", b.call(max_fn, [mry_v, mrx_v]), in_tol), in_d, in_sl)

    b.position_at_end(in_sl)
    emit_chain_assemble_hessian(
        b, plan, t_val, tp1_val, ws["q_base"], ws["s_base"], ws["r_base"],
        ws["q_work"], ws["s_work"], ws["r_work"], st_c_p, st_d_p, tm_c_p, in_c_p,
        ws["act_in"], act_bx_z, act_bx_w, rho_v, "ah",
    )
    rst = b.call(ric_fn, [
        t_val, ws["q_work"], ws["s_work"], ws["r_work"], rz_p, rw_p, ws["f_mat"], ws["g_mat"],
        b.gep(ws["neg_r_nu"], [c_dz]), ws["neg_r_nu"], ws["zero_nu"],
        ir.Constant(i32, 1 if plan.fix_z0 else 0), sig_v, del_v,
        dz_p, dw_p, ws["dnu"], tail_ws, tail_b,
    ])
    b.store(b.add(b.load(iit_a), z1), iit_a)
    rok = fn.append_basic_block("rok")
    b.cbranch(b.icmp_signed("==", rst, ir.Constant(i32, 0)), rok, fin_bb)
    b.position_at_end(rok)
    emit_chain_p_matvec(
        b, t_val, dz, dw, ws["q_base"], ws["s_base"], ws["r_base"], dz_p, dw_p, pdz_p, pdw_p,
        dt, "pd",
    )
    emit_chain_ineq_ax(
        b, plan, t_val, dz_p, dw_p, st_c_p, st_d_p, tm_c_p, in_c_p, ws["dax_in"], "adx"
    )

    c0_a, e0_a, e1_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    for sl in (c0_a, e0_a, e1_a):
        b.store(zf, sl)
    with emit_counted_loop(b, z0, n_v, 1, "lc0") as jv:
        dx_b = b.fsub(b.load(b.gep(ws["xs"], [jv])), b.load(b.gep(ws["xbar"], [jv])))
        gj = b.fadd(
            b.fadd(b.load(b.gep(ws["px"], [jv])), b.load(b.gep(ws["q_all"], [jv]))),
            b.fmul(sig_v, dx_b),
        )
        b.store(b.fadd(b.load(c0_a), b.fmul(b.load(b.gep(ws["dx"], [jv])), gj)), c0_a)
    c1_v = b.fadd(
        emit_vec_dot(b, ws["dx"], ws["pdx"], n_v, dt, "lpp"),
        b.fmul(sig_v, emit_vec_dot(b, ws["dx"], ws["dx"], n_v, dt, "lxx")),
    )
    has_ry = b.fcmp_ordered(">", mry_v, zf)
    nu_start = z0 if plan.fix_z0 else c_dz
    with emit_counted_loop(b, nu_start, nz_v, 1, "leq") as kv:
        nu_k = b.load(b.gep(ws["nu"], [kv]))
        dnu_k, ry_k = b.load(b.gep(ws["dnu"], [kv])), b.load(b.gep(ws["r_nu"], [kv]))
        d_k = b.fsub(b.fmul(del_v, dnu_k), ry_k)
        e0_a1 = b.fmul(d_k, b.fadd(b.fmul(del_v, nu_k), ry_k))
        e0_v = b.select(has_ry, e0_a1, b.fmul(del_v, b.fmul(nu_k, dnu_k)))
        e1_v = b.select(has_ry, b.fmul(d_k, d_k), b.fmul(del_v, b.fmul(dnu_k, dnu_k)))
        b.store(b.fadd(b.load(e0_a), e0_v), e0_a)
        b.store(b.fadd(b.load(e1_a), e1_v), e1_a)
    wp_v = b.select(has_ry, del_v, one_f)
    b0_v = b.fadd(b.fmul(wp_v, b.load(c0_a)), b.load(e0_a))
    a0_v = b.fadd(b.fmul(wp_v, c1_v), b.load(e1_a))
    ls_go = fn.append_basic_block("lsg")
    b.cbranch(b.and_(emit_is_finite(b, mod, a0_v, dt), b.fcmp_ordered(">", a0_v, zf)), ls_go, in_d)
    b.position_at_end(ls_go)
    alp = b.call(ls_fn, [
        n_v, m_in, b0_v, a0_v, wp_v, rho_v, rho_v, ws["xs"], ws["dx"], ws["zbar"],
        ws["lx_all"], ws["ux_all"], ws["ax_in"], ws["dax_in"], ws["ybar_in"],
        ws["l_in"], ws["u_in"], ws["is_eq_z"],
    ])
    b.cbranch(b.and_(emit_is_finite(b, mod, alp, dt), b.fcmp_ordered(">", alp, zf)), in_up, in_d)

    b.position_at_end(in_up)
    emit_vec_axpy(b, ws["xs"], alp, ws["dx"], n_v, "ux")
    emit_vec_axpy(b, ws["px"], alp, ws["pdx"], n_v, "upx")
    emit_vec_axpy(b, ws["ax_in"], alp, ws["dax_in"], m_in, "uax")
    emit_vec_axpy(b, ws["nu"], alp, ws["dnu"], nz_v, "unu")
    ii.add_incoming(b.add(ii, z1), b.block)
    b.branch(in_c)
    b.position_at_end(in_d)


def emit_chain_infeas_check(
    b: Any,
    mod: ir.Module,
    plan: QPChainPlan,
    t_val: Any,
    nz_v: Any,
    n_v: Any,
    m_in: Any,
    st_c_p: Any,
    st_d_p: Any,
    tm_c_p: Any,
    in_c_p: Any,
    ws: dict[str, Any],
    rc_a: Any,
    fin_p: ir.Block,
    o_upd: ir.Block,
) -> None:
    dt, dz, dw = plan.dtype, plan.d_z, plan.d_w
    f32 = dt == np.dtype(np.float32)
    ty, i32, i64 = dtype_to_llvm(dt), ir.IntType(32), ir.IntType(64)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_dz, c_dw = ir.Constant(i64, dz), ir.Constant(i64, dw)
    c_dz2, c_dzdw = ir.Constant(i64, dz * dz), ir.Constant(i64, dz * dw)
    zf = llvm_const(dt, 0.0)
    eps_inf = llvm_const(dt, 1e-4 if f32 else 1e-7)
    tiny = llvm_const(dt, 1e-7 if f32 else 1e-12)
    nz_rel = llvm_const(dt, 1e-6 if f32 else 1e-11)
    fabs_fn = mod.declare_intrinsic("llvm.fabs", [ty])
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    fn = b.function

    emit_vec_sub(b, ws["dx"], ws["xs"], ws["xbar"], n_v, "cid_x")
    emit_vec_sub(b, ws["dnu"], ws["nu"], ws["nubar"], nz_v, "cid_n")
    emit_vec_sub(b, ws["dax_in"], ws["y_in"], ws["ybar_in"], m_in, "cid_y")
    emit_vec_sub(b, ws["rx"], ws["zs"], ws["zbar"], n_v, "cid_z")

    dyn_a, atn_a, sup_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    bad_a = b.alloca(ir.IntType(1))
    b.store(zf, dyn_a)
    nu_s = z0 if plan.fix_z0 else c_dz
    for st_i, cnt, ptr, tg in (
        (nu_s, nz_v, ws["dnu"], "cn"), (z0, m_in, ws["dax_in"], "cy"), (z0, n_v, ws["rx"], "cz")
    ):
        with emit_counted_loop(b, st_i, cnt, 1, f"ci_{tg}") as kv:
            v = b.call(fabs_fn, [b.load(b.gep(ptr, [kv]))])
            b.store(b.call(max_fn, [b.load(dyn_a), v]), dyn_a)
    dyn = b.load(dyn_a)
    p_chk, p_sup, d_chk, p_hit, d_hit = (
        fn.append_basic_block(s) for s in ("ci_pc", "ci_ps", "ci_dc", "ci_ph", "ci_dh")
    )
    b.cbranch(b.fcmp_ordered(">", dyn, tiny), p_chk, d_chk)

    b.position_at_end(p_chk)
    emit_vec_fill(b, ws["pdx"], zf, n_v, "ci_z")
    aty_z, aty_w = ws["pdx"], b.gep(ws["pdx"], [nz_v])
    off_i: Any = z0
    if plan.stage_m > 0:
        sm = plan.stage_m
        with emit_counted_loop(b, z0, t_val, 1, "ci_st") as tv:
            gz, gw = b.gep(aty_z, [b.mul(tv, c_dz)]), b.gep(aty_w, [b.mul(tv, c_dw)])
            ct = b.gep(st_c_p, [b.mul(tv, ir.Constant(i64, sm * dz))])
            dtp = b.gep(st_d_p, [b.mul(tv, ir.Constant(i64, sm * dw))])
            rb = b.mul(tv, ir.Constant(i64, sm))
            for r in range(sm):
                yv = b.load(b.gep(ws["dax_in"], [b.add(rb, ir.Constant(i64, r))]))
                for a in range(dz):
                    p = b.gep(gz, [ir.Constant(i64, a)])
                    cv = b.load(b.gep(ct, [ir.Constant(i64, r * dz + a)]))
                    b.store(b.fadd(b.load(p), b.fmul(yv, cv)), p)
                for i in range(dw):
                    p = b.gep(gw, [ir.Constant(i64, i)])
                    dv = b.load(b.gep(dtp, [ir.Constant(i64, r * dw + i)]))
                    b.store(b.fadd(b.load(p), b.fmul(yv, dv)), p)
        off_i = b.mul(t_val, ir.Constant(i64, sm))
    for m_cnt, c_mat, gz_b in (
        (plan.term_m, tm_c_p, b.gep(aty_z, [b.mul(t_val, c_dz)])),
        (plan.init_m, in_c_p, aty_z),
    ):
        for r in range(m_cnt):
            yv = b.load(b.gep(ws["dax_in"], [b.add(off_i, ir.Constant(i64, r))]))
            for a in range(dz):
                p = b.gep(gz_b, [ir.Constant(i64, a)])
                cv = b.load(b.gep(c_mat, [ir.Constant(i64, r * dz + a)]))
                b.store(b.fadd(b.load(p), b.fmul(yv, cv)), p)
        off_i = b.add(off_i, ir.Constant(i64, m_cnt))

    b.store(zf, atn_a)
    fix_b = ir.Constant(ir.IntType(1), 1 if plan.fix_z0 else 0)
    with emit_counted_loop(b, z0, t_val, 1, "ci_eq") as tv:
        ft = b.gep(ws["f_mat"], [b.mul(tv, c_dz2)])
        gt = b.gep(ws["g_mat"], [b.mul(tv, c_dzdw)])
        nt = b.gep(ws["dnu"], [b.mul(tv, c_dz)])
        ntp1 = b.gep(ws["dnu"], [b.mul(b.add(tv, z1), c_dz)])
        has_n = b.or_(b.icmp_signed(">", tv, z0), fix_b)
        for a in range(dz):
            ftn: Any = zf
            for r in range(dz):
                f_ra = b.load(b.gep(ft, [ir.Constant(i64, r * dz + a)]))
                ftn = b.fadd(ftn, b.fmul(f_ra, b.load(b.gep(ntp1, [ir.Constant(i64, r)]))))
            nv = b.select(has_n, b.load(b.gep(nt, [ir.Constant(i64, a)])), zf)
            idx = b.add(b.mul(tv, c_dz), ir.Constant(i64, a))
            pz = b.fadd(b.load(b.gep(ws["pdx"], [idx])), b.load(b.gep(ws["rx"], [idx])))
            v = b.fadd(b.fsub(nv, ftn), pz)
            b.store(b.call(max_fn, [b.load(atn_a), b.call(fabs_fn, [v])]), atn_a)
        for i in range(dw):
            gtn: Any = zf
            for r in range(dz):
                g_ri = b.load(b.gep(gt, [ir.Constant(i64, r * dw + i)]))
                gtn = b.fadd(gtn, b.fmul(g_ri, b.load(b.gep(ntp1, [ir.Constant(i64, r)]))))
            idx = b.add(nz_v, b.add(b.mul(tv, c_dw), ir.Constant(i64, i)))
            pw = b.fadd(b.load(b.gep(ws["pdx"], [idx])), b.load(b.gep(ws["rx"], [idx])))
            v = b.fadd(b.fneg(gtn), pw)
            b.store(b.call(max_fn, [b.load(atn_a), b.call(fabs_fn, [v])]), atn_a)
    has_ne = b.or_(b.icmp_signed(">", t_val, z0), fix_b)
    for a in range(dz):
        idx = b.add(b.mul(t_val, c_dz), ir.Constant(i64, a))
        nv = b.select(has_ne, b.load(b.gep(ws["dnu"], [idx])), zf)
        v = b.fadd(nv, b.fadd(b.load(b.gep(ws["pdx"], [idx])), b.load(b.gep(ws["rx"], [idx]))))
        b.store(b.call(max_fn, [b.load(atn_a), b.call(fabs_fn, [v])]), atn_a)
    b.cbranch(b.fcmp_ordered("<=", b.load(atn_a), b.fmul(eps_inf, dyn)), p_sup, d_chk)

    b.position_at_end(p_sup)
    b.store(zf, sup_a)
    b.store(ir.Constant(ir.IntType(1), 0), bad_a)
    if plan.fix_z0:
        for a in range(dz):
            zi = b.load(b.gep(ws["z_init"], [ir.Constant(i64, a)]))
            dn = b.load(b.gep(ws["dnu"], [ir.Constant(i64, a)]))
            b.store(b.fadd(b.load(sup_a), b.fmul(zi, dn)), sup_a)
    with emit_counted_loop(b, z0, b.mul(t_val, c_dz), 1, "ci_sc") as kv:
        cv = b.load(b.gep(ws["c_vec"], [kv]))
        dn = b.load(b.gep(ws["dnu"], [b.add(c_dz, kv)]))
        b.store(b.fadd(b.load(sup_a), b.fmul(cv, dn)), sup_a)
    noise, neg_n = b.fmul(nz_rel, dyn), b.fneg(b.fmul(nz_rel, dyn))
    for cnt, mul_p, lo_p, hi_p, tg in (
        (m_in, ws["dax_in"], ws["l_in"], ws["u_in"], "sy"),
        (n_v, ws["rx"], ws["lx_all"], ws["ux_all"], "sz"),
    ):
        with emit_counted_loop(b, z0, cnt, 1, f"ci_{tg}") as kv:
            v = b.load(b.gep(mul_p, [kv]))
            gt_b, lc_b, lt_b, nx_b = (
                fn.append_basic_block(f"ci_{tg}_{s}") for s in ("g", "c", "l", "n")
            )
            b.cbranch(b.fcmp_ordered(">", v, noise), gt_b, lc_b)
            b.position_at_end(gt_b)
            uv = b.load(b.gep(hi_p, [kv]))
            fu = emit_is_finite(b, mod, uv, dt)
            b.store(b.select(fu, b.fadd(b.load(sup_a), b.fmul(uv, v)), b.load(sup_a)), sup_a)
            b.store(b.select(fu, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
            b.branch(nx_b)
            b.position_at_end(lc_b)
            b.cbranch(b.fcmp_ordered("<", v, neg_n), lt_b, nx_b)
            b.position_at_end(lt_b)
            lv = b.load(b.gep(lo_p, [kv]))
            fl = emit_is_finite(b, mod, lv, dt)
            b.store(b.select(fl, b.fadd(b.load(sup_a), b.fmul(lv, v)), b.load(sup_a)), sup_a)
            b.store(b.select(fl, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
            b.branch(nx_b)
            b.position_at_end(nx_b)
    p_lim = b.fneg(b.fmul(eps_inf, dyn))
    p_ok = b.and_(b.not_(b.load(bad_a)), b.fcmp_ordered("<", b.load(sup_a), p_lim))
    b.cbranch(p_ok, p_hit, d_chk)

    b.position_at_end(p_hit)
    b.store(ir.Constant(i32, 2), rc_a)
    b.branch(fin_p)

    b.position_at_end(d_chk)
    b.store(zf, dyn_a)
    with emit_counted_loop(b, z0, n_v, 1, "ci_dx") as jv:
        dxv = b.call(fabs_fn, [b.load(b.gep(ws["dx"], [jv]))])
        b.store(b.call(max_fn, [b.load(dyn_a), dxv]), dyn_a)
    dxn = b.load(dyn_a)
    d_go, d_rec = fn.append_basic_block("ci_dg"), fn.append_basic_block("ci_dr")
    b.cbranch(b.fcmp_ordered(">", dxn, tiny), d_go, o_upd)

    b.position_at_end(d_go)
    dz_p, dw_p = ws["dx"], b.gep(ws["dx"], [nz_v])
    pdz_p, pdw_p = ws["pdx"], b.gep(ws["pdx"], [nz_v])
    emit_chain_p_matvec(
        b, t_val, dz, dw, ws["q_base"], ws["s_base"], ws["r_base"], dz_p, dw_p, pdz_p, pdw_p,
        dt, "cid",
    )
    b.store(zf, atn_a)
    with emit_counted_loop(b, z0, n_v, 1, "ci_pd") as jv:
        pdv = b.call(fabs_fn, [b.load(b.gep(ws["pdx"], [jv]))])
        b.store(b.call(max_fn, [b.load(atn_a), pdv]), atn_a)
    qdx = emit_vec_dot(b, ws["q_all"], ws["dx"], n_v, dt, "ci_qdx")
    dtol = b.fmul(eps_inf, dxn)
    d_ok = b.and_(b.fcmp_ordered("<=", b.load(atn_a), dtol), b.fcmp_ordered("<", qdx, b.fneg(dtol)))
    b.cbranch(d_ok, d_rec, o_upd)

    b.position_at_end(d_rec)
    b.store(ir.Constant(ir.IntType(1), 0), bad_a)
    if plan.fix_z0:
        for a in range(dz):
            v = b.call(fabs_fn, [b.load(b.gep(dz_p, [ir.Constant(i64, a)]))])
            b.store(b.or_(b.load(bad_a), b.fcmp_ordered(">", v, dtol)), bad_a)
    with emit_counted_loop(b, z0, t_val, 1, "ci_dy") as tv:
        zt, ztp1 = b.gep(dz_p, [b.mul(tv, c_dz)]), b.gep(dz_p, [b.mul(b.add(tv, z1), c_dz)])
        wt = b.gep(dw_p, [b.mul(tv, c_dw)])
        ft, gt = b.gep(ws["f_mat"], [b.mul(tv, c_dz2)]), b.gep(ws["g_mat"], [b.mul(tv, c_dzdw)])
        for a in range(dz):
            acc: Any = zf
            for c in range(dz):
                fv = b.load(b.gep(ft, [ir.Constant(i64, a * dz + c)]))
                acc = b.fadd(acc, b.fmul(fv, b.load(b.gep(zt, [ir.Constant(i64, c)]))))
            for i in range(dw):
                gv = b.load(b.gep(gt, [ir.Constant(i64, a * dw + i)]))
                acc = b.fadd(acc, b.fmul(gv, b.load(b.gep(wt, [ir.Constant(i64, i)]))))
            df = b.call(fabs_fn, [b.fsub(b.load(b.gep(ztp1, [ir.Constant(i64, a)])), acc)])
            b.store(b.or_(b.load(bad_a), b.fcmp_ordered(">", df, dtol)), bad_a)
    emit_chain_ineq_ax(
        b, plan, t_val, dz_p, dw_p, st_c_p, st_d_p, tm_c_p, in_c_p, ws["dax_in"], "cia"
    )
    neg_dt = b.fneg(dtol)
    for cnt, val_p, lo_p, hi_p, tg in (
        (m_in, ws["dax_in"], ws["l_in"], ws["u_in"], "rm"),
        (n_v, ws["dx"], ws["lx_all"], ws["ux_all"], "rn"),
    ):
        with emit_counted_loop(b, z0, cnt, 1, f"ci_{tg}") as kv:
            vd = b.load(b.gep(val_p, [kv]))
            fu = emit_is_finite(b, mod, b.load(b.gep(hi_p, [kv])), dt)
            fl = emit_is_finite(b, mod, b.load(b.gep(lo_p, [kv])), dt)
            bu = b.and_(fu, b.fcmp_ordered(">", vd, dtol))
            bl = b.and_(fl, b.fcmp_ordered("<", vd, neg_dt))
            b.store(b.or_(b.load(bad_a), b.or_(bu, bl)), bad_a)
    b.cbranch(b.not_(b.load(bad_a)), d_hit, o_upd)

    b.position_at_end(d_hit)
    b.store(ir.Constant(i32, 3), rc_a)
    b.branch(fin_p)


__all__ = ["emit_chain_fused_inner_loop", "emit_chain_infeas_check"]
