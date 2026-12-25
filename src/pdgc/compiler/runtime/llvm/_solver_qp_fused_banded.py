from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPBandedPlan
from ._banded_ldl_emit import emit_banded_block_ldl_factor_fn, emit_banded_block_ldl_solve_fn
from ._ir_kit import emit_counted_loop
from ._solver_common import (
    emit_is_finite,
    emit_vec_axpy,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_scale,
    emit_vec_sub,
)
from ._solver_qp_fused_banded_ops import (
    build_banded_ws,
    emit_banded_active_kkt,
    emit_banded_eval_and_init,
    emit_banded_spmv_fn,
    qp_fused_banded_workspace_bytes,
)
from ._solver_qp_fused_infeas import emit_fused_infeas_check_fn
from ._solver_qp_fused_ops import (
    emit_box_active_update,
    emit_fused_residuals_fn,
    emit_local_ineqs_active_grad,
    emit_local_ineqs_at_vec,
    emit_local_ineqs_ax,
)
from ._sparse_qp_ops import emit_qp_1d_linesearch_fn
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_fused_banded_module(
    plan: QPBandedPlan,
    *,
    entry_name: str = "pdgc_qp_fused_banded",
) -> ir.Module:
    dt = plan.dtype
    f32 = dt == np.dtype(np.float32)
    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i8pp, i64p, tp, f64p = (
        i8.as_pointer(), i8.as_pointer().as_pointer(), i64.as_pointer(),
        ty.as_pointer(), f64.as_pointer(),
    )
    d_x, b_bw = plan.block_size, plan.half_bandwidth
    band_stride = (b_bw + 1) * d_x * d_x

    mod = ir.Module(name=f"pdgc_{entry_name}")
    base_fn = emit_kernel_into_module(mod, plan.base_eval_ir, fn_name="__qp_b_base", internal=True)
    loc_fns = [
        emit_kernel_into_module(mod, kir_i, fn_name=f"__qp_b_loc_{i}", internal=True)
        for i, kir_i in enumerate(plan.local_eval_irs)
    ]
    bnd_fn = (
        emit_kernel_into_module(mod, plan.bounds_eval_ir, fn_name="__qp_b_bnd", internal=True)
        if plan.bounds_eval_ir is not None
        else None
    )
    spmv_fn = emit_banded_spmv_fn(mod, d_x, b_bw, dt)
    fac_fn = emit_banded_block_ldl_factor_fn(
        mod, d_x, b_bw, dt, fn_name="__qp_b_fac", internal=True
    )
    sol_fn = emit_banded_block_ldl_solve_fn(
        mod, d_x, b_bw, dt, fn_name="__qp_b_sol", internal=True
    )
    ls_fn = emit_qp_1d_linesearch_fn(mod, dt, fn_name="__qp_b_ls", internal=True)
    res_fn = emit_fused_residuals_fn(mod, dt, fn_name="__qp_b_res")
    inf_fn = emit_fused_infeas_check_fn(mod, dt, fn_name="__qp_b_inf")

    fnty = ir.FunctionType(
        i32,
        [
            i64p, i8pp, tp, tp, tp, tp, tp, i8p, i8p, i8p, i64,
            i32, i32, i32, f64, f64, f64, f64, f64, f64p,
        ],
    )
    fn = ir.Function(mod, fnty, name=entry_name)
    (
        sym_arg, theta_ptrs, lx_const, ux_const, x_io, y_io, z_io, act_in_out, act_bx_out,
        ws_arg, ws_bytes, max_out, max_in, ruiz_it, eps_a_d, eps_r_d, sig_d, rho_d, _dlt_d,
        stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f, half_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0), llvm_const(dt, 0.5)
    eps_reg = llvm_const(dt, 1e-7 if f32 else 1e-13)
    sig_min = llvm_const(dt, 1e-6 if f32 else 1e-9)
    rho_min, rho_max = llvm_const(dt, 1e-6), llvm_const(dt, 1e5 if f32 else 1e8)
    ea, er, sig0, rho0 = (
        b.fptrunc(v, ty) if f32 else v for v in (eps_a_d, eps_r_d, sig_d, rho_d)
    )
    fabs_fn = mod.declare_intrinsic("llvm.fabs", [ty])
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = mod.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(plan.sym_dims)
    }
    v_val = sym_vals[plan.vertex_dim]
    n_v = b.mul(v_val, ir.Constant(i64, d_x))
    e_counts = [z1 if t.batch_dim is None else sym_vals[t.batch_dim] for t in plan.local_terms]
    m_tot: Any = z0
    a_counts: list[Any] = []
    for t, ec in zip(plan.local_terms, e_counts):
        m_tot = b.add(m_tot, b.mul(ec, ir.Constant(i64, t.res_dim)))
        ac = b.mul(ec, ir.Constant(i64, t.res_dim * t.local_dim))
        a_counts.append(b.select(b.icmp_signed(">", ac, z0), ac, z1))
    v_c = b.select(b.icmp_signed(">", v_val, z0), v_val, z1)
    n_c = b.select(b.icmp_signed(">", n_v, z0), n_v, z1)
    m_c = b.select(b.icmp_signed(">", m_tot, z0), m_tot, z1)
    band_raw = b.mul(v_val, ir.Constant(i64, band_stride))
    band_c = b.select(b.icmp_signed(">", band_raw, z0), band_raw, z1)
    ws, req_top = build_banded_ws(plan, v_c, n_c, m_c, band_c, a_counts).emit_slices(b, ws_arg)

    rc_a, fac_ok_a = b.alloca(i32), b.alloca(i32)
    oit_a, iit_a = b.alloca(i64), b.alloca(i64)
    c_sc_a, sig_c, rho_c, prev_pr, obj_a, pr_a, dr_a = (b.alloca(ty) for _ in range(7))
    prev_par, res_buf = b.alloca(ty, size=2), b.alloca(ty, size=5)
    for slot, val in (
        (rc_a, ir.Constant(i32, 4)), (fac_ok_a, ir.Constant(i32, 0)), (oit_a, z0), (iit_a, z0),
        (c_sc_a, one_f), (sig_c, b.call(max_fn, [sig0, sig_min])),
        (rho_c, b.call(min_fn, [b.call(max_fn, [rho0, rho_min]), rho_max])),
        (prev_pr, llvm_const(dt, float("inf"))), (obj_a, zf), (pr_a, zf), (dr_a, zf),
    ):
        b.store(val, slot)

    fin_bb, err_b_bb, ok_ws = (fn.append_basic_block(s) for s in ("fin", "errb", "okws"))
    b.cbranch(b.icmp_signed("<", ws_bytes, req_top), fin_bb, ok_ws)
    b.position_at_end(err_b_bb)
    b.store(ir.Constant(i32, 5), rc_a)
    b.branch(fin_bb)

    b.position_at_end(ok_ws)
    tail_ws, tail_b = b.gep(ws_arg, [req_top]), b.sub(ws_bytes, req_top)
    lx_p, ux_p, a_ptrs = emit_banded_eval_and_init(
        b, mod, plan, sym_vals, v_val, n_v, m_tot, band_raw, e_counts, base_fn, loc_fns, bnd_fn,
        theta_ptrs, lx_const, ux_const, x_io, y_io, z_io, ws, tail_ws, tail_b, ruiz_it, c_sc_a,
        rc_a, obj_a, fin_bb, err_b_bb,
    )

    c_sc = b.load(c_sc_a)
    b.call(spmv_fn, [v_val, ws["band_base"], ws["xs"], ws["px"]])
    emit_local_ineqs_ax(
        b, plan.local_terms, e_counts, a_ptrs, ws["xs"], ws["ax"], d_x, v_val, theta_ptrs, dt, "ax0"
    )
    emit_local_ineqs_at_vec(
        b, plan.local_terms, e_counts, a_ptrs, ws["ys"], ws["aty"], d_x, v_val, theta_ptrs, dt,
        "at0",
    )
    b.call(res_fn, [
        n_v, m_tot, ws["xs"], ws["ys"], ws["zs"], ws["px"], ws["ax"], ws["aty"], ws["q_base"],
        ws["l_loc"], ws["u_loc"], lx_p, ux_p, ws["ey_sc"], c_sc, res_buf,
    ])
    pr0, cp0, dr0, ps0, ds0 = (b.load(b.gep(res_buf, [ir.Constant(i64, i)])) for i in range(5))
    b.store(pr0, pr_a)
    b.store(dr0, dr_a)
    b.store(b.call(max_fn, [pr0, cp0]), prev_pr)
    b.store(ir.Constant(i32, 0), rc_a)
    cv0 = b.and_(
        b.fcmp_ordered("<=", b.call(max_fn, [pr0, cp0]), b.fadd(ea, b.fmul(er, ps0))),
        b.fcmp_ordered("<=", dr0, b.fadd(ea, b.fmul(er, ds0))),
    )
    out_c, out_b, out_mx, fin_p = (fn.append_basic_block(s) for s in ("oc", "ob", "omx", "finp"))
    b.cbranch(cv0, fin_p, out_c)

    b.position_at_end(out_c)
    b.cbranch(b.icmp_signed("<", b.load(oit_a), b.sext(max_out, i64)), out_b, out_mx)
    b.position_at_end(out_mx)
    b.store(ir.Constant(i32, 1), rc_a)
    b.branch(fin_p)

    b.position_at_end(out_b)
    sig_v, rho_v = b.load(sig_c), b.load(rho_c)
    oerr = b.call(max_fn, [b.load(prev_pr), b.load(dr_a)])
    tol_lo = b.fmul(llvm_const(dt, 1e-6 if f32 else 1e-13), c_sc)
    tol_hi = b.fmul(
        b.call(min_fn, [llvm_const(dt, 1e-3), b.fmul(llvm_const(dt, 0.05), oerr)]), c_sc
    )
    in_tol = b.call(max_fn, [tol_lo, tol_hi])
    in_c, in_b, in_ck, in_fc, in_sl, in_up, in_d = (
        fn.append_basic_block(s) for s in ("ic", "ib", "ik", "if", "is", "iu", "id")
    )
    b.branch(in_c)
    b.position_at_end(in_c)
    ii = b.phi(i64)
    ii.add_incoming(z0, out_b)
    b.cbranch(b.icmp_signed("<", ii, b.sext(max_in, i64)), in_b, in_d)

    b.position_at_end(in_b)
    emit_local_ineqs_active_grad(
        b, plan.local_terms, e_counts, a_ptrs, ws["ax"], ws["ybar"], ws["l_loc"], ws["u_loc"],
        ws["ys"], act_in_out, ws["aty"], rho_v, d_x, v_val, theta_ptrs, dt, "ag",
    )
    emit_box_active_update(
        b, n_v, ws["xs"], ws["zbar"], lx_p, ux_p, ws["zs"], act_bx_out, rho_v, dt, "bx"
    )
    serr_a = b.alloca(ty)
    b.store(zf, serr_a)
    with emit_counted_loop(b, z0, n_v, 1, "rx_l") as jv:
        pv = b.fadd(b.load(b.gep(ws["px"], [jv])), b.load(b.gep(ws["q_base"], [jv])))
        dx_b = b.fsub(b.load(b.gep(ws["xs"], [jv])), b.load(b.gep(ws["xbar"], [jv])))
        az = b.fadd(b.load(b.gep(ws["aty"], [jv])), b.load(b.gep(ws["zs"], [jv])))
        rv = b.fadd(b.fadd(pv, b.fmul(sig_v, dx_b)), az)
        b.store(rv, b.gep(ws["rx"], [jv]))
        b.store(b.call(max_fn, [b.load(serr_a), b.call(fabs_fn, [rv])]), serr_a)
    b.cbranch(b.fcmp_ordered("<=", b.load(serr_a), in_tol), in_d, in_ck)

    b.position_at_end(in_ck)
    nf_a = b.alloca(ir.IntType(1))
    same_p = b.and_(
        b.icmp_signed("!=", b.load(fac_ok_a), ir.Constant(i32, 0)),
        b.and_(
            b.fcmp_ordered("==", sig_v, b.load(b.gep(prev_par, [z0]))),
            b.fcmp_ordered("==", rho_v, b.load(b.gep(prev_par, [z1]))),
        ),
    )
    b.store(b.not_(same_p), nf_a)
    with emit_counted_loop(b, z0, m_tot, 1, "cm_a") as iv:
        dm = b.icmp_signed(
            "!=", b.load(b.gep(act_in_out, [iv])), b.load(b.gep(ws["p_act_in"], [iv]))
        )
        b.store(b.or_(b.load(nf_a), dm), nf_a)
    with emit_counted_loop(b, z0, n_v, 1, "cn_a") as jv:
        dn = b.icmp_signed(
            "!=", b.load(b.gep(act_bx_out, [jv])), b.load(b.gep(ws["p_act_bx"], [jv]))
        )
        b.store(b.or_(b.load(nf_a), dn), nf_a)
    b.cbranch(b.load(nf_a), in_fc, in_sl)

    b.position_at_end(in_fc)
    emit_banded_active_kkt(
        b, plan, e_counts, a_ptrs, act_in_out, rho_v, ws["band_base"], ws["band_work"],
        v_val, theta_ptrs,
    )
    with emit_counted_loop(b, z0, n_v, 1, "ds_l") as jv:
        ab = b.icmp_signed("!=", b.load(b.gep(act_bx_out, [jv])), ir.Constant(i8, 0))
        b.store(b.fadd(sig_v, b.select(ab, rho_v, zf)), b.gep(ws["dshift"], [jv]))
    fst = b.call(
        fac_fn,
        [v_val, ws["band_work"], ws["dshift"], ws["blk_sgn"], eps_reg, eps_reg, tail_ws, tail_b],
    )
    fac_ok_b = fn.append_basic_block("fok")
    b.cbranch(b.icmp_signed("==", fst, ir.Constant(i32, 0)), fac_ok_b, fin_bb)
    b.position_at_end(fac_ok_b)
    emit_vec_copy(b, act_in_out, ws["p_act_in"], m_tot, "sai")
    emit_vec_copy(b, act_bx_out, ws["p_act_bx"], n_v, "sab")
    b.store(sig_v, b.gep(prev_par, [z0]))
    b.store(rho_v, b.gep(prev_par, [z1]))
    b.store(ir.Constant(i32, 1), fac_ok_a)
    b.branch(in_sl)

    b.position_at_end(in_sl)
    emit_vec_scale(b, ws["dx"], ws["rx"], llvm_const(dt, -1.0), n_v, "nrx")
    b.call(sol_fn, [v_val, ws["dx"], tail_ws])
    b.store(b.add(b.load(iit_a), z1), iit_a)
    b.call(spmv_fn, [v_val, ws["band_base"], ws["dx"], ws["pdx"]])
    emit_local_ineqs_ax(
        b, plan.local_terms, e_counts, a_ptrs, ws["dx"], ws["dax"], d_x, v_val, theta_ptrs, dt,
        "adx",
    )
    c0_a = b.alloca(ty)
    b.store(zf, c0_a)
    with emit_counted_loop(b, z0, n_v, 1, "lc0") as jv:
        dx_b = b.fsub(b.load(b.gep(ws["xs"], [jv])), b.load(b.gep(ws["xbar"], [jv])))
        gj = b.fadd(
            b.fadd(b.load(b.gep(ws["px"], [jv])), b.load(b.gep(ws["q_base"], [jv]))),
            b.fmul(sig_v, dx_b),
        )
        b.store(b.fadd(b.load(c0_a), b.fmul(b.load(b.gep(ws["dx"], [jv])), gj)), c0_a)
    a0_v = b.fadd(
        emit_vec_dot(b, ws["dx"], ws["pdx"], n_v, dt, "lpp"),
        b.fmul(sig_v, emit_vec_dot(b, ws["dx"], ws["dx"], n_v, dt, "lxx")),
    )
    ls_go = fn.append_basic_block("lsg")
    b.cbranch(b.and_(emit_is_finite(b, mod, a0_v, dt), b.fcmp_ordered(">", a0_v, zf)), ls_go, in_d)
    b.position_at_end(ls_go)
    alp = b.call(ls_fn, [
        n_v, m_tot, b.load(c0_a), a0_v, one_f, rho_v, rho_v, ws["xs"], ws["dx"], ws["zbar"],
        lx_p, ux_p, ws["ax"], ws["dax"], ws["ybar"], ws["l_loc"], ws["u_loc"], ws["is_eq_z"],
    ])
    b.cbranch(b.and_(emit_is_finite(b, mod, alp, dt), b.fcmp_ordered(">", alp, zf)), in_up, in_d)

    b.position_at_end(in_up)
    emit_vec_axpy(b, ws["xs"], alp, ws["dx"], n_v, "ux")
    emit_vec_axpy(b, ws["px"], alp, ws["pdx"], n_v, "upx")
    emit_vec_axpy(b, ws["ax"], alp, ws["dax"], m_tot, "uax")
    ii.add_incoming(b.add(ii, z1), b.block)
    b.branch(in_c)

    b.position_at_end(in_d)
    b.store(b.add(b.load(oit_a), z1), oit_a)
    b.call(spmv_fn, [v_val, ws["band_base"], ws["xs"], ws["px"]])
    emit_local_ineqs_ax(
        b, plan.local_terms, e_counts, a_ptrs, ws["xs"], ws["ax"], d_x, v_val, theta_ptrs, dt, "axf"
    )
    emit_local_ineqs_active_grad(
        b, plan.local_terms, e_counts, a_ptrs, ws["ax"], ws["ybar"], ws["l_loc"], ws["u_loc"],
        ws["ys"], act_in_out, ws["aty"], rho_v, d_x, v_val, theta_ptrs, dt, "agf",
    )
    emit_box_active_update(
        b, n_v, ws["xs"], ws["zbar"], lx_p, ux_p, ws["zs"], act_bx_out, rho_v, dt, "bxf"
    )
    b.call(res_fn, [
        n_v, m_tot, ws["xs"], ws["ys"], ws["zs"], ws["px"], ws["ax"], ws["aty"], ws["q_base"],
        ws["l_loc"], ws["u_loc"], lx_p, ux_p, ws["ey_sc"], c_sc, res_buf,
    ])
    pr_v, cp_v, dr_v, ps_v, ds_v = (b.load(b.gep(res_buf, [ir.Constant(i64, i)])) for i in range(5))
    pc_v = b.call(max_fn, [pr_v, cp_v])
    ptol, dtol = b.fadd(ea, b.fmul(er, ps_v)), b.fadd(ea, b.fmul(er, ds_v))
    b.store(pr_v, pr_a)
    b.store(dr_v, dr_a)
    b.store(ir.Constant(i32, 0), rc_a)
    o_inf, ic_run, o_upd = (fn.append_basic_block(s) for s in ("oinf", "icr", "oupd"))
    conv = b.and_(b.fcmp_ordered("<=", pc_v, ptol), b.fcmp_ordered("<=", dr_v, dtol))
    b.cbranch(conv, fin_p, o_inf)

    b.position_at_end(o_inf)
    b.cbranch(b.icmp_signed(">=", b.load(oit_a), ir.Constant(i64, 2)), ic_run, o_upd)
    b.position_at_end(ic_run)
    emit_vec_sub(b, ws["wn1"], ws["xs"], ws["xbar"], n_v, "idx")
    emit_vec_sub(b, ws["wm1"], ws["ys"], ws["ybar"], m_tot, "idy")
    emit_vec_sub(b, ws["wn2"], ws["zs"], ws["zbar"], n_v, "idz")
    b.call(spmv_fn, [v_val, ws["band_base"], ws["wn1"], ws["pdx"]])
    emit_local_ineqs_ax(
        b, plan.local_terms, e_counts, a_ptrs, ws["wn1"], ws["dax"], d_x, v_val, theta_ptrs, dt,
        "iadx",
    )
    emit_local_ineqs_at_vec(
        b, plan.local_terms, e_counts, a_ptrs, ws["wm1"], ws["rx"], d_x, v_val, theta_ptrs, dt,
        "iaty",
    )
    irc = b.call(inf_fn, [
        n_v, m_tot, ws["q_base"], ws["l_loc"], ws["u_loc"], lx_p, ux_p,
        ws["wn1"], ws["wm1"], ws["wn2"], ws["pdx"], ws["dax"], ws["rx"], ws["ey_sc"], c_sc,
    ])
    b.store(irc, rc_a)
    b.cbranch(b.icmp_signed("!=", irc, ir.Constant(i32, 0)), fin_p, o_upd)

    b.position_at_end(o_upd)
    emit_vec_copy(b, ws["xs"], ws["xbar"], n_v, "ubx")
    emit_vec_copy(b, ws["ys"], ws["ybar"], m_tot, "uby")
    emit_vec_copy(b, ws["zs"], ws["zbar"], n_v, "ubz")
    inc_p = b.and_(
        b.fcmp_ordered(">", pc_v, b.fmul(llvm_const(dt, 0.25), b.load(prev_pr))),
        b.fcmp_ordered(">", pc_v, ptol),
    )
    rn = b.call(min_fn, [b.fmul(rho_v, llvm_const(dt, 10.0)), rho_max])
    dec_s = b.and_(b.fcmp_ordered("<=", pc_v, ptol), b.fcmp_ordered(">", dr_v, dtol))
    sn = b.call(max_fn, [b.fmul(sig_v, llvm_const(dt, 0.1)), sig_min])
    b.store(b.select(inc_p, rn, rho_v), rho_c)
    b.store(b.select(dec_s, sn, sig_v), sig_c)
    b.store(pc_v, prev_pr)
    b.branch(out_c)

    b.position_at_end(fin_p)
    inv_c = b.fdiv(one_f, c_sc)
    with emit_counted_loop(b, z0, n_v, 1, "un_xz") as jv:
        b.store(b.load(b.gep(ws["xs"], [jv])), b.gep(x_io, [jv]))
        b.store(b.fmul(b.load(b.gep(ws["zs"], [jv])), inv_c), b.gep(z_io, [jv]))
    with emit_counted_loop(b, z0, m_tot, 1, "un_y") as iv:
        ei = b.load(b.gep(ws["ey_sc"], [iv]))
        b.store(b.fmul(b.load(b.gep(ws["ys"], [iv])), b.fmul(ei, inv_c)), b.gep(y_io, [iv]))
    obj_s = b.fadd(
        b.fmul(half_f, emit_vec_dot(b, ws["xs"], ws["px"], n_v, dt, "objp")),
        emit_vec_dot(b, ws["q_base"], ws["xs"], n_v, dt, "objq"),
    )
    b.store(b.fadd(b.fmul(obj_s, inv_c), b.load(ws["c0"])), obj_a)
    b.branch(fin_bb)

    b.position_at_end(fin_bb)
    for i_s, slot in ((0, obj_a), (1, pr_a), (2, dr_a), (5, rho_c)):
        v_s = b.load(slot)
        b.store(b.fpext(v_s, f64) if f32 else v_s, b.gep(stats_p, [ir.Constant(i64, i_s)]))
    for i_s, slot in ((3, oit_a), (4, iit_a)):
        b.store(b.sitofp(b.load(slot), f64), b.gep(stats_p, [ir.Constant(i64, i_s)]))
    b.ret(b.load(rc_a))
    return mod


__all__ = ["qp_fused_banded_workspace_bytes", "emit_qp_fused_banded_module"]
