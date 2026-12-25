from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPSparsePlan
from ._ir_kit import emit_counted_loop
from ._solver_common import emit_vec_copy, emit_vec_dot, emit_vec_sub
from ._solver_lm_pcg import emit_csc_sym_spmv_fn
from ._solver_qp_fused_infeas import emit_fused_infeas_check_fn
from ._solver_qp_fused_ops import (
    emit_box_active_update,
    emit_fused_residuals_fn,
    emit_local_ineqs_active_grad,
    emit_local_ineqs_at_vec,
    emit_local_ineqs_ax,
)
from ._solver_qp_fused_sparse_setup import (
    build_sparse_fused_ws,
    emit_sparse_fused_eval_and_init,
    emit_sparse_saddle_active,
    qp_fused_sparse_workspace_bytes,
)
from ._solver_qp_fused_sparse_ssn import emit_sparse_fused_inner_loop
from ._sparse_ldl_emit import emit_qdldl_solve_fn, emit_sqd_qdldl_factor_fn
from ._sparse_qp_ops import emit_csc_spmv_fn, emit_csc_spmv_t_fn, emit_qp_1d_linesearch_fn
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_fused_sparse_module(
    plan: QPSparsePlan,
    *,
    entry_name: str = "pdgc_qp_fused_sparse",
) -> ir.Module:
    dt, d_x = plan.dtype, plan.block_size
    f32 = dt == np.dtype(np.float32)
    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i8pp, i64p, tp, f64p = (
        i8.as_pointer(), i8.as_pointer().as_pointer(), i64.as_pointer(),
        ty.as_pointer(), f64.as_pointer(),
    )

    mod = ir.Module(name=f"pdgc_{entry_name}")
    base_fn = emit_kernel_into_module(mod, plan.base_eval_ir, fn_name="__qp_s_base", internal=True)
    loc_fns = [
        emit_kernel_into_module(mod, kir_i, fn_name=f"__qp_s_loc_{i}", internal=True)
        for i, kir_i in enumerate(plan.local_eval_irs)
    ]
    sad_fns = [
        emit_kernel_into_module(mod, kir_i, fn_name=f"__qp_s_sad_{i}", internal=True)
        for i, kir_i in enumerate(plan.saddle_eval_irs)
    ]
    bnd_fn = (
        emit_kernel_into_module(mod, plan.bounds_eval_ir, fn_name="__qp_s_bnd", internal=True)
        if plan.bounds_eval_ir is not None
        else None
    )
    sym_spmv = emit_csc_sym_spmv_fn(mod, dt, "__qp_s_pspmv", internal=True)
    spmv = emit_csc_spmv_fn(mod, dt, "__qp_s_spmv", internal=True)
    spmv_t = emit_csc_spmv_t_fn(mod, dt, "__qp_s_spmvt", internal=True)
    sqd_fac = emit_sqd_qdldl_factor_fn(mod, dt, "__qp_s_fac", internal=True)
    qd_sol = emit_qdldl_solve_fn(mod, dt, "__qp_s_sol", internal=True)
    ls_fn = emit_qp_1d_linesearch_fn(mod, dt, "__qp_s_ls", internal=True)
    res_fn = emit_fused_residuals_fn(mod, dt, "__qp_s_res")
    inf_fn = emit_fused_infeas_check_fn(mod, dt, "__qp_s_inf")

    fnty = ir.FunctionType(
        i32,
        [
            i64p, i8pp, i8pp, i8pp, i8pp,
            i64, i64, i64, i64, i64,
            i64p, i64p, i64p, i64p,
            i64p, i64p, i64p, i64p, i64p, i64p, i8p, i64p, i64p, i64p,
            tp, tp, tp, tp, tp, i8p, i8p,
            i8p, i64, i32, i32, i32, f64, f64, f64, f64, f64, f64p,
        ],
    )
    fn = ir.Function(mod, fnty, name=entry_name)
    (
        sym_arg, base_in_ptrs, theta_ptrs, loc_smap_ptrs, sad_smap_ptrs,
        p_nnz, p_buf_sz, a_nnz, kkt_nnz, kkt_lnnz,
        p_ap, p_ai, a_ap, a_ai,
        kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_perm, kkt_sgn, p_to_k, a_to_k, a_row,
        lx_const, ux_const, x_io, y_io, z_io, act_in_out, act_bx_out,
        ws_arg, ws_bytes, max_out, max_in, _ruiz_it, ea_d, er_d, sig_d, rho_d, del_d, stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f, half_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0), llvm_const(dt, 0.5)
    eps_reg = llvm_const(dt, 1e-7 if f32 else 1e-13)
    sig_min = llvm_const(dt, 1e-6 if f32 else 1e-9)
    del_min = llvm_const(dt, 1e-5 if f32 else 1e-9)
    rho_min, rho_max = llvm_const(dt, 1e-6), llvm_const(dt, 1e5 if f32 else 1e8)
    ea, er, sig0, rho0, del0 = (
        b.fptrunc(v, ty) if f32 else v for v in (ea_d, er_d, sig_d, rho_d, del_d)
    )
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = mod.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(plan.sym_dims)
    }
    sym_vals[plan.h_len_sym] = p_buf_sz
    v_val = sym_vals[plan.vertex_dim]
    n_v = b.mul(v_val, ir.Constant(i64, d_x))
    e_loc = [z1 if t.batch_dim is None else sym_vals[t.batch_dim] for t in plan.local_terms]
    e_sad = [z1 if t.batch_dim is None else sym_vals[t.batch_dim] for t in plan.saddle_terms]
    m_sad: Any = z0
    m_loc: Any = z0
    sad_ac: list[Any] = []
    loc_ac: list[Any] = []
    for t, ec in zip(plan.saddle_terms, e_sad):
        m_sad = b.add(m_sad, b.mul(ec, ir.Constant(i64, t.res_dim)))
        ac = (
            b.mul(v_val, ir.Constant(i64, t.res_dim * d_x))
            if t.is_global
            else b.mul(ec, ir.Constant(i64, t.res_dim * t.local_dim))
        )
        sad_ac.append(b.select(b.icmp_signed(">", ac, z0), ac, z1))
    for t, ec in zip(plan.local_terms, e_loc):
        m_loc = b.add(m_loc, b.mul(ec, ir.Constant(i64, t.res_dim)))
        ac = b.mul(ec, ir.Constant(i64, t.res_dim * t.local_dim))
        loc_ac.append(b.select(b.icmp_signed(">", ac, z0), ac, z1))
    m_tot, n_tot = b.add(m_sad, m_loc), b.add(n_v, m_sad)
    n_c, ms_c, mt_c, nt_c, p_c, a_c, kn_c, kl_c = (
        b.select(b.icmp_signed(">", c, z0), c, z1)
        for c in (n_v, m_sad, m_tot, n_tot, p_buf_sz, a_nnz, b.add(kkt_nnz, z1), kkt_lnnz)
    )
    ws, req_top = build_sparse_fused_ws(
        plan, n_c, ms_c, mt_c, nt_c, p_c, a_c, kn_c, kl_c, loc_ac, sad_ac
    ).emit_slices(b, ws_arg)

    rc_a, fac_ok_a = b.alloca(i32), b.alloca(i32)
    oit_a, iit_a = b.alloca(i64), b.alloca(i64)
    sig_c, rho_c, del_c, prev_pr, obj_a, pr_a, dr_a = (b.alloca(ty) for _ in range(7))
    prev_par, res_buf = b.alloca(ty, size=3), b.alloca(ty, size=5)
    for slot, val in (
        (rc_a, ir.Constant(i32, 4)), (fac_ok_a, ir.Constant(i32, 0)), (oit_a, z0), (iit_a, z0),
        (sig_c, b.call(max_fn, [sig0, sig_min])),
        (rho_c, b.call(min_fn, [b.call(max_fn, [rho0, rho_min]), rho_max])),
        (del_c, b.call(min_fn, [b.call(max_fn, [del0, del_min]), one_f])),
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
    lx_p, ux_p, all_leaves = emit_sparse_fused_eval_and_init(
        b, mod, plan, sym_vals, v_val, n_v, m_tot, a_nnz, e_sad, e_loc, base_fn, sad_fns,
        loc_fns, bnd_fn, base_in_ptrs, theta_ptrs, sad_smap_ptrs, lx_const, ux_const,
        x_io, y_io, z_io, ws, tail_ws, tail_b, rc_a, obj_a, fin_bb, err_b_bb,
    )

    loc_a_ptrs = [ws[f"a_loc_{i}"] for i in range(len(plan.local_terms))]
    l_smap_i32 = [
        b.bitcast(b.load(b.gep(loc_smap_ptrs, [ir.Constant(i64, i)])), i32.as_pointer())
        for i in range(len(plan.local_terms))
    ]
    ax_loc_p, ys_loc_p = b.gep(ws["ax"], [m_sad]), b.gep(ws["ys"], [m_sad])
    ybar_loc_p = b.gep(ws["ybar"], [m_sad])
    l_loc_p, u_loc_p = b.gep(ws["l_all"], [m_sad]), b.gep(ws["u_all"], [m_sad])
    act_loc_p = b.gep(ws["act_all"], [m_sad])

    def _eval_ax(x_vec: Any, ax_vec: Any, tg: str) -> None:
        b.call(spmv, [m_sad, n_v, a_ap, a_ai, ws["a_ax"], x_vec, ax_vec])
        emit_local_ineqs_ax(
            b, plan.local_terms, e_loc, loc_a_ptrs, x_vec, b.gep(ax_vec, [m_sad]),
            d_x, v_val, theta_ptrs, dt, tg,
        )

    def _eval_aty(y_vec: Any, aty_vec: Any, tg: str) -> None:
        b.call(spmv_t, [m_sad, n_v, a_ap, a_ai, ws["a_ax"], y_vec, aty_vec])
        emit_local_ineqs_at_vec(
            b, plan.local_terms, e_loc, loc_a_ptrs, b.gep(y_vec, [m_sad]), aty_vec,
            d_x, v_val, theta_ptrs, dt, tg, zero_aty=False,
        )

    b.call(sym_spmv, [n_v, p_ap, p_ai, ws["p_ax"], zf, ws["xs"], ws["px"]])
    _eval_ax(ws["xs"], ws["ax"], "ax0")
    _eval_aty(ws["ys"], ws["aty"], "at0")
    b.call(res_fn, [
        n_v, m_tot, ws["xs"], ws["ys"], ws["zs"], ws["px"], ws["ax"], ws["aty"], ws["q_base"],
        ws["l_all"], ws["u_all"], lx_p, ux_p, ws["ey_sc"], one_f, res_buf,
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
    sig_v, rho_v, del_v = b.load(sig_c), b.load(rho_c), b.load(del_c)
    inv_rho = b.fdiv(one_f, rho_v)
    oerr = b.call(max_fn, [b.load(prev_pr), b.load(dr_a)])
    tol_lo = llvm_const(dt, 1e-6 if f32 else 1e-13)
    tol_hi = b.call(min_fn, [llvm_const(dt, 1e-3), b.fmul(llvm_const(dt, 0.05), oerr)])
    in_tol = b.call(max_fn, [tol_lo, tol_hi])
    emit_sparse_fused_inner_loop(
        b, mod, plan, v_val, n_v, m_sad, m_tot, n_tot, p_nnz, a_nnz, kkt_nnz, p_ap, p_ai, a_ap,
        a_ai, kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_perm, kkt_sgn, p_to_k, a_to_k, a_row,
        e_loc, loc_a_ptrs, l_smap_i32, theta_ptrs, lx_p, ux_p, act_bx_out, ws, sym_spmv, spmv_t,
        sqd_fac, qd_sol, ls_fn, _eval_ax, sig_v, rho_v, del_v, inv_rho, in_tol, max_in, eps_reg,
        fac_ok_a, prev_par, iit_a, fin_bb,
    )

    b.store(b.add(b.load(oit_a), z1), oit_a)
    b.call(sym_spmv, [n_v, p_ap, p_ai, ws["p_ax"], zf, ws["xs"], ws["px"]])
    _eval_ax(ws["xs"], ws["ax"], "axf")
    emit_sparse_saddle_active(b, mod, m_sad, ws, rho_v, inv_rho, dt, "sdf_s")
    b.call(spmv_t, [m_sad, n_v, a_ap, a_ai, ws["a_ax"], ws["ys"], ws["aty"]])
    emit_local_ineqs_active_grad(
        b, plan.local_terms, e_loc, loc_a_ptrs, ax_loc_p, ybar_loc_p, l_loc_p, u_loc_p,
        ys_loc_p, act_loc_p, ws["aty"], rho_v, d_x, v_val, theta_ptrs, dt, "agf", zero_aty=False,
    )
    emit_box_active_update(
        b, n_v, ws["xs"], ws["zbar"], lx_p, ux_p, ws["zs"], act_bx_out, rho_v, dt, "bxf"
    )
    b.call(res_fn, [
        n_v, m_tot, ws["xs"], ws["ys"], ws["zs"], ws["px"], ws["ax"], ws["aty"], ws["q_base"],
        ws["l_all"], ws["u_all"], lx_p, ux_p, ws["ey_sc"], one_f, res_buf,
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
    b.call(sym_spmv, [n_v, p_ap, p_ai, ws["p_ax"], zf, ws["wn1"], ws["pdx"]])
    _eval_ax(ws["wn1"], ws["dax"], "iadx")
    _eval_aty(ws["wm1"], ws["rx"], "iaty")
    irc = b.call(inf_fn, [
        n_v, m_tot, ws["q_base"], ws["l_all"], ws["u_all"], lx_p, ux_p,
        ws["wn1"], ws["wm1"], ws["wn2"], ws["pdx"], ws["dax"], ws["rx"], ws["ey_sc"], one_f,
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
    dn = b.call(max_fn, [b.fmul(del_v, llvm_const(dt, 0.1)), del_min])
    dec_s = b.and_(b.fcmp_ordered("<=", pc_v, ptol), b.fcmp_ordered(">", dr_v, dtol))
    sn = b.call(max_fn, [b.fmul(sig_v, llvm_const(dt, 0.1)), sig_min])
    b.store(b.select(inc_p, rn, rho_v), rho_c)
    b.store(b.select(inc_p, dn, del_v), del_c)
    b.store(b.select(dec_s, sn, sig_v), sig_c)
    b.store(pc_v, prev_pr)
    b.branch(out_c)

    b.position_at_end(fin_p)
    emit_vec_copy(b, ws["xs"], x_io, n_v, "ux_o")
    emit_vec_copy(b, ws["zs"], z_io, n_v, "uz_o")
    u_off2: Any = z0
    for idx_lf, (_orig_i, int_off, m_lf) in enumerate(all_leaves):
        with emit_counted_loop(b, z0, m_lf, 1, f"uy_o_{idx_lf}") as iv:
            src_i, dst_i = b.add(int_off, iv), b.add(u_off2, iv)
            b.store(b.load(b.gep(ws["ys"], [src_i])), b.gep(y_io, [dst_i]))
            b.store(b.load(b.gep(ws["act_all"], [src_i])), b.gep(act_in_out, [dst_i]))
        u_off2 = b.add(u_off2, m_lf)
    obj_s = b.fadd(
        b.fmul(half_f, emit_vec_dot(b, ws["xs"], ws["px"], n_v, dt, "objp")),
        emit_vec_dot(b, ws["q_base"], ws["xs"], n_v, dt, "objq"),
    )
    b.store(b.fadd(obj_s, b.load(ws["c0"])), obj_a)
    b.branch(fin_bb)

    b.position_at_end(fin_bb)
    for i_s, slot in ((0, obj_a), (1, pr_a), (2, dr_a), (5, rho_c)):
        v_s = b.load(slot)
        b.store(b.fpext(v_s, f64) if f32 else v_s, b.gep(stats_p, [ir.Constant(i64, i_s)]))
    for i_s, slot in ((3, oit_a), (4, iit_a)):
        b.store(b.sitofp(b.load(slot), f64), b.gep(stats_p, [ir.Constant(i64, i_s)]))
    b.ret(b.load(rc_a))
    return mod


__all__ = ["qp_fused_sparse_workspace_bytes", "emit_qp_fused_sparse_module"]
