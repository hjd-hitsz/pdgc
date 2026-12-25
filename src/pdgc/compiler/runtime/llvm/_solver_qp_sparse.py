from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_copy, emit_vec_dot
from ._solver_lm_pcg import emit_csc_sym_spmv_fn
from ._solver_qp_sparse_admm import emit_qp_admm_warmup_fn
from ._solver_qp_sparse_ls import (
    emit_qp_infeas_check_fn,
    emit_qp_kkt_assemble_fn,
    emit_qp_residuals_fn,
)
from ._solver_qp_sparse_ssn import emit_qp_ssn_inner_fn
from ._solver_qp_sparse_sym import (
    SparseKKTSymbolic,
    build_sparse_kkt_symbolic,
    qp_sparse_workspace_bytes,
    qp_sparse_ws_builder,
)
from ._sparse_ldl_emit import emit_qdldl_solve_fn, emit_sqd_qdldl_factor_fn
from ._sparse_qp_ops import (
    emit_csc_spmv_fn,
    emit_csc_spmv_t_fn,
    emit_qp_1d_linesearch_fn,
    emit_ruiz_equil_sparse_fn,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_qp_sparse_core_fn(
    module: ir.Module,
    dtype: np.dtype,
    *,
    fn_name: str = "__qp_sparse_core",
    internal: bool = True,
) -> ir.Function:
    dt = np.dtype(dtype)
    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    sym_spmv = emit_csc_sym_spmv_fn(module, dt, f"{fn_name}_pspmv", internal=True)
    spmv = emit_csc_spmv_fn(module, dt, f"{fn_name}_spmv", internal=True)
    spmv_t = emit_csc_spmv_t_fn(module, dt, f"{fn_name}_spmvt", internal=True)
    ruiz_fn = emit_ruiz_equil_sparse_fn(module, dt, f"{fn_name}_ruiz", internal=True)
    ls_fn = emit_qp_1d_linesearch_fn(module, dt, f"{fn_name}_ls", internal=True)
    sqd_fac = emit_sqd_qdldl_factor_fn(module, dt, f"{fn_name}_fac", internal=True)
    qd_sol = emit_qdldl_solve_fn(module, dt, f"{fn_name}_sol", internal=True)
    kkt_asm = emit_qp_kkt_assemble_fn(module, dt, f"{fn_name}_kasm", internal=True)
    res_fn = emit_qp_residuals_fn(module, dt, f"{fn_name}_res", internal=True)
    inf_fn = emit_qp_infeas_check_fn(module, dt, sym_spmv, spmv, spmv_t, f"{fn_name}_inf")
    admm_fn = emit_qp_admm_warmup_fn(
        module, dt, kkt_asm, sqd_fac, qd_sol, sym_spmv, spmv, spmv_t, res_fn, f"{fn_name}_admm"
    )
    ssn_fn = emit_qp_ssn_inner_fn(
        module, dt, kkt_asm, sqd_fac, qd_sol, sym_spmv, spmv, spmv_t, ls_fn, f"{fn_name}_ssn"
    )
    fnty = ir.FunctionType(
        i32,
        [i64, i64, i64, i64, i64, i64,
         i64p, i64p, tp, tp, i64p, i64p, tp, tp, tp, tp, tp,
         i64p, i64p, i64p, i64p, i64p, i64p, i64p, i8p, i64p, i64p, i64p,
         tp, tp, tp, i8p, i8p, tp, tp, tp, tp, i32,
         i8p, i64, i32, i32, i32, i32, f64, f64, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, kkt_lnnz,
        p_ap, p_ai, p_ax, q_p, a_ap, a_ai, a_ax, l_p, u_p, lx_p, ux_p,
        kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_li, kkt_perm, kkt_sgn,
        p_to_k, a_to_k, a_row,
        x_io, y_io, z_io, act_in, act_bx, lx_out, dinv_out, lx_c, dinv_c, fac_val,
        ws_arg, ws_bytes, smode, max_out, max_in, ruiz_it,
        ea_a, er_a, sig_a, rho_a, del_a, stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dt == np.dtype(np.float32)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    z_f, one_f, half_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0), llvm_const(dt, 0.5)
    eps_reg = llvm_const(dt, 1e-7 if f32 else 1e-13)
    sig_min, del_min = llvm_const(dt, 1e-6 if f32 else 1e-9), llvm_const(dt, 1e-5 if f32 else 1e-9)
    rho_min, rho_max = llvm_const(dt, 1e-6), llvm_const(dt, 1e5 if f32 else 1e8)
    ea, er, sig0, rho0, del0 = (
        b.fptrunc(v, ty) if f32 else v for v in (ea_a, er_a, sig_a, rho_a, del_a)
    )
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    n_tot = b.add(n_v, m_v)
    n_c, m_c, nt_c, p_c, a_c, kn_c, kl_c = (
        b.select(b.icmp_signed(">", c, z0), c, z1)
        for c in (n_v, m_v, n_tot, p_nnz, a_nnz, kkt_nnz, kkt_lnnz)
    )
    ws_b = qp_sparse_ws_builder(n_c, m_c, nt_c, p_c, a_c, kn_c, kl_c, dt)
    ws, req_ws = ws_b.emit_slices(b, ws_arg)
    rc_a, fac_ok_a = b.alloca(i32), b.alloca(i32)
    oit_a, iit_a, admm_sol_a = b.alloca(i64), b.alloca(i64), b.alloca(i64)
    c_sc_a, sig_c, rho_c, del_c = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    prev_pr, obj_a, pr_a, dr_a, max_u_a = (b.alloca(ty) for _ in range(5))
    prev_par, res_buf = b.alloca(ty, size=3), b.alloca(ty, size=5)
    for slot, val in (
        (rc_a, ir.Constant(i32, 4)), (fac_ok_a, ir.Constant(i32, 0)),
        (oit_a, z0), (iit_a, z0), (c_sc_a, one_f),
        (sig_c, b.call(max_fn, [sig0, sig_min])),
        (rho_c, b.call(min_fn, [b.call(max_fn, [rho0, rho_min]), rho_max])),
        (del_c, b.call(min_fn, [b.call(max_fn, [del0, del_min]), llvm_const(dt, 1.0)])),
        (obj_a, z_f), (pr_a, z_f), (dr_a, z_f), (max_u_a, one_f),
    ):
        b.store(val, slot)
    fin_bb, ws_ok, bnd_ok, n0_bb, nz_bb, admm_bb, ssn_init, fin_post = (
        fn.append_basic_block(s) for s in ("fin", "wsok", "bok", "n0", "nz", "admm", "ssni", "finp")
    )
    b.cbranch(b.icmp_signed("<", ws_bytes, req_ws), fin_bb, ws_ok)

    b.position_at_end(ws_ok)
    bad_b = b.alloca(ir.IntType(1))
    b.store(ir.Constant(ir.IntType(1), 0), bad_b)
    with emit_counted_loop(b, 0, m_v, 1, "cb_m") as iv:
        lv, uv = b.load(b.gep(l_p, [iv])), b.load(b.gep(u_p, [iv]))
        b.store(b.or_(b.load(bad_b), b.fcmp_unordered(">", lv, uv)), bad_b)
        eq_m = b.and_(emit_is_finite(b, module, lv, dt), b.fcmp_ordered("==", lv, uv))
        b.store(b.select(eq_m, ir.Constant(i8, 1), ir.Constant(i8, 0)), b.gep(ws["is_eq"], [iv]))
    with emit_counted_loop(b, 0, n_v, 1, "cb_n") as jv:
        lxv, uxv = b.load(b.gep(lx_p, [jv])), b.load(b.gep(ux_p, [jv]))
        b.store(b.or_(b.load(bad_b), b.fcmp_unordered(">", lxv, uxv)), bad_b)
    b.store(ir.Constant(i32, 5), rc_a)
    b.cbranch(b.load(bad_b), fin_bb, bnd_ok)

    b.position_at_end(bnd_ok)
    b.cbranch(b.icmp_signed("<=", n_v, z0), n0_bb, nz_bb)
    b.position_at_end(n0_bb)
    n0_inf = b.alloca(ir.IntType(1))
    b.store(ir.Constant(ir.IntType(1), 0), n0_inf)
    with emit_counted_loop(b, 0, m_v, 1, "n0_m") as iv:
        lv, uv = b.load(b.gep(l_p, [iv])), b.load(b.gep(u_p, [iv]))
        v0 = b.or_(b.fcmp_ordered("<", z_f, lv), b.fcmp_ordered(">", z_f, uv))
        b.store(b.or_(b.load(n0_inf), v0), n0_inf)
        b.store(ir.Constant(i8, 0), b.gep(act_in, [iv]))
        b.store(z_f, b.gep(y_io, [iv]))
    b.store(b.select(b.load(n0_inf), ir.Constant(i32, 2), ir.Constant(i32, 0)), rc_a)
    b.branch(fin_bb)

    b.position_at_end(nz_bb)
    b.cbranch(b.icmp_signed("==", smode, ir.Constant(i32, 1)), admm_bb, ssn_init)
    b.position_at_end(admm_bb)
    for src, dst, cnt, tg in (
        (x_io, ws["xs"], n_v, "acx"), (y_io, ws["ys"], m_v, "acy"), (z_io, ws["zs"], n_v, "acz")
    ):
        emit_vec_copy(b, src, dst, cnt, tg)
    m4 = b.mul(max_out, ir.Constant(i32, 4))
    ad_max = b.select(
        b.icmp_signed(">", m4, ir.Constant(i32, 40)),
        b.select(b.icmp_signed("<", m4, ir.Constant(i32, 200)), m4, ir.Constant(i32, 200)),
        ir.Constant(i32, 40),
    )
    ast = b.call(admm_fn, [
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, p_ap, p_ai, p_ax, q_p, a_ap, a_ai, a_ax,
        l_p, u_p, lx_p, ux_p, kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_li, kkt_perm, kkt_sgn,
        p_to_k, a_to_k, a_row, ws["is_eq"], ws["xs"], ws["ys"], ws["zs"], lx_c, dinv_c, fac_val,
        ad_max, ea, er, b.load(sig_c), b.load(rho_c),
        ws["kkt_ax"], ws["dshift"], ws["rhsp"], ws["d_ws"], ws["yw_ws"], ws["dx"], ws["dnu"],
        ws["wn1"], ws["wm1"], ws["px_s"], ws["ax_s"], ws["aty_s"], ws["dx_sc"], ws["ey_sc"],
        ws["li_ws"], ws["iw_ws"], ws["lnx_ws"], ws["bw_ws"], admm_sol_a,
    ])
    b.store(b.add(b.load(iit_a), b.load(admm_sol_a)), iit_a)
    ad_ok, ad_err, ad_cv = (fn.append_basic_block(s) for s in ("adok", "ader", "adcv"))
    b.cbranch(b.icmp_signed("==", ast, ir.Constant(i32, 4)), ad_err, ad_ok)
    b.position_at_end(ad_err)
    b.store(ir.Constant(i32, 4), rc_a)
    b.branch(fin_bb)
    b.position_at_end(ad_ok)
    for src, dst, cnt, tg in (
        (ws["xs"], x_io, n_v, "awx"), (ws["ys"], y_io, m_v, "awy"), (ws["zs"], z_io, n_v, "awz")
    ):
        emit_vec_copy(b, src, dst, cnt, tg)
    b.cbranch(b.icmp_signed("==", ast, ir.Constant(i32, 1)), ad_cv, ssn_init)
    b.position_at_end(ad_cv)
    for src, dst, cnt, tg in (
        (q_p, ws["qs"], n_v, "adq"), (lx_c, lx_out, kkt_lnnz, "adlc"),
        (dinv_c, dinv_out, n_tot, "addc"),
    ):
        emit_vec_copy(b, src, dst, cnt, tg)
    b.call(res_fn, [
        n_v, m_v, ws["xs"], ws["ys"], ws["zs"], ws["px_s"], ws["ax_s"], ws["aty_s"],
        ws["qs"], l_p, u_p, lx_p, ux_p, ws["dx_sc"], ws["ey_sc"], one_f, res_buf,
    ])
    for slot, val in (
        (fac_ok_a, ir.Constant(i32, 1)), (pr_a, b.load(b.gep(res_buf, [z0]))),
        (dr_a, b.load(b.gep(res_buf, [ir.Constant(i64, 2)]))), (rc_a, ir.Constant(i32, 0)),
    ):
        b.store(val, slot)
    b.branch(fin_post)

    b.position_at_end(ssn_init)
    for src, dst, cnt, tag in (
        (p_ax, ws["ps_ax"], p_nnz, "cp_p"), (a_ax, ws["as_ax"], a_nnz, "cp_a"),
        (q_p, ws["qs"], n_v, "cp_q"), (l_p, ws["ls"], m_v, "cp_l"), (u_p, ws["us"], m_v, "cp_u"),
        (lx_p, ws["lxs"], n_v, "cp_lx"), (ux_p, ws["uxs"], n_v, "cp_ux"),
    ):
        emit_vec_copy(b, src, dst, cnt, tag)
    b.call(ruiz_fn, [
        n_v, m_v, p_ap, p_ai, ws["ps_ax"], a_ap, a_ai, ws["as_ax"],
        ws["qs"], ws["ls"], ws["us"], ws["lxs"], ws["uxs"],
        ws["dx_sc"], ws["ey_sc"], c_sc_a, ws["wn1"], ws["wm1"], ruiz_it,
    ])
    c_sc = b.load(c_sc_a)
    with emit_counted_loop(b, 0, n_v, 1, "sc_xz") as jv:
        dj = b.load(b.gep(ws["dx_sc"], [jv]))
        xv, zv = b.load(b.gep(x_io, [jv])), b.load(b.gep(z_io, [jv]))
        xs_v = b.select(emit_is_finite(b, module, xv, dt), b.fdiv(xv, dj), z_f)
        zs_v = b.select(emit_is_finite(b, module, zv, dt), b.fmul(c_sc, b.fmul(zv, dj)), z_f)
        for nm, val in (("xs", xs_v), ("xbar", xs_v), ("zs", zs_v), ("zbar", zs_v)):
            b.store(val, b.gep(ws[nm], [jv]))
        b.store(b.call(max_fn, [b.load(max_u_a), b.fdiv(one_f, b.fmul(c_sc, dj))]), max_u_a)
    with emit_counted_loop(b, 0, m_v, 1, "sc_y") as iv:
        ei, yv = b.load(b.gep(ws["ey_sc"], [iv])), b.load(b.gep(y_io, [iv]))
        ys_v = b.select(emit_is_finite(b, module, yv, dt), b.fmul(c_sc, b.fdiv(yv, ei)), z_f)
        b.store(ys_v, b.gep(ws["ys"], [iv]))
        b.store(ys_v, b.gep(ws["ybar"], [iv]))
        b.store(b.call(max_fn, [b.load(max_u_a), b.fdiv(one_f, ei)]), max_u_a)

    b.call(sym_spmv, [n_v, p_ap, p_ai, ws["ps_ax"], z_f, ws["xs"], ws["px_s"]])
    b.call(spmv, [m_v, n_v, a_ap, a_ai, ws["as_ax"], ws["xs"], ws["ax_s"]])
    b.call(spmv_t, [m_v, n_v, a_ap, a_ai, ws["as_ax"], ws["ys"], ws["aty_s"]])
    b.call(res_fn, [
        n_v, m_v, ws["xs"], ws["ys"], ws["zs"], ws["px_s"], ws["ax_s"], ws["aty_s"],
        ws["qs"], ws["ls"], ws["us"], ws["lxs"], ws["uxs"], ws["dx_sc"], ws["ey_sc"], c_sc, res_buf,
    ])
    pr0, cp0, dr0, ps0, ds0 = (b.load(b.gep(res_buf, [ir.Constant(i64, i)])) for i in range(5))
    for slot, val in (
        (pr_a, pr0), (dr_a, dr0), (prev_pr, b.call(max_fn, [pr0, cp0])),
        (rc_a, ir.Constant(i32, 0)),
    ):
        b.store(val, slot)
    cv0 = b.and_(
        b.fcmp_ordered("<=", b.call(max_fn, [pr0, cp0]), b.fadd(ea, b.fmul(er, ps0))),
        b.fcmp_ordered("<=", dr0, b.fadd(ea, b.fmul(er, ds0))),
    )
    out_c, out_b, out_ok, out_er, out_max = (
        fn.append_basic_block(s) for s in ("oc", "ob", "ook", "oer", "omx")
    )
    b.cbranch(cv0, fin_post, out_c)
    b.position_at_end(out_c)
    b.cbranch(b.icmp_signed("<", b.load(oit_a), b.sext(max_out, i64)), out_b, out_max)
    b.position_at_end(out_max)
    b.store(ir.Constant(i32, 1), rc_a)
    b.branch(fin_post)
    b.position_at_end(out_b)
    sig_v, rho_v, del_v = b.load(sig_c), b.load(rho_c), b.load(del_c)
    oerr = b.call(max_fn, [b.load(prev_pr), b.load(dr_a)])
    itol_r = b.fdiv(
        b.call(min_fn, [llvm_const(dt, 1e-3), b.fmul(llvm_const(dt, 0.05), oerr)]), b.load(max_u_a)
    )
    in_tol = b.call(max_fn, [llvm_const(dt, 1e-6 if f32 else 1e-13), itol_r])
    sst = b.call(ssn_fn, [
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, p_ap, p_ai, ws["ps_ax"], ws["qs"], a_ap, a_ai, ws["as_ax"],
        ws["ls"], ws["us"], ws["lxs"], ws["uxs"], kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp,
        kkt_perm, kkt_sgn, p_to_k, a_to_k, a_row, ws["is_eq"],
        ws["xs"], ws["ys"], ws["zs"], ws["xbar"], ws["ybar"], ws["zbar"], ws["px_s"], ws["ax_s"],
        ws["aty_s"], act_in, act_bx, lx_out, dinv_out,
        ws["rx"], ws["ry"], ws["dx"], ws["dnu"], ws["pdx"], ws["dax"], ws["kkt_ax"], ws["dshift"],
        ws["rhsp"], ws["d_ws"], ws["yw_ws"], ws["li_ws"], ws["iw_ws"], ws["lnx_ws"], ws["bw_ws"],
        ws["p_act_in"], ws["p_act_bx"], prev_par, fac_ok_a, iit_a,
        sig_v, rho_v, del_v, in_tol, max_in,
    ])
    b.cbranch(b.icmp_signed("==", sst, ir.Constant(i32, 0)), out_ok, out_er)
    b.position_at_end(out_er)
    b.store(sst, rc_a)
    b.branch(fin_bb)
    b.position_at_end(out_ok)
    b.store(b.add(b.load(oit_a), z1), oit_a)
    b.call(res_fn, [
        n_v, m_v, ws["xs"], ws["ys"], ws["zs"], ws["px_s"], ws["ax_s"], ws["aty_s"],
        ws["qs"], ws["ls"], ws["us"], ws["lxs"], ws["uxs"], ws["dx_sc"], ws["ey_sc"], c_sc, res_buf,
    ])
    pr_v, cp_v, dr_v, ps_v, ds_v = (b.load(b.gep(res_buf, [ir.Constant(i64, i)])) for i in range(5))
    pc_v = b.call(max_fn, [pr_v, cp_v])
    ptol, dtol = b.fadd(ea, b.fmul(er, ps_v)), b.fadd(ea, b.fmul(er, ds_v))
    o_inf, ic_run, o_upd = (fn.append_basic_block(s) for s in ("oinf", "icr", "oupd"))
    for slot, val in ((pr_a, pr_v), (dr_a, dr_v), (rc_a, ir.Constant(i32, 0))):
        b.store(val, slot)
    ok_o = b.and_(b.fcmp_ordered("<=", pc_v, ptol), b.fcmp_ordered("<=", dr_v, dtol))
    b.cbranch(ok_o, fin_post, o_inf)

    b.position_at_end(o_inf)
    b.cbranch(b.icmp_signed(">=", b.load(oit_a), ir.Constant(i64, 2)), ic_run, o_upd)
    b.position_at_end(ic_run)
    inf_rc = b.call(inf_fn, [
        n_v, m_v, p_ap, p_ai, ws["ps_ax"], a_ap, a_ai, ws["as_ax"], ws["qs"],
        l_p, u_p, lx_p, ux_p, ws["xs"], ws["ys"], ws["zs"], ws["xbar"], ws["ybar"], ws["zbar"],
        ws["dx_sc"], ws["ey_sc"], c_sc, ws["wn1"], ws["wn2"], ws["wm1"],
    ])
    b.store(inf_rc, rc_a)
    b.cbranch(b.icmp_signed("!=", inf_rc, ir.Constant(i32, 0)), fin_post, o_upd)

    b.position_at_end(o_upd)
    for src, dst, cnt, tg in (
        (ws["xs"], ws["xbar"], n_v, "ubx"), (ws["ys"], ws["ybar"], m_v, "uby"),
        (ws["zs"], ws["zbar"], n_v, "ubz"),
    ):
        emit_vec_copy(b, src, dst, cnt, tg)
    inc_p = b.and_(
        b.fcmp_ordered(">", pc_v, b.fmul(llvm_const(dt, 0.25), b.load(prev_pr))),
        b.fcmp_ordered(">", pc_v, ptol),
    )
    rn = b.call(min_fn, [b.fmul(rho_v, llvm_const(dt, 10.0)), rho_max])
    dn = b.call(max_fn, [b.fmul(del_v, llvm_const(dt, 0.1)), del_min])
    dec_s = b.and_(b.fcmp_ordered("<=", pc_v, ptol), b.fcmp_ordered(">", dr_v, dtol))
    sn = b.call(max_fn, [b.fmul(sig_v, llvm_const(dt, 0.1)), sig_min])
    for slot, val in (
        (rho_c, b.select(inc_p, rn, rho_v)), (del_c, b.select(inc_p, dn, del_v)),
        (sig_c, b.select(dec_s, sn, sig_v)), (prev_pr, pc_v),
    ):
        b.store(val, slot)
    b.branch(out_c)

    b.position_at_end(fin_post)
    with emit_counted_loop(b, 0, m_v, 1, "fa_m") as iv:
        eq_f = b.icmp_signed("!=", b.load(b.gep(ws["is_eq"], [iv])), ir.Constant(i8, 0))
        nz_y = b.fcmp_ordered("!=", b.load(b.gep(ws["ys"], [iv])), z_f)
        a_i8 = b.select(b.or_(eq_f, nz_y), ir.Constant(i8, 1), ir.Constant(i8, 0))
        b.store(a_i8, b.gep(act_in, [iv]))
    with emit_counted_loop(b, 0, n_v, 1, "fa_n") as jv:
        nz_z = b.fcmp_ordered("!=", b.load(b.gep(ws["zs"], [jv])), z_f)
        b.store(b.select(nz_z, ir.Constant(i8, 1), ir.Constant(i8, 0)), b.gep(act_bx, [jv]))
    f_need, f_unsc = fn.append_basic_block("fnf"), fn.append_basic_block("fun")
    rc_ok = b.icmp_signed("<=", b.load(rc_a), ir.Constant(i32, 1))
    need_f0 = b.and_(
        b.icmp_signed("==", b.load(fac_ok_a), ir.Constant(i32, 0)),
        b.and_(rc_ok, b.icmp_signed(">", n_tot, z0)),
    )
    b.cbranch(need_f0, f_need, f_unsc)
    b.position_at_end(f_need)
    b.call(kkt_asm, [
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, ws["ps_ax"], ws["as_ax"], p_to_k, a_to_k, a_row,
        kkt_perm, act_in, act_bx, ws["is_eq"], b.load(sig_c), b.load(del_c), b.load(rho_c),
        b.load(rho_c), ir.Constant(i32, 0), ws["kkt_ax"], ws["dshift"],
    ])
    b.call(sqd_fac, [
        n_tot, kkt_ap, kkt_ai, ws["kkt_ax"], ws["dshift"], kkt_sgn, eps_reg, kkt_et, kkt_lnz,
        kkt_lp, ws["li_ws"], lx_out, ws["d_ws"], dinv_out, ws["yw_ws"], ws["iw_ws"],
        ws["lnx_ws"], ws["bw_ws"],
    ])
    b.branch(f_unsc)
    b.position_at_end(f_unsc)
    inv_cf = b.fdiv(one_f, b.load(c_sc_a))
    with emit_counted_loop(b, 0, n_v, 1, "un_xz") as jv:
        dj = b.load(b.gep(ws["dx_sc"], [jv]))
        b.store(b.fmul(b.load(b.gep(ws["xs"], [jv])), dj), b.gep(x_io, [jv]))
        b.store(b.fmul(b.load(b.gep(ws["zs"], [jv])), b.fdiv(inv_cf, dj)), b.gep(z_io, [jv]))
    with emit_counted_loop(b, 0, m_v, 1, "un_y") as iv:
        ei = b.load(b.gep(ws["ey_sc"], [iv]))
        b.store(b.fmul(b.load(b.gep(ws["ys"], [iv])), b.fmul(ei, inv_cf)), b.gep(y_io, [iv]))
    obj_s = b.fadd(
        b.fmul(half_f, emit_vec_dot(b, ws["xs"], ws["px_s"], n_v, dt, "objp")),
        emit_vec_dot(b, ws["qs"], ws["xs"], n_v, dt, "objq"),
    )
    b.store(b.fmul(obj_s, inv_cf), obj_a)
    b.branch(fin_bb)

    b.position_at_end(fin_bb)
    for i_s, slot in ((0, obj_a), (1, pr_a), (2, dr_a), (5, rho_c)):
        v_s = b.load(slot)
        b.store(b.fpext(v_s, f64) if f32 else v_s, b.gep(stats_p, [ir.Constant(i64, i_s)]))
    for i_s, slot in ((3, oit_a), (4, iit_a)):
        b.store(b.sitofp(b.load(slot), f64), b.gep(stats_p, [ir.Constant(i64, i_s)]))
    b.ret(b.load(rc_a))
    return fn


def emit_qp_sparse_module(
    dtype: np.dtype, *, entry_name: str = "pdgc_qp_sparse_solve"
) -> ir.Module:
    module = ir.Module(name=f"pdgc_{entry_name}")
    emit_qp_sparse_core_fn(module, np.dtype(dtype), fn_name=entry_name, internal=False)
    return module


__all__ = [
    "SparseKKTSymbolic", "build_sparse_kkt_symbolic", "qp_sparse_workspace_bytes",
    "emit_qp_sparse_core_fn", "emit_qp_sparse_module",
]
