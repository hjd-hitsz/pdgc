from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPChainPlan
from ..abi import WorkspacePlan
from ._chain_riccati_emit import chain_riccati_workspace_bytes, emit_chain_riccati_solve_fn
from ._ir_kit import WorkspaceLayoutBuilder, emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_copy, emit_vec_dot, emit_vec_fill
from ._solver_qp_fused_chain_ops import (
    emit_chain_active_grad_and_fold,
    emit_chain_ineq_ax,
    emit_chain_p_matvec,
)
from ._solver_qp_fused_chain_res import emit_chain_kkt_residuals, emit_chain_y_io
from ._solver_qp_fused_chain_ssn import emit_chain_fused_inner_loop, emit_chain_infeas_check
from ._solver_qp_fused_ops import emit_box_active_update, emit_load_idx64, emit_validate_bounds_loop
from ._sparse_qp_ops import emit_qp_1d_linesearch_fn
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def _build_chain_ws(
    plan: QPChainPlan,
    n_c: Any,
    mi_c: Any,
    nz_c: Any,
    q_cnt: Any,
    s_cnt: Any,
    r_cnt: Any,
    st_c_cnt: Any,
    st_d_cnt: Any,
) -> WorkspaceLayoutBuilder:
    dt, dz = plan.dtype, plan.d_z
    wb = WorkspaceLayoutBuilder(64)
    wb.add("c0", 1, dt)
    for nm, cnt in (
        ("q_base", q_cnt), ("s_base", s_cnt), ("r_base", r_cnt),
        ("q_work", q_cnt), ("s_work", s_cnt), ("r_work", r_cnt),
        ("f_mat", q_cnt), ("g_mat", s_cnt), ("c_vec", nz_c), ("z_init", dz),
        ("q_all", n_c), ("lx_all", n_c), ("ux_all", n_c),
        ("xs", n_c), ("xbar", n_c), ("zs", n_c), ("zbar", n_c),
        ("px", n_c), ("aty", n_c), ("rx", n_c), ("dx", n_c), ("pdx", n_c),
        ("nu", nz_c), ("nubar", nz_c), ("r_nu", nz_c), ("neg_r_nu", nz_c),
        ("dnu", nz_c), ("zero_nu", nz_c),
        ("ax_in", mi_c), ("dax_in", mi_c), ("y_in", mi_c), ("ybar_in", mi_c),
        ("l_in", mi_c), ("u_in", mi_c),
    ):
        wb.add(nm, cnt, dt)
    if plan.stage_m > 0:
        wb.add("st_c", st_c_cnt, dt)
        wb.add("st_d", st_d_cnt, dt)
    if plan.term_m > 0:
        wb.add("tm_c", plan.term_m * dz, dt)
    if plan.init_m > 0:
        wb.add("in_c", plan.init_m * dz, dt)
    u8 = np.dtype(np.uint8)
    for nm, cnt in (("act_in", mi_c), ("act_bx", n_c), ("is_eq_z", mi_c)):
        wb.add(nm, cnt, u8)
    return wb


def qp_fused_chain_workspace_bytes(
    plan: QPChainPlan,
    dim_values: dict[Any, int],
) -> int:
    t_n = int(dim_values[plan.t_dim])
    tp1_n = int(dim_values[plan.tp1_dim])
    dz, dw = plan.d_z, plan.d_w
    n = tp1_n * dz + t_n * dw
    m_in = t_n * plan.stage_m + plan.term_m + plan.init_m
    t_c, tp1_c = max(t_n, 1), max(tp1_n, 1)
    wb = _build_chain_ws(
        plan, max(n, 1), max(m_in, 1), max(tp1_n * dz, 1),
        tp1_c * dz * dz, t_c * dz * dw, t_c * dw * dw,
        max(t_n * plan.stage_m * dz, 1), max(t_n * plan.stage_m * dw, 1),
    )
    _, ev_ws = WorkspacePlan(plan.eval_ir.workspaces).resolve(dim_values)
    ric_ws = chain_riccati_workspace_bytes(t_n, dz, dw, plan.dtype)
    return wb.total_bytes(extra_tail_bytes=max(ev_ws, ric_ws))


def emit_qp_fused_chain_module(
    plan: QPChainPlan,
    *,
    entry_name: str = "pdgc_qp_fused_chain",
) -> ir.Module:
    dt, dz, dw = plan.dtype, plan.d_z, plan.d_w
    f32 = dt == np.dtype(np.float32)
    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i8pp, i64p, tp, f64p = (
        i8.as_pointer(), i8.as_pointer().as_pointer(), i64.as_pointer(),
        ty.as_pointer(), f64.as_pointer(),
    )

    mod = ir.Module(name=f"pdgc_{entry_name}")
    eval_fn = emit_kernel_into_module(mod, plan.eval_ir, fn_name="__qp_ch_eval", internal=True)
    ric_fn = emit_chain_riccati_solve_fn(mod, dz, dw, dt, fn_name="__qp_ch_ric", internal=True)
    ls_fn = emit_qp_1d_linesearch_fn(mod, dt, fn_name="__qp_ch_ls", internal=True)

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
        ws_arg, ws_bytes, max_out, max_in, _ruiz_it, ea_d, er_d, sig_d, rho_d, del_d, stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_dz, c_dw = ir.Constant(i64, dz), ir.Constant(i64, dw)
    c_dz2, c_dw2, c_dzdw = (
        ir.Constant(i64, dz * dz), ir.Constant(i64, dw * dw), ir.Constant(i64, dz * dw)
    )
    zf, one_f, half_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0), llvm_const(dt, 0.5)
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
    t_val, tp1_val = sym_vals[plan.t_dim], sym_vals[plan.tp1_dim]
    nz_v, nw_v = b.mul(tp1_val, c_dz), b.mul(t_val, c_dw)
    n_v = b.add(nz_v, nw_v)
    m_st = b.mul(t_val, ir.Constant(i64, plan.stage_m))
    m_st_tm = b.add(m_st, ir.Constant(i64, plan.term_m))
    m_in = b.add(m_st_tm, ir.Constant(i64, plan.init_m))

    t_c = b.select(b.icmp_signed(">", t_val, z0), t_val, z1)
    tp1_c = b.select(b.icmp_signed(">", tp1_val, z0), tp1_val, z1)
    n_c = b.select(b.icmp_signed(">", n_v, z0), n_v, z1)
    mi_c = b.select(b.icmp_signed(">", m_in, z0), m_in, z1)
    nz_c = b.select(b.icmp_signed(">", nz_v, z0), nz_v, z1)
    st_c_r, st_d_r = b.mul(m_st, c_dz), b.mul(m_st, c_dw)
    ws, req_top = _build_chain_ws(
        plan, n_c, mi_c, nz_c,
        b.mul(tp1_c, c_dz2), b.mul(t_c, c_dzdw), b.mul(t_c, c_dw2),
        b.select(b.icmp_signed(">", st_c_r, z0), st_c_r, z1),
        b.select(b.icmp_signed(">", st_d_r, z0), st_d_r, z1),
    ).emit_slices(b, ws_arg)

    rc_a = b.alloca(i32)
    oit_a, iit_a = b.alloca(i64), b.alloca(i64)
    sig_c, rho_c, del_c, prev_pr, obj_a, pr_a, dr_a = (b.alloca(ty) for _ in range(7))
    for slot, val in (
        (rc_a, ir.Constant(i32, 4)), (oit_a, z0), (iit_a, z0),
        (sig_c, b.call(max_fn, [sig0, sig_min])),
        (rho_c, b.call(min_fn, [b.call(max_fn, [rho0, rho_min]), rho_max])),
        (del_c, b.call(min_fn, [b.call(max_fn, [del0, del_min]), one_f])),
        (prev_pr, llvm_const(dt, float("inf"))), (obj_a, zf), (pr_a, zf), (dr_a, zf),
    ):
        b.store(val, slot)

    fin_bb, err_b_bb, chk_t_bb, ev_bb, main_bb = (
        fn.append_basic_block(s) for s in ("fin", "errb", "chkt", "ev", "main")
    )
    bad_sz = b.or_(
        b.icmp_signed("<", ws_bytes, req_top),
        b.or_(b.icmp_signed("<", t_val, z0), b.icmp_signed("!=", tp1_val, b.add(t_val, z1))),
    )
    b.cbranch(bad_sz, err_b_bb, chk_t_bb)
    b.position_at_end(err_b_bb)
    b.store(ir.Constant(i32, 5), rc_a)
    b.branch(fin_bb)

    b.position_at_end(chk_t_bb)
    if plan.idx_theta_pos is not None and plan.idx_dtype is not None:
        with emit_counted_loop(b, z0, t_val, 1, "chk_idx") as tv:
            iv = emit_load_idx64(b, theta_ptrs, plan.idx_theta_pos, plan.idx_dtype, tv)
            ok_i = fn.append_basic_block("idx_ok")
            b.cbranch(b.icmp_signed("==", iv, tv), ok_i, err_b_bb)
            b.position_at_end(ok_i)
    b.branch(ev_bb)

    b.position_at_end(ev_bb)
    tail_ws, tail_b = b.gep(ws_arg, [req_top]), b.sub(ws_bytes, req_top)
    ev_sym = b.alloca(i64, size=max(len(plan.eval_ir.sym_dims), 1))
    for i, s in enumerate(plan.eval_ir.sym_dims):
        b.store(sym_vals[s], b.gep(ev_sym, [ir.Constant(i64, i)]))
    q_vec_p, r_vec_p = ws["q_all"], b.gep(ws["q_all"], [nz_v])
    lx_z_p, lx_w_p = ws["lx_all"], b.gep(ws["lx_all"], [nz_v])
    ux_z_p, ux_w_p = ws["ux_all"], b.gep(ws["ux_all"], [nz_v])
    ev_outs: list[Any] = [
        ws["c0"], ws["q_base"], ws["s_base"], ws["r_base"], q_vec_p, r_vec_p,
        ws["f_mat"], ws["g_mat"], ws["c_vec"], ws["z_init"],
    ]
    st_c_p = ws["st_c"] if plan.stage_m > 0 else ws["c0"]
    st_d_p = ws["st_d"] if plan.stage_m > 0 else ws["c0"]
    tm_c_p = ws["tm_c"] if plan.term_m > 0 else ws["c0"]
    in_c_p = ws["in_c"] if plan.init_m > 0 else ws["c0"]
    if plan.stage_m > 0:
        ev_outs.extend((st_c_p, st_d_p, ws["l_in"], ws["u_in"]))
    if plan.term_m > 0:
        ev_outs.extend((tm_c_p, b.gep(ws["l_in"], [m_st]), b.gep(ws["u_in"], [m_st])))
    if plan.init_m > 0:
        ev_outs.extend((in_c_p, b.gep(ws["l_in"], [m_st_tm]), b.gep(ws["u_in"], [m_st_tm])))
    if plan.has_dyn_lx:
        ev_outs.extend((lx_z_p, lx_w_p))
    if plan.has_dyn_ux:
        ev_outs.extend((ux_z_p, ux_w_p))

    out_ptrs = b.alloca(i8p, size=max(len(ev_outs), 1))
    for i, op in enumerate(ev_outs):
        b.store(b.bitcast(op, i8p), b.gep(out_ptrs, [ir.Constant(i64, i)]))
    ev_st = b.call(eval_fn, [ev_sym, theta_ptrs, out_ptrs, tail_ws, tail_b])
    b.cbranch(b.icmp_signed("==", ev_st, ir.Constant(i32, 0)), main_bb, fin_bb)

    b.position_at_end(main_bb)
    z_off_io = z0 if plan.z_leaf_idx == 0 else nw_v
    w_off_io = nz_v if plan.z_leaf_idx == 0 else z0
    if not plan.has_dyn_lx:
        emit_vec_copy(b, b.gep(lx_const, [z_off_io]), lx_z_p, nz_v, "clxz")
        emit_vec_copy(b, b.gep(lx_const, [w_off_io]), lx_w_p, nw_v, "clxw")
    if not plan.has_dyn_ux:
        emit_vec_copy(b, b.gep(ux_const, [z_off_io]), ux_z_p, nz_v, "cuxz")
        emit_vec_copy(b, b.gep(ux_const, [w_off_io]), ux_w_p, nw_v, "cuxw")

    emit_validate_bounds_loop(
        b, mod, n_v, m_in, ws["l_in"], ws["u_in"], ws["lx_all"], ws["ux_all"], dt, err_b_bb, "vb"
    )
    emit_vec_fill(b, ws["is_eq_z"], ir.Constant(i8, 0), m_in, "zieq")
    emit_vec_fill(b, ws["zero_nu"], zf, nz_v, "znu0")

    z_cur, w_cur = ws["xs"], b.gep(ws["xs"], [nz_v])
    pz_p, pw_p = ws["px"], b.gep(ws["px"], [nz_v])
    aty_z, aty_w = ws["aty"], b.gep(ws["aty"], [nz_v])
    act_bx_z, act_bx_w = ws["act_bx"], b.gep(ws["act_bx"], [nz_v])

    for src_io, dst_z, dst_w, tg in (
        (x_io, z_cur, w_cur, "ix"), (z_io, ws["zs"], b.gep(ws["zs"], [nz_v]), "iz"),
    ):
        with emit_counted_loop(b, z0, nz_v, 1, f"{tg}z") as jv:
            v = b.load(b.gep(src_io, [b.add(z_off_io, jv)]))
            b.store(b.select(emit_is_finite(b, mod, v, dt), v, zf), b.gep(dst_z, [jv]))
        with emit_counted_loop(b, z0, nw_v, 1, f"{tg}w") as jv:
            v = b.load(b.gep(src_io, [b.add(w_off_io, jv)]))
            b.store(b.select(emit_is_finite(b, mod, v, dt), v, zf), b.gep(dst_w, [jv]))
    emit_vec_copy(b, ws["xs"], ws["xbar"], n_v, "ixb")
    emit_vec_copy(b, ws["zs"], ws["zbar"], n_v, "izb")
    emit_vec_fill(b, ws["nu"], zf, nz_v, "inu")
    emit_vec_fill(b, ws["y_in"], zf, m_in, "iyi")
    eq_len = nz_v if plan.fix_z0 else b.mul(t_val, c_dz)
    emit_chain_y_io(
        b, mod, plan, t_val, tp1_val, m_st, m_st_tm, eq_len, ws, y_io, None, unpack=True
    )
    emit_vec_copy(b, ws["nu"], ws["nubar"], nz_v, "inb")
    emit_vec_copy(b, ws["y_in"], ws["ybar_in"], m_in, "iyb")

    emit_chain_p_matvec(
        b, t_val, dz, dw, ws["q_base"], ws["s_base"], ws["r_base"], z_cur, w_cur, pz_p, pw_p,
        dt, "p0",
    )
    emit_chain_ineq_ax(
        b, plan, t_val, z_cur, w_cur, st_c_p, st_d_p, tm_c_p, in_c_p, ws["ax_in"], "a0"
    )
    emit_chain_active_grad_and_fold(
        b, plan, t_val, tp1_val, st_c_p, st_d_p, tm_c_p, in_c_p, ws["ax_in"], ws["ybar_in"],
        ws["l_in"], ws["u_in"], ws["y_in"], ws["act_in"], aty_z, aty_w, rho0, "ag0",
    )
    emit_box_active_update(
        b, n_v, ws["xs"], ws["zbar"], ws["lx_all"], ws["ux_all"], ws["zs"], ws["act_bx"],
        rho0, dt, "bx0",
    )
    pr0, cp0, dr0, ps0, ds0 = emit_chain_kkt_residuals(
        b, mod, plan, t_val, nz_v, n_v, m_in, ws, zf, zf, False, "r0"
    )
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
    oerr = b.call(max_fn, [b.load(prev_pr), b.load(dr_a)])
    tol_lo = llvm_const(dt, 1e-6 if f32 else 1e-13)
    tol_hi = b.call(min_fn, [llvm_const(dt, 1e-3), b.fmul(llvm_const(dt, 0.05), oerr)])
    in_tol = b.call(max_fn, [tol_lo, tol_hi])
    emit_chain_fused_inner_loop(
        b, mod, plan, t_val, tp1_val, nz_v, n_v, m_in, st_c_p, st_d_p, tm_c_p, in_c_p, ws,
        ric_fn, ls_fn, sig_v, rho_v, del_v, in_tol, max_in, iit_a, tail_ws, tail_b, fin_bb,
    )

    b.store(b.add(b.load(oit_a), z1), oit_a)
    emit_chain_p_matvec(
        b, t_val, dz, dw, ws["q_base"], ws["s_base"], ws["r_base"], z_cur, w_cur, pz_p, pw_p,
        dt, "pf",
    )
    emit_chain_ineq_ax(
        b, plan, t_val, z_cur, w_cur, st_c_p, st_d_p, tm_c_p, in_c_p, ws["ax_in"], "af"
    )
    emit_chain_active_grad_and_fold(
        b, plan, t_val, tp1_val, st_c_p, st_d_p, tm_c_p, in_c_p, ws["ax_in"], ws["ybar_in"],
        ws["l_in"], ws["u_in"], ws["y_in"], ws["act_in"], aty_z, aty_w, rho_v, "agf",
    )
    emit_box_active_update(
        b, n_v, ws["xs"], ws["zbar"], ws["lx_all"], ws["ux_all"], ws["zs"], ws["act_bx"],
        rho_v, dt, "bxf",
    )
    pr_v, cp_v, dr_v, ps_v, ds_v = emit_chain_kkt_residuals(
        b, mod, plan, t_val, nz_v, n_v, m_in, ws, zf, zf, False, "rf"
    )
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
    emit_chain_infeas_check(
        b, mod, plan, t_val, nz_v, n_v, m_in, st_c_p, st_d_p, tm_c_p, in_c_p, ws, rc_a, fin_p, o_upd
    )

    b.position_at_end(o_upd)
    emit_vec_copy(b, ws["xs"], ws["xbar"], n_v, "ubx")
    emit_vec_copy(b, ws["nu"], ws["nubar"], nz_v, "ubn")
    emit_vec_copy(b, ws["y_in"], ws["ybar_in"], m_in, "uby")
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
    emit_vec_copy(b, z_cur, b.gep(x_io, [z_off_io]), nz_v, "oxz")
    emit_vec_copy(b, w_cur, b.gep(x_io, [w_off_io]), nw_v, "oxw")
    emit_vec_copy(b, ws["zs"], b.gep(z_io, [z_off_io]), nz_v, "ozz")
    emit_vec_copy(b, b.gep(ws["zs"], [nz_v]), b.gep(z_io, [w_off_io]), nw_v, "ozw")
    emit_vec_copy(b, act_bx_z, b.gep(act_bx_out, [z_off_io]), nz_v, "obz")
    emit_vec_copy(b, act_bx_w, b.gep(act_bx_out, [w_off_io]), nw_v, "obw")
    emit_chain_y_io(
        b, mod, plan, t_val, tp1_val, m_st, m_st_tm, eq_len, ws, y_io, act_in_out, unpack=False
    )
    obj_s = b.fadd(
        b.fmul(half_f, emit_vec_dot(b, ws["xs"], ws["px"], n_v, dt, "objp")),
        emit_vec_dot(b, ws["q_all"], ws["xs"], n_v, dt, "objq"),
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


__all__ = ["qp_fused_chain_workspace_bytes", "emit_qp_fused_chain_module"]
