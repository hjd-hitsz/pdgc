from __future__ import annotations

from collections.abc import Callable
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ..abi import KernelStatus
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._solver_common import (
    emit_is_finite,
    emit_proj_step,
    emit_vec_clamp,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_fill,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_all_finite_vec(
    b: Any, module: ir.Module, ptr: Any, n_v: Any, dt: np.dtype, init_ok: Any, tag: str
) -> Any:
    def _step(jv: Any, acc: Any) -> Any:
        return b.and_(acc, emit_is_finite(b, module, b.load(b.gep(ptr, [jv])), dt))

    return emit_reduction_loop(b, 0, n_v, 1, init_ok, tag, _step)


def emit_vec_inf_norm(
    b: Any, module: ir.Module, ptr: Any, n_v: Any, dt: np.dtype, tag: str
) -> Any:
    ty = dtype_to_llvm(dt)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    def _step(iv: Any, acc: Any) -> Any:
        return b.call(max_fn, [acc, b.call(fabs_fn, [b.load(b.gep(ptr, [iv]))])])

    return emit_reduction_loop(b, 0, n_v, 1, llvm_const(dt, 0.0), tag, _step)


def emit_qp_is_bad(
    b: Any, module: ir.Module, p_step: Any, n_v: Any, dt: np.dtype,
    qprc: Any, qp_st: Any, ctol_d: Any, tag: str,
) -> Any:
    f64, i32, i64 = ir.DoubleType(), ir.IntType(32), ir.IntType(64)
    p_fin = emit_all_finite_vec(
        b, module, p_step, n_v, dt, ir.Constant(ir.IntType(1), 1), f"{tag}_pf"
    )
    qp_pr = b.load(b.gep(qp_st, [ir.Constant(i64, 1)]))
    c_1e2 = ir.Constant(f64, 1e-2)
    c_100 = b.fmul(ir.Constant(f64, 100.0), ctol_d)
    pr_lim = b.select(b.fcmp_ordered(">", c_1e2, c_100), c_1e2, c_100)
    max_bad = b.and_(
        b.icmp_signed("==", qprc, ir.Constant(i32, 1)), b.fcmp_ordered(">", qp_pr, pr_lim)
    )
    return b.or_(
        b.not_(p_fin), b.or_(b.icmp_signed(">=", qprc, ir.Constant(i32, 2)), max_bad)
    )


def emit_sqp_merit_and_ls(
    b: Any,
    module: ir.Module,
    fn: ir.Function,
    dt: np.dtype,
    has_bounds: bool,
    n_v: Any,
    me_v: Any,
    mi_v: Any,
    m_v: Any,
    x_p: Any,
    x_try_p: Any,
    p_step_p: Any,
    g_p: Any,
    lb_p: Any,
    ub_p: Any,
    h_p: Any,
    c_p: Any,
    h_try_p: Any,
    c_try_p: Any,
    ap_tmp_p: Any,
    y_qp_p: Any,
    pbp_v: Any,
    f_a: Any,
    l1_a: Any,
    l2_a: Any,
    mu_a: Any,
    muel_a: Any,
    del_a: Any,
    alp_a: Any,
    fev_a: Any,
    kst_a: Any,
    ft_sl: Any,
    v4_buf: Any,
    is_el: Any,
    max_ls: Any,
    m_eta: Any,
    m_tau: Any,
    m_rho: Any,
    viol_fn: ir.Function,
    l1_fn: ir.Function,
    eval_val_fn: Callable[[], Any],
    ls_acc: ir.Block,
    ls_fl: ir.Block,
    kerr_bb: ir.Block,
) -> None:
    ty, i32, i64 = dtype_to_llvm(dt), ir.IntType(32), ir.IntType(64)
    z1 = ir.Constant(i64, 1)
    zf, one_f, half_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0), llvm_const(dt, 0.5)
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    l1_lin = b.call(l1_fn, [h_p, me_v, c_p, mi_v, ap_tmp_p])
    gp = emit_vec_dot(b, g_p, p_step_p, n_v, dt, "gp")
    pbp = b.call(max_fn, [zf, pbp_v])
    max_y = emit_vec_inf_norm(b, module, y_qp_p, m_v, dt, "mxy")
    mu_v = b.select(is_el, b.load(mu_a), b.call(max_fn, [b.load(mu_a), b.fadd(max_y, one_f)]))
    dl1 = b.fsub(b.load(l1_a), l1_lin)
    req = b.fdiv(b.fadd(gp, b.fmul(half_f, pbp)), b.fmul(b.fsub(one_f, m_rho), dl1))
    mu_n = b.select(
        b.and_(b.not_(is_el), b.fcmp_ordered(">", dl1, zf)),
        b.call(max_fn, [mu_v, b.fadd(req, one_f)]),
        mu_v,
    )
    b.store(mu_n, mu_a)
    merit0 = b.fadd(b.load(f_a), b.fmul(mu_n, b.load(l1_a)))
    dmer = b.fadd(gp, b.fmul(mu_n, b.fsub(l1_lin, b.load(l1_a))))
    mer2_0 = b.fadd(b.load(f_a), b.fmul(half_f, b.fmul(b.load(muel_a), b.load(l2_a))))
    b.store(one_f, alp_a)

    pre_ls = b.block
    ls_c, ls_b, ls_ok, ls_sh = (
        fn.append_basic_block(s) for s in ("lsc", "lsb", "lsok", "lssh")
    )
    b.branch(ls_c)
    b.position_at_end(ls_c)
    ls_k = b.phi(i32)
    ls_k.add_incoming(ir.Constant(i32, 0), pre_ls)
    b.cbranch(b.icmp_signed("<", ls_k, max_ls), ls_b, ls_fl)

    b.position_at_end(ls_b)
    al = b.load(alp_a)
    emit_proj_step(b, module, x_try_p, x_p, al, p_step_p, lb_p, ub_p, n_v, dt, has_bounds, "ls_x")
    stv = eval_val_fn()
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(stv, kst_a)
    b.cbranch(b.icmp_signed("==", stv, ok_st), ls_ok, kerr_bb)

    b.position_at_end(ls_ok)
    f_tr = b.load(ft_sl)
    b.call(viol_fn, [h_try_p, me_v, c_try_p, mi_v, v4_buf])
    l1_tr, l2_tr = b.load(b.gep(v4_buf, [z1])), b.load(b.gep(v4_buf, [ir.Constant(i64, 2)]))
    mer_tr = b.fadd(f_tr, b.fmul(mu_n, l1_tr))
    arm1 = b.select(
        b.fcmp_ordered("<", dmer, zf),
        b.fcmp_ordered("<=", mer_tr, b.fadd(merit0, b.fmul(m_eta, b.fmul(al, dmer)))),
        b.fcmp_ordered("<", mer_tr, merit0),
    )
    mer2_tr = b.fadd(f_tr, b.fmul(half_f, b.fmul(b.load(muel_a), l2_tr)))
    del_v = b.load(del_a)
    arm1_ok = b.and_(emit_is_finite(b, module, mer_tr, dt), arm1)
    arm2_cond = b.select(
        b.fcmp_ordered("<", del_v, zf),
        b.fcmp_ordered("<=", mer2_tr, b.fadd(mer2_0, b.fmul(m_eta, b.fmul(al, del_v)))),
        b.fcmp_ordered("<", mer2_tr, mer2_0),
    )
    arm2_ok = b.and_(emit_is_finite(b, module, mer2_tr, dt), arm2_cond)
    b.cbranch(b.select(is_el, arm2_ok, arm1_ok), ls_acc, ls_sh)

    b.position_at_end(ls_sh)
    b.store(b.fmul(al, m_tau), alp_a)
    ls_k.add_incoming(b.add(ls_k, ir.Constant(i32, 1)), ls_sh)
    b.branch(ls_c)


def emit_sqp_sparse_elastic_body(
    b: Any,
    module: ir.Module,
    fn: ir.Function,
    dt: np.dtype,
    has_bounds: bool,
    n_v: Any,
    me_v: Any,
    mi_v: Any,
    m_v: Any,
    a_ap: Any,
    a_ai: Any,
    ws: dict[str, Any],
    c_ineq_p: Any,
    qp_fn: ir.Function,
    qp_base_args: list[Any],
    spmv: ir.Function,
    spmv_t: ir.Function,
    mu_a: Any,
    muel_a: Any,
    del_a: Any,
    elc_a: Any,
    is_el_a: Any,
    qp_mi: Any,
    qp_ea: Any,
    qp_er: Any,
    qp_st: Any,
    done_bb: ir.Block,
) -> None:
    f32 = dt == np.dtype(np.float32)
    ty, f64, i32, i64 = dtype_to_llvm(dt), ir.DoubleType(), ir.IntType(32), ir.IntType(64)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    mu_el_cap = llvm_const(dt, 1e5 if f32 else 1e7)
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    b.store(ir.Constant(i32, 1), is_el_a)
    b.store(b.add(b.load(elc_a), ir.Constant(i64, 1)), elc_a)
    g_inf = emit_vec_inf_norm(b, module, ws["g"], n_v, dt, "el_gi")
    mu_e0 = b.call(max_fn, [b.load(muel_a), b.fmul(llvm_const(dt, 10.0), b.load(mu_a))])
    mu_el = b.call(
        min_fn,
        [mu_el_cap, b.call(max_fn, [mu_e0, b.fmul(llvm_const(dt, 10.0), b.fadd(g_inf, one_f))])],
    )
    b.store(mu_el, muel_a)
    mu_el_d = b.fpext(mu_el, f64) if f32 else mu_el
    inv_mu_d = b.fdiv(ir.Constant(f64, 1.0), mu_el_d)
    emit_vec_fill(b, ws["p_step"], zf, n_v, "zp_el")
    emit_vec_fill(b, ws["y_qp"], zf, m_v, "zy_el")
    emit_vec_fill(b, ws["z_qp"], zf, n_v, "zz_el")
    b.call(qp_fn, [
        *qp_base_args, ir.Constant(i32, 0), ir.Constant(i32, 1), qp_mi, ir.Constant(i32, 0),
        qp_ea, qp_er, ir.Constant(f64, 1e-6), mu_el_d, inv_mu_d, qp_st,
    ])
    if has_bounds:
        emit_vec_clamp(b, module, ws["p_step"], ws["lx_p"], ws["ux_p"], n_v, dt, "el_cl")
    b.call(spmv, [m_v, n_v, a_ap, a_ai, ws["a_ax"], ws["p_step"], ws["ap_tmp"]])
    d_eq = emit_vec_dot(b, ws["c_all"], ws["ap_tmp"], me_v, dt, "el_deq")
    d_in = emit_reduction_loop(
        b, 0, mi_v, 1, zf, "el_din",
        lambda iv, acc: b.fadd(
            acc,
            b.fmul(
                b.call(max_fn, [zf, b.load(b.gep(c_ineq_p, [iv]))]),
                b.load(b.gep(ws["ap_tmp"], [b.add(me_v, iv)])),
            ),
        ),
    )
    del_v0 = b.fadd(
        emit_vec_dot(b, ws["g"], ws["p_step"], n_v, dt, "el_gp"),
        b.fmul(mu_el, b.fadd(d_eq, d_in)),
    )
    b.store(del_v0, del_a)
    el_sfg = fn.append_basic_block("elsg")
    el_ok = b.and_(emit_is_finite(b, module, del_v0, dt), b.fcmp_ordered("<", del_v0, zf))
    b.cbranch(el_ok, done_bb, el_sfg)

    b.position_at_end(el_sfg)
    with emit_counted_loop(b, 0, me_v, 1, "es_e") as iv:
        b.store(b.fmul(mu_el, b.load(b.gep(ws["c_all"], [iv]))), b.gep(ws["ap_tmp"], [iv]))
    with emit_counted_loop(b, 0, mi_v, 1, "es_i") as iv:
        v = b.fmul(mu_el, b.call(max_fn, [zf, b.load(b.gep(c_ineq_p, [iv]))]))
        b.store(v, b.gep(ws["ap_tmp"], [b.add(me_v, iv)]))
    b.call(spmv_t, [m_v, n_v, a_ap, a_ai, ws["a_ax"], ws["ap_tmp"], ws["aty_tmp"]])
    inv_sc = b.fdiv(one_f, b.fadd(one_f, mu_el))
    with emit_counted_loop(b, 0, n_v, 1, "es_p") as jv:
        qg = b.fadd(b.load(b.gep(ws["g"], [jv])), b.load(b.gep(ws["aty_tmp"], [jv])))
        b.store(qg, b.gep(ws["px_tmp"], [jv]))
        b.store(b.fmul(b.fneg(qg), inv_sc), b.gep(ws["p_step"], [jv]))
    if has_bounds:
        emit_vec_clamp(b, module, ws["p_step"], ws["lx_p"], ws["ux_p"], n_v, dt, "es_cl")
    b.store(emit_vec_dot(b, ws["px_tmp"], ws["p_step"], n_v, dt, "es_dg"), del_a)
    b.branch(done_bb)


def emit_sqp_step_check(
    b: Any,
    module: ir.Module,
    fn: ir.Function,
    dt: np.dtype,
    n_v: Any,
    mi_v: Any,
    m_v: Any,
    x_p: Any,
    lb_p: Any,
    ub_p: Any,
    c_ineq_p: Any,
    y_cur_p: Any,
    y_cur_in_p: Any,
    y_qp_p: Any,
    p_step_p: Any,
    lag_g_p: Any,
    cv_a: Any,
    gn_a: Any,
    muel_a: Any,
    is_el: Any,
    xtol: Any,
    ctol: Any,
    k2_buf: Any,
    kkt_fn: ir.Function,
    compute_lag_fn: Callable[[], None],
    mer_bb: ir.Block,
    conv_bb: ir.Block,
    inf_bb: ir.Block,
    oc_bb: ir.Block,
) -> None:
    f32 = dt == np.dtype(np.float32)
    i64 = ir.IntType(64)
    p_inf = emit_vec_inf_norm(b, module, p_step_p, n_v, dt, "pinf")
    st_sm, st_cv, st_uy, st_kg, st_nf, st_eb = (
        fn.append_basic_block(s) for s in ("st_sm", "st_cv", "st_uy", "st_kg", "st_nf", "st_eb")
    )
    b.cbranch(b.fcmp_ordered("<=", p_inf, xtol), st_sm, mer_bb)
    b.position_at_end(st_sm)
    b.cbranch(b.fcmp_ordered("<=", b.load(cv_a), ctol), st_cv, st_nf)
    b.position_at_end(st_cv)
    b.cbranch(is_el, st_kg, st_uy)
    b.position_at_end(st_uy)
    emit_vec_copy(b, y_qp_p, y_cur_p, m_v, "uy_cv")
    b.branch(st_kg)
    b.position_at_end(st_kg)
    compute_lag_fn()
    b.call(kkt_fn, [n_v, mi_v, x_p, lag_g_p, lb_p, ub_p, c_ineq_p, y_cur_in_p, k2_buf])
    b.store(b.load(b.gep(k2_buf, [ir.Constant(i64, 0)])), gn_a)
    b.branch(conv_bb)
    b.position_at_end(st_nf)
    cap_b = llvm_const(dt, 1e4 if f32 else 1e5)
    b.cbranch(b.and_(is_el, b.fcmp_ordered("<", b.load(muel_a), cap_b)), st_eb, inf_bb)
    b.position_at_end(st_eb)
    b.store(b.fmul(b.load(muel_a), llvm_const(dt, 100.0)), muel_a)
    b.branch(oc_bb)


__all__ = [
    "emit_all_finite_vec",
    "emit_vec_inf_norm",
    "emit_qp_is_bad",
    "emit_sqp_merit_and_ls",
    "emit_sqp_sparse_elastic_body",
    "emit_sqp_step_check",
]
