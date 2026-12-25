from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._solver_common import emit_is_finite, emit_vec_fill
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_csc_spmv_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__csc_spmv",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(ir.VoidType(), [i64, i64, i64p, i64p, tp, tp, tp])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    m_val, n_val, ap_p, ai_p, ax_p, x_p, y_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z1 = ir.Constant(i64, 1)
    emit_vec_fill(b, y_p, llvm_const(dtype, 0.0), m_val, "spmv_z")
    with emit_counted_loop(b, 0, n_val, 1, "spmv_j") as jv:
        xj = b.load(b.gep(x_p, [jv]))
        ps = b.load(b.gep(ap_p, [jv]))
        pe = b.load(b.gep(ap_p, [b.add(jv, z1)]))
        with emit_counted_loop(b, ps, pe, 1, "spmv_p") as pv:
            ri = b.load(b.gep(ai_p, [pv]))
            yp = b.gep(y_p, [ri])
            b.store(b.fadd(b.load(yp), b.fmul(b.load(b.gep(ax_p, [pv])), xj)), yp)
    b.ret_void()
    return fn


def emit_csc_spmv_t_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__csc_spmv_t",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(ir.VoidType(), [i64, i64, i64p, i64p, tp, tp, tp])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    _m_val, n_val, ap_p, ai_p, ax_p, x_p, y_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z1, zero_f = ir.Constant(i64, 1), llvm_const(dtype, 0.0)
    with emit_counted_loop(b, 0, n_val, 1, "spmvt_j") as jv:
        ps = b.load(b.gep(ap_p, [jv]))
        pe = b.load(b.gep(ap_p, [b.add(jv, z1)]))

        def _step(pv: Any, acc: Any) -> Any:
            ri = b.load(b.gep(ai_p, [pv]))
            return b.fadd(acc, b.fmul(b.load(b.gep(ax_p, [pv])), b.load(b.gep(x_p, [ri]))))

        b.store(emit_reduction_loop(b, ps, pe, 1, zero_f, "spmvt_p", _step), b.gep(y_p, [jv]))
    b.ret_void()
    return fn


def emit_ruiz_equil_sparse_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__ruiz_equil_sparse",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i32, i64 = dtype_to_llvm(dtype), ir.IntType(32), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(
        ir.VoidType(),
        [i64, i64, i64p, i64p, tp, i64p, i64p, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, i32],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_val, m_val, p_ap, p_ai, p_ax, a_ap, a_ai, a_ax, q_p, l_p, u_p, lx_p, ux_p,
        dx_p, ey_p, c_out, wn_p, wm_p, ruiz_iters,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    f32 = dtype == np.dtype(np.float32)
    zero_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    z_thr = llvm_const(dtype, 1e-6 if f32 else 1e-12)
    min_sc = llvm_const(dtype, 1e-4 if f32 else 1e-8)
    max_sc = llvm_const(dtype, 1e4 if f32 else 1e8)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    emit_vec_fill(b, dx_p, one_f, n_val, "rz_dx1")
    emit_vec_fill(b, ey_p, one_f, m_val, "rz_ey1")
    c_a = b.alloca(ty)
    b.store(one_f, c_a)
    go_bb, ret_bb = fn.append_basic_block("rz_go"), fn.append_basic_block("rz_ret")
    run_ok = b.and_(
        b.icmp_signed(">", ruiz_iters, ir.Constant(i32, 0)), b.icmp_signed(">", n_val, z0)
    )
    b.cbranch(run_ok, go_bb, ret_bb)

    b.position_at_end(go_bb)
    n_f = b.sitofp(n_val, ty)
    def _accum_p_norm(tag: str) -> None:
        with emit_counted_loop(b, 0, n_val, 1, f"{tag}_n") as jv:
            ps, pe = b.load(b.gep(p_ap, [jv])), b.load(b.gep(p_ap, [b.add(jv, z1)]))
            with emit_counted_loop(b, ps, pe, 1, f"{tag}_p") as pv:
                ri = b.load(b.gep(p_ai, [pv]))
                av = b.call(fabs_fn, [b.load(b.gep(p_ax, [pv]))])
                wj, wr = b.gep(wn_p, [jv]), b.gep(wn_p, [ri])
                b.store(b.call(max_fn, [b.load(wj), av]), wj)
                b.store(b.call(max_fn, [b.load(wr), av]), wr)

    with emit_counted_loop(b, 0, b.sext(ruiz_iters, i64), 1, "rz_it"):
        emit_vec_fill(b, wn_p, zero_f, n_val, "rz_wnz")
        emit_vec_fill(b, wm_p, zero_f, m_val, "rz_wmz")
        _accum_p_norm("rz_p1")
        with emit_counted_loop(b, 0, n_val, 1, "rz_an") as jv:
            ps, pe = b.load(b.gep(a_ap, [jv])), b.load(b.gep(a_ap, [b.add(jv, z1)]))
            with emit_counted_loop(b, ps, pe, 1, "rz_ap") as pv:
                ri = b.load(b.gep(a_ai, [pv]))
                av = b.call(fabs_fn, [b.load(b.gep(a_ax, [pv]))])
                wj, wr = b.gep(wn_p, [jv]), b.gep(wm_p, [ri])
                b.store(b.call(max_fn, [b.load(wj), av]), wj)
                b.store(b.call(max_fn, [b.load(wr), av]), wr)

        with emit_counted_loop(b, 0, n_val, 1, "rz_dxu") as jv:
            nv = b.load(b.gep(wn_p, [jv]))
            raw = b.select(
                b.fcmp_ordered("<=", nv, z_thr), one_f, b.fdiv(one_f, b.call(sqrt_fn, [nv]))
            )
            old_d = b.load(b.gep(dx_p, [jv]))
            new_d = b.call(min_fn, [b.call(max_fn, [b.fmul(old_d, raw), min_sc]), max_sc])
            eff = b.fdiv(new_d, old_d)
            b.store(new_d, b.gep(dx_p, [jv]))
            b.store(eff, b.gep(wn_p, [jv]))
            qp = b.gep(q_p, [jv])
            b.store(b.fmul(b.load(qp), eff), qp)

        with emit_counted_loop(b, 0, m_val, 1, "rz_eyu") as iv:
            nv = b.load(b.gep(wm_p, [iv]))
            raw = b.select(
                b.fcmp_ordered("<=", nv, z_thr), one_f, b.fdiv(one_f, b.call(sqrt_fn, [nv]))
            )
            old_e = b.load(b.gep(ey_p, [iv]))
            new_e = b.call(min_fn, [b.call(max_fn, [b.fmul(old_e, raw), min_sc]), max_sc])
            b.store(new_e, b.gep(ey_p, [iv]))
            b.store(b.fdiv(new_e, old_e), b.gep(wm_p, [iv]))

        with emit_counted_loop(b, 0, n_val, 1, "rz_as") as jv:
            dj = b.load(b.gep(wn_p, [jv]))
            ps, pe = b.load(b.gep(a_ap, [jv])), b.load(b.gep(a_ap, [b.add(jv, z1)]))
            with emit_counted_loop(b, ps, pe, 1, "rz_asp") as pv:
                ri = b.load(b.gep(a_ai, [pv]))
                ap = b.gep(a_ax, [pv])
                b.store(b.fmul(b.load(ap), b.fmul(b.load(b.gep(wm_p, [ri])), dj)), ap)
        with emit_counted_loop(b, 0, n_val, 1, "rz_ps") as jv:
            dj = b.load(b.gep(wn_p, [jv]))
            ps, pe = b.load(b.gep(p_ap, [jv])), b.load(b.gep(p_ap, [b.add(jv, z1)]))
            with emit_counted_loop(b, ps, pe, 1, "rz_psp") as pv:
                ri = b.load(b.gep(p_ai, [pv]))
                pp = b.gep(p_ax, [pv])
                b.store(b.fmul(b.load(pp), b.fmul(b.load(b.gep(wn_p, [ri])), dj)), pp)

        emit_vec_fill(b, wn_p, zero_f, n_val, "rz_pc0")
        _accum_p_norm("rz_p2")
        p_sum = emit_reduction_loop(
            b, 0, n_val, 1, zero_f, "rz_ps2",
            lambda jv, acc: b.fadd(acc, b.load(b.gep(wn_p, [jv]))),
        )
        q_inf = emit_reduction_loop(
            b, 0, n_val, 1, zero_f, "rz_qi",
            lambda jv, acc: b.call(max_fn, [acc, b.call(fabs_fn, [b.load(b.gep(q_p, [jv]))])]),
        )
        cnorm = b.call(max_fn, [b.fdiv(p_sum, n_f), q_inf])
        raw_g = b.select(b.fcmp_ordered("<=", cnorm, z_thr), one_f, b.fdiv(one_f, cnorm))
        old_c = b.load(c_a)
        new_c = b.call(min_fn, [b.call(max_fn, [b.fmul(old_c, raw_g), min_sc]), max_sc])
        gam = b.fdiv(new_c, old_c)
        b.store(new_c, c_a)
        with emit_counted_loop(b, 0, b.load(b.gep(p_ap, [n_val])), 1, "rz_pg") as pv:
            pp = b.gep(p_ax, [pv])
            b.store(b.fmul(b.load(pp), gam), pp)
        with emit_counted_loop(b, 0, n_val, 1, "rz_qg") as jv:
            qp = b.gep(q_p, [jv])
            b.store(b.fmul(b.load(qp), gam), qp)

    with emit_counted_loop(b, 0, m_val, 1, "rz_lu") as iv:
        ei = b.load(b.gep(ey_p, [iv]))
        lp, up = b.gep(l_p, [iv]), b.gep(u_p, [iv])
        lv, uv = b.load(lp), b.load(up)
        b.store(b.select(emit_is_finite(b, module, lv, dtype), b.fmul(lv, ei), lv), lp)
        b.store(b.select(emit_is_finite(b, module, uv, dtype), b.fmul(uv, ei), uv), up)
    with emit_counted_loop(b, 0, n_val, 1, "rz_bx") as jv:
        dj = b.load(b.gep(dx_p, [jv]))
        lxp, uxp = b.gep(lx_p, [jv]), b.gep(ux_p, [jv])
        lxv, uxv = b.load(lxp), b.load(uxp)
        b.store(b.select(emit_is_finite(b, module, lxv, dtype), b.fdiv(lxv, dj), lxv), lxp)
        b.store(b.select(emit_is_finite(b, module, uxv, dtype), b.fdiv(uxv, dj), uxv), uxp)
    b.branch(ret_bb)

    b.position_at_end(ret_bb)
    b.store(b.load(c_a), c_out)
    b.ret_void()
    return fn


def emit_qp_1d_linesearch_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_1d_linesearch",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p = ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        ty, [i64, i64, ty, ty, ty, ty, ty, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, i8p]
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_val, m_val, b0_v, a0_v, wp_v, rho_y, rho_x,
        x_p, dx_p, zbar_p, lx_p, ux_p, ax_p, dax_p, ybar_p, l_p, u_p, is_eq_p,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dtype == np.dtype(np.float32)
    z_f, one_f, half_f, two_f = (llvm_const(dtype, v) for v in (0.0, 1.0, 0.5, 2.0))
    eps_tol = llvm_const(dtype, 1e-6 if f32 else 1e-12)
    a_tol, a_max = llvm_const(dtype, 1e-6 if f32 else 1e-13), llvm_const(dtype, 1e6)
    inv_ry, inv_rx = b.fdiv(one_f, rho_y), b.fdiv(one_f, rho_x)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    def _eval_ggp(alp: Any, tag: str) -> tuple[Any, Any]:
        p_a, pp_a = b.alloca(ty), b.alloca(ty)
        b.store(z_f, p_a)
        b.store(z_f, pp_a)
        with emit_counted_loop(b, 0, m_val, 1, f"{tag}_m") as iv:
            is_iq = b.icmp_signed("==", b.load(b.gep(is_eq_p, [iv])), ir.Constant(i8, 0))
            da = b.load(b.gep(dax_p, [iv]))
            wi = b.fadd(
                b.fadd(b.load(b.gep(ax_p, [iv])), b.fmul(inv_ry, b.load(b.gep(ybar_p, [iv])))),
                b.fmul(alp, da),
            )
            li_v, ui_v = b.load(b.gep(l_p, [iv])), b.load(b.gep(u_p, [iv]))
            act = b.and_(is_iq, b.or_(b.fcmp_ordered("<", wi, li_v), b.fcmp_ordered(">", wi, ui_v)))
            pi_v = b.call(min_fn, [b.call(max_fn, [wi, li_v]), ui_v])
            dp_i = b.select(act, b.fmul(da, b.fmul(rho_y, b.fsub(wi, pi_v))), z_f)
            b.store(b.fadd(b.load(p_a), dp_i), p_a)
            b.store(b.fadd(b.load(pp_a), b.select(act, b.fmul(rho_y, b.fmul(da, da)), z_f)), pp_a)
        with emit_counted_loop(b, 0, n_val, 1, f"{tag}_n") as jv:
            dj = b.load(b.gep(dx_p, [jv]))
            wj = b.fadd(
                b.fadd(b.load(b.gep(x_p, [jv])), b.fmul(inv_rx, b.load(b.gep(zbar_p, [jv])))),
                b.fmul(alp, dj),
            )
            lxv, uxv = b.load(b.gep(lx_p, [jv])), b.load(b.gep(ux_p, [jv]))
            act = b.or_(b.fcmp_ordered("<", wj, lxv), b.fcmp_ordered(">", wj, uxv))
            pj = b.call(min_fn, [b.call(max_fn, [wj, lxv]), uxv])
            dp_j = b.select(act, b.fmul(dj, b.fmul(rho_x, b.fsub(wj, pj))), z_f)
            b.store(b.fadd(b.load(p_a), dp_j), p_a)
            b.store(b.fadd(b.load(pp_a), b.select(act, b.fmul(rho_x, b.fmul(dj, dj)), z_f)), pp_a)
        gv = b.fadd(b.fadd(b0_v, b.fmul(alp, a0_v)), b.fmul(wp_v, b.load(p_a)))
        return gv, b.fadd(a0_v, b.fmul(wp_v, b.load(pp_a)))

    ret_a, lo_a, hi_a, glo_a, ghi_a, cur_a, gc_a, gpc_a, pw_a = (b.alloca(ty) for _ in range(9))
    st_a = b.alloca(i32)
    g0, _gp0 = _eval_ggp(z_f, "ls0")
    tol = b.fmul(eps_tol, b.call(max_fn, [one_f, b.call(fabs_fn, [g0])]))
    done_bb, chk1_bb = fn.append_basic_block("ls_dn"), fn.append_basic_block("ls_c1")
    b.store(z_f, ret_a)
    b.cbranch(b.fcmp_ordered(">=", g0, z_f), done_bb, chk1_bb)

    b.position_at_end(chk1_bb)
    g1, gp1 = _eval_ggp(one_f, "ls1")
    b.store(one_f, ret_a)
    br_chk, hi_le1, hi_gt1, brk_ok = (
        fn.append_basic_block(s) for s in ("ls_bc", "ls_le1", "ls_gt1", "ls_bk")
    )
    b.cbranch(b.fcmp_ordered("<=", b.call(fabs_fn, [g1]), tol), done_bb, br_chk)
    b.position_at_end(br_chk)
    b.cbranch(b.fcmp_ordered(">", g1, z_f), hi_le1, hi_gt1)

    b.position_at_end(hi_le1)
    for slot, val in (
        (lo_a, z_f), (glo_a, g0), (hi_a, one_f), (ghi_a, g1),
        (cur_a, one_f), (gc_a, g1), (gpc_a, gp1),
    ):
        b.store(val, slot)
    b.branch(brk_ok)

    b.position_at_end(hi_gt1)
    n1 = b.select(b.fcmp_ordered(">", gp1, z_f), b.fsub(one_f, b.fdiv(g1, gp1)), two_f)
    hi0 = b.call(min_fn, [b.call(max_fn, [two_f, n1]), a_max])
    for slot, val in ((lo_a, one_f), (glo_a, g1), (hi_a, hi0)):
        b.store(val, slot)
    ec, eb, e_hit, e_pos, e_adv = (
        fn.append_basic_block(s) for s in ("le_c", "le_b", "le_h", "le_p", "le_a")
    )
    b.branch(ec)
    b.position_at_end(ec)
    ei = b.phi(i64)
    ei.add_incoming(ir.Constant(i64, 0), hi_gt1)
    b.cbranch(b.icmp_signed("<", ei, ir.Constant(i64, 24)), eb, e_hit)
    b.position_at_end(eb)
    hv = b.load(hi_a)
    gh, gph = _eval_ggp(hv, "lse")
    b.store(hv, ret_a)
    b.cbranch(b.fcmp_ordered("<=", b.call(fabs_fn, [gh]), tol), done_bb, e_pos)
    b.position_at_end(e_pos)
    for slot, val in ((ghi_a, gh), (cur_a, hv), (gc_a, gh), (gpc_a, gph)):
        b.store(val, slot)
    b.cbranch(b.fcmp_ordered(">", gh, z_f), brk_ok, e_adv)
    b.position_at_end(e_adv)
    nxt = b.select(b.fcmp_ordered(">", gph, z_f), b.fsub(hv, b.fdiv(gh, gph)), b.fmul(two_f, hv))
    hi_n = b.call(min_fn, [b.call(max_fn, [b.fmul(two_f, hv), nxt]), a_max])
    for slot, val in ((lo_a, hv), (glo_a, gh), (hi_a, hi_n)):
        b.store(val, slot)
    ei.add_incoming(b.add(ei, ir.Constant(i64, 1)), e_adv)
    b.cbranch(b.fcmp_ordered(">=", hv, a_max), e_hit, ec)
    b.position_at_end(e_hit)
    b.store(b.load(hi_a), ret_a)
    b.branch(done_bb)

    b.position_at_end(brk_ok)
    b.store(b.fsub(b.load(hi_a), b.load(lo_a)), pw_a)
    b.store(ir.Constant(i32, 0), st_a)
    nc, nb, n_fin, n_upd = (fn.append_basic_block(s) for s in ("ln_c", "ln_b", "ln_f", "ln_u"))
    b.branch(nc)
    b.position_at_end(nc)
    ni = b.phi(i64)
    ni.add_incoming(ir.Constant(i64, 0), brk_ok)
    b.cbranch(b.icmp_signed("<", ni, ir.Constant(i64, 28)), nb, n_fin)
    b.position_at_end(nb)
    lo_v, hi_v, glo_v, ghi_v = b.load(lo_a), b.load(hi_a), b.load(glo_a), b.load(ghi_a)
    mid, gpc_v = b.fmul(half_f, b.fadd(lo_v, hi_v)), b.load(gpc_a)
    a_nw = b.select(
        b.fcmp_ordered(">", gpc_v, z_f), b.fsub(b.load(cur_a), b.fdiv(b.load(gc_a), gpc_v)), mid
    )
    dg_br = b.fsub(ghi_v, glo_v)
    a_sc = b.select(
        b.fcmp_ordered(">", dg_br, z_f),
        b.fsub(lo_v, b.fdiv(b.fmul(glo_v, b.fsub(hi_v, lo_v)), dg_br)), mid,
    )
    nw_in = b.and_(b.fcmp_ordered(">", a_nw, lo_v), b.fcmp_ordered("<", a_nw, hi_v))
    sc_in = b.and_(b.fcmp_ordered(">", a_sc, lo_v), b.fcmp_ordered("<", a_sc, hi_v))
    a_try = b.select(
        b.icmp_signed(">=", b.load(st_a), ir.Constant(i32, 2)),
        mid, b.select(nw_in, a_nw, b.select(sc_in, a_sc, mid)),
    )
    gt, gpt = _eval_ggp(a_try, "lsn")
    b.store(a_try, ret_a)
    w_tol = b.fmul(a_tol, b.call(max_fn, [one_f, a_try]))
    conv = b.or_(
        b.fcmp_ordered("<=", b.call(fabs_fn, [gt]), tol),
        b.fcmp_ordered("<=", b.fsub(hi_v, lo_v), w_tol),
    )
    b.cbranch(conv, done_bb, n_upd)
    b.position_at_end(n_upd)
    lt0 = b.fcmp_ordered("<", gt, z_f)
    lo_n, hi_n2 = b.select(lt0, a_try, lo_v), b.select(lt0, hi_v, a_try)
    w_new = b.fsub(hi_n2, lo_n)
    shrunk = b.fcmp_ordered("<=", w_new, b.fmul(half_f, b.load(pw_a)))
    st_n = b.select(shrunk, ir.Constant(i32, 0), b.add(b.load(st_a), ir.Constant(i32, 1)))
    for slot, val in (
        (lo_a, lo_n), (glo_a, b.select(lt0, gt, glo_v)),
        (hi_a, hi_n2), (ghi_a, b.select(lt0, ghi_v, gt)),
        (cur_a, a_try), (gc_a, gt), (gpc_a, gpt), (st_a, st_n), (pw_a, w_new),
    ):
        b.store(val, slot)
    ni.add_incoming(b.add(ni, ir.Constant(i64, 1)), n_upd)
    b.branch(nc)
    b.position_at_end(n_fin)
    b.store(b.fmul(half_f, b.fadd(b.load(lo_a), b.load(hi_a))), ret_a)
    b.branch(done_bb)
    b.position_at_end(done_bb)
    b.ret(b.load(ret_a))
    return fn


__all__ = [
    "emit_csc_spmv_fn", "emit_csc_spmv_t_fn",
    "emit_ruiz_equil_sparse_fn", "emit_qp_1d_linesearch_fn",
]
