from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._solver_common import emit_is_finite, emit_vec_copy, emit_vec_fill, emit_vec_scale
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_ruiz_equilibrate_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_ruiz_equilibrate",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i32, i64 = dtype_to_llvm(dtype), ir.IntType(32), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(module, ir.FunctionType(ty, [i64, i64, i32, *([tp] * 18)]), name=fn_name)
    fn.linkage = "internal"
    (
        n_v, m_v, r_it, p_in, q_in, a_in, l_in, u_in, lx_in, ux_in,
        p_s, q_s, a_s, l_s, u_s, lx_s, ux_s, dx_sc, dy_sc, tmp_n, tmp_m,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0 = ir.Constant(i64, 0)
    zf, one_f, min_nm = (llvm_const(dtype, v) for v in (0.0, 1.0, 1e-4))
    s_lo, s_hi = llvm_const(dtype, 1e-4), llvm_const(dtype, 1e4)
    c_lo, c_hi = llvm_const(dtype, 1e-6), llvm_const(dtype, 1e6)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    nn, mn = b.mul(n_v, n_v), b.mul(m_v, n_v)
    for src, dst, cnt, tg in (
        (p_in, p_s, nn, "rp"), (q_in, q_s, n_v, "rq"), (a_in, a_s, mn, "ra"),
        (l_in, l_s, m_v, "rl"), (u_in, u_s, m_v, "ru"), (lx_in, lx_s, n_v, "rlx"),
        (ux_in, ux_s, n_v, "rux"),
    ):
        emit_vec_copy(b, src, dst, cnt, tg)
    emit_vec_fill(b, dx_sc, one_f, n_v, "rz_dx")
    emit_vec_fill(b, dy_sc, one_f, m_v, "rz_dy")

    c_a, q_inf_a, sum_p_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    b.store(one_f, c_a)
    skip_bb, run_bb = fn.append_basic_block("rz_sk"), fn.append_basic_block("rz_run")
    b.cbranch(
        b.and_(b.icmp_signed(">", r_it, ir.Constant(i32, 0)), b.icmp_signed(">", n_v, z0)),
        run_bb,
        skip_bb,
    )
    b.position_at_end(skip_bb)
    b.ret(one_f)

    b.position_at_end(run_bb)
    n_f = b.sitofp(n_v, ty)
    with emit_counted_loop(b, z0, b.sext(r_it, i64), 1, "rz_it"):
        with emit_counted_loop(b, z0, n_v, 1, "rz_cn") as jv:
            jr = b.mul(jv, n_v)

            def _p_step(kv: Any, acc: Any) -> Any:
                v = b.call(fabs_fn, [b.load(b.gep(p_s, [b.add(jr, kv)]))])
                return b.call(max_fn, [acc, v])

            def _a_step(iv: Any, acc: Any) -> Any:
                v = b.call(fabs_fn, [b.load(b.gep(a_s, [b.add(b.mul(iv, n_v), jv)]))])
                return b.call(max_fn, [acc, v])

            mp = emit_reduction_loop(b, z0, n_v, 1, zf, "rz_pm", _p_step)
            ma = emit_reduction_loop(b, z0, m_v, 1, mp, "rz_am", _a_step)
            inv_sq = b.fdiv(one_f, b.call(sqrt_fn, [ma]))
            st = b.select(b.fcmp_ordered("<", ma, min_nm), one_f, inv_sq)
            dp = b.gep(dx_sc, [jv])
            od = b.load(dp)
            nd = b.call(min_fn, [b.call(max_fn, [b.fmul(od, st), s_lo]), s_hi])
            b.store(b.fdiv(nd, od), b.gep(tmp_n, [jv]))
            b.store(nd, dp)

        with emit_counted_loop(b, z0, m_v, 1, "rz_rn") as iv:
            irw = b.mul(iv, n_v)

            def _r_step(jv: Any, acc: Any) -> Any:
                v = b.call(fabs_fn, [b.load(b.gep(a_s, [b.add(irw, jv)]))])
                return b.call(max_fn, [acc, v])

            mr = emit_reduction_loop(b, z0, n_v, 1, zf, "rz_rm", _r_step)
            inv_sr = b.fdiv(one_f, b.call(sqrt_fn, [mr]))
            sr = b.select(b.fcmp_ordered("<", mr, min_nm), one_f, inv_sr)
            dp = b.gep(dy_sc, [iv])
            od = b.load(dp)
            nd = b.call(min_fn, [b.call(max_fn, [b.fmul(od, sr), s_lo]), s_hi])
            b.store(b.fdiv(nd, od), b.gep(tmp_m, [iv]))
            b.store(nd, dp)

        b.store(zf, q_inf_a)
        b.store(zf, sum_p_a)
        with emit_counted_loop(b, z0, n_v, 1, "rz_sp") as jv:
            sj = b.load(b.gep(tmp_n, [jv]))
            qp = b.gep(q_s, [jv])
            qn = b.fmul(b.load(qp), sj)
            b.store(qn, qp)
            b.store(b.call(max_fn, [b.load(q_inf_a), b.call(fabs_fn, [qn])]), q_inf_a)
            jr = b.mul(jv, n_v)

            def _sp_step(kv: Any, acc: Any) -> Any:
                pp = b.gep(p_s, [b.add(jr, kv)])
                nv = b.fmul(b.load(pp), b.fmul(sj, b.load(b.gep(tmp_n, [kv]))))
                b.store(nv, pp)
                return b.call(max_fn, [acc, b.call(fabs_fn, [nv])])

            rm = emit_reduction_loop(b, z0, n_v, 1, zf, "rz_spk", _sp_step)
            b.store(b.fadd(b.load(sum_p_a), rm), sum_p_a)

        with emit_counted_loop(b, z0, m_v, 1, "rz_sa") as iv:
            si, irw = b.load(b.gep(tmp_m, [iv])), b.mul(iv, n_v)
            with emit_counted_loop(b, z0, n_v, 1, "rz_saj") as jv:
                ap = b.gep(a_s, [b.add(irw, jv)])
                b.store(b.fmul(b.load(ap), b.fmul(si, b.load(b.gep(tmp_n, [jv])))), ap)

        denom = b.call(max_fn, [b.fdiv(b.load(sum_p_a), n_f), b.load(q_inf_a)])
        rg = b.select(b.fcmp_ordered("<", denom, min_nm), one_f, b.fdiv(one_f, denom))
        co = b.load(c_a)
        cn = b.call(min_fn, [b.call(max_fn, [b.fmul(co, rg), c_lo]), c_hi])
        ge = b.fdiv(cn, co)
        b.store(cn, c_a)
        emit_vec_scale(b, p_s, p_s, ge, nn, "rz_gp")
        emit_vec_scale(b, q_s, q_s, ge, n_v, "rz_gq")

    with emit_counted_loop(b, z0, m_v, 1, "rz_bm") as iv:
        dyi = b.load(b.gep(dy_sc, [iv]))
        for bp in (l_s, u_s):
            p0 = b.gep(bp, [iv])
            v0 = b.load(p0)
            b.store(b.select(emit_is_finite(b, module, v0, dtype), b.fmul(v0, dyi), v0), p0)
    with emit_counted_loop(b, z0, n_v, 1, "rz_bn") as jv:
        inv_d = b.fdiv(one_f, b.load(b.gep(dx_sc, [jv])))
        for bp in (lx_s, ux_s):
            p0 = b.gep(bp, [jv])
            v0 = b.load(p0)
            b.store(b.select(emit_is_finite(b, module, v0, dtype), b.fmul(v0, inv_d), v0), p0)
    b.ret(b.load(c_a))
    return fn


def _emit_ls_eval_fn(module: ir.Module, dtype: np.dtype) -> ir.Function:
    name = f"__qp_ls_eval_{dtype.name}"
    existing = module.globals.get(name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(64)
    tp, i8p = ty.as_pointer(), i8.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(ir.VoidType(), [i64, i64, *([ty] * 6), *([tp] * 10), i8p, tp, tp]),
        name=name,
    )
    fn.linkage = "internal"
    (
        n_v, m_v, alpha, c0, c1, sc_s, rho, inv_rho,
        x_p, dx_p, ax_p, adx_p, yb_p, zb_p, l_p, u_p, lx_p, ux_p, is_eq_p, out_v, out_s,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0 = ir.Constant(i64, 0)
    val_a, slp_a = b.alloca(ty), b.alloca(ty)
    b.store(b.fadd(c0, b.fmul(alpha, c1)), val_a)
    b.store(c1, slp_a)
    s_rho = b.fmul(sc_s, rho)

    for is_box, cnt in ((False, m_v), (True, n_v)):
        tg = "lb" if is_box else "lm"
        with emit_counted_loop(b, z0, cnt, 1, tg) as iv:
            do_bb, nx_bb = fn.append_basic_block(f"{tg}_d"), fn.append_basic_block(f"{tg}_n")
            if is_box:
                b.branch(do_bb)
            else:
                ieq = b.icmp_signed("==", b.load(b.gep(is_eq_p, [iv])), ir.Constant(i8, 0))
                b.cbranch(ieq, do_bb, nx_bb)
            b.position_at_end(do_bb)
            dv = b.load(b.gep(dx_p if is_box else adx_p, [iv]))
            base_v = b.load(b.gep(x_p if is_box else ax_p, [iv]))
            mul_v = b.load(b.gep(zb_p if is_box else yb_p, [iv]))
            w = b.fadd(b.fadd(base_v, b.fmul(alpha, dv)), b.fmul(inv_rho, mul_v))
            lo_v = b.load(b.gep(lx_p if is_box else l_p, [iv]))
            hi_v = b.load(b.gep(ux_p if is_box else u_p, [iv]))
            lo_b, ck_h, hi_b, acc_b = (
                fn.append_basic_block(f"{tg}_{s}") for s in ("l", "c", "h", "a")
            )
            cond_l = (
                b.or_(b.fcmp_ordered("==", lo_v, hi_v), b.fcmp_ordered("<", w, lo_v))
                if is_box else b.fcmp_ordered("<", w, lo_v)
            )
            b.cbranch(cond_l, lo_b, ck_h)
            b.position_at_end(lo_b)
            df_l = b.fsub(w, lo_v)
            b.branch(acc_b)
            b.position_at_end(ck_h)
            b.cbranch(b.fcmp_ordered(">", w, hi_v), hi_b, nx_bb)
            b.position_at_end(hi_b)
            df_h = b.fsub(w, hi_v)
            b.branch(acc_b)
            b.position_at_end(acc_b)
            df = b.phi(ty)
            df.add_incoming(df_l, lo_b)
            df.add_incoming(df_h, hi_b)
            b.store(b.fadd(b.load(val_a), b.fmul(s_rho, b.fmul(df, dv))), val_a)
            b.store(b.fadd(b.load(slp_a), b.fmul(s_rho, b.fmul(dv, dv))), slp_a)
            b.branch(nx_bb)
            b.position_at_end(nx_bb)

    b.store(b.load(val_a), out_v)
    b.store(b.load(slp_a), out_s)
    b.ret_void()
    return fn


def emit_qp_line_search_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_exact_ls",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    eval_fn = _emit_ls_eval_fn(module, dtype)
    ty, i8, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(64)
    tp, i8p = ty.as_pointer(), i8.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(ty, [i64, i64, ty, ty, ty, ty, *([tp] * 10), i8p]),
        name=fn_name,
    )
    fn.linkage = "internal"
    (
        n_v, m_v, c0, c1, sc_s, rho, x_p, dx_p, ax_p, adx_p, yb_p, zb_p,
        l_p, u_p, lx_p, ux_p, is_eq_p,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dtype == np.dtype(np.float32)
    zf, half_f, one_f, two_f = (llvm_const(dtype, v) for v in (0.0, 0.5, 1.0, 2.0))
    tol_r = llvm_const(dtype, 1e-5 if f32 else 1e-12)
    m_frac, s_frac, cap_hi = (llvm_const(dtype, v) for v in (1e-5 if f32 else 1e-9, 0.05, 1e8))
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    inv_rho = b.fdiv(one_f, rho)

    tv_a, ts_a, alo_a, ahi_a, vlo_a, vhi_a, ac_a, vc_a, sc_a = (b.alloca(ty) for _ in range(9))
    ev_args = [
        n_v, m_v, zf, c0, c1, sc_s, rho, inv_rho,
        x_p, dx_p, ax_p, adx_p, yb_p, zb_p, l_p, u_p, lx_p, ux_p, is_eq_p, tv_a, ts_a,
    ]
    b.call(eval_fn, ev_args)
    v0 = b.load(tv_a)
    tol_ls = b.fmul(tol_r, b.call(max_fn, [one_f, b.call(fabs_fn, [v0])]))
    ev_args[2] = one_f
    b.call(eval_fn, ev_args)
    v1, s1 = b.load(tv_a), b.load(ts_a)

    ret1, ck0, ret0, brk_bb = (
        fn.append_basic_block(s) for s in ("ls_r1", "ls_c0", "ls_r0", "ls_b")
    )
    b.cbranch(b.fcmp_ordered("<=", b.call(fabs_fn, [v1]), tol_ls), ret1, ck0)
    b.position_at_end(ret1)
    b.ret(one_f)
    b.position_at_end(ck0)
    b.cbranch(b.fcmp_ordered(">=", v0, zf), ret0, brk_bb)
    b.position_at_end(ret0)
    b.ret(b.select(b.fcmp_ordered("<=", v1, zf), one_f, zf))

    b.position_at_end(brk_bb)
    in01, exp_bb, slv_bb = (fn.append_basic_block(s) for s in ("ls_01", "ls_ex", "ls_sv"))
    b.cbranch(b.fcmp_ordered(">", v1, zf), in01, exp_bb)
    b.position_at_end(in01)
    for slot, val in (
        (alo_a, zf), (vlo_a, v0), (ahi_a, one_f), (vhi_a, v1),
        (ac_a, one_f), (vc_a, v1), (sc_a, s1),
    ):
        b.store(val, slot)
    b.branch(slv_bb)

    b.position_at_end(exp_bb)
    b.store(one_f, alo_a)
    b.store(v1, vlo_a)
    g_raw = b.select(
        b.fcmp_ordered(">", s1, zf),
        b.fsub(one_f, b.fmul(llvm_const(dtype, 1.05), b.fdiv(v1, s1))),
        two_f,
    )
    b.store(b.call(min_fn, [b.call(max_fn, [g_raw, two_f]), llvm_const(dtype, 1e4)]), ahi_a)
    ec, eb, em, ed = (fn.append_basic_block(s) for s in ("ec", "eb", "em", "ed"))
    b.branch(ec)
    b.position_at_end(ec)
    ei = b.phi(i64)
    ei.add_incoming(ir.Constant(i64, 0), exp_bb)
    b.cbranch(b.icmp_signed("<", ei, ir.Constant(i64, 30)), eb, ed)
    b.position_at_end(eb)
    ah_v = b.load(ahi_a)
    ev_args[2] = ah_v
    b.call(eval_fn, ev_args)
    vh_v, sh_v = b.load(tv_a), b.load(ts_a)
    for slot, val in ((vhi_a, vh_v), (ac_a, ah_v), (vc_a, vh_v), (sc_a, sh_v)):
        b.store(val, slot)
    stop_ex = b.or_(b.fcmp_ordered(">=", vh_v, zf), b.fcmp_ordered(">=", ah_v, cap_hi))
    b.cbranch(stop_ex, ed, em)
    b.position_at_end(em)
    b.store(ah_v, alo_a)
    b.store(vh_v, vlo_a)
    b.store(b.call(min_fn, [b.fmul(ah_v, two_f), cap_hi]), ahi_a)
    ei.add_incoming(b.add(ei, ir.Constant(i64, 1)), em)
    b.branch(ec)
    b.position_at_end(ed)
    e_ret = fn.append_basic_block("er")
    b.cbranch(b.fcmp_ordered("<", b.load(vhi_a), zf), e_ret, slv_bb)
    b.position_at_end(e_ret)
    b.ret(b.load(ahi_a))

    b.position_at_end(slv_bb)
    lc, lb, ld, lh, lu = (fn.append_basic_block(s) for s in ("lc", "lb", "ld", "lh", "lu"))
    b.branch(lc)
    b.position_at_end(lc)
    li_p = b.phi(i64)
    li_p.add_incoming(ir.Constant(i64, 0), slv_bb)
    b.cbranch(b.icmp_signed("<", li_p, ir.Constant(i64, 25)), lb, ld)
    b.position_at_end(lb)
    alo, ahi, vlo, vhi = b.load(alo_a), b.load(ahi_a), b.load(vlo_a), b.load(vhi_a)
    w_d, mid = b.fsub(ahi, alo), b.fmul(half_f, b.fadd(alo, ahi))
    ok_w = fn.append_basic_block("low")
    b.cbranch(b.fcmp_ordered("<=", w_d, b.fmul(tol_r, b.call(max_fn, [one_f, ahi]))), ld, ok_w)
    b.position_at_end(ok_w)
    not_b = b.icmp_signed("!=", b.and_(li_p, ir.Constant(i64, 3)), ir.Constant(i64, 3))
    sc_v = b.load(sc_a)
    s_safe = b.select(b.fcmp_ordered(">", sc_v, zf), sc_v, one_f)
    a_nt = b.fsub(b.load(ac_a), b.fdiv(b.load(vc_a), s_safe))
    m_in = b.fmul(m_frac, w_d)
    in_nt = b.and_(
        b.fcmp_ordered(">", a_nt, b.fadd(alo, m_in)),
        b.fcmp_ordered("<", a_nt, b.fsub(ahi, m_in)),
    )
    ok_nt = b.and_(
        b.and_(
            not_b,
            b.and_(b.fcmp_ordered(">", sc_v, zf), emit_is_finite(b, module, a_nt, dtype)),
        ),
        in_nt,
    )
    dv = b.fsub(vhi, vlo)
    dv_safe = b.select(b.fcmp_ordered(">", dv, zf), dv, one_f)
    a_sc = b.fsub(alo, b.fdiv(b.fmul(vlo, w_d), dv_safe))
    s_in = b.fmul(s_frac, w_d)
    in_sc = b.and_(
        b.fcmp_ordered(">", a_sc, b.fadd(alo, s_in)),
        b.fcmp_ordered("<", a_sc, b.fsub(ahi, s_in)),
    )
    ok_sc = b.and_(
        b.and_(not_b, b.and_(b.fcmp_ordered(">", dv, zf), emit_is_finite(b, module, a_sc, dtype))),
        in_sc,
    )
    a_nx = b.select(ok_nt, a_nt, b.select(ok_sc, a_sc, mid))
    ev_args[2] = a_nx
    b.call(eval_fn, ev_args)
    vn, sn = b.load(tv_a), b.load(ts_a)
    b.cbranch(b.fcmp_ordered("<=", b.call(fabs_fn, [vn]), tol_ls), lh, lu)
    b.position_at_end(lh)
    b.ret(a_nx)
    b.position_at_end(lu)
    neg = b.fcmp_ordered("<", vn, zf)
    b.store(b.select(neg, a_nx, alo), alo_a)
    b.store(b.select(neg, vn, vlo), vlo_a)
    b.store(b.select(neg, ahi, a_nx), ahi_a)
    b.store(b.select(neg, vhi, vn), vhi_a)
    b.store(a_nx, ac_a)
    b.store(vn, vc_a)
    b.store(sn, sc_a)
    li_p.add_incoming(b.add(li_p, ir.Constant(i64, 1)), lu)
    b.branch(lc)

    b.position_at_end(ld)
    b.ret(b.fmul(half_f, b.fadd(b.load(alo_a), b.load(ahi_a))))
    return fn


__all__ = ["emit_ruiz_equilibrate_fn", "emit_qp_line_search_fn"]
