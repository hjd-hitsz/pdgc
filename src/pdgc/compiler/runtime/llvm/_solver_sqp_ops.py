from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import emit_vec_copy, emit_vec_dot
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_sqp_eye_fn(
    module: ir.Module, dtype: np.dtype, fn_name: str = "__sqp_eye"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    fn = ir.Function(module, ir.FunctionType(ir.VoidType(), [i64, ty.as_pointer()]), name=fn_name)
    fn.linkage = "internal"
    n_v, m_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    with emit_counted_loop(b, 0, n_v, 1, "se_i") as iv:
        row = b.mul(iv, n_v)
        with emit_counted_loop(b, 0, n_v, 1, "se_j") as jv:
            v = b.select(b.icmp_signed("==", iv, jv), one_f, zf)
            b.store(v, b.gep(m_p, [b.add(row, jv)]))
    b.ret_void()
    return fn


def emit_sqp_dense_mv_fn(
    module: ir.Module, dtype: np.dtype, fn_name: str = "__sqp_dmv"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(
        module, ir.FunctionType(ir.VoidType(), [i64, i64, tp, tp, tp]), name=fn_name
    )
    fn.linkage = "internal"
    rows, cols, mat_p, x_p, out_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    with emit_counted_loop(b, 0, rows, 1, "dmv_r") as rv:
        dv = emit_vec_dot(b, b.gep(mat_p, [b.mul(rv, cols)]), x_p, cols, dtype, "dmv_d")
        b.store(dv, b.gep(out_p, [rv]))
    b.ret_void()
    return fn


def emit_sqp_dense_mvt_add_fn(
    module: ir.Module, dtype: np.dtype, fn_name: str = "__sqp_dmvt_add"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(
        module, ir.FunctionType(ir.VoidType(), [i64, i64, tp, tp, tp, tp]), name=fn_name
    )
    fn.linkage = "internal"
    m_v, n_v, a_p, y_p, g_p, out_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    emit_vec_copy(b, g_p, out_p, n_v, "mvt_cp")
    with emit_counted_loop(b, 0, m_v, 1, "mvt_i") as iv:
        yi = b.load(b.gep(y_p, [iv]))
        row = b.gep(a_p, [b.mul(iv, n_v)])
        with emit_counted_loop(b, 0, n_v, 1, "mvt_j") as jv:
            op = b.gep(out_p, [jv])
            av = b.load(b.gep(row, [jv]))
            b.store(b.fadd(b.load(op), b.fmul(yi, av)), op)
    b.ret_void()
    return fn


def emit_sqp_viol_merit_fn(
    module: ir.Module, dtype: np.dtype, fn_name: str = "__sqp_viol"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(
        module, ir.FunctionType(ir.VoidType(), [tp, i64, tp, i64, tp]), name=fn_name
    )
    fn.linkage = "internal"
    h_p, me_v, c_p, mi_v, out4 = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zf = llvm_const(dtype, 0.0)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    eq_inf, in_inf, l1_a, l2_a = (b.alloca(ty) for _ in range(4))
    for sl in (eq_inf, in_inf, l1_a, l2_a):
        b.store(zf, sl)
    with emit_counted_loop(b, 0, me_v, 1, "sv_e") as iv:
        hv = b.load(b.gep(h_p, [iv]))
        ah = b.call(fabs_fn, [hv])
        b.store(b.call(max_fn, [b.load(eq_inf), ah]), eq_inf)
        b.store(b.fadd(b.load(l1_a), ah), l1_a)
        b.store(b.fadd(b.load(l2_a), b.fmul(hv, hv)), l2_a)
    with emit_counted_loop(b, 0, mi_v, 1, "sv_i") as iv:
        cv = b.load(b.gep(c_p, [iv]))
        pc = b.call(max_fn, [zf, cv])
        b.store(b.call(max_fn, [b.load(in_inf), pc]), in_inf)
        b.store(b.fadd(b.load(l1_a), pc), l1_a)
        b.store(b.fadd(b.load(l2_a), b.fmul(pc, pc)), l2_a)
    eq_v, in_v = b.load(eq_inf), b.load(in_inf)
    for idx, v in enumerate((b.call(max_fn, [eq_v, in_v]), b.load(l1_a), b.load(l2_a), eq_v)):
        b.store(v, b.gep(out4, [ir.Constant(i64, idx)]))
    b.ret_void()
    return fn


def emit_sqp_kkt_metrics_fn(
    module: ir.Module, dtype: np.dtype, has_bounds: bool, fn_name: str = "__sqp_kkt"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(ir.VoidType(), [i64, i64, tp, tp, tp, tp, tp, tp, tp]),
        name=fn_name,
    )
    fn.linkage = "internal"
    n_v, mi_v, x_p, lg_p, lb_p, ub_p, c_p, li_p, out2 = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zf = llvm_const(dtype, 0.0)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    gn_a, cp_a = b.alloca(ty), b.alloca(ty)
    b.store(zf, gn_a)
    b.store(zf, cp_a)
    with emit_counted_loop(b, 0, n_v, 1, "sk_n") as jv:
        lgv = b.load(b.gep(lg_p, [jv]))
        if has_bounds:
            xv = b.load(b.gep(x_p, [jv]))
            lo, hi = b.load(b.gep(lb_p, [jv])), b.load(b.gep(ub_p, [jv]))
            prj = b.call(min_fn, [b.call(max_fn, [b.fsub(xv, lgv), lo]), hi])
            err = b.call(fabs_fn, [b.fsub(xv, prj)])
        else:
            err = b.call(fabs_fn, [lgv])
        b.store(b.call(max_fn, [b.load(gn_a), err]), gn_a)
    with emit_counted_loop(b, 0, mi_v, 1, "sk_i") as iv:
        prod_v = b.fmul(b.load(b.gep(li_p, [iv])), b.load(b.gep(c_p, [iv])))
        b.store(b.call(max_fn, [b.load(cp_a), b.call(fabs_fn, [prod_v])]), cp_a)
    b.store(b.load(gn_a), b.gep(out2, [ir.Constant(i64, 0)]))
    b.store(b.load(cp_a), b.gep(out2, [ir.Constant(i64, 1)]))
    b.ret_void()
    return fn


def emit_sqp_l1_lin_fn(
    module: ir.Module, dtype: np.dtype, fn_name: str = "__sqp_l1_lin"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(module, ir.FunctionType(ty, [tp, i64, tp, i64, tp]), name=fn_name)
    fn.linkage = "internal"
    h_p, me_v, c_p, mi_v, ap_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zf = llvm_const(dtype, 0.0)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    acc_a = b.alloca(ty)
    b.store(zf, acc_a)
    with emit_counted_loop(b, 0, me_v, 1, "sl1_e") as iv:
        val = b.fadd(b.load(b.gep(h_p, [iv])), b.load(b.gep(ap_p, [iv])))
        b.store(b.fadd(b.load(acc_a), b.call(fabs_fn, [val])), acc_a)
    with emit_counted_loop(b, 0, mi_v, 1, "sl1_i") as iv:
        val = b.fadd(b.load(b.gep(c_p, [iv])), b.load(b.gep(ap_p, [b.add(me_v, iv)])))
        b.store(b.fadd(b.load(acc_a), b.call(max_fn, [zf, val])), acc_a)
    b.ret(b.load(acc_a))
    return fn


def emit_sqp_bounds_shift_fn(
    module: ir.Module, dtype: np.dtype, has_bounds: bool, fn_name: str = "__sqp_bshift"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(ir.VoidType(), [i64, i64, i64, tp, tp, tp, tp, tp, tp, tp, tp, tp]),
        name=fn_name,
    )
    fn.linkage = "internal"
    n_v, me_v, mi_v, h_p, c_p, x_p, lb_p, ub_p, l_qp, u_qp, lx_p, ux_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    ninf = llvm_const(dtype, float("-inf"))
    with emit_counted_loop(b, 0, me_v, 1, "sbs_e") as iv:
        nh = b.fneg(b.load(b.gep(h_p, [iv])))
        b.store(nh, b.gep(l_qp, [iv]))
        b.store(nh, b.gep(u_qp, [iv]))
    with emit_counted_loop(b, 0, mi_v, 1, "sbs_i") as iv:
        row = b.add(me_v, iv)
        b.store(ninf, b.gep(l_qp, [row]))
        b.store(b.fneg(b.load(b.gep(c_p, [iv]))), b.gep(u_qp, [row]))
    if has_bounds:
        with emit_counted_loop(b, 0, n_v, 1, "sbs_x") as jv:
            xv = b.load(b.gep(x_p, [jv]))
            b.store(b.fsub(b.load(b.gep(lb_p, [jv])), xv), b.gep(lx_p, [jv]))
            b.store(b.fsub(b.load(b.gep(ub_p, [jv])), xv), b.gep(ux_p, [jv]))
    b.ret_void()
    return fn


def emit_sqp_powell_bfgs_fn(
    module: ir.Module, dtype: np.dtype, mv_fn: ir.Function, fn_name: str = "__sqp_pbfgs"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(
        module, ir.FunctionType(ir.VoidType(), [i64, tp, tp, tp, tp, tp]), name=fn_name
    )
    fn.linkage = "internal"
    n_v, b_p, s_p, y_p, bs_p, r_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dtype == np.dtype(np.float32)
    z1 = ir.Constant(i64, 1)
    one_f, half_f = llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    c_02, c_08 = llvm_const(dtype, 0.2), llvm_const(dtype, 0.8)
    eps_c = llvm_const(dtype, 1e-7 if f32 else 1e-14)
    b.call(mv_fn, [n_v, n_v, b_p, s_p, bs_p])
    sbs = emit_vec_dot(b, s_p, bs_p, n_v, dtype, "pb_sbs")
    sy = emit_vec_dot(b, s_p, y_p, n_v, dtype, "pb_sy")
    go1, go2, done = (fn.append_basic_block(s) for s in ("pb_g1", "pb_g2", "pb_dn"))
    b.cbranch(b.fcmp_ordered(">", sbs, eps_c), go1, done)

    b.position_at_end(go1)
    denom = b.fsub(sbs, sy)
    th_damp = b.fdiv(b.fmul(c_08, sbs), denom)
    theta = b.select(b.fcmp_ordered(">=", sy, b.fmul(c_02, sbs)), one_f, th_damp)
    om_th = b.fsub(one_f, theta)
    with emit_counted_loop(b, 0, n_v, 1, "pb_r") as iv:
        rv = b.fadd(
            b.fmul(theta, b.load(b.gep(y_p, [iv]))),
            b.fmul(om_th, b.load(b.gep(bs_p, [iv]))),
        )
        b.store(rv, b.gep(r_p, [iv]))
    sr = emit_vec_dot(b, s_p, r_p, n_v, dtype, "pb_sr")
    b.cbranch(b.fcmp_ordered(">", sr, eps_c), go2, done)

    b.position_at_end(go2)
    inv_sbs, inv_sr = b.fdiv(one_f, sbs), b.fdiv(one_f, sr)
    with emit_counted_loop(b, 0, n_v, 1, "pb_ui") as iv:
        row = b.mul(iv, n_v)
        bsi = b.fmul(b.load(b.gep(bs_p, [iv])), inv_sbs)
        ri = b.fmul(b.load(b.gep(r_p, [iv])), inv_sr)
        with emit_counted_loop(b, 0, n_v, 1, "pb_uj") as jv:
            bp = b.gep(b_p, [b.add(row, jv)])
            d1 = b.fmul(bsi, b.load(b.gep(bs_p, [jv])))
            d2 = b.fmul(ri, b.load(b.gep(r_p, [jv])))
            b.store(b.fadd(b.fsub(b.load(bp), d1), d2), bp)
    with emit_counted_loop(b, 0, n_v, 1, "pb_si") as iv:
        row_i = b.mul(iv, n_v)
        with emit_counted_loop(b, b.add(iv, z1), n_v, 1, "pb_sj") as jv:
            p_ij = b.gep(b_p, [b.add(row_i, jv)])
            p_ji = b.gep(b_p, [b.add(b.mul(jv, n_v), iv)])
            avg = b.fmul(half_f, b.fadd(b.load(p_ij), b.load(p_ji)))
            b.store(avg, p_ij)
            b.store(avg, p_ji)
    b.branch(done)

    b.position_at_end(done)
    b.ret_void()
    return fn


def emit_sqp_dense_elastic_build_fn(
    module: ir.Module, dtype: np.dtype, fn_name: str = "__sqp_del_bld"
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(ir.VoidType(), [i64, i64, i64, tp, tp, tp, tp, tp, ty, ty, tp, tp]),
        name=fn_name,
    )
    fn.linkage = "internal"
    n_v, me_v, mi_v, b_p, g_p, a_p, h_p, c_p, mu_el, d_reg, p_out, q_out = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zf = llvm_const(dtype, 0.0)
    emit_vec_copy(b, b_p, p_out, b.mul(n_v, n_v), "elb_p")
    emit_vec_copy(b, g_p, q_out, n_v, "elb_q")
    with emit_counted_loop(b, 0, n_v, 1, "elb_rg") as jv:
        dp = b.gep(p_out, [b.add(b.mul(jv, n_v), jv)])
        b.store(b.fadd(b.load(dp), d_reg), dp)
    with emit_counted_loop(b, 0, me_v, 1, "elb_e") as iv:
        row = b.gep(a_p, [b.mul(iv, n_v)])
        m_hi = b.fmul(mu_el, b.load(b.gep(h_p, [iv])))
        with emit_counted_loop(b, 0, n_v, 1, "elb_ej") as jv:
            aj = b.load(b.gep(row, [jv]))
            qp = b.gep(q_out, [jv])
            b.store(b.fadd(b.load(qp), b.fmul(m_hi, aj)), qp)
            m_aj = b.fmul(mu_el, aj)
            pr = b.mul(jv, n_v)
            with emit_counted_loop(b, 0, n_v, 1, "elb_ek") as kv:
                pp = b.gep(p_out, [b.add(pr, kv)])
                b.store(b.fadd(b.load(pp), b.fmul(m_aj, b.load(b.gep(row, [kv])))), pp)
    with emit_counted_loop(b, 0, mi_v, 1, "elb_i") as iv:
        ci = b.load(b.gep(c_p, [iv]))
        pos_bb, nx_bb = fn.append_basic_block("elb_ip"), fn.append_basic_block("elb_in")
        b.cbranch(b.fcmp_ordered(">", ci, zf), pos_bb, nx_bb)
        b.position_at_end(pos_bb)
        row = b.gep(a_p, [b.mul(b.add(me_v, iv), n_v)])
        m_ci = b.fmul(mu_el, ci)
        with emit_counted_loop(b, 0, n_v, 1, "elb_ij") as jv:
            aj = b.load(b.gep(row, [jv]))
            qp = b.gep(q_out, [jv])
            b.store(b.fadd(b.load(qp), b.fmul(m_ci, aj)), qp)
            m_aj = b.fmul(mu_el, aj)
            pr = b.mul(jv, n_v)
            with emit_counted_loop(b, 0, n_v, 1, "elb_ik") as kv:
                pp = b.gep(p_out, [b.add(pr, kv)])
                b.store(b.fadd(b.load(pp), b.fmul(m_aj, b.load(b.gep(row, [kv])))), pp)
        b.branch(nx_bb)
        b.position_at_end(nx_bb)
    b.ret_void()
    return fn


__all__ = [
    "emit_sqp_eye_fn",
    "emit_sqp_dense_mv_fn",
    "emit_sqp_dense_mvt_add_fn",
    "emit_sqp_viol_merit_fn",
    "emit_sqp_kkt_metrics_fn",
    "emit_sqp_l1_lin_fn",
    "emit_sqp_bounds_shift_fn",
    "emit_sqp_powell_bfgs_fn",
    "emit_sqp_dense_elastic_build_fn",
]
