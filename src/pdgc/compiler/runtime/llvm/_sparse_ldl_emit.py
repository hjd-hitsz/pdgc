from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._solver_common import emit_is_finite
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_permute_vec(
    builder: Any, perm_ptr: Any, src_ptr: Any, dst_ptr: Any, n_val: Any, tag: str,
    *, negate: bool = False,
) -> None:
    with emit_counted_loop(builder, 0, n_val, 1, f"{tag}_p") as iv:
        val = builder.load(builder.gep(src_ptr, [builder.load(builder.gep(perm_ptr, [iv]))]))
        builder.store(builder.fneg(val) if negate else val, builder.gep(dst_ptr, [iv]))


def emit_unpermute_vec(
    builder: Any, perm_ptr: Any, src_ptr: Any, dst_ptr: Any, n_val: Any, tag: str
) -> None:
    with emit_counted_loop(builder, 0, n_val, 1, f"{tag}_u") as iv:
        idx = builder.load(builder.gep(perm_ptr, [iv]))
        builder.store(builder.load(builder.gep(src_ptr, [iv])), builder.gep(dst_ptr, [idx]))


def _emit_qdldl_factor_body(
    module: ir.Module, fn: ir.Function, dtype: np.dtype, *, is_sqd: bool, vec_shift: bool = False
) -> ir.Function:
    if is_sqd:
        (
            n_val, ap_p, ai_p, ax_p, diag_shift_p, col_sign_p, eps_reg, etree_p, _lnz_p, lp_p,
            li_p, lx_p, d_p, dinv_p, ywork_p, iwork_p, lnext_p, bwork_p,
        ) = fn.args
        mu_v = None
    elif vec_shift:
        (
            n_val, ap_p, ai_p, ax_p, diag_shift_p, etree_p, _lnz_p, lp_p, li_p, lx_p, d_p, dinv_p,
            ywork_p, iwork_p, lnext_p, bwork_p,
        ) = fn.args
        mu_v = col_sign_p = eps_reg = None
    else:
        (
            n_val, ap_p, ai_p, ax_p, mu_v, etree_p, _lnz_p, lp_p, li_p, lx_p, d_p, dinv_p,
            ywork_p, iwork_p, lnext_p, bwork_p,
        ) = fn.args
        diag_shift_p = col_sign_p = eps_reg = None
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    top_a, el_a, dk_a = b.alloca(i64), b.alloca(i64), b.alloca(ty)
    zero_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    neg_one_f = llvm_const(dtype, -1.0)
    eps_piv = llvm_const(dtype, 1e-20 if dtype == np.dtype(np.float32) else 1e-30)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty]) if is_sqd else None
    max_fn = (
        module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
        if is_sqd
        else None
    )

    with emit_counted_loop(b, 0, n_val, 1, "qi") as ii:
        b.store(zero_f, b.gep(ywork_p, [ii]))
        b.store(ir.Constant(i8, 0), b.gep(bwork_p, [ii]))
        b.store(b.load(b.gep(lp_p, [ii])), b.gep(lnext_p, [ii]))
    init_d = b.block
    k_c, k_b, ok_ret, fail_ret = (fn.append_basic_block(s) for s in ("kc", "kb", "ok", "fl"))
    b.branch(k_c)
    b.position_at_end(k_c)
    k = b.phi(i64)
    k.add_incoming(z0, init_d)
    b.cbranch(b.icmp_signed("<", k, n_val), k_b, ok_ret)

    b.position_at_end(k_b)
    b.store(b.load(b.gep(diag_shift_p, [k])) if (is_sqd or vec_shift) else mu_v, dk_a)
    b.store(ir.Constant(i8, 1), b.gep(bwork_p, [k]))
    b.store(n_val, top_a)
    p_s, p_e = b.load(b.gep(ap_p, [k])), b.load(b.gep(ap_p, [b.add(k, z1)]))
    p_c, p_b, p_dg, p_of, p_lt, p_inc, s_in = (
        fn.append_basic_block(s) for s in ("pc", "pb", "pdg", "pof", "plt", "pinc", "sin")
    )
    b.branch(p_c)
    b.position_at_end(p_c)
    pv = b.phi(i64)
    pv.add_incoming(p_s, k_b)
    b.cbranch(b.icmp_signed("<", pv, p_e), p_b, s_in)

    b.position_at_end(p_b)
    row_i, a_val = b.load(b.gep(ai_p, [pv])), b.load(b.gep(ax_p, [pv]))
    b.cbranch(b.icmp_signed("==", row_i, k), p_dg, p_of)
    b.position_at_end(p_dg)
    b.store(b.fadd(b.load(dk_a), a_val), dk_a)
    b.branch(p_inc)
    b.position_at_end(p_of)
    b.cbranch(b.icmp_signed("<", row_i, k), p_lt, p_inc)

    b.position_at_end(p_lt)
    b.store(a_val, b.gep(ywork_p, [row_i]))
    b.store(z0, el_a)
    w_c, w_ck, w_b, ps_in, ps_c, ps_b = (
        fn.append_basic_block(s) for s in ("wc", "wck", "wb", "psi", "psc", "psb")
    )
    b.branch(w_c)
    b.position_at_end(w_c)
    cv = b.phi(i64)
    cv.add_incoming(row_i, p_lt)
    b.cbranch(b.icmp_signed(">=", cv, z0), w_ck, ps_in)
    b.position_at_end(w_ck)
    b.cbranch(b.icmp_signed("==", b.load(b.gep(bwork_p, [cv])), ir.Constant(i8, 0)), w_b, ps_in)
    b.position_at_end(w_b)
    el_v = b.load(el_a)
    b.store(cv, b.gep(iwork_p, [el_v]))
    b.store(b.add(el_v, z1), el_a)
    b.store(ir.Constant(i8, 1), b.gep(bwork_p, [cv]))
    cv.add_incoming(b.load(b.gep(etree_p, [cv])), w_b)
    b.branch(w_c)

    b.position_at_end(ps_in)
    q0 = b.sub(b.load(el_a), z1)
    b.branch(ps_c)
    b.position_at_end(ps_c)
    qv = b.phi(i64)
    qv.add_incoming(q0, ps_in)
    b.cbranch(b.icmp_signed(">=", qv, z0), ps_b, p_inc)
    b.position_at_end(ps_b)
    t_new = b.sub(b.load(top_a), z1)
    b.store(t_new, top_a)
    b.store(b.load(b.gep(iwork_p, [qv])), b.gep(iwork_p, [t_new]))
    qv.add_incoming(b.sub(qv, z1), ps_b)
    b.branch(ps_c)

    b.position_at_end(p_inc)
    pv.add_incoming(b.add(pv, z1), p_inc)
    b.branch(p_c)

    b.position_at_end(s_in)
    top0 = b.load(top_a)
    s_c, s_b, in_c, in_b, s_aft, k_piv, k_inv, k_st = (
        fn.append_basic_block(s) for s in ("sc", "sb", "inc", "inb", "sa", "kp", "ki", "ks")
    )
    b.branch(s_c)
    b.position_at_end(s_c)
    idx = b.phi(i64)
    idx.add_incoming(top0, s_in)
    b.cbranch(b.icmp_signed("<", idx, n_val), s_b, k_piv)

    b.position_at_end(s_b)
    col_c = b.load(b.gep(iwork_p, [idx]))
    b.store(ir.Constant(i8, 0), b.gep(bwork_p, [col_c]))
    yv = b.load(b.gep(ywork_p, [col_c]))
    b.store(zero_f, b.gep(ywork_p, [col_c]))
    lp_s, lp_e = b.load(b.gep(lp_p, [col_c])), b.load(b.gep(lnext_p, [col_c]))
    b.branch(in_c)
    b.position_at_end(in_c)
    lpv = b.phi(i64)
    lpv.add_incoming(lp_s, s_b)
    b.cbranch(b.icmp_signed("<", lpv, lp_e), in_b, s_aft)
    b.position_at_end(in_b)
    yp = b.gep(ywork_p, [b.load(b.gep(li_p, [lpv]))])
    b.store(b.fsub(b.load(yp), b.fmul(b.load(b.gep(lx_p, [lpv])), yv)), yp)
    lpv.add_incoming(b.add(lpv, z1), in_b)
    b.branch(in_c)

    b.position_at_end(s_aft)
    l_kc = b.fmul(yv, b.load(b.gep(dinv_p, [col_c])))
    b.store(b.fsub(b.load(dk_a), b.fmul(l_kc, yv)), dk_a)
    b.store(k, b.gep(li_p, [lp_e]))
    b.store(l_kc, b.gep(lx_p, [lp_e]))
    b.store(b.add(lp_e, z1), b.gep(lnext_p, [col_c]))
    idx.add_incoming(b.add(idx, z1), s_aft)
    b.branch(s_c)

    b.position_at_end(k_piv)
    b.store(ir.Constant(i8, 0), b.gep(bwork_p, [k]))
    dk = b.load(dk_a)
    if is_sqd:
        assert fabs_fn is not None and max_fn is not None
        b.cbranch(emit_is_finite(b, module, dk, dtype), k_inv, fail_ret)
        b.position_at_end(k_inv)
        sgn_i8 = b.load(b.gep(col_sign_p, [k]))
        sgn_f = b.select(b.icmp_signed(">=", sgn_i8, ir.Constant(i8, 0)), one_f, neg_one_f)
        eps_sqd = b.call(max_fn, [eps_reg, eps_piv])
        dk_reg = b.fmul(sgn_f, b.call(max_fn, [b.call(fabs_fn, [dk]), eps_sqd]))
        dk_fin = b.select(b.fcmp_ordered("<=", b.fmul(sgn_f, dk), eps_sqd), dk_reg, dk)
    else:
        piv_ok = b.and_(emit_is_finite(b, module, dk, dtype), b.fcmp_ordered(">", dk, eps_piv))
        b.cbranch(piv_ok, k_inv, fail_ret)
        b.position_at_end(k_inv)
        dk_fin = dk
    inv_dk = b.fdiv(one_f, dk_fin)
    b.cbranch(emit_is_finite(b, module, inv_dk, dtype), k_st, fail_ret)
    b.position_at_end(k_st)
    b.store(dk_fin, b.gep(d_p, [k]))
    b.store(inv_dk, b.gep(dinv_p, [k]))
    k.add_incoming(b.add(k, z1), k_st)
    b.branch(k_c)

    b.position_at_end(fail_ret)
    b.ret(ir.Constant(i32, 1))
    b.position_at_end(ok_ret)
    b.ret(ir.Constant(i32, 0))
    return fn


def emit_qdldl_factor_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qdldl_factor",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64p, i64p, tp, ty, i64p, i64p, i64p, i64p, tp, tp, tp, tp, i64p, i64p, i8p],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    return _emit_qdldl_factor_body(module, fn, dtype, is_sqd=False)


def emit_qdldl_diag_factor_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qdldl_diag_factor",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64p, i64p, tp, tp, i64p, i64p, i64p, i64p, tp, tp, tp, tp, i64p, i64p, i8p],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    return _emit_qdldl_factor_body(module, fn, dtype, is_sqd=False, vec_shift=True)


def emit_sqd_qdldl_factor_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__sqd_qdldl_factor",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64p, i64p, tp, tp, i8p, ty, i64p, i64p, i64p, i64p, tp, tp, tp, tp, i64p, i64p, i8p],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    return _emit_qdldl_factor_body(module, fn, dtype, is_sqd=True)


def emit_qdldl_solve_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qdldl_solve",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(ir.VoidType(), [i64, i64p, i64p, tp, tp, tp])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    n_val, lp_p, li_p, lx_p, dinv_p, x_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z1 = ir.Constant(i64, 1)

    with emit_counted_loop(b, 0, n_val, 1, "qf") as jf:
        xj = b.load(b.gep(x_p, [jf]))
        ps, pe = b.load(b.gep(lp_p, [jf])), b.load(b.gep(lp_p, [b.add(jf, z1)]))
        with emit_counted_loop(b, ps, pe, 1, "qfp") as pf:
            xp = b.gep(x_p, [b.load(b.gep(li_p, [pf]))])
            b.store(b.fsub(b.load(xp), b.fmul(b.load(b.gep(lx_p, [pf])), xj)), xp)

    with emit_counted_loop(b, 0, n_val, 1, "qd") as jd:
        xdp = b.gep(x_p, [jd])
        b.store(b.fmul(b.load(xdp), b.load(b.gep(dinv_p, [jd]))), xdp)

    with emit_counted_loop(b, b.sub(n_val, z1), ir.Constant(i64, -1), -1, "qb") as jb:
        xb0 = b.load(b.gep(x_p, [jb]))
        bps, bpe = b.load(b.gep(lp_p, [jb])), b.load(b.gep(lp_p, [b.add(jb, z1)]))

        def _bstep(pb: Any, acc: Any) -> Any:
            rb = b.load(b.gep(li_p, [pb]))
            return b.fsub(acc, b.fmul(b.load(b.gep(lx_p, [pb])), b.load(b.gep(x_p, [rb]))))

        b.store(emit_reduction_loop(b, bps, bpe, 1, xb0, "qbp", _bstep), b.gep(x_p, [jb]))

    b.ret_void()
    return fn


def emit_sparse_lin_dispatch(
    module: ir.Module,
    dtype: np.dtype,
    fac_fn: ir.Function,
    sol_fn: ir.Function,
    pcg_fn: ir.Function,
) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64p, i64p, i64p, tp, i64p, i64p, i64p, i64p, i64p, tp, tp, tp, tp, i64p, i64p,
         i8p, tp, tp, tp, tp, tp, tp, ty, i32, i32, ty],
    )
    fn = ir.Function(module, fnty, name="__sparse_lin_dispatch")
    fn.linkage = "internal"
    (
        n_v, perm_p, ap_p, ai_p, ax_p, dpos_p, et_p, lnz_p, lp_p, li_p, lx_p, d_p, dinv_p,
        yw_p, iw_p, lnx_p, bw_p, pcg_p, zcg_p, apcg_p, g_p, rhsp_p, dx_p, mu_v, lmode, cg_m, cgt,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    emit_permute_vec(b, perm_p, g_p, rhsp_p, n_v, "dsp_pg", negate=True)
    qd_bb, qds_bb, pcg_bb, ok_bb, fl_bb = (
        fn.append_basic_block(s) for s in ("qd", "qds", "pcg", "ok", "fl")
    )
    b.cbranch(b.icmp_signed("==", lmode, ir.Constant(i32, 0)), qd_bb, pcg_bb)
    b.position_at_end(qd_bb)
    f_args = [
        n_v, ap_p, ai_p, ax_p, mu_v, et_p, lnz_p, lp_p, li_p, lx_p, d_p, dinv_p,
        yw_p, iw_p, lnx_p, bw_p,
    ]
    b.cbranch(b.icmp_signed("==", b.call(fac_fn, f_args), ir.Constant(i32, 0)), qds_bb, fl_bb)
    b.position_at_end(qds_bb)
    b.call(sol_fn, [n_v, lp_p, li_p, lx_p, dinv_p, rhsp_p])
    b.branch(ok_bb)
    b.position_at_end(pcg_bb)
    p_args = [n_v, ap_p, ai_p, ax_p, dpos_p, mu_v, rhsp_p, yw_p, pcg_p, zcg_p, apcg_p, cg_m, cgt]
    b.call(pcg_fn, p_args)
    b.branch(ok_bb)
    b.position_at_end(ok_bb)
    emit_unpermute_vec(b, perm_p, rhsp_p, dx_p, n_v, "dsp_udx")
    b.ret(ir.Constant(i32, 0))
    b.position_at_end(fl_bb)
    b.ret(ir.Constant(i32, 1))
    return fn


__all__ = [
    "emit_permute_vec",
    "emit_unpermute_vec",
    "emit_qdldl_factor_fn",
    "emit_qdldl_diag_factor_fn",
    "emit_sqd_qdldl_factor_fn",
    "emit_qdldl_solve_fn",
    "emit_sparse_lin_dispatch",
]
