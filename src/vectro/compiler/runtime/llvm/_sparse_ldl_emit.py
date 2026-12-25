from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._solver_common import emit_is_finite
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_permute_vec(
    builder: Any, perm_ptr: Any, src_ptr: Any, dst_ptr: Any, n_val: Any, tag: str,
    *, negate: bool = False,
) -> None:
    i64, fn, pre = ir.IntType(64), builder.function, builder.block
    cond, body, done = (fn.append_basic_block(f"{tag}_{s}") for s in ("pc", "pb", "pd"))
    builder.branch(cond)
    builder.position_at_end(cond)
    iv = builder.phi(i64)
    iv.add_incoming(ir.Constant(i64, 0), pre)
    builder.cbranch(builder.icmp_signed("<", iv, n_val), body, done)
    builder.position_at_end(body)
    val = builder.load(builder.gep(src_ptr, [builder.load(builder.gep(perm_ptr, [iv]))]))
    builder.store(builder.fneg(val) if negate else val, builder.gep(dst_ptr, [iv]))
    iv.add_incoming(builder.add(iv, ir.Constant(i64, 1)), body)
    builder.branch(cond)
    builder.position_at_end(done)


def emit_unpermute_vec(
    builder: Any, perm_ptr: Any, src_ptr: Any, dst_ptr: Any, n_val: Any, tag: str
) -> None:
    i64, fn, pre = ir.IntType(64), builder.function, builder.block
    cond, body, done = (fn.append_basic_block(f"{tag}_{s}") for s in ("uc", "ub", "ud"))
    builder.branch(cond)
    builder.position_at_end(cond)
    iv = builder.phi(i64)
    iv.add_incoming(ir.Constant(i64, 0), pre)
    builder.cbranch(builder.icmp_signed("<", iv, n_val), body, done)
    builder.position_at_end(body)
    idx = builder.load(builder.gep(perm_ptr, [iv]))
    builder.store(builder.load(builder.gep(src_ptr, [iv])), builder.gep(dst_ptr, [idx]))
    iv.add_incoming(builder.add(iv, ir.Constant(i64, 1)), body)
    builder.branch(cond)
    builder.position_at_end(done)


def emit_qdldl_factor_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qdldl_factor",
    *,
    internal: bool = True,
) -> ir.Function:
    ty = dtype_to_llvm(dtype)
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i64p, tp, i8p = i64.as_pointer(), ty.as_pointer(), i8.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64p, i64p, tp, ty, i64p, i64p, i64p, i64p, tp, tp, tp, tp, i64p, i64p, i8p],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        n_val, ap_p, ai_p, ax_p, mu_v, etree_p, _lnz_p, lp_p, li_p, lx_p, d_p, dinv_p,
        ywork_p, iwork_p, lnext_p, bwork_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    top_a, el_a, dk_a = b.alloca(i64), b.alloca(i64), b.alloca(ty)
    zero_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    eps_piv = llvm_const(dtype, 1e-20 if dtype == np.dtype(np.float32) else 1e-30)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)

    init_pre = b.block
    init_c, init_b, init_d = (fn.append_basic_block(s) for s in ("ic", "ib", "id"))
    b.branch(init_c)
    b.position_at_end(init_c)
    ii = b.phi(i64)
    ii.add_incoming(z0, init_pre)
    b.cbranch(b.icmp_signed("<", ii, n_val), init_b, init_d)
    b.position_at_end(init_b)
    b.store(zero_f, b.gep(ywork_p, [ii]))
    b.store(ir.Constant(i8, 0), b.gep(bwork_p, [ii]))
    b.store(b.load(b.gep(lp_p, [ii])), b.gep(lnext_p, [ii]))
    ii.add_incoming(b.add(ii, z1), init_b)
    b.branch(init_c)

    b.position_at_end(init_d)
    k_c, k_b, ok_ret, fail_ret = (fn.append_basic_block(s) for s in ("kc", "kb", "ok", "fl"))
    b.branch(k_c)
    b.position_at_end(k_c)
    k = b.phi(i64)
    k.add_incoming(z0, init_d)
    b.cbranch(b.icmp_signed("<", k, n_val), k_b, ok_ret)

    b.position_at_end(k_b)
    b.store(mu_v, dk_a)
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
    piv_ok = b.and_(emit_is_finite(b, module, dk, dtype), b.fcmp_ordered(">", dk, eps_piv))
    b.cbranch(piv_ok, k_inv, fail_ret)
    b.position_at_end(k_inv)
    inv_dk = b.fdiv(one_f, dk)
    b.cbranch(emit_is_finite(b, module, inv_dk, dtype), k_st, fail_ret)
    b.position_at_end(k_st)
    b.store(dk, b.gep(d_p, [k]))
    b.store(inv_dk, b.gep(dinv_p, [k]))
    k.add_incoming(b.add(k, z1), k_st)
    b.branch(k_c)

    b.position_at_end(fail_ret)
    b.ret(ir.Constant(i32, 1))
    b.position_at_end(ok_ret)
    b.ret(ir.Constant(i32, 0))
    return fn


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
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)

    f_pre = b.block
    fc, fb, fp_c, fp_b, fp_d, fd = (
        fn.append_basic_block(s) for s in ("f_c", "f_b", "fp_c", "fp_b", "fp_d", "f_d")
    )
    b.branch(fc)
    b.position_at_end(fc)
    jf = b.phi(i64)
    jf.add_incoming(z0, f_pre)
    b.cbranch(b.icmp_signed("<", jf, n_val), fb, fd)
    b.position_at_end(fb)
    xj = b.load(b.gep(x_p, [jf]))
    ps, pe = b.load(b.gep(lp_p, [jf])), b.load(b.gep(lp_p, [b.add(jf, z1)]))
    b.branch(fp_c)
    b.position_at_end(fp_c)
    pf = b.phi(i64)
    pf.add_incoming(ps, fb)
    b.cbranch(b.icmp_signed("<", pf, pe), fp_b, fp_d)
    b.position_at_end(fp_b)
    xp = b.gep(x_p, [b.load(b.gep(li_p, [pf]))])
    b.store(b.fsub(b.load(xp), b.fmul(b.load(b.gep(lx_p, [pf])), xj)), xp)
    pf.add_incoming(b.add(pf, z1), fp_b)
    b.branch(fp_c)
    b.position_at_end(fp_d)
    jf.add_incoming(b.add(jf, z1), fp_d)
    b.branch(fc)

    b.position_at_end(fd)
    dc, db, dd = (fn.append_basic_block(s) for s in ("d_c", "d_b", "d_d"))
    b.branch(dc)
    b.position_at_end(dc)
    jd = b.phi(i64)
    jd.add_incoming(z0, fd)
    b.cbranch(b.icmp_signed("<", jd, n_val), db, dd)
    b.position_at_end(db)
    xdp = b.gep(x_p, [jd])
    b.store(b.fmul(b.load(xdp), b.load(b.gep(dinv_p, [jd]))), xdp)
    jd.add_incoming(b.add(jd, z1), db)
    b.branch(dc)

    b.position_at_end(dd)
    nm1 = b.sub(n_val, z1)
    bc, bb, bp_c, bp_b, bp_d, bd = (
        fn.append_basic_block(s) for s in ("b_c", "b_b", "bp_c", "bp_b", "bp_d", "b_d")
    )
    b.branch(bc)
    b.position_at_end(bc)
    jb = b.phi(i64)
    jb.add_incoming(nm1, dd)
    b.cbranch(b.icmp_signed(">=", jb, z0), bb, bd)
    b.position_at_end(bb)
    xb0 = b.load(b.gep(x_p, [jb]))
    bps, bpe = b.load(b.gep(lp_p, [jb])), b.load(b.gep(lp_p, [b.add(jb, z1)]))
    b.branch(bp_c)
    b.position_at_end(bp_c)
    pb = b.phi(i64)
    pb.add_incoming(bps, bb)
    acc = b.phi(ty)
    acc.add_incoming(xb0, bb)
    b.cbranch(b.icmp_signed("<", pb, bpe), bp_b, bp_d)
    b.position_at_end(bp_b)
    rb = b.load(b.gep(li_p, [pb]))
    acc_n = b.fsub(acc, b.fmul(b.load(b.gep(lx_p, [pb])), b.load(b.gep(x_p, [rb]))))
    pb.add_incoming(b.add(pb, z1), bp_b)
    acc.add_incoming(acc_n, bp_b)
    b.branch(bp_c)
    b.position_at_end(bp_d)
    b.store(acc, b.gep(x_p, [jb]))
    jb.add_incoming(b.sub(jb, z1), bp_d)
    b.branch(bc)

    b.position_at_end(bd)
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
    "emit_qdldl_solve_fn",
    "emit_sparse_lin_dispatch",
]
