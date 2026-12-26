from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....config import RuntimeConfig
from ....exceptions import PDGCCompileError
from ....typing.pytree import FlatLayout
from ....typing.shapes import SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from ._blas_symbols import declare_potrf, declare_potrs
from ._ir_kit import emit_counted_loop
from ._linalg_emit import emit_cholesky_inline, emit_trsm_inline
from ._solver_common import (
    align64_int,
    emit_align64,
    emit_dim_expr,
    emit_is_finite,
    emit_vec_axpy,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_fill,
    emit_vec_scale,
    emit_vec_waxpy,
    emit_ws_slice,
)
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_csc_sym_spmv_fn(
    module: ir.Module, dtype: np.dtype, fn_name: str = "__csc_sym_spmv", *, internal: bool = True
) -> ir.Function:
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(ir.VoidType(), [i64, i64p, i64p, tp, ty, tp, tp])
    fn = ir.Function(module, fnty, fn_name)
    if internal:
        fn.linkage = "internal"
    n_val, ap_p, ai_p, ax_p, mu_v, x_p, y_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zero_f, z0, z1 = llvm_const(dtype, 0.0), ir.Constant(i64, 0), ir.Constant(i64, 1)
    emit_vec_fill(b, y_p, zero_f, n_val, "spmv_z")
    pre = b.block
    jc, jb, pc, pb, pdg, pof, pnx, jst, dn = (
        fn.append_basic_block(s) for s in ("jc", "jb", "pc", "pb", "dg", "of", "nx", "st", "dn")
    )
    b.branch(jc)
    b.position_at_end(jc)
    jv = b.phi(i64)
    jv.add_incoming(z0, pre)
    b.cbranch(b.icmp_signed("<", jv, n_val), jb, dn)
    b.position_at_end(jb)
    xj = b.load(b.gep(x_p, [jv]))
    ps, pe = b.load(b.gep(ap_p, [jv])), b.load(b.gep(ap_p, [b.add(jv, z1)]))
    b.branch(pc)
    b.position_at_end(pc)
    pv, acc = b.phi(i64), b.phi(ty)
    pv.add_incoming(ps, jb)
    acc.add_incoming(zero_f, jb)
    b.cbranch(b.icmp_signed("<", pv, pe), pb, jst)
    b.position_at_end(pb)
    ri, av = b.load(b.gep(ai_p, [pv])), b.load(b.gep(ax_p, [pv]))
    b.cbranch(b.icmp_signed("==", ri, jv), pdg, pof)
    b.position_at_end(pdg)
    acc_d = b.fadd(acc, b.fmul(b.fadd(av, mu_v), xj))
    b.branch(pnx)
    b.position_at_end(pof)
    yp = b.gep(y_p, [ri])
    b.store(b.fadd(b.load(yp), b.fmul(av, xj)), yp)
    acc_o = b.fadd(acc, b.fmul(av, b.load(b.gep(x_p, [ri]))))
    b.branch(pnx)
    b.position_at_end(pnx)
    acc_n = b.phi(ty)
    acc_n.add_incoming(acc_d, pdg)
    acc_n.add_incoming(acc_o, pof)
    pv.add_incoming(b.add(pv, z1), pnx)
    acc.add_incoming(acc_n, pnx)
    b.branch(pc)
    b.position_at_end(jst)
    yjp = b.gep(y_p, [jv])
    b.store(b.fadd(b.load(yjp), acc), yjp)
    jv.add_incoming(b.add(jv, z1), jst)
    b.branch(jc)
    b.position_at_end(dn)
    b.ret_void()
    return fn


def emit_csc_sym_pcg_fn(
    module: ir.Module,
    dtype: np.dtype,
    spmv_fn: ir.Function,
    fn_name: str = "__csc_sym_pcg",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i32, i64 = dtype_to_llvm(dtype), ir.IntType(32), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(i32, [i64, i64p, i64p, tp, i64p, ty, tp, tp, tp, tp, tp, i32, ty])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    n_val, ap_p, ai_p, ax_p, dpos_p, mu_v, x_p, r_p, p_p, z_p, apv_p, max_it, rtol = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    rz_a = b.alloca(ty)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    emit_vec_copy(b, x_p, r_p, n_val, "pcg_r0")
    emit_vec_fill(b, x_p, llvm_const(dtype, 0.0), n_val, "pcg_x0")
    r0_n = b.call(sqrt_fn, [emit_vec_dot(b, r_p, r_p, n_val, dtype, "pcg_rn0")])
    tol_v, max64 = b.fmul(rtol, r0_n), b.sext(max_it, i64)
    done_ok, lc, pc, pb, pd, p_init, p_upd, lstep, lpos = (
        fn.append_basic_block(s) for s in ("ok", "lc", "pc", "pb", "pd", "pi", "pu", "ls", "lp")
    )
    pre_k = b.block
    b.cbranch(b.fcmp_ordered("<=", r0_n, llvm_const(dtype, 1e-30)), done_ok, lc)
    b.position_at_end(lc)
    kv = b.phi(i64)
    kv.add_incoming(z0, pre_k)
    b.cbranch(b.icmp_signed("<", kv, max64), pc, done_ok)
    b.position_at_end(pc)
    iv = b.phi(i64)
    iv.add_incoming(z0, lc)
    b.cbranch(b.icmp_signed("<", iv, n_val), pb, pd)
    b.position_at_end(pb)
    dv = b.fadd(b.load(b.gep(ax_p, [b.load(b.gep(dpos_p, [iv]))])), mu_v)
    den = b.call(max_fn, [dv, llvm_const(dtype, 1e-12)])
    b.store(b.fdiv(b.load(b.gep(r_p, [iv])), den), b.gep(z_p, [iv]))
    iv.add_incoming(b.add(iv, z1), pb)
    b.branch(pc)
    b.position_at_end(pd)
    rz_new = emit_vec_dot(b, r_p, z_p, n_val, dtype, "pcg_rz")
    b.cbranch(b.icmp_signed("==", kv, z0), p_init, p_upd)
    b.position_at_end(p_init)
    emit_vec_copy(b, z_p, p_p, n_val, "pcg_p0")
    b.branch(lstep)
    b.position_at_end(p_upd)
    emit_vec_scale(b, p_p, p_p, b.fdiv(rz_new, b.load(rz_a)), n_val, "pcg_ps")
    emit_vec_axpy(b, p_p, llvm_const(dtype, 1.0), z_p, n_val, "pcg_pa")
    b.branch(lstep)
    b.position_at_end(lstep)
    b.store(rz_new, rz_a)
    b.call(spmv_fn, [n_val, ap_p, ai_p, ax_p, mu_v, p_p, apv_p])
    pap = emit_vec_dot(b, p_p, apv_p, n_val, dtype, "pcg_pap")
    ok_p = b.and_(
        emit_is_finite(b, module, pap, dtype), b.fcmp_ordered(">", pap, llvm_const(dtype, 1e-30))
    )
    b.cbranch(ok_p, lpos, done_ok)
    b.position_at_end(lpos)
    alpha = b.fdiv(rz_new, pap)
    emit_vec_axpy(b, x_p, alpha, p_p, n_val, "pcg_x")
    emit_vec_axpy(b, r_p, b.fneg(alpha), apv_p, n_val, "pcg_r")
    rn = b.call(sqrt_fn, [emit_vec_dot(b, r_p, r_p, n_val, dtype, "pcg_rn")])
    kv.add_incoming(b.add(kv, z1), b.block)
    b.cbranch(b.fcmp_ordered("<=", rn, tol_v), done_ok, lc)
    b.position_at_end(done_ok)
    b.ret(ir.Constant(i32, 0))
    return fn


def lm_dense_workspace_bytes(
    gn_ir: KernelIR, r_ir: KernelIR, flat_layout: FlatLayout, dim_values: dict[SymDim, int]
) -> int:
    n = flat_layout.total_elems(dim_values)
    m = r_ir.outputs[0].shape.total_size_expr().eval(dim_values)
    esz = flat_layout.dtype.itemsize
    cur = 0
    for cnt in (m, n, n * n, n * n, n * n, n, n, n, n):
        cur = align64_int(cur) + cnt * esz
    _, ws_gn = WorkspacePlan(gn_ir.workspaces).resolve(dim_values)
    _, ws_r = WorkspacePlan(r_ir.workspaces).resolve(dim_values)
    return align64_int(align64_int(cur) + max(ws_gn, ws_r))


def emit_lm_dense_module(
    gn_ir: KernelIR,
    r_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    entry_name: str = "pdgc_lm_dense_solve",
) -> ir.Module:
    if len(flat_layout.blocks) != 1 or not flat_layout.blocks[0].shape.is_static:
        raise PDGCCompileError("emit_lm_dense_module requires a single static decision block")
    n, dtype = flat_layout.total_elems({}), flat_layout.dtype
    ty, f64, i32, i64 = dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(32), ir.IntType(64)
    i8p = ir.IntType(8).as_pointer()
    n_extra = len(gn_ir.inputs) - 1
    module = ir.Module(name=f"pdgc_{entry_name}")
    gn_fn = emit_kernel_into_module(module, gn_ir, fn_name="__oracle_gn_dense", internal=True)
    r_fn = emit_kernel_into_module(module, r_ir, fn_name="__oracle_r_dense", internal=True)
    fnty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), ty.as_pointer(), i8p, i64, i32, i32, i32,
         f64, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        sym_arg, extra_arg, x_ptr, ws_arg, ws_bytes, smode, max_iter, max_inner,
        gtol_arg, xtol_arg, ftol_arg, tau_arg, stats_ptr,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(gn_ir.sym_dims)
    }
    r_sym = b.alloca(i64, size=max(len(r_ir.sym_dims), 1))
    for i, s in enumerate(r_ir.sym_dims):
        b.store(sym_vals[s], b.gep(r_sym, [ir.Constant(i64, i)]))
    m_val = emit_dim_expr(b, r_ir.outputs[0].shape.total_size_expr(), sym_vals)
    c_n, c_nn = ir.Constant(i64, n), ir.Constant(i64, n * n)

    f_a, gn_a, mu_a, nu_a = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    it_a, fev_a, rc_a = b.alloca(i64), b.alloca(i64), b.alloca(i32)
    att_a, acc_f = b.alloca(i32), b.alloca(ir.IntType(1))
    gn_in, gn_out = b.alloca(i8p, size=max(1 + n_extra, 1)), b.alloca(i8p, size=3)
    r_in, r_out = b.alloca(i8p, size=max(1 + n_extra, 1)), b.alloca(i8p, size=1)
    lapack_min_n = int(RuntimeConfig.get("lapack_min_n"))
    use_lapack = n >= lapack_min_n and n <= (1 << 31) - 1
    uplo_a = b.alloca(ir.IntType(8)) if use_lapack else None
    n32_a = b.alloca(i32) if use_lapack else None
    one32_a = b.alloca(i32) if use_lapack else None
    info_a = b.alloca(i32) if use_lapack else None
    if use_lapack and uplo_a is not None and n32_a is not None and one32_a is not None:
        b.store(ir.Constant(ir.IntType(8), ord("U")), uplo_a)
        b.store(ir.Constant(i32, n), n32_a)
        b.store(ir.Constant(i32, 1), one32_a)

    cur: Any = ir.Constant(i64, 0)
    ptrs: list[Any] = []
    for cnt in (m_val, c_n, c_nn, c_nn, c_nn, c_n, c_n, c_n, c_n):
        p_s, cur = emit_ws_slice(b, ws_arg, cur, cnt, dtype)
        ptrs.append(p_s)
    r_ptr, g_ptr, h_ptr, hr_ptr, l_ptr, xt_ptr, dx_ptr, yw_ptr, ng_ptr = ptrs
    cur = emit_align64(b, cur)
    ows, ows_b = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)
    b.store(b.bitcast(x_ptr, i8p), b.gep(gn_in, [ir.Constant(i64, 0)]))
    b.store(b.bitcast(xt_ptr, i8p), b.gep(r_in, [ir.Constant(i64, 0)]))
    for p in range(n_extra):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(gn_in, [ir.Constant(i64, 1 + p)]))
        b.store(ep, b.gep(r_in, [ir.Constant(i64, 1 + p)]))
    for idx_o, ptr_o in enumerate((r_ptr, g_ptr, h_ptr)):
        b.store(b.bitcast(ptr_o, i8p), b.gep(gn_out, [ir.Constant(i64, idx_o)]))
    b.store(b.bitcast(r_ptr, i8p), b.gep(r_out, [ir.Constant(i64, 0)]))
    f32 = dtype == np.dtype(np.float32)
    gtol, xtol, ftol, tau = (
        b.fptrunc(v, ty) if f32 else v for v in (gtol_arg, xtol_arg, ftol_arg, tau_arg)
    )
    z_f, one_f, half_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    for slot, val in ((f_a, z_f), (gn_a, z_f), (mu_a, tau), (nu_a, llvm_const(dtype, 2.0))):
        b.store(val, slot)
    b.store(ir.Constant(i64, 0), it_a)
    b.store(ir.Constant(i64, 0), fev_a)
    b.store(ir.Constant(i32, 3), rc_a)
    fin_bb, ws_ok, ok0_bb = (fn.append_basic_block(s) for s in ("fin", "wsok", "ok0"))
    b.cbranch(b.icmp_signed("<", ows_b, ir.Constant(i64, 0)), fin_bb, ws_ok)
    b.position_at_end(ws_ok)
    st0 = b.call(gn_fn, [sym_arg, gn_in, gn_out, ows, ows_b])
    b.store(ir.Constant(i64, 1), fev_a)
    f0 = b.fmul(half_f, emit_vec_dot(b, r_ptr, r_ptr, m_val, dtype, "f0"))
    b.store(f0, f_a)
    ok0 = b.and_(b.icmp_signed("==", st0, ok_st), emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok0, ok0_bb, fin_bb)
    b.position_at_end(ok0_bb)
    md = z_f
    for di in range(n):
        md = b.call(max_fn, [md, b.load(b.gep(h_ptr, [ir.Constant(i64, di * n + di)]))])
    md_p = b.select(b.fcmp_ordered(">", md, z_f), md, one_f)
    mu0 = b.call(max_fn, [llvm_const(dtype, 1e-12), b.fmul(tau, md_p)])
    mu_g = b.call(max_fn, [tau, llvm_const(dtype, 1e-12)])
    b.store(b.select(b.icmp_signed("==", smode, ir.Constant(i32, 0)), mu0, mu_g), mu_a)
    bb_names = (
        "oc", "cm", "ob", "ic", "ib", "cf", "ck", "sk", "ac", "a2", "rj", "id", "lf", "cv", "mx",
    )
    oc, chkm, ob, ic, ib, cfl, cok, sok, acc_bb, ac2, rej_bb, idn, ls_fl, conv_bb, maxed_bb = (
        fn.append_basic_block(s) for s in bb_names
    )
    b.branch(oc)
    b.position_at_end(oc)
    gi_v = z_f
    for di in range(n):
        gv = b.call(fabs_fn, [b.load(b.gep(g_ptr, [ir.Constant(i64, di)]))])
        gi_v = b.call(max_fn, [gi_v, gv])
    b.store(gi_v, gn_a)
    b.cbranch(b.fcmp_ordered("<=", gi_v, gtol), conv_bb, chkm)
    b.position_at_end(chkm)
    b.cbranch(b.icmp_signed("<", b.load(it_a), b.sext(max_iter, i64)), ob, maxed_bb)
    b.position_at_end(ob)
    emit_vec_scale(b, ng_ptr, g_ptr, llvm_const(dtype, -1.0), c_n, "dng")
    b.store(ir.Constant(i32, 0), att_a)
    b.store(ir.Constant(ir.IntType(1), 0), acc_f)
    b.branch(ic)
    b.position_at_end(ic)
    av = b.load(att_a)
    b.cbranch(b.icmp_signed("<", av, max_inner), ib, idn)
    b.position_at_end(ib)
    mu_v = b.load(mu_a)
    if (
        use_lapack
        and uplo_a is not None
        and n32_a is not None
        and one32_a is not None
        and info_a is not None
    ):
        memcpy = module.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
        b.call(
            memcpy,
            [
                b.bitcast(l_ptr, i8p),
                b.bitcast(h_ptr, i8p),
                ir.Constant(i64, n * n * dtype.itemsize),
                ir.Constant(ir.IntType(1), 0),
            ],
        )
        with emit_counted_loop(b, 0, n, 1, "dmu") as dv:
            dp = b.gep(l_ptr, [b.add(b.mul(dv, c_n), dv)])
            b.store(b.fadd(b.load(dp), mu_v), dp)
        b.call(
            memcpy,
            [
                b.bitcast(dx_ptr, i8p),
                b.bitcast(ng_ptr, i8p),
                ir.Constant(i64, n * dtype.itemsize),
                ir.Constant(ir.IntType(1), 0),
            ],
        )
        b.call(declare_potrf(module, dtype), [uplo_a, n32_a, l_ptr, n32_a, info_a])
        rf_ok = fn.append_basic_block("lrf_ok")
        b.cbranch(b.icmp_signed("==", b.load(info_a), ir.Constant(i32, 0)), rf_ok, cfl)
        b.position_at_end(rf_ok)
        with emit_counted_loop(b, 0, n, 1, "ldok") as dv:
            dval = b.load(b.gep(l_ptr, [b.add(b.mul(dv, c_n), dv)]))
            dok_l = fn.append_basic_block("ld_ok")
            b.cbranch(
                b.and_(emit_is_finite(b, module, dval, dtype), b.fcmp_ordered(">", dval, z_f)),
                dok_l,
                cfl,
            )
            b.position_at_end(dok_l)
        b.call(
            declare_potrs(module, dtype),
            [uplo_a, n32_a, one32_a, l_ptr, n32_a, dx_ptr, n32_a, info_a],
        )
        rs_ok = fn.append_basic_block("lrs_ok")
        b.cbranch(b.icmp_signed("==", b.load(info_a), ir.Constant(i32, 0)), rs_ok, cfl)
        b.position_at_end(rs_ok)
    else:
        emit_vec_copy(b, h_ptr, hr_ptr, c_nn, "cph")
        for di in range(n):
            dp = b.gep(hr_ptr, [ir.Constant(i64, di * n + di)])
            b.store(b.fadd(b.load(dp), mu_v), dp)
        emit_cholesky_inline(b, module, hr_ptr, l_ptr, n, dtype, cfl, "dch")
        emit_trsm_inline(b, l_ptr, ng_ptr, yw_ptr, n, 1, dtype, True, False, "dtf")
        emit_trsm_inline(b, l_ptr, yw_ptr, dx_ptr, n, 1, dtype, True, True, "dtb")
    b.branch(cok)
    b.position_at_end(cfl)
    b.branch(rej_bb)
    b.position_at_end(cok)
    dx_n = b.call(sqrt_fn, [emit_vec_dot(b, dx_ptr, dx_ptr, c_n, dtype, "dxn")])
    x_n = b.call(sqrt_fn, [emit_vec_dot(b, x_ptr, x_ptr, c_n, dtype, "xn")])
    b.cbranch(b.fcmp_ordered("<=", dx_n, b.fmul(xtol, b.fadd(x_n, xtol))), conv_bb, sok)
    b.position_at_end(sok)
    emit_vec_waxpy(b, xt_ptr, x_ptr, one_f, dx_ptr, c_n, "xt")
    str_t = b.call(r_fn, [r_sym, r_in, r_out, ows, ows_b])
    b.store(b.add(b.load(fev_a), ir.Constant(i64, 1)), fev_a)
    f_tr = b.fmul(half_f, emit_vec_dot(b, r_ptr, r_ptr, m_val, dtype, "ftr"))
    f_cur = b.load(f_a)
    actual = b.fsub(f_cur, f_tr)
    emit_vec_waxpy(b, yw_ptr, ng_ptr, mu_v, dx_ptr, c_n, "mdg")
    pred = b.fmul(half_f, emit_vec_dot(b, dx_ptr, yw_ptr, c_n, dtype, "prd"))
    fin_ok = b.and_(emit_is_finite(b, module, f_tr, dtype), b.fcmp_ordered(">", pred, z_f))
    ok_a = b.and_(b.icmp_signed("==", str_t, ok_st), fin_ok)
    b.cbranch(b.and_(ok_a, b.fcmp_ordered(">", actual, z_f)), acc_bb, rej_bb)
    b.position_at_end(acc_bb)
    emit_vec_copy(b, xt_ptr, x_ptr, c_n, "cpx")
    st_n = b.call(gn_fn, [sym_arg, gn_in, gn_out, ows, ows_b])
    b.store(b.add(b.load(fev_a), ir.Constant(i64, 1)), fev_a)
    f_new = b.fmul(half_f, emit_vec_dot(b, r_ptr, r_ptr, m_val, dtype, "fn"))
    b.store(f_new, f_a)
    t_g = b.fsub(b.fmul(llvm_const(dtype, 2.0), b.fdiv(actual, pred)), one_f)
    cub = b.fsub(one_f, b.fmul(t_g, b.fmul(t_g, t_g)))
    fac = b.call(max_fn, [llvm_const(dtype, 1.0 / 3.0), cub])
    b.store(b.call(max_fn, [llvm_const(dtype, 1e-12), b.fmul(mu_v, fac)]), mu_a)
    b.store(llvm_const(dtype, 2.0), nu_a)
    b.store(b.add(b.load(it_a), ir.Constant(i64, 1)), it_a)
    b.store(ir.Constant(ir.IntType(1), 1), acc_f)
    b.cbranch(b.icmp_signed("!=", st_n, ok_st), fin_bb, ac2)
    b.position_at_end(ac2)
    df = b.call(fabs_fn, [b.fsub(f_cur, f_new)])
    ft_r = b.fmul(ftol, b.fadd(one_f, b.call(fabs_fn, [f_new])))
    sm_f = b.and_(
        b.fcmp_ordered("<=", df, ft_r), b.fcmp_ordered("<=", dx_n, llvm_const(dtype, 1e-6))
    )
    b.cbranch(sm_f, conv_bb, idn)
    b.position_at_end(rej_bb)
    nu_v = b.load(nu_a)
    nxt_mu = b.call(min_fn, [b.fmul(mu_v, nu_v), llvm_const(dtype, 1e16)])
    b.store(nxt_mu, mu_a)
    b.store(b.fmul(nu_v, llvm_const(dtype, 2.0)), nu_a)
    b.store(b.add(av, ir.Constant(i32, 1)), att_a)
    b.cbranch(b.fcmp_ordered(">=", nxt_mu, llvm_const(dtype, 1e16)), idn, ic)
    b.position_at_end(idn)
    b.cbranch(b.load(acc_f), oc, ls_fl)
    for bb_t, code_t in ((ls_fl, 2), (conv_bb, 0), (maxed_bb, 1)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, code_t), rc_a)
        b.branch(fin_bb)
    b.position_at_end(fin_bb)
    for i_s, v_s in enumerate((b.load(f_a), b.load(gn_a))):
        vd = b.fpext(v_s, f64) if dtype == np.dtype(np.float32) else v_s
        b.store(vd, b.gep(stats_ptr, [ir.Constant(i64, i_s)]))
    b.store(b.sitofp(b.load(it_a), f64), b.gep(stats_ptr, [ir.Constant(i64, 2)]))
    b.store(b.sitofp(b.load(fev_a), f64), b.gep(stats_ptr, [ir.Constant(i64, 3)]))
    md_o = b.load(mu_a)
    b.store(
        b.fpext(md_o, f64) if dtype == np.dtype(np.float32) else md_o,
        b.gep(stats_ptr, [ir.Constant(i64, 4)]),
    )
    b.ret(b.load(rc_a))
    return module


def emit_csc_sym_spmv_diag_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__csc_sym_spmv_diag",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(ir.VoidType(), [i64, i64p, i64p, tp, tp, tp, tp])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    n_val, ap_p, ai_p, ax_p, shift_p, x_p, y_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zero_f, z0, z1 = llvm_const(dtype, 0.0), ir.Constant(i64, 0), ir.Constant(i64, 1)
    emit_vec_fill(b, y_p, zero_f, n_val, "spmv_z")
    pre = b.block
    jc, jb, pc, pb, pdg, pof, pnx, jst, dn = (
        fn.append_basic_block(s) for s in ("jc", "jb", "pc", "pb", "dg", "of", "nx", "st", "dn")
    )
    b.branch(jc)
    b.position_at_end(jc)
    jv = b.phi(i64)
    jv.add_incoming(z0, pre)
    b.cbranch(b.icmp_signed("<", jv, n_val), jb, dn)
    b.position_at_end(jb)
    xj = b.load(b.gep(x_p, [jv]))
    shj = b.load(b.gep(shift_p, [jv]))
    ps, pe = b.load(b.gep(ap_p, [jv])), b.load(b.gep(ap_p, [b.add(jv, z1)]))
    b.branch(pc)
    b.position_at_end(pc)
    pv, acc = b.phi(i64), b.phi(ty)
    pv.add_incoming(ps, jb)
    acc.add_incoming(zero_f, jb)
    b.cbranch(b.icmp_signed("<", pv, pe), pb, jst)
    b.position_at_end(pb)
    ri, av = b.load(b.gep(ai_p, [pv])), b.load(b.gep(ax_p, [pv]))
    b.cbranch(b.icmp_signed("==", ri, jv), pdg, pof)
    b.position_at_end(pdg)
    acc_d = b.fadd(acc, b.fmul(b.fadd(av, shj), xj))
    b.branch(pnx)
    b.position_at_end(pof)
    yp = b.gep(y_p, [ri])
    b.store(b.fadd(b.load(yp), b.fmul(av, xj)), yp)
    acc_o = b.fadd(acc, b.fmul(av, b.load(b.gep(x_p, [ri]))))
    b.branch(pnx)
    b.position_at_end(pnx)
    acc_n = b.phi(ty)
    acc_n.add_incoming(acc_d, pdg)
    acc_n.add_incoming(acc_o, pof)
    pv.add_incoming(b.add(pv, z1), pnx)
    acc.add_incoming(acc_n, pnx)
    b.branch(pc)
    b.position_at_end(jst)
    yjp = b.gep(y_p, [jv])
    b.store(b.fadd(b.load(yjp), acc), yjp)
    jv.add_incoming(b.add(jv, z1), jst)
    b.branch(jc)
    b.position_at_end(dn)
    b.ret_void()
    return fn


def emit_csc_sym_pcg_diag_fn(
    module: ir.Module,
    dtype: np.dtype,
    spmv_fn: ir.Function,
    fn_name: str = "__csc_sym_pcg_diag",
    *,
    internal: bool = True,
) -> ir.Function:
    ty, i32, i64 = dtype_to_llvm(dtype), ir.IntType(32), ir.IntType(64)
    i64p, tp = i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(i32, [i64, i64p, i64p, tp, i64p, tp, tp, tp, tp, tp, tp, i32, ty])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    n_val, ap_p, ai_p, ax_p, dpos_p, shift_p, x_p, r_p, p_p, z_p, apv_p, max_it, rtol = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    rz_a = b.alloca(ty)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    emit_vec_copy(b, x_p, r_p, n_val, "pcgd_r0")
    emit_vec_fill(b, x_p, llvm_const(dtype, 0.0), n_val, "pcgd_x0")
    r0_n = b.call(sqrt_fn, [emit_vec_dot(b, r_p, r_p, n_val, dtype, "pcgd_rn0")])
    tol_v, max64 = b.fmul(rtol, r0_n), b.sext(max_it, i64)
    done_ok, lc, pc, pb, pd, p_init, p_upd, lstep, lpos = (
        fn.append_basic_block(s) for s in ("ok", "lc", "pc", "pb", "pd", "pi", "pu", "ls", "lp")
    )
    pre_k = b.block
    b.cbranch(b.fcmp_ordered("<=", r0_n, llvm_const(dtype, 1e-30)), done_ok, lc)
    b.position_at_end(lc)
    kv = b.phi(i64)
    kv.add_incoming(z0, pre_k)
    b.cbranch(b.icmp_signed("<", kv, max64), pc, done_ok)
    b.position_at_end(pc)
    iv = b.phi(i64)
    iv.add_incoming(z0, lc)
    b.cbranch(b.icmp_signed("<", iv, n_val), pb, pd)
    b.position_at_end(pb)
    dv = b.fadd(
        b.load(b.gep(ax_p, [b.load(b.gep(dpos_p, [iv]))])),
        b.load(b.gep(shift_p, [iv])),
    )
    den = b.call(max_fn, [dv, llvm_const(dtype, 1e-12)])
    b.store(b.fdiv(b.load(b.gep(r_p, [iv])), den), b.gep(z_p, [iv]))
    iv.add_incoming(b.add(iv, z1), pb)
    b.branch(pc)
    b.position_at_end(pd)
    rz_new = emit_vec_dot(b, r_p, z_p, n_val, dtype, "pcgd_rz")
    b.cbranch(b.icmp_signed("==", kv, z0), p_init, p_upd)
    b.position_at_end(p_init)
    emit_vec_copy(b, z_p, p_p, n_val, "pcgd_p0")
    b.branch(lstep)
    b.position_at_end(p_upd)
    emit_vec_scale(b, p_p, p_p, b.fdiv(rz_new, b.load(rz_a)), n_val, "pcgd_ps")
    emit_vec_axpy(b, p_p, llvm_const(dtype, 1.0), z_p, n_val, "pcgd_pa")
    b.branch(lstep)
    b.position_at_end(lstep)
    b.store(rz_new, rz_a)
    b.call(spmv_fn, [n_val, ap_p, ai_p, ax_p, shift_p, p_p, apv_p])
    pap = emit_vec_dot(b, p_p, apv_p, n_val, dtype, "pcgd_pap")
    ok_p = b.and_(
        emit_is_finite(b, module, pap, dtype), b.fcmp_ordered(">", pap, llvm_const(dtype, 1e-30))
    )
    b.cbranch(ok_p, lpos, done_ok)
    b.position_at_end(lpos)
    alpha = b.fdiv(rz_new, pap)
    emit_vec_axpy(b, x_p, alpha, p_p, n_val, "pcgd_x")
    emit_vec_axpy(b, r_p, b.fneg(alpha), apv_p, n_val, "pcgd_r")
    rn = b.call(sqrt_fn, [emit_vec_dot(b, r_p, r_p, n_val, dtype, "pcgd_rn")])
    kv.add_incoming(b.add(kv, z1), b.block)
    b.cbranch(b.fcmp_ordered("<=", rn, tol_v), done_ok, lc)
    b.position_at_end(done_ok)
    b.ret(ir.Constant(i32, 0))
    return fn


__all__ = [
    "emit_csc_sym_spmv_fn", "emit_csc_sym_pcg_fn",
    "emit_csc_sym_spmv_diag_fn", "emit_csc_sym_pcg_diag_fn",
    "lm_dense_workspace_bytes", "emit_lm_dense_module",
]
