from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....config import RuntimeConfig
from ....typing.pytree import FlatLayout
from ....typing.shapes import SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from . import _solver_common as _sc
from ._blas_symbols import declare_potrf, declare_potrs
from ._ir_kit import emit_counted_loop
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def dense_newton_workspace_bytes(
    fgh_ir: KernelIR, flat_layout: FlatLayout, dim_values: dict[SymDim, int]
) -> int:
    n, esz = flat_layout.total_elems(dim_values), flat_layout.dtype.itemsize
    cur = 0
    for cnt in (n, n * n, n * n, n * n, n, n, n, n, n):
        cur = _sc.align64_int(cur) + cnt * esz
    _, ows = WorkspacePlan(fgh_ir.workspaces).resolve(dim_values)
    return _sc.align64_int(_sc.align64_int(cur) + ows)


def _emit_dyn_chol_solve_fn(module: ir.Module, dtype: np.dtype) -> ir.Function:
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    fn = ir.Function(
        module, ir.FunctionType(i32, [i64, tp, tp, tp, tp, tp, ty]), "__dense_chol_solve"
    )
    fn.linkage = "internal"
    n_v, a_p, l_p, rhs_p, y_p, x_p, reg_v = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    zf, z0, z1 = llvm_const(dtype, 0.0), ir.Constant(i64, 0), ir.Constant(i64, 1)
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    fail_bb = fn.append_basic_block("fl")
    uplo_p, n32_p, one32_p, info_p = b.alloca(i8), b.alloca(i32), b.alloca(i32), b.alloca(i32)
    lapack_min_n = int(RuntimeConfig.get("lapack_min_n"))
    use_lap = b.and_(
        b.icmp_signed(">=", n_v, ir.Constant(i64, lapack_min_n)),
        b.icmp_signed("<=", n_v, ir.Constant(i64, (1 << 31) - 1)),
    )
    lap_bb, inl_bb = fn.append_basic_block("lap"), fn.append_basic_block("inl")
    b.cbranch(use_lap, lap_bb, inl_bb)

    b.position_at_end(lap_bb)
    b.store(ir.Constant(i8, ord("U")), uplo_p)
    b.store(b.trunc(n_v, i32), n32_p)
    b.store(ir.Constant(i32, 1), one32_p)
    memcpy = module.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
    esz = ir.Constant(i64, dtype.itemsize)
    vol_f = ir.Constant(ir.IntType(1), 0)
    b.call(memcpy, [b.bitcast(l_p, i8p), b.bitcast(a_p, i8p), b.mul(b.mul(n_v, n_v), esz), vol_f])
    with emit_counted_loop(b, 0, n_v, 1, "lreg") as rv:
        dp = b.gep(l_p, [b.add(b.mul(rv, n_v), rv)])
        b.store(b.fadd(b.load(dp), reg_v), dp)
    b.call(memcpy, [b.bitcast(x_p, i8p), b.bitcast(rhs_p, i8p), b.mul(n_v, esz), vol_f])
    b.call(declare_potrf(module, dtype), [uplo_p, n32_p, l_p, n32_p, info_p])
    rf_ok = fn.append_basic_block("lrf_ok")
    b.cbranch(b.icmp_signed("==", b.load(info_p), ir.Constant(i32, 0)), rf_ok, fail_bb)
    b.position_at_end(rf_ok)
    with emit_counted_loop(b, 0, n_v, 1, "ldok") as dv:
        dval = b.load(b.gep(l_p, [b.add(b.mul(dv, n_v), dv)]))
        dok_l = fn.append_basic_block("ld_ok")
        b.cbranch(
            b.and_(_sc.emit_is_finite(b, module, dval, dtype), b.fcmp_ordered(">", dval, zf)),
            dok_l,
            fail_bb,
        )
        b.position_at_end(dok_l)
    b.call(declare_potrs(module, dtype), [uplo_p, n32_p, one32_p, l_p, n32_p, x_p, n32_p, info_p])
    rs_ok = fn.append_basic_block("lrs_ok")
    b.cbranch(b.icmp_signed("==", b.load(info_p), ir.Constant(i32, 0)), rs_ok, fail_bb)
    b.position_at_end(rs_ok)
    b.ret(ir.Constant(i32, 0))

    b.position_at_end(inl_bb)
    ic, ib, jc, jb, kc, kb, kd, dkc, dkb, dkd, dok, uc, ub, ud, idn = (
        fn.append_basic_block(s)
        for s in (
            "ic", "ib", "jc", "jb", "kc", "kb", "kd",
            "dkc", "dkb", "dkd", "dok", "uc", "ub", "ud", "id",
        )
    )
    b.branch(ic)
    b.position_at_end(ic)
    iv = b.phi(i64)
    iv.add_incoming(z0, inl_bb)
    b.cbranch(b.icmp_signed("<", iv, n_v), ib, idn)
    b.position_at_end(ib)
    irow = b.mul(iv, n_v)
    b.branch(jc)
    b.position_at_end(jc)
    jv = b.phi(i64)
    jv.add_incoming(z0, ib)
    b.cbranch(b.icmp_signed("<", jv, iv), jb, dkc)
    b.position_at_end(jb)
    jrow = b.mul(jv, n_v)
    b.branch(kc)
    b.position_at_end(kc)
    kv, sphi = b.phi(i64), b.phi(ty)
    kv.add_incoming(z0, jb)
    sphi.add_incoming(zf, jb)
    b.cbranch(b.icmp_signed("<", kv, jv), kb, kd)
    b.position_at_end(kb)
    lik = b.load(b.gep(l_p, [b.add(irow, kv)]))
    ljk = b.load(b.gep(l_p, [b.add(jrow, kv)]))
    kv.add_incoming(b.add(kv, z1), kb)
    sphi.add_incoming(b.fadd(sphi, b.fmul(lik, ljk)), kb)
    b.branch(kc)
    b.position_at_end(kd)
    aij = b.load(b.gep(a_p, [b.add(irow, jv)]))
    ljj = b.load(b.gep(l_p, [b.add(jrow, jv)]))
    b.store(b.fdiv(b.fsub(aij, sphi), ljj), b.gep(l_p, [b.add(irow, jv)]))
    jv.add_incoming(b.add(jv, z1), kd)
    b.branch(jc)

    b.position_at_end(dkc)
    dkv, ds = b.phi(i64), b.phi(ty)
    dkv.add_incoming(z0, jc)
    ds.add_incoming(zf, jc)
    b.cbranch(b.icmp_signed("<", dkv, iv), dkb, dkd)
    b.position_at_end(dkb)
    lv = b.load(b.gep(l_p, [b.add(irow, dkv)]))
    dkv.add_incoming(b.add(dkv, z1), dkb)
    ds.add_incoming(b.fadd(ds, b.fmul(lv, lv)), dkb)
    b.branch(dkc)
    b.position_at_end(dkd)
    didx = b.add(irow, iv)
    diag = b.fsub(b.fadd(b.load(b.gep(a_p, [didx])), reg_v), ds)
    ok_d = b.and_(_sc.emit_is_finite(b, module, diag, dtype), b.fcmp_ordered(">", diag, zf))
    b.cbranch(ok_d, dok, fail_bb)
    b.position_at_end(dok)
    b.store(b.call(sqrt_fn, [diag]), b.gep(l_p, [didx]))
    ip1 = b.add(iv, z1)
    b.branch(uc)
    b.position_at_end(uc)
    uv = b.phi(i64)
    uv.add_incoming(ip1, dok)
    b.cbranch(b.icmp_signed("<", uv, n_v), ub, ud)
    b.position_at_end(ub)
    b.store(zf, b.gep(l_p, [b.add(irow, uv)]))
    uv.add_incoming(b.add(uv, z1), ub)
    b.branch(uc)
    b.position_at_end(ud)
    iv.add_incoming(b.add(iv, z1), ud)
    b.branch(ic)

    b.position_at_end(idn)
    fc, fb, fjc, fjb, fjd, fd = (
        fn.append_basic_block(s) for s in ("fc", "fb", "fjc", "fjb", "fjd", "fd")
    )
    b.branch(fc)
    b.position_at_end(fc)
    fi = b.phi(i64)
    fi.add_incoming(z0, idn)
    b.cbranch(b.icmp_signed("<", fi, n_v), fb, fd)
    b.position_at_end(fb)
    frow = b.mul(fi, n_v)
    b.branch(fjc)
    b.position_at_end(fjc)
    fj, fs = b.phi(i64), b.phi(ty)
    fj.add_incoming(z0, fb)
    fs.add_incoming(zf, fb)
    b.cbranch(b.icmp_signed("<", fj, fi), fjb, fjd)
    b.position_at_end(fjb)
    v_f = b.fmul(b.load(b.gep(l_p, [b.add(frow, fj)])), b.load(b.gep(y_p, [fj])))
    fj.add_incoming(b.add(fj, z1), fjb)
    fs.add_incoming(b.fadd(fs, v_f), fjb)
    b.branch(fjc)
    b.position_at_end(fjd)
    lii = b.load(b.gep(l_p, [b.add(frow, fi)]))
    b.store(b.fdiv(b.fsub(b.load(b.gep(rhs_p, [fi])), fs), lii), b.gep(y_p, [fi]))
    fi.add_incoming(b.add(fi, z1), fjd)
    b.branch(fc)

    b.position_at_end(fd)
    nm1 = b.sub(n_v, z1)
    bc, bb, bjc, bjb, bjd, bd = (
        fn.append_basic_block(s) for s in ("bc", "bb", "bjc", "bjb", "bjd", "bd")
    )
    b.branch(bc)
    b.position_at_end(bc)
    bi = b.phi(i64)
    bi.add_incoming(nm1, fd)
    b.cbranch(b.icmp_signed(">=", bi, z0), bb, bd)
    b.position_at_end(bb)
    bip1 = b.add(bi, z1)
    b.branch(bjc)
    b.position_at_end(bjc)
    bj, bs = b.phi(i64), b.phi(ty)
    bj.add_incoming(bip1, bb)
    bs.add_incoming(zf, bb)
    b.cbranch(b.icmp_signed("<", bj, n_v), bjb, bjd)
    b.position_at_end(bjb)
    lt_v = b.load(b.gep(l_p, [b.add(b.mul(bj, n_v), bi)]))
    bj.add_incoming(b.add(bj, z1), bjb)
    bs.add_incoming(b.fadd(bs, b.fmul(lt_v, b.load(b.gep(x_p, [bj])))), bjb)
    b.branch(bjc)
    b.position_at_end(bjd)
    lbb = b.load(b.gep(l_p, [b.add(b.mul(bi, n_v), bi)]))
    b.store(b.fdiv(b.fsub(b.load(b.gep(y_p, [bi])), bs), lbb), b.gep(x_p, [bi]))
    bi.add_incoming(b.sub(bi, z1), bjd)
    b.branch(bc)

    b.position_at_end(bd)
    b.ret(ir.Constant(i32, 0))
    b.position_at_end(fail_bb)
    b.ret(ir.Constant(i32, 1))
    return fn


def emit_dense_newton_module(
    fgh_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    entry_name: str = "pdgc_dense_newton_solve",
) -> ir.Module:
    dtype = flat_layout.dtype
    ty, f64, i32, i64 = dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(32), ir.IntType(64)
    i8p, tp = ir.IntType(8).as_pointer(), ty.as_pointer()
    n_blk, n_ex = len(flat_layout.blocks), len(fgh_ir.inputs) - len(flat_layout.blocks)

    module = ir.Module(name=f"pdgc_{entry_name}")
    fgh_fn = emit_kernel_into_module(module, fgh_ir, fn_name="__oracle_fgh", internal=True)
    chol_fn = _emit_dyn_chol_solve_fn(module, dtype)

    fnty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64, i32,
         f64, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        sym_arg, extra_arg, x_ptr, ws_arg, ws_bytes,
        max_it, gtol_a, ftol_a, xtol_a, reg_a, stats_p,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)

    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(fgh_ir.sym_dims)
    }
    n_val = _sc.emit_dim_expr(b, flat_layout.total_size, sym_vals)
    boffs = [_sc.emit_dim_expr(b, blk.offset_expr, sym_vals) for blk in flat_layout.blocks]
    nn_val = b.mul(n_val, n_val)

    f_slot = b.alloca(ty)
    in_p, out_p = b.alloca(i8p, size=max(n_blk + n_ex, 1)), b.alloca(i8p, size=2 + n_blk)
    f_a, gn_a, fn_a, dg_a, stp_a, r_cur_a = (b.alloca(ty) for _ in range(6))
    it_a, fev_a = b.alloca(i64), b.alloca(i64)
    rc_a, att_a, st_err_a = b.alloca(i32), b.alloca(i32), b.alloca(i32)

    cur: Any = z0
    ptrs: list[Any] = []
    for cnt in (n_val, nn_val, nn_val, nn_val, n_val, n_val, n_val, n_val, n_val):
        sp, cur = _sc.emit_ws_slice(b, ws_arg, cur, cnt, dtype)
        ptrs.append(sp)
    g_p, h_p, hr_p, l_p, xn_p, gn_p, d_p, yw_p, ng_p = ptrs
    cur = _sc.emit_align64(b, cur)
    ows, ows_b = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)
    for p in range(n_ex):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(in_p, [ir.Constant(i64, n_blk + p)]))

    def call_fgh(xp: Any, gp: Any, hp: Any) -> tuple[Any, Any]:
        for k in range(n_blk):
            b.store(b.bitcast(b.gep(xp, [boffs[k]]), i8p), b.gep(in_p, [ir.Constant(i64, k)]))
            b.store(b.bitcast(b.gep(gp, [boffs[k]]), i8p), b.gep(out_p, [ir.Constant(i64, 1 + k)]))
        b.store(b.bitcast(f_slot, i8p), b.gep(out_p, [z0]))
        b.store(b.bitcast(hp, i8p), b.gep(out_p, [ir.Constant(i64, 1 + n_blk)]))
        st = b.call(fgh_fn, [sym_arg, in_p, out_p, ows, ows_b])
        return st, b.load(f_slot)

    f32 = dtype == np.dtype(np.float32)
    gtol, ftol, xtol, init_reg = (
        b.fptrunc(v, ty) if f32 else v for v in (gtol_a, ftol_a, xtol_a, reg_a)
    )
    zf, one_f, half_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    ok_st, bnd_st = (
        ir.Constant(i32, int(KernelStatus.OK)), ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    )
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    b.store(z0, it_a)
    b.store(z0, fev_a)
    b.store(zf, f_a)
    b.store(zf, gn_a)
    b.store(ir.Constant(i32, 3), rc_a)
    fin_bb, err_bb, ws_ok = (fn.append_basic_block(s) for s in ("fin", "err", "wsok"))
    b.cbranch(b.icmp_signed("<", ows_b, z0), fin_bb, ws_ok)
    b.position_at_end(err_bb)
    erc = b.select(
        b.icmp_signed("==", b.load(st_err_a), bnd_st), ir.Constant(i32, 4), ir.Constant(i32, 3)
    )
    b.store(erc, rc_a)
    b.branch(fin_bb)

    b.position_at_end(ws_ok)
    st0, f0 = call_fgh(x_ptr, g_p, h_p)
    b.store(z1, fev_a)
    b.store(st0, st_err_a)
    b.store(f0, f_a)
    iok = fn.append_basic_block("iok")
    ok0 = b.and_(b.icmp_signed("==", st0, ok_st), _sc.emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok0, iok, err_bb)

    b.position_at_end(iok)
    b.store(b.call(sqrt_fn, [_sc.emit_vec_dot(b, g_p, g_p, n_val, dtype, "gn0")]), gn_a)
    lc, chkm, lb_bb, conv_bb, maxed_bb, lsfl_bb = (
        fn.append_basic_block(s) for s in ("lc", "cm", "lb", "cv", "mx", "lf")
    )
    b.branch(lc)
    b.position_at_end(lc)
    cur_it, cur_gn = b.load(it_a), b.load(gn_a)
    b.cbranch(b.fcmp_ordered("<=", cur_gn, gtol), conv_bb, chkm)
    b.position_at_end(chkm)
    b.cbranch(b.icmp_signed("<", cur_it, b.sext(max_it, i64)), lb_bb, maxed_bb)

    b.position_at_end(lb_bb)
    _sc.emit_vec_scale(b, ng_p, g_p, llvm_const(dtype, -1.0), n_val, "dn_ng")
    b.store(init_reg, r_cur_a)
    b.store(ir.Constant(i32, 0), att_a)
    ac, ab, aok, afl, afb, ls_go = (
        fn.append_basic_block(s) for s in ("ac", "ab", "aok", "afl", "afb", "lsg")
    )
    b.branch(ac)
    b.position_at_end(ac)
    av = b.load(att_a)
    b.cbranch(b.icmp_signed("<", av, ir.Constant(i32, 12)), ab, afb)
    b.position_at_end(ab)
    cst = b.call(chol_fn, [n_val, h_p, l_p, ng_p, yw_p, d_p, b.load(r_cur_a)])
    b.cbranch(b.icmp_signed("==", cst, ir.Constant(i32, 0)), aok, afl)
    b.position_at_end(aok)
    dg_v = _sc.emit_vec_dot(b, g_p, d_p, n_val, dtype, "dn_dg")
    b.store(dg_v, dg_a)
    ok_d = b.and_(_sc.emit_is_finite(b, module, dg_v, dtype), b.fcmp_ordered("<", dg_v, zf))
    b.cbranch(ok_d, ls_go, afl)
    b.position_at_end(afl)
    nxt_r = b.call(
        max_fn, [b.fmul(b.load(r_cur_a), llvm_const(dtype, 10.0)), llvm_const(dtype, 1e-6)]
    )
    b.store(nxt_r, r_cur_a)
    b.store(b.add(av, ir.Constant(i32, 1)), att_a)
    b.branch(ac)
    b.position_at_end(afb)
    _sc.emit_vec_copy(b, ng_p, d_p, n_val, "dn_sd")
    b.store(b.fneg(b.fmul(cur_gn, cur_gn)), dg_a)
    b.branch(ls_go)

    b.position_at_end(ls_go)
    f_cur, dg_cur = b.load(f_a), b.load(dg_a)
    b.store(one_f, stp_a)
    lsc, lsb, lsok, lssh, lsac = (
        fn.append_basic_block(s) for s in ("lsc", "lsb", "lso", "lsh", "lsa")
    )
    b.branch(lsc)
    b.position_at_end(lsc)
    lsk = b.phi(i32)
    lsk.add_incoming(ir.Constant(i32, 0), ls_go)
    b.cbranch(b.icmp_signed("<", lsk, ir.Constant(i32, 30)), lsb, lsfl_bb)
    b.position_at_end(lsb)
    stp = b.load(stp_a)
    _sc.emit_vec_waxpy(b, xn_p, x_ptr, stp, d_p, n_val, "dn_x")
    stl, fl = call_fgh(xn_p, gn_p, hr_p)
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(stl, st_err_a)
    b.cbranch(b.icmp_signed("==", stl, ok_st), lsok, err_bb)
    b.position_at_end(lsok)
    b.store(fl, fn_a)
    arm_r = b.fadd(f_cur, b.fmul(llvm_const(dtype, 1e-4), b.fmul(stp, dg_cur)))
    arm_ok = b.and_(_sc.emit_is_finite(b, module, fl, dtype), b.fcmp_ordered("<=", fl, arm_r))
    b.cbranch(arm_ok, lsac, lssh)
    b.position_at_end(lssh)
    b.store(b.fmul(stp, half_f), stp_a)
    lsk.add_incoming(b.add(lsk, ir.Constant(i32, 1)), lssh)
    b.branch(lsc)

    b.position_at_end(lsac)
    f_new = b.load(fn_a)
    _sc.emit_vec_sub(b, yw_p, xn_p, x_ptr, n_val, "dn_dx")
    dx_n = b.call(sqrt_fn, [_sc.emit_vec_dot(b, yw_p, yw_p, n_val, dtype, "dn_dxn")])
    _sc.emit_vec_copy(b, xn_p, x_ptr, n_val, "dn_cpx")
    _sc.emit_vec_copy(b, gn_p, g_p, n_val, "dn_cpg")
    _sc.emit_vec_copy(b, hr_p, h_p, nn_val, "dn_cph")
    b.store(f_new, f_a)
    b.store(b.add(cur_it, z1), it_a)
    b.store(b.call(sqrt_fn, [_sc.emit_vec_dot(b, g_p, g_p, n_val, dtype, "dn_gn")]), gn_a)
    x_n = b.call(sqrt_fn, [_sc.emit_vec_dot(b, x_ptr, x_ptr, n_val, dtype, "dn_xn")])
    df_v = b.call(fabs_fn, [b.fsub(f_cur, f_new)])
    sx = b.and_(
        b.fcmp_ordered(">", xtol, zf),
        b.fcmp_ordered("<=", dx_n, b.fmul(xtol, b.fadd(one_f, x_n))),
    )
    sf = b.and_(
        b.fcmp_ordered(">", ftol, zf),
        b.fcmp_ordered("<=", df_v, b.fmul(ftol, b.fadd(one_f, b.call(fabs_fn, [f_new])))),
    )
    b.cbranch(b.or_(sx, sf), conv_bb, lc)

    for bb_t, c_t in ((conv_bb, 0), (maxed_bb, 1), (lsfl_bb, 2)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, c_t), rc_a)
        b.branch(fin_bb)
    b.position_at_end(fin_bb)
    for i_s, v_s in enumerate((b.load(f_a), b.load(gn_a))):
        b.store(b.fpext(v_s, f64) if f32 else v_s, b.gep(stats_p, [ir.Constant(i64, i_s)]))
    b.store(b.sitofp(b.load(it_a), f64), b.gep(stats_p, [ir.Constant(i64, 2)]))
    b.store(b.sitofp(b.load(fev_a), f64), b.gep(stats_p, [ir.Constant(i64, 3)]))
    b.ret(b.load(rc_a))
    return module


__all__ = ["dense_newton_workspace_bytes", "emit_dense_newton_module"]
