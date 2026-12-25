from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.pytree import FlatLayout
from ....typing.shapes import SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from ._solver_common import (
    align64_int,
    emit_align64,
    emit_call_fg,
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


def trust_region_newton_cg_workspace_bytes(
    fg_ir: KernelIR, hvp_ir: KernelIR, flat_layout: FlatLayout, dim_values: dict[SymDim, int]
) -> int:
    n, esz = flat_layout.total_elems(dim_values), flat_layout.dtype.itemsize
    cur = 0
    for _ in range(8):
        cur = align64_int(cur) + n * esz
    _, ws_fg = WorkspacePlan(fg_ir.workspaces).resolve(dim_values)
    _, ws_hv = WorkspacePlan(hvp_ir.workspaces).resolve(dim_values)
    return align64_int(align64_int(cur) + max(ws_fg, ws_hv))


def emit_trust_region_newton_cg_module(
    fg_ir: KernelIR,
    hvp_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    entry_name: str = "vectro_tr_ncg_solve",
) -> ir.Module:
    module = ir.Module(name=f"vectro_{entry_name}")
    fg_fn = emit_kernel_into_module(module, fg_ir, fn_name="__oracle_fg", internal=True)
    hvp_fn = emit_kernel_into_module(module, hvp_ir, fn_name="__oracle_hvp", internal=True)

    dtype = flat_layout.dtype
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    n_blk, n_ex = len(flat_layout.blocks), len(fg_ir.inputs) - len(flat_layout.blocks)

    fnty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64, i32, i32,
         f64, f64, f64, f64, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        sym_arg, extra_arg, x_ptr, ws_arg, ws_bytes, max_it, cg_max,
        gtol_a, ftol_a, xtol_a, r_init_a, r_max_a, r_min_a, eta_a, stats_p,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)

    f_slot = b.alloca(ty)
    fg_in = b.alloca(i8p, size=max(n_blk + n_ex, 1))
    fg_out = b.alloca(i8p, size=max(1 + n_blk, 1))
    hv_in = b.alloca(i8p, size=max(2 * n_blk + n_ex, 1))
    hv_out = b.alloca(i8p, size=max(n_blk, 1))
    hv_sym = b.alloca(i64, size=max(len(hvp_ir.sym_dims), 1))
    f_cur_a, gn_a, rad_a, rr_a = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    it_a, fev_a, hv_a = b.alloca(i64), b.alloca(i64), b.alloca(i64)
    hit_a, rc_a, st_err_a = b.alloca(i8), b.alloca(i32), b.alloca(i32)

    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(fg_ir.sym_dims)
    }
    for i, s in enumerate(hvp_ir.sym_dims):
        b.store(sym_vals[s], b.gep(hv_sym, [ir.Constant(i64, i)]))
    n_val = emit_dim_expr(b, flat_layout.total_size, sym_vals)
    boffs = [emit_dim_expr(b, blk.offset_expr, sym_vals) for blk in flat_layout.blocks]

    cur: Any = z0
    ptrs: list[Any] = []
    for _ in range(8):
        sp, cur = emit_ws_slice(b, ws_arg, cur, n_val, dtype)
        ptrs.append(sp)
    g_p, xn_p, gn_p, p_p, r_p, d_p, hd_p, hp_p = ptrs
    cur = emit_align64(b, cur)
    ows, ows_b = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)

    for k in range(n_blk):
        b.store(b.bitcast(b.gep(x_ptr, [boffs[k]]), i8p), b.gep(hv_in, [ir.Constant(i64, k)]))
        b.store(b.bitcast(b.gep(d_p, [boffs[k]]), i8p), b.gep(hv_in, [ir.Constant(i64, n_blk + k)]))
        b.store(b.bitcast(b.gep(hd_p, [boffs[k]]), i8p), b.gep(hv_out, [ir.Constant(i64, k)]))
    for p in range(n_ex):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(hv_in, [ir.Constant(i64, 2 * n_blk + p)]))

    f32 = dtype == np.dtype(np.float32)
    gtol, ftol, xtol, r_init, r_max, r_min, eta = (
        b.fptrunc(v, ty) if f32 else v
        for v in (gtol_a, ftol_a, xtol_a, r_init_a, r_max_a, r_min_a, eta_a)
    )
    zf, one_f, half_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    ok_st, bnd_st = (
        ir.Constant(i32, int(KernelStatus.OK)), ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    )
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    for slot in (it_a, fev_a, hv_a):
        b.store(z0, slot)
    b.store(zf, f_cur_a)
    b.store(zf, gn_a)
    b.store(r_init, rad_a)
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
    st0, f0 = emit_call_fg(
        b, fg_fn, flat_layout, boffs, sym_arg, extra_arg, n_ex,
        x_ptr, f_slot, g_p, fg_in, fg_out, ows, ows_b,
    )
    b.store(z1, fev_a)
    b.store(st0, st_err_a)
    b.store(f0, f_cur_a)
    iok = fn.append_basic_block("iok")
    ok0 = b.and_(b.icmp_signed("==", st0, ok_st), emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok0, iok, err_bb)

    b.position_at_end(iok)
    b.store(b.call(sqrt_fn, [emit_vec_dot(b, g_p, g_p, n_val, dtype, "gn0")]), gn_a)
    ic, chkm, ib, conv_bb, maxed_bb, fail_bb = (
        fn.append_basic_block(s) for s in ("ic", "cm", "ib", "cv", "mx", "fl")
    )
    b.branch(ic)
    b.position_at_end(ic)
    cur_it, cur_gn = b.load(it_a), b.load(gn_a)
    b.cbranch(b.fcmp_ordered("<=", cur_gn, gtol), conv_bb, chkm)
    b.position_at_end(chkm)
    b.cbranch(b.icmp_signed("<", cur_it, b.sext(max_it, i64)), ib, maxed_bb)

    b.position_at_end(ib)
    rad = b.load(rad_a)
    rad_sq = b.fmul(rad, rad)
    sq_gn = b.call(sqrt_fn, [cur_gn])
    cg_tol = b.fmul(b.select(b.fcmp_ordered("<", sq_gn, half_f), sq_gn, half_f), cur_gn)
    emit_vec_fill(b, p_p, zf, n_val, "zp")
    emit_vec_fill(b, hp_p, zf, n_val, "zhp")
    emit_vec_copy(b, g_p, r_p, n_val, "cpr")
    emit_vec_scale(b, d_p, g_p, llvm_const(dtype, -1.0), n_val, "negd")
    b.store(emit_vec_dot(b, r_p, r_p, n_val, dtype, "rr0"), rr_a)
    b.store(ir.Constant(i8, 0), hit_a)

    pre_cg = b.block
    cgc, cgb, hvok, bnd_bb, pos_bb, step_in, cg_cnt, cgd = (
        fn.append_basic_block(s) for s in ("cgc", "cgb", "hvok", "bnd", "pos", "sin", "cgct", "cgd")
    )
    b.branch(cgc)
    b.position_at_end(cgc)
    cg_j = b.phi(i64)
    cg_j.add_incoming(z0, pre_cg)
    b.cbranch(b.icmp_signed("<", cg_j, b.sext(cg_max, i64)), cgb, cgd)

    b.position_at_end(cgb)
    st_h = b.call(hvp_fn, [hv_sym, hv_in, hv_out, ows, ows_b])
    b.store(b.add(b.load(hv_a), z1), hv_a)
    b.store(st_h, st_err_a)
    b.cbranch(b.icmp_signed("==", st_h, ok_st), hvok, err_bb)

    b.position_at_end(hvok)
    dhd = emit_vec_dot(b, d_p, hd_p, n_val, dtype, "dhd")
    dd = emit_vec_dot(b, d_p, d_p, n_val, dtype, "dd")
    pp = emit_vec_dot(b, p_p, p_p, n_val, dtype, "pp")
    pd = emit_vec_dot(b, p_p, d_p, n_val, dtype, "pd")
    b.cbranch(b.fcmp_ordered("<=", dhd, zf), bnd_bb, pos_bb)

    b.position_at_end(pos_bb)
    rr_cur = b.load(rr_a)
    al_cg = b.fdiv(rr_cur, dhd)
    p_nxt_sq = b.fadd(
        pp,
        b.fadd(
            b.fmul(llvm_const(dtype, 2.0), b.fmul(al_cg, pd)),
            b.fmul(al_cg, b.fmul(al_cg, dd)),
        ),
    )
    b.cbranch(b.fcmp_ordered(">=", p_nxt_sq, rad_sq), bnd_bb, step_in)

    b.position_at_end(bnd_bb)
    disc = b.call(max_fn, [b.fadd(b.fmul(pd, pd), b.fmul(dd, b.fsub(rad_sq, pp))), zf])
    dd_safe = b.call(max_fn, [dd, llvm_const(dtype, 1e-30)])
    tau_b = b.fdiv(b.fadd(b.fneg(pd), b.call(sqrt_fn, [disc])), dd_safe)
    emit_vec_axpy(b, p_p, tau_b, d_p, n_val, "tr_pb")
    emit_vec_axpy(b, hp_p, tau_b, hd_p, n_val, "tr_hpb")
    b.store(ir.Constant(i8, 1), hit_a)
    b.branch(cgd)

    b.position_at_end(step_in)
    emit_vec_axpy(b, p_p, al_cg, d_p, n_val, "tr_pi")
    emit_vec_axpy(b, hp_p, al_cg, hd_p, n_val, "tr_hpi")
    emit_vec_axpy(b, r_p, al_cg, hd_p, n_val, "tr_ri")
    rr_new = emit_vec_dot(b, r_p, r_p, n_val, dtype, "rrn")
    b.cbranch(b.fcmp_ordered("<=", b.call(sqrt_fn, [rr_new]), cg_tol), cgd, cg_cnt)

    b.position_at_end(cg_cnt)
    emit_vec_scale(b, d_p, d_p, b.fdiv(rr_new, rr_cur), n_val, "tr_ds")
    emit_vec_axpy(b, d_p, llvm_const(dtype, -1.0), r_p, n_val, "tr_dr")
    b.store(rr_new, rr_a)
    cg_j.add_incoming(b.add(cg_j, z1), b.block)
    b.branch(cgc)

    b.position_at_end(cgd)
    gp_dot = emit_vec_dot(b, g_p, p_p, n_val, dtype, "gpd")
    php_dot = emit_vec_dot(b, p_p, hp_p, n_val, dtype, "php")
    pred = b.fneg(b.fadd(gp_dot, b.fmul(half_f, php_dot)))
    emit_vec_waxpy(b, xn_p, x_ptr, one_f, p_p, n_val, "tr_xn")
    st_t, f_tr = emit_call_fg(
        b, fg_fn, flat_layout, boffs, sym_arg, extra_arg, n_ex,
        xn_p, f_slot, gn_p, fg_in, fg_out, ows, ows_b,
    )
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(st_t, st_err_a)
    tr_ok, acc_bb, rej_bb = (fn.append_basic_block(s) for s in ("trok", "acc", "rej"))
    b.cbranch(b.icmp_signed("==", st_t, ok_st), tr_ok, err_bb)

    b.position_at_end(tr_ok)
    f_cur = b.load(f_cur_a)
    actual = b.fsub(f_cur, f_tr)
    f_fin = emit_is_finite(b, module, f_tr, dtype)
    eps_f = b.fmul(llvm_const(dtype, 1e-14), b.fadd(one_f, b.call(fabs_fn, [f_cur])))
    tiny_ok = b.and_(
        f_fin,
        b.and_(
            b.fcmp_ordered("<=", f_tr, f_cur),
            b.and_(b.fcmp_ordered(">", pred, zf), b.fcmp_ordered("<=", pred, eps_f)),
        ),
    )
    raw_rho = b.select(
        b.and_(f_fin, b.fcmp_ordered(">", pred, llvm_const(dtype, 1e-30))),
        b.fdiv(actual, pred),
        llvm_const(dtype, -1.0),
    )
    rho = b.select(tiny_ok, one_f, raw_rho)
    rad_sh = b.call(max_fn, [b.fmul(llvm_const(dtype, 0.25), rad), r_min])
    rad_ex = b.call(min_fn, [b.fmul(llvm_const(dtype, 2.0), rad), r_max])
    do_ex = b.and_(
        b.fcmp_ordered(">", rho, llvm_const(dtype, 0.75)),
        b.icmp_signed("!=", b.load(hit_a), ir.Constant(i8, 0)),
    )
    new_rad = b.select(
        b.fcmp_ordered("<", rho, llvm_const(dtype, 0.25)),
        rad_sh,
        b.select(do_ex, rad_ex, rad),
    )
    b.store(new_rad, rad_a)
    b.store(b.add(cur_it, z1), it_a)
    b.cbranch(b.and_(f_fin, b.fcmp_ordered(">", rho, eta)), acc_bb, rej_bb)

    b.position_at_end(acc_bb)
    p_norm = b.call(sqrt_fn, [emit_vec_dot(b, p_p, p_p, n_val, dtype, "pn")])
    emit_vec_copy(b, xn_p, x_ptr, n_val, "cpx")
    emit_vec_copy(b, gn_p, g_p, n_val, "cpg")
    b.store(f_tr, f_cur_a)
    b.store(b.call(sqrt_fn, [emit_vec_dot(b, g_p, g_p, n_val, dtype, "gnn")]), gn_a)
    x_n = b.call(sqrt_fn, [emit_vec_dot(b, x_ptr, x_ptr, n_val, dtype, "xn")])
    df_v = b.call(fabs_fn, [actual])
    sx = b.and_(
        b.fcmp_ordered(">", xtol, zf),
        b.fcmp_ordered("<=", p_norm, b.fmul(xtol, b.fadd(one_f, x_n))),
    )
    sf = b.and_(
        b.fcmp_ordered(">", ftol, zf),
        b.fcmp_ordered("<=", df_v, b.fmul(ftol, b.fadd(one_f, b.call(fabs_fn, [f_tr])))),
    )
    b.cbranch(b.or_(sx, sf), conv_bb, ic)

    b.position_at_end(rej_bb)
    b.cbranch(b.fcmp_ordered("<=", new_rad, r_min), fail_bb, ic)

    for bb_t, c_t in ((conv_bb, 0), (maxed_bb, 1), (fail_bb, 2)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, c_t), rc_a)
        b.branch(fin_bb)
    b.position_at_end(fin_bb)
    for i_s, v_s in enumerate((b.load(f_cur_a), b.load(gn_a))):
        b.store(b.fpext(v_s, f64) if f32 else v_s, b.gep(stats_p, [ir.Constant(i64, i_s)]))
    for i_s, v_s in ((2, it_a), (3, fev_a), (4, hv_a)):
        b.store(b.sitofp(b.load(v_s), f64), b.gep(stats_p, [ir.Constant(i64, i_s)]))
    b.ret(b.load(rc_a))
    return module


__all__ = ["trust_region_newton_cg_workspace_bytes", "emit_trust_region_newton_cg_module"]
