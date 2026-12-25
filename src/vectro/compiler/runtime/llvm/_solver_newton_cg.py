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
    emit_vec_sub,
    emit_vec_waxpy,
    emit_ws_slice,
)
from ._solver_tr_ncg import (
    emit_trust_region_newton_cg_module,
    trust_region_newton_cg_workspace_bytes,
)
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def newton_cg_workspace_bytes(
    fg_ir: KernelIR,
    hvp_ir: KernelIR,
    flat_layout: FlatLayout,
    dim_values: dict[SymDim, int],
) -> int:
    n, esz = flat_layout.total_elems(dim_values), flat_layout.dtype.itemsize
    cursor = 0
    for _ in range(7):
        cursor = align64_int(cursor) + n * esz
    _, ws_fg = WorkspacePlan(fg_ir.workspaces).resolve(dim_values)
    _, ws_hv = WorkspacePlan(hvp_ir.workspaces).resolve(dim_values)
    return align64_int(align64_int(cursor) + max(ws_fg, ws_hv))


def emit_newton_cg_fn(
    module: ir.Module,
    fg_fn: ir.Function,
    hvp_fn: ir.Function,
    fg_ir: KernelIR,
    hvp_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    entry_name: str = "vectro_newton_cg_solve",
    internal: bool = False,
) -> ir.Function:
    dtype = flat_layout.dtype
    ty, f64, i32, i64 = dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(32), ir.IntType(64)
    i8p, tp = ir.IntType(8).as_pointer(), ty.as_pointer()
    n_blk, n_ex = len(flat_layout.blocks), len(fg_ir.inputs) - len(flat_layout.blocks)

    fnty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64,
         i32, i32, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    if internal:
        fn.linkage = "internal"
    (
        sym_arg, extra_arg, x_ptr, ws_arg, ws_bytes,
        max_iter_arg, cg_max_arg, gtol_arg, ftol_arg, xtol_arg, stats_ptr,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    f_slot = b.alloca(ty)
    fg_in = b.alloca(i8p, size=max(n_blk + n_ex, 1))
    fg_out = b.alloca(i8p, size=max(1 + n_blk, 1))
    hv_in = b.alloca(i8p, size=max(2 * n_blk + n_ex, 1))
    hv_out = b.alloca(i8p, size=max(n_blk, 1))
    hv_sym = b.alloca(i64, size=max(len(hvp_ir.sym_dims), 1))
    f_cur_a, gnorm_a, stp_a, f_new_a, dg_a, rr_a = (b.alloca(ty) for _ in range(6))
    iters_a, fev_a, hv_cnt_a = b.alloca(i64), b.alloca(i64), b.alloca(i64)
    ret_code_a, st_err_a = b.alloca(i32), b.alloca(i32)

    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(fg_ir.sym_dims)
    }
    for i, sym in enumerate(hvp_ir.sym_dims):
        b.store(sym_vals[sym], b.gep(hv_sym, [ir.Constant(i64, i)]))
    n_val = emit_dim_expr(b, flat_layout.total_size, sym_vals)
    block_offsets = [emit_dim_expr(b, blk.offset_expr, sym_vals) for blk in flat_layout.blocks]

    cur: Any = z0
    ptrs: list[Any] = []
    for _ in range(7):
        sp, cur = emit_ws_slice(b, ws_arg, cur, n_val, dtype)
        ptrs.append(sp)
    g_ptr, x_new_ptr, g_new_ptr, p_ptr, r_ptr, d_ptr, hd_ptr = ptrs
    cur = emit_align64(b, cur)
    oracle_ws, oracle_ws_bytes = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)

    for k in range(n_blk):
        xp_k = b.bitcast(b.gep(x_ptr, [block_offsets[k]]), i8p)
        b.store(xp_k, b.gep(hv_in, [ir.Constant(i64, k)]))
        b.store(
            b.bitcast(b.gep(d_ptr, [block_offsets[k]]), i8p),
            b.gep(hv_in, [ir.Constant(i64, n_blk + k)]),
        )
        b.store(
            b.bitcast(b.gep(hd_ptr, [block_offsets[k]]), i8p), b.gep(hv_out, [ir.Constant(i64, k)])
        )
    for p in range(n_ex):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(hv_in, [ir.Constant(i64, 2 * n_blk + p)]))

    f32 = dtype == np.dtype(np.float32)
    gtol, ftol, xtol = (b.fptrunc(v, ty) if f32 else v for v in (gtol_arg, ftol_arg, xtol_arg))
    zero_f, one_f, half_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    c1_f = llvm_const(dtype, 1e-4)
    ok_st, bnd_st = (
        ir.Constant(i32, int(KernelStatus.OK)), ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    )
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])

    for sl in (iters_a, fev_a, hv_cnt_a):
        b.store(z0, sl)
    b.store(zero_f, f_cur_a)
    b.store(zero_f, gnorm_a)
    b.store(ir.Constant(i32, 3), ret_code_a)
    finish_bb, err_bb, ws_ok_bb = (fn.append_basic_block(s) for s in ("finish", "err", "ws_ok"))
    b.cbranch(b.icmp_signed("<", oracle_ws_bytes, z0), finish_bb, ws_ok_bb)
    b.position_at_end(err_bb)
    erc = b.select(
        b.icmp_signed("==", b.load(st_err_a), bnd_st), ir.Constant(i32, 4), ir.Constant(i32, 3)
    )
    b.store(erc, ret_code_a)
    b.branch(finish_bb)

    b.position_at_end(ws_ok_bb)
    st0, f0 = emit_call_fg(
        b, fg_fn, flat_layout, block_offsets, sym_arg, extra_arg, n_ex,
        x_ptr, f_slot, g_ptr, fg_in, fg_out, oracle_ws, oracle_ws_bytes,
    )
    b.store(z1, fev_a)
    b.store(st0, st_err_a)
    b.store(f0, f_cur_a)
    init_ok_bb = fn.append_basic_block("init_ok")
    ok0 = b.and_(b.icmp_signed("==", st0, ok_st), emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok0, init_ok_bb, err_bb)

    b.position_at_end(init_ok_bb)
    b.store(b.call(sqrt_fn, [emit_vec_dot(b, g_ptr, g_ptr, n_val, dtype, "gn0")]), gnorm_a)
    iter_cond_bb, conv_bb, chk_max_bb, maxed_bb, iter_body_bb = (
        fn.append_basic_block(s) for s in ("iter_cond", "conv", "chk_max", "maxed", "iter_body")
    )
    b.branch(iter_cond_bb)
    b.position_at_end(iter_cond_bb)
    cur_it, cur_gn = b.load(iters_a), b.load(gnorm_a)
    b.cbranch(b.fcmp_ordered("<=", cur_gn, gtol), conv_bb, chk_max_bb)
    b.position_at_end(chk_max_bb)
    b.cbranch(b.icmp_signed("<", cur_it, b.sext(max_iter_arg, i64)), iter_body_bb, maxed_bb)

    b.position_at_end(iter_body_bb)
    sqrt_gn = b.call(sqrt_fn, [cur_gn])
    cg_tol = b.fmul(b.select(b.fcmp_ordered("<", sqrt_gn, half_f), sqrt_gn, half_f), cur_gn)
    emit_vec_fill(b, p_ptr, zero_f, n_val, "zp")
    emit_vec_copy(b, g_ptr, r_ptr, n_val, "cpr")
    emit_vec_scale(b, d_ptr, g_ptr, llvm_const(dtype, -1.0), n_val, "negd")
    b.store(emit_vec_dot(b, r_ptr, r_ptr, n_val, dtype, "rr0"), rr_a)

    cg_pre = b.block
    cg_cond, cg_body, hv_ok, nc_bb, nc_first, pos_bb, cg_cont, cg_done = (
        fn.append_basic_block(s)
        for s in ("cg_c", "cg_b", "hv_ok", "cg_nc", "cg_nc0", "cg_pos", "cg_cont", "cg_d")
    )
    b.branch(cg_cond)
    b.position_at_end(cg_cond)
    cg_j = b.phi(i64)
    cg_j.add_incoming(z0, cg_pre)
    b.cbranch(b.icmp_signed("<", cg_j, b.sext(cg_max_arg, i64)), cg_body, cg_done)

    b.position_at_end(cg_body)
    st_hv = b.call(hvp_fn, [hv_sym, hv_in, hv_out, oracle_ws, oracle_ws_bytes])
    b.store(b.add(b.load(hv_cnt_a), z1), hv_cnt_a)
    b.store(st_hv, st_err_a)
    b.cbranch(b.icmp_signed("==", st_hv, ok_st), hv_ok, err_bb)

    b.position_at_end(hv_ok)
    dhd = emit_vec_dot(b, d_ptr, hd_ptr, n_val, dtype, "dhd")
    dd = emit_vec_dot(b, d_ptr, d_ptr, n_val, dtype, "dd")
    b.cbranch(b.fcmp_ordered("<=", dhd, b.fmul(llvm_const(dtype, 1e-14), dd)), nc_bb, pos_bb)

    b.position_at_end(nc_bb)
    b.cbranch(b.icmp_signed("==", cg_j, z0), nc_first, cg_done)
    b.position_at_end(nc_first)
    emit_vec_scale(b, p_ptr, g_ptr, llvm_const(dtype, -1.0), n_val, "nc_sd")
    b.branch(cg_done)

    b.position_at_end(pos_bb)
    rr_cur = b.load(rr_a)
    alpha_cg = b.fdiv(rr_cur, dhd)
    emit_vec_axpy(b, p_ptr, alpha_cg, d_ptr, n_val, "cg_p")
    emit_vec_axpy(b, r_ptr, alpha_cg, hd_ptr, n_val, "cg_r")
    rr_new = emit_vec_dot(b, r_ptr, r_ptr, n_val, dtype, "rrn")
    b.cbranch(b.fcmp_ordered("<=", b.call(sqrt_fn, [rr_new]), cg_tol), cg_done, cg_cont)

    b.position_at_end(cg_cont)
    emit_vec_scale(b, d_ptr, d_ptr, b.fdiv(rr_new, rr_cur), n_val, "cg_ds")
    emit_vec_axpy(b, d_ptr, llvm_const(dtype, -1.0), r_ptr, n_val, "cg_dr")
    b.store(rr_new, rr_a)
    cg_j.add_incoming(b.add(cg_j, z1), b.block)
    b.branch(cg_cond)

    b.position_at_end(cg_done)
    dg_v = emit_vec_dot(b, p_ptr, g_ptr, n_val, dtype, "nc_dg")
    b.store(dg_v, dg_a)
    ls_go, ls_fix = fn.append_basic_block("ls_go"), fn.append_basic_block("ls_fix")
    b.cbranch(b.fcmp_ordered("<", dg_v, zero_f), ls_go, ls_fix)
    b.position_at_end(ls_fix)
    emit_vec_scale(b, p_ptr, g_ptr, llvm_const(dtype, -1.0), n_val, "ls_sd")
    b.store(b.fneg(b.fmul(cur_gn, cur_gn)), dg_a)
    b.branch(ls_go)

    b.position_at_end(ls_go)
    f_cur, dg_cur = b.load(f_cur_a), b.load(dg_a)
    b.store(one_f, stp_a)
    ls_cond, ls_body, ls_st_ok, ls_sh, ls_acc, ls_fail = (
        fn.append_basic_block(s) for s in ("ls_c", "ls_b", "ls_st_ok", "ls_sh", "ls_acc", "ls_fail")
    )
    b.branch(ls_cond)
    b.position_at_end(ls_cond)
    ls_k = b.phi(i64)
    ls_k.add_incoming(z0, ls_go)
    b.cbranch(b.icmp_signed("<", ls_k, ir.Constant(i64, 30)), ls_body, ls_fail)

    b.position_at_end(ls_body)
    stp = b.load(stp_a)
    emit_vec_waxpy(b, x_new_ptr, x_ptr, stp, p_ptr, n_val, "lsx")
    st_l, f_l = emit_call_fg(
        b, fg_fn, flat_layout, block_offsets, sym_arg, extra_arg, n_ex,
        x_new_ptr, f_slot, g_new_ptr, fg_in, fg_out, oracle_ws, oracle_ws_bytes,
    )
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(st_l, st_err_a)
    b.cbranch(b.icmp_signed("==", st_l, ok_st), ls_st_ok, err_bb)

    b.position_at_end(ls_st_ok)
    b.store(f_l, f_new_a)
    arm_ok = b.and_(
        emit_is_finite(b, module, f_l, dtype),
        b.fcmp_ordered("<=", f_l, b.fadd(f_cur, b.fmul(c1_f, b.fmul(stp, dg_cur)))),
    )
    b.cbranch(arm_ok, ls_acc, ls_sh)
    b.position_at_end(ls_sh)
    b.store(b.fmul(stp, half_f), stp_a)
    ls_k.add_incoming(b.add(ls_k, z1), ls_sh)
    b.branch(ls_cond)

    b.position_at_end(ls_acc)
    f_new = b.load(f_new_a)
    emit_vec_sub(b, d_ptr, x_new_ptr, x_ptr, n_val, "dx")
    dx_n = b.call(sqrt_fn, [emit_vec_dot(b, d_ptr, d_ptr, n_val, dtype, "dxn")])
    emit_vec_copy(b, x_new_ptr, x_ptr, n_val, "cpx")
    emit_vec_copy(b, g_new_ptr, g_ptr, n_val, "cpg")
    b.store(f_new, f_cur_a)
    b.store(b.add(cur_it, z1), iters_a)
    b.store(b.call(sqrt_fn, [emit_vec_dot(b, g_ptr, g_ptr, n_val, dtype, "gnn")]), gnorm_a)
    x_n = b.call(sqrt_fn, [emit_vec_dot(b, x_ptr, x_ptr, n_val, dtype, "xn")])
    df_v = b.call(fabs_fn, [b.fsub(f_cur, f_new)])
    stop_x = b.and_(
        b.fcmp_ordered(">", xtol, zero_f),
        b.fcmp_ordered("<=", dx_n, b.fmul(xtol, b.fadd(one_f, x_n))),
    )
    stop_f = b.and_(
        b.fcmp_ordered(">", ftol, zero_f),
        b.fcmp_ordered("<=", df_v, b.fmul(ftol, b.fadd(one_f, b.call(fabs_fn, [f_new])))),
    )
    b.cbranch(b.or_(stop_x, stop_f), conv_bb, iter_cond_bb)

    for bb_t, code_t in ((conv_bb, 0), (maxed_bb, 1), (ls_fail, 2)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, code_t), ret_code_a)
        b.branch(finish_bb)
    b.position_at_end(finish_bb)
    for idx_s, val_s in enumerate((b.load(f_cur_a), b.load(gnorm_a))):
        b.store(b.fpext(val_s, f64) if f32 else val_s, b.gep(stats_ptr, [ir.Constant(i64, idx_s)]))
    for idx_s, sl_s in ((2, iters_a), (3, fev_a), (4, hv_cnt_a)):
        b.store(b.sitofp(b.load(sl_s), f64), b.gep(stats_ptr, [ir.Constant(i64, idx_s)]))
    b.ret(b.load(ret_code_a))
    return fn


def emit_newton_cg_module(
    fg_ir: KernelIR,
    hvp_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    entry_name: str = "vectro_newton_cg_solve",
) -> ir.Module:
    module = ir.Module(name=f"vectro_{entry_name}")
    fg_fn = emit_kernel_into_module(module, fg_ir, fn_name="__oracle_fg", internal=True)
    hvp_fn = emit_kernel_into_module(module, hvp_ir, fn_name="__oracle_hvp", internal=True)
    emit_newton_cg_fn(module, fg_fn, hvp_fn, fg_ir, hvp_ir, flat_layout, entry_name=entry_name)
    return module


__all__ = [
    "newton_cg_workspace_bytes",
    "emit_newton_cg_fn",
    "emit_newton_cg_module",
    "trust_region_newton_cg_workspace_bytes",
    "emit_trust_region_newton_cg_module",
]
