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
    emit_proj_grad_norm,
    emit_vec_axpy,
    emit_vec_clamp,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_scale,
    emit_vec_sub,
    emit_ws_slice,
)
from ._solver_line_search import emit_strong_wolfe_or_armijo
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def lbfgs_workspace_bytes(
    fg_ir: KernelIR,
    flat_layout: FlatLayout,
    dim_values: dict[SymDim, int],
    *,
    history_size: int = 10,
) -> int:
    n = flat_layout.total_elems(dim_values)
    esz = flat_layout.dtype.itemsize
    m = max(int(history_size), 1)
    cursor = 0
    for count in (n, n, n, n, n, m * n, m * n, m, m):
        cursor = align64_int(cursor) + count * esz
    _, oracle_bytes = WorkspacePlan(fg_ir.workspaces).resolve(dim_values)
    return align64_int(align64_int(cursor) + oracle_bytes)


def emit_lbfgs_fn(
    module: ir.Module,
    fg_fn: ir.Function,
    fg_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    entry_name: str = "vectro_lbfgs_solve",
    history_size: int = 10,
    has_bounds: bool = False,
    use_strong_wolfe: bool = True,
    internal: bool = False,
) -> ir.Function:
    dtype = flat_layout.dtype
    ty, f64, i32, i64 = dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(32), ir.IntType(64)
    i8p, tp = ir.IntType(8).as_pointer(), ty.as_pointer()
    m = max(int(history_size), 1)
    n_blk, n_ex = len(flat_layout.blocks), len(fg_ir.inputs) - len(flat_layout.blocks)

    fnty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, tp, tp, i8p, i64,
         i32, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    if internal:
        fn.linkage = "internal"
    (
        sym_arg, extra_arg, x_ptr, lb_ptr, ub_ptr, ws_arg, ws_bytes,
        max_iter_arg, gtol_arg, ftol_arg, xtol_arg, stats_ptr,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    f_slot = b.alloca(ty)
    in_ptrs = b.alloca(i8p, size=max(n_blk + n_ex, 1))
    out_ptrs = b.alloca(i8p, size=max(1 + n_blk, 1))
    f_cur_a, gnorm_a, f_new_a, dg_a = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    iters_a, fev_a, hcnt_a, hhead_a = b.alloca(i64), b.alloca(i64), b.alloca(i64), b.alloca(i64)
    ls_allocas = (
        b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty),
        b.alloca(ty), b.alloca(ty), b.alloca(ty),
    )
    ret_code_a, ls_err_st_a = b.alloca(i32), b.alloca(i32)

    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(fg_ir.sym_dims)
    }
    n_val = emit_dim_expr(b, flat_layout.total_size, sym_vals)
    block_offsets = [emit_dim_expr(b, blk.offset_expr, sym_vals) for blk in flat_layout.blocks]

    c_m, c_mm1 = ir.Constant(i64, m), ir.Constant(i64, m - 1)
    mn_val = b.mul(c_m, n_val)
    cur: Any = z0
    ptrs: list[Any] = []
    for cnt in (n_val, n_val, n_val, n_val, n_val, mn_val, mn_val, c_m, c_m):
        sp, cur = emit_ws_slice(b, ws_arg, cur, cnt, dtype)
        ptrs.append(sp)
    g_ptr, x_new_ptr, g_new_ptr, d_ptr, q_ptr, s_mat, y_mat, rho_ptr, alpha_ptr = ptrs
    cur = emit_align64(b, cur)
    oracle_ws, oracle_ws_bytes = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)

    f32 = dtype == np.dtype(np.float32)
    gtol, ftol, xtol = (b.fptrunc(v, ty) if f32 else v for v in (gtol_arg, ftol_arg, xtol_arg))
    zero_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    ok_st, bnd_st = (
        ir.Constant(i32, int(KernelStatus.OK)), ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    )
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])

    def mask_active(vec_p: Any, tag: str, grad_sign: bool) -> None:
        if not has_bounds:
            return
        pre = b.block
        mc, mb, md = (fn.append_basic_block(f"{tag}_{s}") for s in ("c", "b", "d"))
        b.branch(mc)
        b.position_at_end(mc)
        mi = b.phi(i64)
        mi.add_incoming(z0, pre)
        b.cbranch(b.icmp_signed("<", mi, n_val), mb, md)
        b.position_at_end(mb)
        xv, vv = b.load(b.gep(x_ptr, [mi])), b.load(b.gep(vec_p, [mi]))
        lv, uv = b.load(b.gep(lb_ptr, [mi])), b.load(b.gep(ub_ptr, [mi]))
        lo_cmp, hi_cmp = (">", "<") if grad_sign else ("<", ">")
        blk = b.or_(
            b.and_(b.fcmp_ordered("<=", xv, lv), b.fcmp_ordered(lo_cmp, vv, zero_f)),
            b.and_(b.fcmp_ordered(">=", xv, uv), b.fcmp_ordered(hi_cmp, vv, zero_f)),
        )
        b.store(b.select(blk, zero_f, vv), b.gep(vec_p, [mi]))
        mi.add_incoming(b.add(mi, z1), mb)
        b.branch(mc)
        b.position_at_end(md)

    for sl in (iters_a, fev_a, hcnt_a, hhead_a):
        b.store(z0, sl)
    b.store(zero_f, f_cur_a)
    b.store(zero_f, gnorm_a)
    b.store(ir.Constant(i32, 3), ret_code_a)
    finish_bb, ws_ok_bb = fn.append_basic_block("finish"), fn.append_basic_block("ws_ok")
    b.cbranch(b.icmp_signed("<", oracle_ws_bytes, z0), finish_bb, ws_ok_bb)

    b.position_at_end(ws_ok_bb)
    if has_bounds:
        emit_vec_clamp(b, module, x_ptr, lb_ptr, ub_ptr, n_val, dtype, "init_cl")
    st0, f0 = emit_call_fg(
        b, fg_fn, flat_layout, block_offsets, sym_arg, extra_arg, n_ex,
        x_ptr, f_slot, g_ptr, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes,
    )
    b.store(z1, fev_a)
    b.store(f0, f_cur_a)
    init_err_bb, init_ok_bb = fn.append_basic_block("init_err"), fn.append_basic_block("init_ok")
    ok0 = b.and_(b.icmp_signed("==", st0, ok_st), emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok0, init_ok_bb, init_err_bb)

    b.position_at_end(init_err_bb)
    rc0 = b.select(b.icmp_signed("==", st0, bnd_st), ir.Constant(i32, 4), ir.Constant(i32, 3))
    b.store(rc0, ret_code_a)
    b.branch(finish_bb)

    b.position_at_end(init_ok_bb)
    gn0 = emit_proj_grad_norm(
        b, module, x_ptr, g_ptr, lb_ptr, ub_ptr, n_val, dtype, has_bounds, "gn0"
    )
    b.store(gn0, gnorm_a)
    loop_cond_bb, conv_bb, check_max_bb, maxed_bb, iter_body_bb = (
        fn.append_basic_block(s) for s in ("iter_cond", "conv", "check_max", "maxed", "iter_body")
    )
    b.branch(loop_cond_bb)
    b.position_at_end(loop_cond_bb)
    cur_it, cur_gn = b.load(iters_a), b.load(gnorm_a)
    b.cbranch(b.fcmp_ordered("<=", cur_gn, gtol), conv_bb, check_max_bb)
    b.position_at_end(check_max_bb)
    b.cbranch(b.icmp_signed("<", cur_it, b.sext(max_iter_arg, i64)), iter_body_bb, maxed_bb)

    b.position_at_end(iter_body_bb)
    emit_vec_copy(b, g_ptr, q_ptr, n_val, "cp_gq")
    mask_active(q_ptr, "actq", True)

    hcnt, hhead = b.load(hcnt_a), b.load(hhead_a)
    l1_pre = b.block
    l1_cond, l1_body, l1_done = (fn.append_basic_block(s) for s in ("tl1_c", "tl1_b", "tl1_d"))
    b.branch(l1_cond)
    b.position_at_end(l1_cond)
    k1 = b.phi(i64)
    k1.add_incoming(z0, l1_pre)
    b.cbranch(b.icmp_signed("<", k1, hcnt), l1_body, l1_done)
    b.position_at_end(l1_body)
    slot1 = b.srem(b.sub(b.add(hhead, c_mm1), k1), c_m)
    s_row1, y_row1 = b.gep(s_mat, [b.mul(slot1, n_val)]), b.gep(y_mat, [b.mul(slot1, n_val)])
    sq_v = emit_vec_dot(b, s_row1, q_ptr, n_val, dtype, "sq")
    a_v = b.fmul(b.load(b.gep(rho_ptr, [slot1])), sq_v)
    b.store(a_v, b.gep(alpha_ptr, [slot1]))
    emit_vec_axpy(b, q_ptr, b.fneg(a_v), y_row1, n_val, "qy")
    k1.add_incoming(b.add(k1, z1), b.block)
    b.branch(l1_cond)

    b.position_at_end(l1_done)
    gam_yes, gam_no, gam_m = (fn.append_basic_block(s) for s in ("gam_y", "gam_n", "gam_m"))
    b.cbranch(b.icmp_signed(">", hcnt, z0), gam_yes, gam_no)
    b.position_at_end(gam_yes)
    last_s = b.srem(b.add(hhead, c_mm1), c_m)
    sl_row, yl_row = b.gep(s_mat, [b.mul(last_s, n_val)]), b.gep(y_mat, [b.mul(last_s, n_val)])
    sy_l = emit_vec_dot(b, sl_row, yl_row, n_val, dtype, "syl")
    yy_l = emit_vec_dot(b, yl_row, yl_row, n_val, dtype, "yyl")
    good_g = b.and_(
        b.fcmp_ordered(">", yy_l, llvm_const(dtype, 1e-30)), b.fcmp_ordered(">", sy_l, zero_f)
    )
    gam_v = b.select(good_g, b.fdiv(sy_l, yy_l), one_f)
    gam_yes_end = b.block
    b.branch(gam_m)
    b.position_at_end(gam_no)
    b.branch(gam_m)
    b.position_at_end(gam_m)
    gamma = b.phi(ty)
    gamma.add_incoming(gam_v, gam_yes_end)
    gamma.add_incoming(one_f, gam_no)
    emit_vec_scale(b, d_ptr, q_ptr, gamma, n_val, "sc_gq")

    l2_pre = b.block
    k2_init = b.sub(hcnt, z1)
    l2_cond, l2_body, l2_done = (fn.append_basic_block(s) for s in ("tl2_c", "tl2_b", "tl2_d"))
    b.branch(l2_cond)
    b.position_at_end(l2_cond)
    k2 = b.phi(i64)
    k2.add_incoming(k2_init, l2_pre)
    b.cbranch(b.icmp_signed(">=", k2, z0), l2_body, l2_done)
    b.position_at_end(l2_body)
    slot2 = b.srem(b.sub(b.add(hhead, c_mm1), k2), c_m)
    s_row2, y_row2 = b.gep(s_mat, [b.mul(slot2, n_val)]), b.gep(y_mat, [b.mul(slot2, n_val)])
    beta = b.fmul(
        b.load(b.gep(rho_ptr, [slot2])), emit_vec_dot(b, y_row2, d_ptr, n_val, dtype, "yd")
    )
    emit_vec_axpy(b, d_ptr, b.fsub(b.load(b.gep(alpha_ptr, [slot2])), beta), s_row2, n_val, "ds")
    k2.add_incoming(b.sub(k2, z1), b.block)
    b.branch(l2_cond)

    b.position_at_end(l2_done)
    emit_vec_scale(b, d_ptr, d_ptr, llvm_const(dtype, -1.0), n_val, "neg_d")
    mask_active(d_ptr, "actd", False)

    dg_val = emit_vec_dot(b, d_ptr, g_ptr, n_val, dtype, "dg0")
    desc_ok_bb, desc_rst_bb = fn.append_basic_block("desc_ok"), fn.append_basic_block("desc_rst")
    b.store(dg_val, dg_a)
    b.cbranch(b.fcmp_ordered("<", dg_val, zero_f), desc_ok_bb, desc_rst_bb)

    b.position_at_end(desc_rst_bb)
    b.store(z0, hcnt_a)
    emit_vec_scale(b, d_ptr, g_ptr, llvm_const(dtype, -1.0), n_val, "sd_d")
    mask_active(d_ptr, "sdd", False)
    b.store(emit_vec_dot(b, d_ptr, g_ptr, n_val, dtype, "dg_sd"), dg_a)
    b.branch(desc_ok_bb)

    b.position_at_end(desc_ok_bb)
    f_cur, dg_cur = b.load(f_cur_a), b.load(dg_a)
    ls_accept_bb, ls_fail_bb, ls_err_bb = (
        fn.append_basic_block(s) for s in ("ls_accept", "ls_fail", "ls_err")
    )
    emit_strong_wolfe_or_armijo(
        b, module, fg_fn, flat_layout, block_offsets, sym_arg, extra_arg, n_ex, n_val, dtype,
        has_bounds, use_strong_wolfe, x_ptr, g_ptr, d_ptr, q_ptr, x_new_ptr, g_new_ptr,
        lb_ptr, ub_ptr, f_slot, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes,
        f_cur, dg_cur, hcnt_a, fev_a, f_new_a, ls_err_st_a,
        ls_accept_bb, ls_fail_bb, ls_err_bb, ls_allocas,
    )

    b.position_at_end(ls_err_bb)
    rcl = b.select(
        b.icmp_signed("==", b.load(ls_err_st_a), bnd_st), ir.Constant(i32, 4), ir.Constant(i32, 3)
    )
    b.store(rcl, ret_code_a)
    b.branch(finish_bb)

    b.position_at_end(ls_accept_bb)
    f_new = b.load(f_new_a)
    emit_vec_sub(b, q_ptr, x_new_ptr, x_ptr, n_val, "s_vec")
    emit_vec_sub(b, d_ptr, g_new_ptr, g_ptr, n_val, "y_vec")
    sy = emit_vec_dot(b, q_ptr, d_ptr, n_val, dtype, "sy")
    ss = emit_vec_dot(b, q_ptr, q_ptr, n_val, dtype, "ss")
    yy = emit_vec_dot(b, d_ptr, d_ptr, n_val, dtype, "yy")
    curv_thresh = b.fmul(llvm_const(dtype, 1e-12), b.call(sqrt_fn, [b.fmul(ss, yy)]))
    upd_h_bb, after_h_bb = fn.append_basic_block("upd_h"), fn.append_basic_block("after_h")
    b.cbranch(b.fcmp_ordered(">", sy, curv_thresh), upd_h_bb, after_h_bb)

    b.position_at_end(upd_h_bb)
    slot_w = b.load(hhead_a)
    emit_vec_copy(b, q_ptr, b.gep(s_mat, [b.mul(slot_w, n_val)]), n_val, "st_s")
    emit_vec_copy(b, d_ptr, b.gep(y_mat, [b.mul(slot_w, n_val)]), n_val, "st_y")
    b.store(b.fdiv(one_f, sy), b.gep(rho_ptr, [slot_w]))
    b.store(b.srem(b.add(slot_w, z1), c_m), hhead_a)
    nxt_hc = b.add(b.load(hcnt_a), z1)
    b.store(b.select(b.icmp_signed("<", nxt_hc, c_m), nxt_hc, c_m), hcnt_a)
    b.branch(after_h_bb)

    b.position_at_end(after_h_bb)
    emit_vec_copy(b, x_new_ptr, x_ptr, n_val, "cp_xn")
    emit_vec_copy(b, g_new_ptr, g_ptr, n_val, "cp_gn")
    b.store(f_new, f_cur_a)
    b.store(b.add(cur_it, z1), iters_a)
    gn_new = emit_proj_grad_norm(
        b, module, x_ptr, g_ptr, lb_ptr, ub_ptr, n_val, dtype, has_bounds, "gnn"
    )
    b.store(gn_new, gnorm_a)
    dx_n = b.call(sqrt_fn, [ss])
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
    b.cbranch(b.or_(stop_x, stop_f), conv_bb, loop_cond_bb)

    for bb_t, code_t in ((conv_bb, 0), (maxed_bb, 1), (ls_fail_bb, 2)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, code_t), ret_code_a)
        b.branch(finish_bb)
    b.position_at_end(finish_bb)
    for idx_s, val_s in enumerate((b.load(f_cur_a), b.load(gnorm_a))):
        b.store(b.fpext(val_s, f64) if f32 else val_s, b.gep(stats_ptr, [ir.Constant(i64, idx_s)]))
    b.store(b.sitofp(b.load(iters_a), f64), b.gep(stats_ptr, [ir.Constant(i64, 2)]))
    b.store(b.sitofp(b.load(fev_a), f64), b.gep(stats_ptr, [ir.Constant(i64, 3)]))
    b.ret(b.load(ret_code_a))
    return fn


def emit_lbfgs_module(
    fg_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    entry_name: str = "vectro_lbfgs_solve",
    history_size: int = 10,
    has_bounds: bool = False,
    use_strong_wolfe: bool = True,
) -> ir.Module:
    module = ir.Module(name=f"vectro_{entry_name}")
    fg_fn = emit_kernel_into_module(module, fg_ir, fn_name="__oracle_fg", internal=True)
    emit_lbfgs_fn(
        module, fg_fn, fg_ir, flat_layout,
        entry_name=entry_name, history_size=history_size,
        has_bounds=has_bounds, use_strong_wolfe=use_strong_wolfe, internal=False,
    )
    return module


__all__ = ["lbfgs_workspace_bytes", "emit_lbfgs_fn", "emit_lbfgs_module"]
