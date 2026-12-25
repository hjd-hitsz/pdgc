from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.pytree import FlatLayout
from ..abi import KernelStatus
from ._solver_common import (
    emit_call_fg,
    emit_is_finite,
    emit_proj_step,
    emit_vec_dot,
    emit_vec_sub,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_strong_wolfe_or_armijo(
    b: Any,
    module: ir.Module,
    fg_fn: ir.Function,
    flat_layout: FlatLayout,
    block_offsets: list[Any],
    sym_arg: Any,
    extra_arg: Any,
    n_extra: int,
    n_val: Any,
    dtype: np.dtype,
    has_bounds: bool,
    use_strong_wolfe: bool,
    x_ptr: Any,
    g_ptr: Any,
    d_ptr: Any,
    q_ptr: Any,
    x_new_ptr: Any,
    g_new_ptr: Any,
    lb_ptr: Any,
    ub_ptr: Any,
    f_slot: Any,
    in_ptrs: Any,
    out_ptrs: Any,
    oracle_ws: Any,
    oracle_ws_bytes: Any,
    f_cur: Any,
    dg_cur: Any,
    hcnt_a: Any,
    fev_a: Any,
    f_new_a: Any,
    ls_err_st_a: Any,
    ls_accept_bb: ir.Block,
    ls_fail_bb: ir.Block,
    ls_err_bb: ir.Block,
    entry_allocas: tuple[Any, Any, Any, Any, Any, Any, Any],
) -> None:
    stp_a, stp_prev_a, f_prev_a, dg_prev_a, lo_a, hi_a, f_lo_a = entry_allocas
    ty = dtype_to_llvm(dtype)
    i32 = ir.IntType(32)
    i64 = ir.IntType(64)
    fn = b.function
    zero_f, one_f, half_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    c1_f, c2_f = llvm_const(dtype, 1e-4), llvm_const(dtype, 0.9)
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])

    d_norm = b.call(sqrt_fn, [emit_vec_dot(b, d_ptr, d_ptr, n_val, dtype, "dn0")])
    inv_dn = b.select(b.fcmp_ordered(">", d_norm, one_f), b.fdiv(one_f, d_norm), one_f)
    stp_init = b.select(b.icmp_signed("==", b.load(hcnt_a), ir.Constant(i64, 0)), inv_dn, one_f)

    if use_strong_wolfe and not has_bounds:
        b.store(zero_f, stp_prev_a)
        b.store(f_cur, f_prev_a)
        b.store(dg_cur, dg_prev_a)
        b.store(stp_init, stp_a)
        sw_pre = b.block
        sw_cond = fn.append_basic_block("sw_c")
        sw_body = fn.append_basic_block("sw_b")
        zoom_start = fn.append_basic_block("zm_start")
        b.branch(sw_cond)

        b.position_at_end(sw_cond)
        ls_i = b.phi(i64)
        ls_i.add_incoming(ir.Constant(i64, 0), sw_pre)
        b.cbranch(b.icmp_signed("<", ls_i, ir.Constant(i64, 30)), sw_body, ls_fail_bb)

        b.position_at_end(sw_body)
        stp = b.load(stp_a)
        emit_proj_step(
            b, module, x_new_ptr, x_ptr, stp, d_ptr, lb_ptr, ub_ptr, n_val, dtype, False, "swx"
        )
        st_w, f_w = emit_call_fg(
            b,
            fg_fn,
            flat_layout,
            block_offsets,
            sym_arg,
            extra_arg,
            n_extra,
            x_new_ptr,
            f_slot,
            g_new_ptr,
            in_ptrs,
            out_ptrs,
            oracle_ws,
            oracle_ws_bytes,
        )
        b.store(b.add(b.load(fev_a), ir.Constant(i64, 1)), fev_a)
        b.store(st_w, ls_err_st_a)
        sw_ok_st = fn.append_basic_block("sw_st_ok")
        b.cbranch(b.icmp_signed("==", st_w, ok_st), sw_ok_st, ls_err_bb)

        b.position_at_end(sw_ok_st)
        sw_fin = fn.append_basic_block("sw_fin")
        sw_nf = fn.append_basic_block("sw_nf")
        b.cbranch(emit_is_finite(b, module, f_w, dtype), sw_fin, sw_nf)

        b.position_at_end(sw_nf)
        b.store(b.fmul(half_f, b.fadd(b.load(stp_prev_a), stp)), stp_a)
        ls_i.add_incoming(b.add(ls_i, ir.Constant(i64, 1)), sw_nf)
        b.branch(sw_cond)

        b.position_at_end(sw_fin)
        b.store(f_w, f_new_a)
        armijo_bad = b.fcmp_ordered(">", f_w, b.fadd(f_cur, b.fmul(c1_f, b.fmul(stp, dg_cur))))
        worse_prev = b.and_(
            b.icmp_signed(">", ls_i, ir.Constant(i64, 0)),
            b.fcmp_ordered(">=", f_w, b.load(f_prev_a)),
        )
        sw_zm1 = fn.append_basic_block("sw_zm1")
        sw_curv = fn.append_basic_block("sw_curv")
        b.cbranch(b.or_(armijo_bad, worse_prev), sw_zm1, sw_curv)

        b.position_at_end(sw_zm1)
        b.store(b.load(stp_prev_a), lo_a)
        b.store(stp, hi_a)
        b.store(b.load(f_prev_a), f_lo_a)
        b.branch(zoom_start)

        b.position_at_end(sw_curv)
        dg_w = emit_vec_dot(b, g_new_ptr, d_ptr, n_val, dtype, "dgw")
        curv_ok = b.fcmp_ordered("<=", b.call(fabs_fn, [dg_w]), b.fmul(b.fneg(c2_f), dg_cur))
        sw_pos = fn.append_basic_block("sw_pos")
        b.cbranch(curv_ok, ls_accept_bb, sw_pos)

        b.position_at_end(sw_pos)
        sw_zm2 = fn.append_basic_block("sw_zm2")
        sw_exp = fn.append_basic_block("sw_exp")
        b.cbranch(b.fcmp_ordered(">=", dg_w, zero_f), sw_zm2, sw_exp)

        b.position_at_end(sw_zm2)
        b.store(stp, lo_a)
        b.store(b.load(stp_prev_a), hi_a)
        b.store(f_w, f_lo_a)
        b.branch(zoom_start)

        b.position_at_end(sw_exp)
        b.store(stp, stp_prev_a)
        b.store(f_w, f_prev_a)
        b.store(dg_w, dg_prev_a)
        nxt_stp = b.fmul(stp, llvm_const(dtype, 2.0))
        cap = llvm_const(dtype, 1e6)
        b.store(b.select(b.fcmp_ordered("<", nxt_stp, cap), nxt_stp, cap), stp_a)
        ls_i.add_incoming(b.add(ls_i, ir.Constant(i64, 1)), sw_exp)
        b.branch(sw_cond)

        b.position_at_end(zoom_start)
        zm_cond = fn.append_basic_block("zm_c")
        zm_body = fn.append_basic_block("zm_b")
        zm_end = fn.append_basic_block("zm_e")
        b.branch(zm_cond)

        b.position_at_end(zm_cond)
        zi = b.phi(i64)
        zi.add_incoming(ir.Constant(i64, 0), zoom_start)
        b.cbranch(b.icmp_signed("<", zi, ir.Constant(i64, 40)), zm_body, zm_end)

        b.position_at_end(zm_body)
        lo_v, hi_v = b.load(lo_a), b.load(hi_a)
        mid = b.fmul(half_f, b.fadd(lo_v, hi_v))
        emit_proj_step(
            b, module, x_new_ptr, x_ptr, mid, d_ptr, lb_ptr, ub_ptr, n_val, dtype, False, "zmx"
        )
        st_z, f_z = emit_call_fg(
            b,
            fg_fn,
            flat_layout,
            block_offsets,
            sym_arg,
            extra_arg,
            n_extra,
            x_new_ptr,
            f_slot,
            g_new_ptr,
            in_ptrs,
            out_ptrs,
            oracle_ws,
            oracle_ws_bytes,
        )
        b.store(b.add(b.load(fev_a), ir.Constant(i64, 1)), fev_a)
        b.store(st_z, ls_err_st_a)
        zm_st_ok = fn.append_basic_block("zm_st_ok")
        b.cbranch(b.icmp_signed("==", st_z, ok_st), zm_st_ok, ls_err_bb)

        b.position_at_end(zm_st_ok)
        b.store(f_z, f_new_a)
        z_bad = b.or_(
            b.not_(emit_is_finite(b, module, f_z, dtype)),
            b.or_(
                b.fcmp_ordered(">", f_z, b.fadd(f_cur, b.fmul(c1_f, b.fmul(mid, dg_cur)))),
                b.fcmp_ordered(">=", f_z, b.load(f_lo_a)),
            ),
        )
        zm_hi = fn.append_basic_block("zm_hi")
        zm_lo = fn.append_basic_block("zm_lo")
        b.cbranch(z_bad, zm_hi, zm_lo)

        b.position_at_end(zm_hi)
        b.store(mid, hi_a)
        zi.add_incoming(b.add(zi, ir.Constant(i64, 1)), zm_hi)
        b.branch(zm_cond)

        b.position_at_end(zm_lo)
        dg_z = emit_vec_dot(b, g_new_ptr, d_ptr, n_val, dtype, "dgz")
        z_curv = b.fcmp_ordered("<=", b.call(fabs_fn, [dg_z]), b.fmul(b.fneg(c2_f), dg_cur))
        zm_upd = fn.append_basic_block("zm_upd")
        b.cbranch(z_curv, ls_accept_bb, zm_upd)

        b.position_at_end(zm_upd)
        flip = b.fcmp_ordered(">=", b.fmul(dg_z, b.fsub(hi_v, lo_v)), zero_f)
        b.store(b.select(flip, lo_v, hi_v), hi_a)
        b.store(mid, lo_a)
        b.store(f_z, f_lo_a)
        zi.add_incoming(b.add(zi, ir.Constant(i64, 1)), zm_upd)
        b.branch(zm_cond)

        b.position_at_end(zm_end)
        lo_fin = b.load(lo_a)
        zm_fb_ok = fn.append_basic_block("zm_fb_ok")
        b.cbranch(b.fcmp_ordered(">", lo_fin, zero_f), zm_fb_ok, ls_fail_bb)
        b.position_at_end(zm_fb_ok)
        emit_proj_step(
            b, module, x_new_ptr, x_ptr, lo_fin, d_ptr, lb_ptr, ub_ptr, n_val, dtype, False, "zmf"
        )
        st_f, f_f = emit_call_fg(
            b,
            fg_fn,
            flat_layout,
            block_offsets,
            sym_arg,
            extra_arg,
            n_extra,
            x_new_ptr,
            f_slot,
            g_new_ptr,
            in_ptrs,
            out_ptrs,
            oracle_ws,
            oracle_ws_bytes,
        )
        b.store(b.add(b.load(fev_a), ir.Constant(i64, 1)), fev_a)
        b.store(f_f, f_new_a)
        b.store(st_f, ls_err_st_a)
        b.cbranch(b.icmp_signed("==", st_f, ok_st), ls_accept_bb, ls_err_bb)
        return

    b.store(stp_init, stp_a)
    ar_pre = b.block
    ar_cond = fn.append_basic_block("ar_c")
    ar_body = fn.append_basic_block("ar_b")
    b.branch(ar_cond)

    b.position_at_end(ar_cond)
    ai_ls = b.phi(i64)
    ai_ls.add_incoming(ir.Constant(i64, 0), ar_pre)
    b.cbranch(b.icmp_signed("<", ai_ls, ir.Constant(i64, 40)), ar_body, ls_fail_bb)

    b.position_at_end(ar_body)
    stp = b.load(stp_a)
    emit_proj_step(
        b, module, x_new_ptr, x_ptr, stp, d_ptr, lb_ptr, ub_ptr, n_val, dtype, has_bounds, "arx"
    )
    st_a, f_a = emit_call_fg(
        b,
        fg_fn,
        flat_layout,
        block_offsets,
        sym_arg,
        extra_arg,
        n_extra,
        x_new_ptr,
        f_slot,
        g_new_ptr,
        in_ptrs,
        out_ptrs,
        oracle_ws,
        oracle_ws_bytes,
    )
    b.store(b.add(b.load(fev_a), ir.Constant(i64, 1)), fev_a)
    b.store(st_a, ls_err_st_a)
    ar_st_ok = fn.append_basic_block("ar_st_ok")
    b.cbranch(b.icmp_signed("==", st_a, ok_st), ar_st_ok, ls_err_bb)

    b.position_at_end(ar_st_ok)
    b.store(f_a, f_new_a)
    emit_vec_sub(b, q_ptr, x_new_ptr, x_ptr, n_val, "ars")
    step_dg = emit_vec_dot(b, q_ptr, g_ptr, n_val, dtype, "ardg")
    ar_ok = b.and_(
        emit_is_finite(b, module, f_a, dtype),
        b.fcmp_ordered("<=", f_a, b.fadd(f_cur, b.fmul(c1_f, step_dg))),
    )
    ar_shrink = fn.append_basic_block("ar_sh")
    b.cbranch(ar_ok, ls_accept_bb, ar_shrink)

    b.position_at_end(ar_shrink)
    b.store(b.fmul(stp, half_f), stp_a)
    ai_ls.add_incoming(b.add(ai_ls, ir.Constant(i64, 1)), ar_shrink)
    b.branch(ar_cond)


__all__ = ["emit_strong_wolfe_or_armijo"]
