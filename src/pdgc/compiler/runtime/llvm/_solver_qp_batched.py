from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from .scalar_emit import dtype_to_llvm


def emit_batched_qp_entries(
    module: ir.Module,
    core_fn: ir.Function,
    n: int,
    m: int,
    dtype: np.dtype,
    entry_name: str,
    range_entry_name: str,
    min_ws_bytes: int,
) -> tuple[ir.Function, ir.Function]:
    ty, f64 = dtype_to_llvm(dtype), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, i32p, f64p = ty.as_pointer(), i8.as_pointer(), i32.as_pointer(), f64.as_pointer()
    common_tys = [
        tp, tp, tp, tp, tp, tp, tp, tp, tp, tp,
        i8p, i64, i32, i32, f64, f64, f64, f64, f64, i32,
        i32p, f64p,
    ]
    rfn = ir.Function(module, ir.FunctionType(i32, [*common_tys, i64, i64]), name=range_entry_name)
    (
        p_ptr, q_ptr, a_ptr, l_ptr, u_ptr, lx_ptr, ux_ptr, x_ptr, y_ptr, z_ptr,
        ws_ptr, ws_bytes, max_out, max_in, eps_abs, eps_rel,
        sigma_init, rho_init, delta_init, ruiz_iters,
        rc_out, stats_out, b_start, b_end,
    ) = rfn.args

    b: Any = ir.IRBuilder(rfn.append_basic_block("entry"))
    z0, z32 = ir.Constant(i64, 0), ir.Constant(i32, 0)
    c_n, c_m = ir.Constant(i64, int(n)), ir.Constant(i64, int(m))
    c_nn, c_mn = ir.Constant(i64, int(n) * int(n)), ir.Constant(i64, int(m) * int(n))
    c_6 = ir.Constant(i64, 6)
    null_i8 = ir.Constant(i8p, None)
    null_tp = ir.Constant(tp, None)

    done_empty = rfn.append_basic_block("bqp_empty")
    chk_ws = rfn.append_basic_block("bqp_ws")
    ws_err = rfn.append_basic_block("bqp_wserr")
    run_bb = rfn.append_basic_block("bqp_run")
    b.cbranch(b.icmp_signed("<=", b_end, b_start), done_empty, chk_ws)
    b.position_at_end(done_empty)
    b.ret(z32)

    b.position_at_end(chk_ws)
    b.cbranch(b.icmp_signed("<", ws_bytes, ir.Constant(i64, int(min_ws_bytes))), ws_err, run_bb)
    b.position_at_end(ws_err)
    b.ret(ir.Constant(i32, 4))

    b.position_at_end(run_bb)
    agg_rc = b.alloca(i32)
    b.store(z32, agg_rc)
    with emit_counted_loop(b, b_start, b_end, 1, "bqp_b") as bi:
        p_b = b.gep(p_ptr, [b.mul(bi, c_nn)])
        q_b = b.gep(q_ptr, [b.mul(bi, c_n)])
        a_b = b.gep(a_ptr, [b.mul(bi, c_mn)])
        l_b = b.gep(l_ptr, [b.mul(bi, c_m)])
        u_b = b.gep(u_ptr, [b.mul(bi, c_m)])
        lx_b = b.gep(lx_ptr, [b.mul(bi, c_n)])
        ux_b = b.gep(ux_ptr, [b.mul(bi, c_n)])
        x_b = b.gep(x_ptr, [b.mul(bi, c_n)])
        y_b = b.gep(y_ptr, [b.mul(bi, c_m)])
        z_b = b.gep(z_ptr, [b.mul(bi, c_n)])
        st_b = b.gep(stats_out, [b.mul(bi, c_6)])
        rc_b = b.call(
            core_fn,
            [
                c_n, c_m, p_b, q_b, a_b, l_b, u_b, lx_b, ux_b, x_b, y_b, z_b,
                ws_ptr, ws_bytes, max_out, max_in, eps_abs, eps_rel,
                sigma_init, rho_init, delta_init, ruiz_iters,
                null_i8, null_i8, null_tp, null_tp, st_b,
            ],
        )
        b.store(rc_b, b.gep(rc_out, [bi]))
        cur_agg = b.load(agg_rc)
        upd = b.and_(b.icmp_signed("==", cur_agg, z32), b.icmp_signed("!=", rc_b, z32))
        b.store(b.select(upd, rc_b, cur_agg), agg_rc)
    b.ret(b.load(agg_rc))

    ffn = ir.Function(module, ir.FunctionType(i32, [*common_tys, i64]), name=entry_name)
    fb: Any = ir.IRBuilder(ffn.append_basic_block("entry"))
    fb.ret(fb.call(rfn, [*ffn.args[:-1], z0, ffn.args[-1]]))
    return ffn, rfn


__all__ = ["emit_batched_qp_entries"]
