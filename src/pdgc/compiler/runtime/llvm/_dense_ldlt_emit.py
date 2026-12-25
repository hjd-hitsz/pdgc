from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._solver_common import emit_is_finite
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_dense_signed_ldlt_factor(
    builder: Any,
    module: ir.Module,
    a_ptr: Any,
    dinv_ptr: Any,
    d: int,
    dtype: np.dtype,
    sign_i8: Any,
    reg_eps: Any,
    reg_delta: Any,
    fail_bb: ir.Block,
    tag: str,
) -> None:
    i8, i64 = ir.IntType(8), ir.IntType(64)
    ty = dtype_to_llvm(dtype)
    zero_f = llvm_const(dtype, 0.0)
    one_f = llvm_const(dtype, 1.0)
    neg_one_f = llvm_const(dtype, -1.0)
    eps_floor = llvm_const(dtype, 1e-20 if dtype == np.dtype(np.float32) else 1e-30)
    c_d = ir.Constant(i64, d)
    z1 = ir.Constant(i64, 1)
    fn = builder.function
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    is_neg = builder.icmp_signed("<", sign_i8, ir.Constant(i8, 0))
    sgn_f = builder.select(is_neg, neg_one_f, one_f)
    thresh = builder.call(max_fn, [reg_eps, eps_floor])
    has_reg = builder.fcmp_ordered(">", reg_delta, zero_f)

    with emit_counted_loop(builder, 0, d, 1, f"{tag}_j") as jv:
        j_row = builder.mul(jv, c_d)

        def _dsum(mv: Any, acc: Any) -> Any:
            ljm = builder.load(builder.gep(a_ptr, [builder.add(j_row, mv)]))
            dm = builder.load(builder.gep(a_ptr, [builder.add(builder.mul(mv, c_d), mv)]))
            return builder.fadd(acc, builder.fmul(builder.fmul(ljm, ljm), dm))

        d_sub = emit_reduction_loop(builder, 0, jv, 1, zero_f, f"{tag}_dm", _dsum)
        diag_idx = builder.add(j_row, jv)
        dj_raw = builder.fsub(builder.load(builder.gep(a_ptr, [diag_idx])), d_sub)

        fin_bb = fn.append_basic_block(f"{tag}_dfin")
        reg_bb = fn.append_basic_block(f"{tag}_dreg")
        keep_bb = fn.append_basic_block(f"{tag}_dkeep")
        piv_bb = fn.append_basic_block(f"{tag}_dpiv")
        inv_bb = fn.append_basic_block(f"{tag}_dinv")

        builder.cbranch(emit_is_finite(builder, module, dj_raw, dtype), fin_bb, fail_bb)
        builder.position_at_end(fin_bb)
        signed_piv = builder.fmul(sgn_f, dj_raw)
        bad_piv = builder.fcmp_ordered("<=", signed_piv, thresh)
        builder.cbranch(bad_piv, reg_bb, keep_bb)

        builder.position_at_end(reg_bb)
        dj_reg = builder.fmul(sgn_f, reg_delta)
        reg_end = builder.block
        builder.cbranch(has_reg, piv_bb, fail_bb)

        builder.position_at_end(keep_bb)
        builder.branch(piv_bb)

        builder.position_at_end(piv_bb)
        dj_phi = builder.phi(ty)
        dj_phi.add_incoming(dj_raw, keep_bb)
        dj_phi.add_incoming(dj_reg, reg_end)
        inv_dj = builder.fdiv(one_f, dj_phi)
        builder.cbranch(emit_is_finite(builder, module, inv_dj, dtype), inv_bb, fail_bb)

        builder.position_at_end(inv_bb)
        builder.store(dj_phi, builder.gep(a_ptr, [diag_idx]))
        builder.store(inv_dj, builder.gep(dinv_ptr, [jv]))

        jp1 = builder.add(jv, z1)
        with emit_counted_loop(builder, jp1, d, 1, f"{tag}_i") as iv:
            i_row = builder.mul(iv, c_d)

            def _osum(mv: Any, acc: Any) -> Any:
                lim = builder.load(builder.gep(a_ptr, [builder.add(i_row, mv)]))
                ljm = builder.load(builder.gep(a_ptr, [builder.add(j_row, mv)]))
                dm = builder.load(builder.gep(a_ptr, [builder.add(builder.mul(mv, c_d), mv)]))
                return builder.fadd(acc, builder.fmul(builder.fmul(lim, ljm), dm))

            o_sub = emit_reduction_loop(builder, 0, jv, 1, zero_f, f"{tag}_om", _osum)
            ij_idx = builder.add(i_row, jv)
            aij = builder.load(builder.gep(a_ptr, [ij_idx]))
            lij = builder.fmul(builder.fsub(aij, o_sub), inv_dj)
            builder.store(lij, builder.gep(a_ptr, [ij_idx]))


def emit_dense_signed_ldlt_solve_vec(
    builder: Any,
    ld_ptr: Any,
    dinv_ptr: Any,
    x_ptr: Any,
    d: int,
    dtype: np.dtype,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    zero_f = llvm_const(dtype, 0.0)
    c_d = ir.Constant(i64, d)
    z1 = ir.Constant(i64, 1)

    with emit_counted_loop(builder, 1, d, 1, f"{tag}_fi") as iv:
        i_row = builder.mul(iv, c_d)

        def _fsum(mv: Any, acc: Any) -> Any:
            lim = builder.load(builder.gep(ld_ptr, [builder.add(i_row, mv)]))
            xm = builder.load(builder.gep(x_ptr, [mv]))
            return builder.fadd(acc, builder.fmul(lim, xm))

        s_val = emit_reduction_loop(builder, 0, iv, 1, zero_f, f"{tag}_fm", _fsum)
        xp = builder.gep(x_ptr, [iv])
        builder.store(builder.fsub(builder.load(xp), s_val), xp)

    with emit_counted_loop(builder, 0, d, 1, f"{tag}_di") as iv:
        xp = builder.gep(x_ptr, [iv])
        builder.store(
            builder.fmul(builder.load(xp), builder.load(builder.gep(dinv_ptr, [iv]))), xp
        )

    with emit_counted_loop(builder, d - 2, -1, -1, f"{tag}_bi") as iv:
        ip1 = builder.add(iv, z1)

        def _bsum(mv: Any, acc: Any) -> Any:
            lmi = builder.load(builder.gep(ld_ptr, [builder.add(builder.mul(mv, c_d), iv)]))
            xm = builder.load(builder.gep(x_ptr, [mv]))
            return builder.fadd(acc, builder.fmul(lmi, xm))

        s_val = emit_reduction_loop(builder, ip1, d, 1, zero_f, f"{tag}_bm", _bsum)
        xp = builder.gep(x_ptr, [iv])
        builder.store(builder.fsub(builder.load(xp), s_val), xp)


__all__ = [
    "emit_dense_signed_ldlt_factor",
    "emit_dense_signed_ldlt_solve_vec",
]
