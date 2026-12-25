from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop, emit_reduction_loop
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_cholesky_inline(
    builder: Any,
    module: ir.Module,
    a_ptr: Any,
    l_ptr: Any,
    n: int,
    dtype: np.dtype,
    err_bb: ir.Block,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    ty = dtype_to_llvm(dtype)
    zero = llvm_const(dtype, 0.0)
    c_n = ir.Constant(i64, n)
    fn = builder.function
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])

    with emit_counted_loop(builder, 0, n, 1, f"{tag}_i") as iv:
        i_row = builder.mul(iv, c_n)
        with emit_counted_loop(builder, 0, iv, 1, f"{tag}_j") as jv:
            j_row = builder.mul(jv, c_n)

            def _off_step(kv: Any, s_acc: Any) -> Any:
                lik = builder.load(builder.gep(l_ptr, [builder.add(i_row, kv)]))
                ljk = builder.load(builder.gep(l_ptr, [builder.add(j_row, kv)]))
                return builder.fadd(s_acc, builder.fmul(lik, ljk))

            s_val = emit_reduction_loop(builder, 0, jv, 1, zero, f"{tag}_k", _off_step)
            aij = builder.load(builder.gep(a_ptr, [builder.add(i_row, jv)]))
            ljj = builder.load(builder.gep(l_ptr, [builder.add(j_row, jv)]))
            builder.store(
                builder.fdiv(builder.fsub(aij, s_val), ljj),
                builder.gep(l_ptr, [builder.add(i_row, jv)]),
            )

        def _diag_step(dkv: Any, ds: Any) -> Any:
            lik2 = builder.load(builder.gep(l_ptr, [builder.add(i_row, dkv)]))
            return builder.fadd(ds, builder.fmul(lik2, lik2))

        ds_val = emit_reduction_loop(builder, 0, iv, 1, zero, f"{tag}_dk", _diag_step)
        diag_idx = builder.add(i_row, iv)
        diag = builder.fsub(builder.load(builder.gep(a_ptr, [diag_idx])), ds_val)
        ok_bb = fn.append_basic_block(f"{tag}_spd_ok")
        builder.cbranch(builder.fcmp_ordered(">", diag, zero), ok_bb, err_bb)
        builder.position_at_end(ok_bb)
        builder.store(builder.call(sqrt_fn, [diag]), builder.gep(l_ptr, [diag_idx]))

        u_start = builder.add(iv, ir.Constant(i64, 1))
        with emit_counted_loop(builder, u_start, n, 1, f"{tag}_uz") as uv:
            builder.store(zero, builder.gep(l_ptr, [builder.add(i_row, uv)]))


def emit_trsm_inline(
    builder: Any,
    tri_ptr: Any,
    rhs_ptr: Any,
    out_ptr: Any,
    n: int,
    k_cols: int,
    dtype: np.dtype,
    lower: bool,
    trans: bool,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    zero = llvm_const(dtype, 0.0)
    c_n = ir.Constant(i64, n)
    c_k = ir.Constant(i64, k_cols)
    z0 = ir.Constant(i64, 0)
    forward = (lower and not trans) or (not lower and trans)

    with emit_counted_loop(builder, 0, k_cols, 1, f"{tag}_c") as col:
        i_start, i_stop, i_step = (0, n, 1) if forward else (n - 1, -1, -1)
        with emit_counted_loop(builder, i_start, i_stop, i_step, f"{tag}_i") as iv:
            j_start = z0 if forward else builder.add(iv, ir.Constant(i64, 1))
            j_stop = iv if forward else c_n

            def _tr_step(jv: Any, s_acc: Any) -> Any:
                t_idx = (
                    builder.add(builder.mul(jv, c_n), iv)
                    if trans
                    else builder.add(builder.mul(iv, c_n), jv)
                )
                t_val = builder.load(builder.gep(tri_ptr, [t_idx]))
                x_val = builder.load(builder.gep(out_ptr, [builder.add(builder.mul(jv, c_k), col)]))
                return builder.fadd(s_acc, builder.fmul(t_val, x_val))

            s_val = emit_reduction_loop(builder, j_start, j_stop, 1, zero, f"{tag}_j", _tr_step)
            out_idx = builder.add(builder.mul(iv, c_k), col)
            b_val = builder.load(builder.gep(rhs_ptr, [out_idx]))
            diag = builder.load(builder.gep(tri_ptr, [builder.add(builder.mul(iv, c_n), iv)]))
            sol = builder.fdiv(builder.fsub(b_val, s_val), diag)
            builder.store(sol, builder.gep(out_ptr, [out_idx]))


def emit_lu_solve_inline(
    builder: Any,
    module: ir.Module,
    a_work: Any,
    a_src: Any,
    rhs_src: Any,
    out_ptr: Any,
    n: int,
    k_cols: int,
    dtype: np.dtype,
    err_bb: ir.Block,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    ty = dtype_to_llvm(dtype)
    zero = llvm_const(dtype, 0.0)
    c_n = ir.Constant(i64, n)
    c_k = ir.Constant(i64, k_cols)
    fn = builder.function
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])

    with emit_counted_loop(builder, 0, n * n, 1, f"{tag}_cpa") as cp_a:
        builder.store(builder.load(builder.gep(a_src, [cp_a])), builder.gep(a_work, [cp_a]))
    with emit_counted_loop(builder, 0, n * k_cols, 1, f"{tag}_cpb") as cp_b:
        builder.store(builder.load(builder.gep(rhs_src, [cp_b])), builder.gep(out_ptr, [cp_b]))

    with emit_counted_loop(builder, 0, n, 1, f"{tag}_k") as kv:
        k_row = builder.mul(kv, c_n)
        k_out = builder.mul(kv, c_k)
        diag_val = builder.load(builder.gep(a_work, [builder.add(k_row, kv)]))
        p_init = builder.call(fabs_fn, [diag_val])
        rv_init = builder.add(kv, ir.Constant(i64, 1))
        p_pre = builder.block
        p_cond = fn.append_basic_block(f"{tag}_p_cond")
        p_body = fn.append_basic_block(f"{tag}_p_body")
        p_done = fn.append_basic_block(f"{tag}_p_done")
        builder.branch(p_cond)
        builder.position_at_end(p_cond)
        rv = builder.phi(i64)
        rv.add_incoming(rv_init, p_pre)
        piv_phi = builder.phi(i64)
        piv_phi.add_incoming(kv, p_pre)
        max_phi = builder.phi(ty)
        max_phi.add_incoming(p_init, p_pre)
        builder.cbranch(builder.icmp_signed("<", rv, c_n), p_body, p_done)
        builder.position_at_end(p_body)
        cand = builder.call(
            fabs_fn, [builder.load(builder.gep(a_work, [builder.add(builder.mul(rv, c_n), kv)]))]
        )
        better = builder.fcmp_ordered(">", cand, max_phi)
        rv.add_incoming(builder.add(rv, ir.Constant(i64, 1)), p_body)
        piv_phi.add_incoming(builder.select(better, rv, piv_phi), p_body)
        max_phi.add_incoming(builder.select(better, cand, max_phi), p_body)
        builder.branch(p_cond)
        builder.position_at_end(p_done)

        nz_bb = fn.append_basic_block(f"{tag}_piv_nz")
        builder.cbranch(builder.fcmp_ordered(">", max_phi, zero), nz_bb, err_bb)
        builder.position_at_end(nz_bb)

        swap_bb = fn.append_basic_block(f"{tag}_swap")
        after_swap = fn.append_basic_block(f"{tag}_after_swap")
        builder.cbranch(builder.icmp_signed("!=", piv_phi, kv), swap_bb, after_swap)
        builder.position_at_end(swap_bb)
        piv_row = builder.mul(piv_phi, c_n)
        with emit_counted_loop(builder, kv, n, 1, f"{tag}_sa") as sc:
            p1 = builder.gep(a_work, [builder.add(k_row, sc)])
            p2 = builder.gep(a_work, [builder.add(piv_row, sc)])
            v1, v2 = builder.load(p1), builder.load(p2)
            builder.store(v2, p1)
            builder.store(v1, p2)
        piv_out = builder.mul(piv_phi, c_k)
        with emit_counted_loop(builder, 0, k_cols, 1, f"{tag}_sb") as sb:
            q1 = builder.gep(out_ptr, [builder.add(k_out, sb)])
            q2 = builder.gep(out_ptr, [builder.add(piv_out, sb)])
            w1, w2 = builder.load(q1), builder.load(q2)
            builder.store(w2, q1)
            builder.store(w1, q2)
        builder.branch(after_swap)

        builder.position_at_end(after_swap)
        piv_elem = builder.load(builder.gep(a_work, [builder.add(k_row, kv)]))
        kp1 = builder.add(kv, ir.Constant(i64, 1))
        with emit_counted_loop(builder, kp1, n, 1, f"{tag}_elim_i") as iv:
            i_row = builder.mul(iv, c_n)
            i_out = builder.mul(iv, c_k)
            aik = builder.load(builder.gep(a_work, [builder.add(i_row, kv)]))
            fac = builder.fdiv(aik, piv_elem)
            with emit_counted_loop(builder, kp1, n, 1, f"{tag}_elim_j") as jv:
                aij_p = builder.gep(a_work, [builder.add(i_row, jv)])
                akj = builder.load(builder.gep(a_work, [builder.add(k_row, jv)]))
                builder.store(builder.fsub(builder.load(aij_p), builder.fmul(fac, akj)), aij_p)
            with emit_counted_loop(builder, 0, k_cols, 1, f"{tag}_elim_c") as cv:
                xic_p = builder.gep(out_ptr, [builder.add(i_out, cv)])
                xkc = builder.load(builder.gep(out_ptr, [builder.add(k_out, cv)]))
                builder.store(builder.fsub(builder.load(xic_p), builder.fmul(fac, xkc)), xic_p)

    emit_trsm_inline(builder, a_work, out_ptr, out_ptr, n, k_cols, dtype, False, False, f"{tag}_bs")


__all__ = [
    "emit_cholesky_inline",
    "emit_trsm_inline",
    "emit_lu_solve_inline",
]
