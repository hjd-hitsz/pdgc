from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from ._blas_symbols import declare_getrf, declare_getrs, declare_potrf, declare_trsm
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._simd_emit import (
    declare_vec_fmuladd,
    declare_vec_reduce_fadd,
    detect_simd_width,
    emit_splat,
    emit_vec_load,
    emit_vec_store,
    is_nvptx_module,
    vec_const,
)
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
    w = detect_simd_width(dtype, module=module)
    use_vec = w > 1 and n >= w
    fma_fn = declare_vec_fmuladd(module, dtype, w) if use_vec else None
    red_fn = declare_vec_reduce_fadd(module, dtype, w) if use_vec else None
    vzero = vec_const(dtype, w, 0.0) if use_vec else None
    mask_w = ir.Constant(i64, -w)

    with emit_counted_loop(builder, 0, n, 1, f"{tag}_i") as iv:
        i_row = builder.mul(iv, c_n)
        with emit_counted_loop(builder, 0, iv, 1, f"{tag}_j") as jv:
            j_row = builder.mul(jv, c_n)
            if use_vec and fma_fn is not None and red_fn is not None and vzero is not None:
                j_vec = builder.and_(jv, mask_w)

                def _off_vstep(kv: Any, vacc: Any) -> Any:
                    li = emit_vec_load(builder, l_ptr, builder.add(i_row, kv), dtype, w)
                    lj = emit_vec_load(builder, l_ptr, builder.add(j_row, kv), dtype, w)
                    return builder.call(fma_fn, [li, lj, vacc])

                vacc_out = emit_reduction_loop(
                    builder, 0, j_vec, w, vzero, f"{tag}_kv", _off_vstep
                )
                s_init = builder.call(red_fn, [zero, vacc_out])
                k_tail_start: Any = j_vec
            else:
                s_init = zero
                k_tail_start = 0

            def _off_step(kv: Any, s_acc: Any) -> Any:
                lik = builder.load(builder.gep(l_ptr, [builder.add(i_row, kv)]))
                ljk = builder.load(builder.gep(l_ptr, [builder.add(j_row, kv)]))
                return builder.fadd(s_acc, builder.fmul(lik, ljk))

            s_val = emit_reduction_loop(builder, k_tail_start, jv, 1, s_init, f"{tag}_k", _off_step)
            aij = builder.load(builder.gep(a_ptr, [builder.add(i_row, jv)]))
            ljj = builder.load(builder.gep(l_ptr, [builder.add(j_row, jv)]))
            builder.store(
                builder.fdiv(builder.fsub(aij, s_val), ljj),
                builder.gep(l_ptr, [builder.add(i_row, jv)]),
            )

        if use_vec and fma_fn is not None and red_fn is not None and vzero is not None:
            i_vec = builder.and_(iv, mask_w)

            def _diag_vstep(dkv: Any, vacc: Any) -> Any:
                li = emit_vec_load(builder, l_ptr, builder.add(i_row, dkv), dtype, w)
                return builder.call(fma_fn, [li, li, vacc])

            dv_out = emit_reduction_loop(builder, 0, i_vec, w, vzero, f"{tag}_dkv", _diag_vstep)
            ds_init = builder.call(red_fn, [zero, dv_out])
            dk_start: Any = i_vec
        else:
            ds_init = zero
            dk_start = 0

        def _diag_step(dkv: Any, ds: Any) -> Any:
            lik2 = builder.load(builder.gep(l_ptr, [builder.add(i_row, dkv)]))
            return builder.fadd(ds, builder.fmul(lik2, lik2))

        ds_val = emit_reduction_loop(builder, dk_start, iv, 1, ds_init, f"{tag}_dk", _diag_step)
        diag_idx = builder.add(i_row, iv)
        diag = builder.fsub(builder.load(builder.gep(a_ptr, [diag_idx])), ds_val)
        ok_bb = fn.append_basic_block(f"{tag}_spd_ok")
        builder.cbranch(builder.fcmp_ordered(">", diag, zero), ok_bb, err_bb)
        builder.position_at_end(ok_bb)
        builder.store(builder.call(sqrt_fn, [diag]), builder.gep(l_ptr, [diag_idx]))

        u_start = builder.add(iv, ir.Constant(i64, 1))
        with emit_counted_loop(builder, u_start, n, 1, f"{tag}_uz") as uv:
            builder.store(zero, builder.gep(l_ptr, [builder.add(i_row, uv)]))


def emit_cholesky_lapack(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    a_ptr: Any,
    l_ptr: Any,
    n: int,
    dtype: np.dtype,
    err_bb: ir.Block,
    tag: str,
) -> None:
    if is_nvptx_module(module):
        emit_cholesky_inline(builder, module, a_ptr, l_ptr, n, dtype, err_bb, tag)
        return
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p = i8.as_pointer()
    zero = llvm_const(dtype, 0.0)
    c_n = ir.Constant(i64, n)
    fn = builder.function

    uplo_p = entry_builder.alloca(i8)
    n_p = entry_builder.alloca(i32)
    info_p = entry_builder.alloca(i32)
    entry_builder.store(ir.Constant(i8, ord("U")), uplo_p)
    entry_builder.store(ir.Constant(i32, n), n_p)

    memcpy = module.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
    builder.call(
        memcpy,
        [
            builder.bitcast(l_ptr, i8p),
            builder.bitcast(a_ptr, i8p),
            ir.Constant(i64, n * n * dtype.itemsize),
            ir.Constant(ir.IntType(1), 0),
        ],
    )
    potrf = declare_potrf(module, dtype)
    builder.call(potrf, [uplo_p, n_p, l_ptr, n_p, info_p])
    ok_bb = fn.append_basic_block(f"{tag}_potrf_ok")
    builder.cbranch(
        builder.icmp_signed("==", builder.load(info_p), ir.Constant(i32, 0)), ok_bb, err_bb
    )
    builder.position_at_end(ok_bb)

    with emit_counted_loop(builder, 0, n, 1, f"{tag}_i") as iv:
        i_row = builder.mul(iv, c_n)
        diag = builder.load(builder.gep(l_ptr, [builder.add(i_row, iv)]))
        dok_bb = fn.append_basic_block(f"{tag}_dok")
        builder.cbranch(builder.fcmp_ordered(">", diag, zero), dok_bb, err_bb)
        builder.position_at_end(dok_bb)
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
    module = builder.function.module
    zero = llvm_const(dtype, 0.0)
    c_n = ir.Constant(i64, n)
    c_k = ir.Constant(i64, k_cols)
    z0 = ir.Constant(i64, 0)
    forward = (lower and not trans) or (not lower and trans)
    i_start, i_stop, i_step = (0, n, 1) if forward else (n - 1, -1, -1)

    w = detect_simd_width(dtype, module=module)
    vw = w
    while vw > 1 and k_cols < vw:
        vw //= 2
    nv_w = w
    while nv_w > 1 and n < nv_w:
        nv_w //= 2

    if vw > 1 and k_cols >= vw:
        k_vec = k_cols & -vw
        fma_fn = declare_vec_fmuladd(module, dtype, vw)
        vzero = vec_const(dtype, vw, 0.0)
        with emit_counted_loop(builder, 0, k_vec, vw, f"{tag}_cv") as col:
            with emit_counted_loop(builder, i_start, i_stop, i_step, f"{tag}_iv") as iv:
                j_start = z0 if forward else builder.add(iv, ir.Constant(i64, 1))
                j_stop = iv if forward else c_n

                def _tr_vstep(jv: Any, vacc: Any) -> Any:
                    t_idx = (
                        builder.add(builder.mul(jv, c_n), iv)
                        if trans
                        else builder.add(builder.mul(iv, c_n), jv)
                    )
                    t_v = emit_splat(builder, builder.load(builder.gep(tri_ptr, [t_idx])), vw)
                    x_v = emit_vec_load(
                        builder, out_ptr, builder.add(builder.mul(jv, c_k), col), dtype, vw
                    )
                    return builder.call(fma_fn, [t_v, x_v, vacc])

                sv = emit_reduction_loop(builder, j_start, j_stop, 1, vzero, f"{tag}_jv", _tr_vstep)
                out_idx = builder.add(builder.mul(iv, c_k), col)
                b_v = emit_vec_load(builder, rhs_ptr, out_idx, dtype, vw)
                diag_v = emit_splat(
                    builder,
                    builder.load(builder.gep(tri_ptr, [builder.add(builder.mul(iv, c_n), iv)])),
                    vw,
                )
                sol_v = builder.fdiv(builder.fsub(b_v, sv), diag_v)
                emit_vec_store(builder, sol_v, out_ptr, out_idx, dtype, vw)
    else:
        k_vec = 0

    if k_cols == 1 and nv_w > 1 and n >= nv_w:
        fma_n = declare_vec_fmuladd(module, dtype, nv_w)
        mask_n = ir.Constant(i64, -nv_w)
        if not trans:
            red_n = declare_vec_reduce_fadd(module, dtype, nv_w)
            vzero_n = vec_const(dtype, nv_w, 0.0)
            with emit_counted_loop(builder, i_start, i_stop, i_step, f"{tag}_i1") as iv:
                i_row = builder.mul(iv, c_n)
                j_start = z0 if forward else builder.add(iv, ir.Constant(i64, 1))
                j_stop = iv if forward else c_n
                j_vec_end = builder.add(j_start, builder.and_(builder.sub(j_stop, j_start), mask_n))

                def _tr1_vstep(jv: Any, vacc: Any) -> Any:
                    t_v = emit_vec_load(builder, tri_ptr, builder.add(i_row, jv), dtype, nv_w)
                    x_v = emit_vec_load(builder, out_ptr, jv, dtype, nv_w)
                    return builder.call(fma_n, [t_v, x_v, vacc])

                sv = emit_reduction_loop(
                    builder, j_start, j_vec_end, nv_w, vzero_n, f"{tag}_j1v", _tr1_vstep
                )
                s0 = builder.call(red_n, [zero, sv])

                def _tr1_tstep(jt: Any, s_acc: Any) -> Any:
                    t_val = builder.load(builder.gep(tri_ptr, [builder.add(i_row, jt)]))
                    x_val = builder.load(builder.gep(out_ptr, [jt]))
                    return builder.fadd(s_acc, builder.fmul(t_val, x_val))

                s_val = emit_reduction_loop(
                    builder, j_vec_end, j_stop, 1, s0, f"{tag}_j1t", _tr1_tstep
                )
                b_val = builder.load(builder.gep(rhs_ptr, [iv]))
                diag = builder.load(builder.gep(tri_ptr, [builder.add(i_row, iv)]))
                sol = builder.fdiv(builder.fsub(b_val, s_val), diag)
                builder.store(sol, builder.gep(out_ptr, [iv]))
        else:
            if rhs_ptr is not out_ptr:
                with emit_counted_loop(builder, 0, n, 1, f"{tag}_cp") as cp:
                    v_cp = builder.load(builder.gep(rhs_ptr, [cp]))
                    builder.store(v_cp, builder.gep(out_ptr, [cp]))
            with emit_counted_loop(builder, i_start, i_stop, i_step, f"{tag}_it") as iv:
                i_row = builder.mul(iv, c_n)
                diag = builder.load(builder.gep(tri_ptr, [builder.add(i_row, iv)]))
                sol = builder.fdiv(builder.load(builder.gep(out_ptr, [iv])), diag)
                builder.store(sol, builder.gep(out_ptr, [iv]))
                nsol = builder.fneg(sol)
                nsol_v = emit_splat(builder, nsol, nv_w)
                j_start = builder.add(iv, ir.Constant(i64, 1)) if forward else z0
                j_stop = c_n if forward else iv
                j_vec_end = builder.add(j_start, builder.and_(builder.sub(j_stop, j_start), mask_n))
                with emit_counted_loop(builder, j_start, j_vec_end, nv_w, f"{tag}_jtv") as jv:
                    t_v = emit_vec_load(builder, tri_ptr, builder.add(i_row, jv), dtype, nv_w)
                    o_v = emit_vec_load(builder, out_ptr, jv, dtype, nv_w)
                    emit_vec_store(
                        builder, builder.call(fma_n, [nsol_v, t_v, o_v]), out_ptr, jv, dtype, nv_w
                    )
                with emit_counted_loop(builder, j_vec_end, j_stop, 1, f"{tag}_jtt") as jt:
                    t_val = builder.load(builder.gep(tri_ptr, [builder.add(i_row, jt)]))
                    op = builder.gep(out_ptr, [jt])
                    builder.store(builder.fsub(builder.load(op), builder.fmul(sol, t_val)), op)
        return

    if k_vec < k_cols:
        with emit_counted_loop(builder, k_vec, k_cols, 1, f"{tag}_c") as col:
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
                    x_val = builder.load(
                        builder.gep(out_ptr, [builder.add(builder.mul(jv, c_k), col)])
                    )
                    return builder.fadd(s_acc, builder.fmul(t_val, x_val))

                s_val = emit_reduction_loop(builder, j_start, j_stop, 1, zero, f"{tag}_j", _tr_step)
                out_idx = builder.add(builder.mul(iv, c_k), col)
                b_val = builder.load(builder.gep(rhs_ptr, [out_idx]))
                diag = builder.load(builder.gep(tri_ptr, [builder.add(builder.mul(iv, c_n), iv)]))
                sol = builder.fdiv(builder.fsub(b_val, s_val), diag)
                builder.store(sol, builder.gep(out_ptr, [out_idx]))


def emit_trsm_blas(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    tri_ptr: Any,
    rhs_ptr: Any,
    out_ptr: Any,
    n: int,
    k_cols: int,
    dtype: np.dtype,
    lower: bool,
    trans: bool,
) -> None:
    if is_nvptx_module(module):
        emit_trsm_inline(builder, tri_ptr, rhs_ptr, out_ptr, n, k_cols, dtype, lower, trans, "trsm")
        return
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p = i8.as_pointer()
    ty = dtype_to_llvm(dtype)

    side_p = entry_builder.alloca(i8)
    uplo_p = entry_builder.alloca(i8)
    transa_p = entry_builder.alloca(i8)
    diag_p = entry_builder.alloca(i8)
    m_p = entry_builder.alloca(i32)
    n_p = entry_builder.alloca(i32)
    alpha_p = entry_builder.alloca(ty)
    entry_builder.store(ir.Constant(i8, ord("R")), side_p)
    entry_builder.store(ir.Constant(i8, ord("U" if lower else "L")), uplo_p)
    entry_builder.store(ir.Constant(i8, ord("T" if trans else "N")), transa_p)
    entry_builder.store(ir.Constant(i8, ord("N")), diag_p)
    entry_builder.store(ir.Constant(i32, k_cols), m_p)
    entry_builder.store(ir.Constant(i32, n), n_p)
    entry_builder.store(llvm_const(dtype, 1.0), alpha_p)

    memcpy = module.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
    builder.call(
        memcpy,
        [
            builder.bitcast(out_ptr, i8p),
            builder.bitcast(rhs_ptr, i8p),
            ir.Constant(i64, n * k_cols * dtype.itemsize),
            ir.Constant(ir.IntType(1), 0),
        ],
    )
    trsm = declare_trsm(module, dtype)
    builder.call(
        trsm,
        [side_p, uplo_p, transa_p, diag_p, m_p, n_p, alpha_p, tri_ptr, n_p, out_ptr, m_p],
    )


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


def emit_lu_solve_lapack(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    a_work: Any,
    ipiv_ptr: Any,
    rhs_work: Any,
    a_src: Any,
    rhs_src: Any,
    out_ptr: Any,
    n: int,
    k_cols: int,
    dtype: np.dtype,
    err_bb: ir.Block,
    tag: str,
) -> None:
    if is_nvptx_module(module):
        emit_lu_solve_inline(
            builder, module, a_work, a_src, rhs_src, out_ptr, n, k_cols, dtype, err_bb, tag
        )
        return
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p = i8.as_pointer()
    zero = llvm_const(dtype, 0.0)
    c_n, c_k = ir.Constant(i64, n), ir.Constant(i64, k_cols)
    fn = builder.function

    trans_p = entry_builder.alloca(i8)
    n_p = entry_builder.alloca(i32)
    nrhs_p = entry_builder.alloca(i32)
    info_p = entry_builder.alloca(i32)
    entry_builder.store(ir.Constant(i8, ord("T")), trans_p)
    entry_builder.store(ir.Constant(i32, n), n_p)
    entry_builder.store(ir.Constant(i32, k_cols), nrhs_p)

    memcpy = module.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
    builder.call(
        memcpy,
        [
            builder.bitcast(a_work, i8p),
            builder.bitcast(a_src, i8p),
            ir.Constant(i64, n * n * dtype.itemsize),
            ir.Constant(ir.IntType(1), 0),
        ],
    )
    getrf = declare_getrf(module, dtype)
    builder.call(getrf, [n_p, n_p, a_work, n_p, ipiv_ptr, info_p])
    rf_ok = fn.append_basic_block(f"{tag}_getrf_ok")
    builder.cbranch(
        builder.icmp_signed("==", builder.load(info_p), ir.Constant(i32, 0)), rf_ok, err_bb
    )
    builder.position_at_end(rf_ok)

    with emit_counted_loop(builder, 0, n, 1, f"{tag}_pivchk") as iv:
        piv = builder.load(builder.gep(a_work, [builder.add(builder.mul(iv, c_n), iv)]))
        pok = fn.append_basic_block(f"{tag}_pok")
        builder.cbranch(builder.fcmp_ordered("!=", piv, zero), pok, err_bb)
        builder.position_at_end(pok)

    getrs = declare_getrs(module, dtype)
    if k_cols == 1:
        builder.call(
            memcpy,
            [
                builder.bitcast(out_ptr, i8p),
                builder.bitcast(rhs_src, i8p),
                ir.Constant(i64, n * dtype.itemsize),
                ir.Constant(ir.IntType(1), 0),
            ],
        )
        builder.call(getrs, [trans_p, n_p, nrhs_p, a_work, n_p, ipiv_ptr, out_ptr, n_p, info_p])
        rs_ok = fn.append_basic_block(f"{tag}_getrs_ok")
        builder.cbranch(
            builder.icmp_signed("==", builder.load(info_p), ir.Constant(i32, 0)), rs_ok, err_bb
        )
        builder.position_at_end(rs_ok)
    else:
        if rhs_work is None:
            raise PDGCCompileError("LU_SOLVE LAPACK with k_cols > 1 requires rhs_work_buf")
        with emit_counted_loop(builder, 0, n, 1, f"{tag}_tr_in_r") as rv:
            r_src = builder.mul(rv, c_k)
            with emit_counted_loop(builder, 0, k_cols, 1, f"{tag}_tr_in_c") as cv:
                val = builder.load(builder.gep(rhs_src, [builder.add(r_src, cv)]))
                builder.store(val, builder.gep(rhs_work, [builder.add(builder.mul(cv, c_n), rv)]))
        builder.call(getrs, [trans_p, n_p, nrhs_p, a_work, n_p, ipiv_ptr, rhs_work, n_p, info_p])
        rs_ok = fn.append_basic_block(f"{tag}_getrs_ok")
        builder.cbranch(
            builder.icmp_signed("==", builder.load(info_p), ir.Constant(i32, 0)), rs_ok, err_bb
        )
        builder.position_at_end(rs_ok)
        with emit_counted_loop(builder, 0, n, 1, f"{tag}_tr_out_r") as rv:
            r_dst = builder.mul(rv, c_k)
            with emit_counted_loop(builder, 0, k_cols, 1, f"{tag}_tr_out_c") as cv:
                val = builder.load(builder.gep(rhs_work, [builder.add(builder.mul(cv, c_n), rv)]))
                builder.store(val, builder.gep(out_ptr, [builder.add(r_dst, cv)]))


__all__ = [
    "emit_cholesky_inline",
    "emit_cholesky_lapack",
    "emit_trsm_inline",
    "emit_trsm_blas",
    "emit_lu_solve_inline",
    "emit_lu_solve_lapack",
]
