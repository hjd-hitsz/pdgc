from __future__ import annotations

from math import prod
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import VectroCompileError
from ....typing.shapes import SymDim
from ...ir.kernel_ir import BatchPermuteStage, SmallLinalgKind, SmallLinalgStage
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._linalg_factor_emit import emit_cholesky_inline, emit_lu_solve_inline, emit_trsm_inline
from ._simd_emit import (
    declare_vec_fmuladd,
    declare_vec_reduce_fadd,
    detect_simd_width,
    emit_splat,
    emit_vec_load,
    emit_vec_store,
    vec_const,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def _emit_matmul(
    builder: Any,
    module: ir.Module,
    a_ptr: Any,
    b_ptr: Any,
    c_ptr: Any,
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    dtype: np.dtype,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    m = a_shape[0] if len(a_shape) == 2 else 1
    k_dim = a_shape[1] if len(a_shape) == 2 else a_shape[0]
    n = b_shape[1] if len(b_shape) == 2 else 1
    zero = llvm_const(dtype, 0.0)
    c_k = ir.Constant(i64, k_dim)
    c_n = ir.Constant(i64, n)
    w = detect_simd_width(dtype)
    vw = w
    while vw > 1 and n < vw:
        vw //= 2
    kv_w = w
    while kv_w > 1 and k_dim < kv_w:
        kv_w //= 2

    with emit_counted_loop(builder, 0, m, 1, f"{tag}_i") as iv:
        a_row = builder.mul(iv, c_k)
        c_row = builder.mul(iv, c_n)
        if vw > 1 and n >= vw:
            n_vec = n & -vw
            fma_fn = declare_vec_fmuladd(module, dtype, vw)
            vzero = vec_const(dtype, vw, 0.0)
            with emit_counted_loop(builder, 0, n_vec, vw, f"{tag}_jv") as jv:
                def _vk_step(kv: Any, vacc: Any) -> Any:
                    a_s = builder.load(builder.gep(a_ptr, [builder.add(a_row, kv)]))
                    b_off = builder.add(builder.mul(kv, c_n), jv)
                    b_v = emit_vec_load(builder, b_ptr, b_off, dtype, vw)
                    return builder.call(fma_fn, [emit_splat(builder, a_s, vw), b_v, vacc])

                vacc_out = emit_reduction_loop(builder, 0, k_dim, 1, vzero, f"{tag}_kv", _vk_step)
                emit_vec_store(builder, vacc_out, c_ptr, builder.add(c_row, jv), dtype, vw)
        else:
            n_vec = 0

        if n == 1 and kv_w > 1 and k_dim >= kv_w:
            k_vec = k_dim & -kv_w
            fma_fn = declare_vec_fmuladd(module, dtype, kv_w)
            red_fn = declare_vec_reduce_fadd(module, dtype, kv_w)
            vzero = vec_const(dtype, kv_w, 0.0)

            def _mv_step(kv: Any, vacc: Any) -> Any:
                av = emit_vec_load(builder, a_ptr, builder.add(a_row, kv), dtype, kv_w)
                bv = emit_vec_load(builder, b_ptr, kv, dtype, kv_w)
                return builder.call(fma_fn, [av, bv, vacc])

            vacc_out = emit_reduction_loop(builder, 0, k_vec, kv_w, vzero, f"{tag}_mv", _mv_step)
            acc0 = builder.call(red_fn, [zero, vacc_out])

            def _mt_step(kt: Any, acc: Any) -> Any:
                a_v = builder.load(builder.gep(a_ptr, [builder.add(a_row, kt)]))
                b_v = builder.load(builder.gep(b_ptr, [kt]))
                return builder.fadd(acc, builder.fmul(a_v, b_v))

            acc_out = emit_reduction_loop(builder, k_vec, k_dim, 1, acc0, f"{tag}_mt", _mt_step)
            builder.store(acc_out, builder.gep(c_ptr, [c_row]))
        elif n_vec < n:
            with emit_counted_loop(builder, n_vec, n, 1, f"{tag}_j") as jv:
                def _sk_step(kv: Any, acc: Any) -> Any:
                    a_v = builder.load(builder.gep(a_ptr, [builder.add(a_row, kv)]))
                    b_v = builder.load(builder.gep(b_ptr, [builder.add(builder.mul(kv, c_n), jv)]))
                    return builder.fadd(acc, builder.fmul(a_v, b_v))

                acc_out = emit_reduction_loop(builder, 0, k_dim, 1, zero, f"{tag}_k", _sk_step)
                builder.store(acc_out, builder.gep(c_ptr, [builder.add(c_row, jv)]))


def emit_small_linalg_body(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    stage: SmallLinalgStage,
    in_ptrs: list[Any],
    out_ptr: Any,
    err_bb: ir.Block,
) -> None:
    tag = f"la{stage.id}"
    if stage.kind == SmallLinalgKind.MATMUL:
        _emit_matmul(
            builder,
            module,
            in_ptrs[0],
            in_ptrs[1],
            out_ptr,
            stage.input_inner_shapes[0],
            stage.input_inner_shapes[1],
            stage.dtype,
            tag,
        )
    elif stage.kind == SmallLinalgKind.CHOLESKY:
        n = stage.input_inner_shapes[0][0]
        emit_cholesky_inline(builder, module, in_ptrs[0], out_ptr, n, stage.dtype, err_bb, tag)
    elif stage.kind == SmallLinalgKind.TRSM:
        n = stage.input_inner_shapes[0][0]
        b_sh = stage.input_inner_shapes[1]
        k_cols = b_sh[1] if len(b_sh) == 2 else 1
        emit_trsm_inline(
            builder,
            in_ptrs[0],
            in_ptrs[1],
            out_ptr,
            n,
            k_cols,
            stage.dtype,
            stage.lower,
            stage.trans,
            tag,
        )
    elif stage.kind == SmallLinalgKind.LU_SOLVE:
        n = stage.input_inner_shapes[0][0]
        b_sh = stage.input_inner_shapes[1]
        k_cols = b_sh[1] if len(b_sh) == 2 else 1
        a_work = entry_builder.alloca(dtype_to_llvm(stage.dtype), size=max(n * n, 1))
        emit_lu_solve_inline(
            builder,
            module,
            a_work,
            in_ptrs[0],
            in_ptrs[1],
            out_ptr,
            n,
            k_cols,
            stage.dtype,
            err_bb,
            tag,
        )
    else:
        raise VectroCompileError(f"Unsupported SmallLinalgKind: {stage.kind}")


def emit_batch_permute(
    builder: Any,
    stage: BatchPermuteStage,
    src_ptr: Any,
    dst_ptr: Any,
    sym_vals: dict[SymDim, Any],
) -> None:
    i64 = ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    src_lens = [
        sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        for d in stage.src_batch_dims
    ]
    dst_lens = [src_lens[p] for p in stage.perm]
    inner_sz = prod(stage.inner_shape)
    if inner_sz == 0:
        return

    fn = builder.function
    skip_bb = fn.append_basic_block(f"perm{stage.id}_skip")
    run_bb = fn.append_basic_block(f"perm{stage.id}_run")
    has_zero: Any = ir.Constant(ir.IntType(1), 0)
    for ln in dst_lens:
        has_zero = builder.or_(has_zero, builder.icmp_signed("<=", ln, z0))
    builder.cbranch(has_zero, skip_bb, run_bb)
    builder.position_at_end(run_bb)

    ivs: list[Any] = []
    inc_bbs: list[ir.Block] = []
    done_bbs: list[ir.Block] = []
    for axis, ln in enumerate(dst_lens):
        pre = builder.block
        cond_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_c")
        body_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_b")
        inc_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_i")
        done_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_d")
        builder.branch(cond_bb)
        builder.position_at_end(cond_bb)
        iv = builder.phi(i64)
        iv.add_incoming(z0, pre)
        builder.cbranch(builder.icmp_signed("<", iv, ln), body_bb, done_bb)
        builder.position_at_end(inc_bb)
        iv.add_incoming(builder.add(iv, ir.Constant(i64, 1)), inc_bb)
        builder.branch(cond_bb)
        builder.position_at_end(body_bb)
        ivs.append(iv)
        inc_bbs.append(inc_bb)
        done_bbs.append(done_bb)

    dst_off: Any = z0
    for iv, ln in zip(ivs, dst_lens):
        dst_off = builder.add(builder.mul(dst_off, ln), iv)
    dst_off = builder.mul(dst_off, ir.Constant(i64, inner_sz))

    src_coords: list[Any] = [z0] * len(stage.perm)
    for dst_ax, src_ax in enumerate(stage.perm):
        src_coords[src_ax] = ivs[dst_ax]
    src_off: Any = z0
    for sc, ln in zip(src_coords, src_lens):
        src_off = builder.add(builder.mul(src_off, ln), sc)
    src_off = builder.mul(src_off, ir.Constant(i64, inner_sz))

    with emit_counted_loop(builder, 0, inner_sz, 1, f"perm{stage.id}_in") as kv:
        val = builder.load(builder.gep(src_ptr, [builder.add(src_off, kv)]))
        builder.store(val, builder.gep(dst_ptr, [builder.add(dst_off, kv)]))

    for inc_bb, done_bb in zip(reversed(inc_bbs), reversed(done_bbs)):
        builder.branch(inc_bb)
        builder.position_at_end(done_bb)
    builder.branch(skip_bb)
    builder.position_at_end(skip_bb)


__all__ = [
    "emit_cholesky_inline",
    "emit_trsm_inline",
    "emit_lu_solve_inline",
    "emit_small_linalg_body",
    "emit_batch_permute",
]
