from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.pytree import FlatLayout
from ._ir_kit import align64, emit_align64, emit_counted_loop, emit_dim_expr, emit_reduction_loop
from ._simd_emit import (
    declare_vec_fmuladd,
    declare_vec_maxnum,
    declare_vec_minnum,
    declare_vec_reduce_fadd,
    detect_simd_width,
    emit_splat,
    emit_vec_load,
    emit_vec_store,
    llvm_float_dtype,
    vec_const,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def align64_int(nbytes: int) -> int:
    return align64(nbytes)


def emit_ws_slice(
    builder: Any,
    ws_base: Any,
    cursor: Any,
    count: Any,
    dtype: np.dtype,
) -> tuple[Any, Any]:
    i64 = ir.IntType(64)
    aligned = emit_align64(builder, cursor)
    ptr_i8 = builder.gep(ws_base, [aligned])
    ptr_typed = builder.bitcast(ptr_i8, dtype_to_llvm(dtype).as_pointer())
    nbytes = builder.mul(count, ir.Constant(i64, dtype.itemsize))
    return ptr_typed, builder.add(aligned, nbytes)


def emit_is_finite(builder: Any, module: ir.Module, val: Any, dtype: np.dtype) -> Any:
    ty = dtype_to_llvm(dtype)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    av = builder.call(fabs_fn, [val])
    return builder.fcmp_ordered("<", av, llvm_const(dtype, float("inf")))


def emit_vec_dot(
    builder: Any, a_ptr: Any, b_ptr: Any, n_val: Any, dtype: np.dtype, tag: str
) -> Any:
    i64 = ir.IntType(64)
    module = builder.function.module
    w = detect_simd_width(dtype, module=builder.function.module)
    start_tail: Any = ir.Constant(i64, 0)
    acc_init: Any = llvm_const(dtype, 0.0)

    if w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        fma_fn = declare_vec_fmuladd(module, dtype, w)
        red_fn = declare_vec_reduce_fadd(module, dtype, w)

        def _vdot(iv: Any, vacc: Any) -> Any:
            va = emit_vec_load(builder, a_ptr, iv, dtype, w)
            vb = emit_vec_load(builder, b_ptr, iv, dtype, w)
            return builder.call(fma_fn, [va, vb, vacc])

        vacc_out = emit_reduction_loop(
            builder, 0, vec_end, w, vec_const(dtype, w, 0.0), f"{tag}_vd", _vdot
        )
        acc_init = builder.call(red_fn, [llvm_const(dtype, 0.0), vacc_out])
        start_tail = vec_end

    def _sdot(iv: Any, acc: Any) -> Any:
        av = builder.load(builder.gep(a_ptr, [iv]))
        bv = builder.load(builder.gep(b_ptr, [iv]))
        return builder.fadd(acc, builder.fmul(av, bv))

    return emit_reduction_loop(builder, start_tail, n_val, 1, acc_init, f"{tag}_d", _sdot)


def emit_vec_copy(builder: Any, src_ptr: Any, dst_ptr: Any, n_val: Any, tag: str) -> None:
    with emit_counted_loop(builder, 0, n_val, 1, f"{tag}_c") as iv:
        builder.store(builder.load(builder.gep(src_ptr, [iv])), builder.gep(dst_ptr, [iv]))


def emit_vec_fill(builder: Any, dst_ptr: Any, val: Any, n_val: Any, tag: str) -> None:
    with emit_counted_loop(builder, 0, n_val, 1, f"{tag}_f") as iv:
        builder.store(val, builder.gep(dst_ptr, [iv]))


def emit_vec_axpy(builder: Any, y_ptr: Any, alpha: Any, x_ptr: Any, n_val: Any, tag: str) -> None:
    i64 = ir.IntType(64)
    dt = llvm_float_dtype(alpha.type)
    w = detect_simd_width(dt, module=builder.function.module) if dt is not None else 1
    start_tail: Any = ir.Constant(i64, 0)
    if dt is not None and w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        valpha = emit_splat(builder, alpha, w)
        with emit_counted_loop(builder, 0, vec_end, w, f"{tag}_va") as iv:
            vy = emit_vec_load(builder, y_ptr, iv, dt, w)
            vx = emit_vec_load(builder, x_ptr, iv, dt, w)
            emit_vec_store(builder, builder.fadd(vy, builder.fmul(valpha, vx)), y_ptr, iv, dt, w)
        start_tail = vec_end
    with emit_counted_loop(builder, start_tail, n_val, 1, f"{tag}_a") as iv:
        yp = builder.gep(y_ptr, [iv])
        xv = builder.load(builder.gep(x_ptr, [iv]))
        builder.store(builder.fadd(builder.load(yp), builder.fmul(alpha, xv)), yp)


def emit_vec_waxpy(
    builder: Any, out_ptr: Any, y_ptr: Any, alpha: Any, x_ptr: Any, n_val: Any, tag: str
) -> None:
    i64 = ir.IntType(64)
    dt = llvm_float_dtype(alpha.type)
    w = detect_simd_width(dt, module=builder.function.module) if dt is not None else 1
    start_tail: Any = ir.Constant(i64, 0)
    if dt is not None and w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        valpha = emit_splat(builder, alpha, w)
        with emit_counted_loop(builder, 0, vec_end, w, f"{tag}_vw") as iv:
            vy = emit_vec_load(builder, y_ptr, iv, dt, w)
            vx = emit_vec_load(builder, x_ptr, iv, dt, w)
            emit_vec_store(builder, builder.fadd(vy, builder.fmul(valpha, vx)), out_ptr, iv, dt, w)
        start_tail = vec_end
    with emit_counted_loop(builder, start_tail, n_val, 1, f"{tag}_w") as iv:
        yv = builder.load(builder.gep(y_ptr, [iv]))
        xv = builder.load(builder.gep(x_ptr, [iv]))
        builder.store(builder.fadd(yv, builder.fmul(alpha, xv)), builder.gep(out_ptr, [iv]))


def emit_vec_sub(builder: Any, out_ptr: Any, a_ptr: Any, b_ptr: Any, n_val: Any, tag: str) -> None:
    i64 = ir.IntType(64)
    dt = llvm_float_dtype(a_ptr.type.pointee)
    w = detect_simd_width(dt, module=builder.function.module) if dt is not None else 1
    start_tail: Any = ir.Constant(i64, 0)
    if dt is not None and w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        with emit_counted_loop(builder, 0, vec_end, w, f"{tag}_vs") as iv:
            va = emit_vec_load(builder, a_ptr, iv, dt, w)
            vb = emit_vec_load(builder, b_ptr, iv, dt, w)
            emit_vec_store(builder, builder.fsub(va, vb), out_ptr, iv, dt, w)
        start_tail = vec_end
    with emit_counted_loop(builder, start_tail, n_val, 1, f"{tag}_s") as iv:
        av = builder.load(builder.gep(a_ptr, [iv]))
        bv = builder.load(builder.gep(b_ptr, [iv]))
        builder.store(builder.fsub(av, bv), builder.gep(out_ptr, [iv]))


def emit_vec_scale(
    builder: Any, out_ptr: Any, x_ptr: Any, alpha: Any, n_val: Any, tag: str
) -> None:
    i64 = ir.IntType(64)
    dt = llvm_float_dtype(alpha.type)
    w = detect_simd_width(dt, module=builder.function.module) if dt is not None else 1
    start_tail: Any = ir.Constant(i64, 0)
    if dt is not None and w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        valpha = emit_splat(builder, alpha, w)
        with emit_counted_loop(builder, 0, vec_end, w, f"{tag}_vm") as iv:
            vx = emit_vec_load(builder, x_ptr, iv, dt, w)
            emit_vec_store(builder, builder.fmul(valpha, vx), out_ptr, iv, dt, w)
        start_tail = vec_end
    with emit_counted_loop(builder, start_tail, n_val, 1, f"{tag}_m") as iv:
        xv = builder.load(builder.gep(x_ptr, [iv]))
        builder.store(builder.fmul(alpha, xv), builder.gep(out_ptr, [iv]))


def emit_vec_clamp(
    builder: Any, module: ir.Module, x_ptr: Any, lb_ptr: Any, ub_ptr: Any, n_val: Any,
    dtype: np.dtype, tag: str,
) -> None:
    i64 = ir.IntType(64)
    ty = dtype_to_llvm(dtype)
    w = detect_simd_width(dtype, module=builder.function.module)
    start_tail: Any = ir.Constant(i64, 0)
    if w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        vmax = declare_vec_maxnum(module, dtype, w)
        vmin = declare_vec_minnum(module, dtype, w)
        with emit_counted_loop(builder, 0, vec_end, w, f"{tag}_vcl") as iv:
            vx = emit_vec_load(builder, x_ptr, iv, dtype, w)
            vlo = emit_vec_load(builder, lb_ptr, iv, dtype, w)
            vhi = emit_vec_load(builder, ub_ptr, iv, dtype, w)
            vcl = builder.call(vmin, [builder.call(vmax, [vx, vlo]), vhi])
            emit_vec_store(builder, vcl, x_ptr, iv, dtype, w)
        start_tail = vec_end
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    with emit_counted_loop(builder, start_tail, n_val, 1, f"{tag}_cl") as iv:
        xp = builder.gep(x_ptr, [iv])
        lo = builder.load(builder.gep(lb_ptr, [iv]))
        hi = builder.load(builder.gep(ub_ptr, [iv]))
        builder.store(builder.call(min_fn, [builder.call(max_fn, [builder.load(xp), lo]), hi]), xp)


def emit_proj_step(
    builder: Any,
    module: ir.Module,
    out_ptr: Any,
    x_ptr: Any,
    alpha: Any,
    d_ptr: Any,
    lb_ptr: Any,
    ub_ptr: Any,
    n_val: Any,
    dtype: np.dtype,
    has_bounds: bool,
    tag: str,
) -> None:
    if not has_bounds:
        emit_vec_waxpy(builder, out_ptr, x_ptr, alpha, d_ptr, n_val, tag)
        return
    i64 = ir.IntType(64)
    ty = dtype_to_llvm(dtype)
    w = detect_simd_width(dtype, module=builder.function.module)
    start_tail: Any = ir.Constant(i64, 0)
    if w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        vmax = declare_vec_maxnum(module, dtype, w)
        vmin = declare_vec_minnum(module, dtype, w)
        valpha = emit_splat(builder, alpha, w)
        with emit_counted_loop(builder, 0, vec_end, w, f"{tag}_vp") as iv:
            vx = emit_vec_load(builder, x_ptr, iv, dtype, w)
            vd = emit_vec_load(builder, d_ptr, iv, dtype, w)
            vcand = builder.fadd(vx, builder.fmul(valpha, vd))
            vlo = emit_vec_load(builder, lb_ptr, iv, dtype, w)
            vhi = emit_vec_load(builder, ub_ptr, iv, dtype, w)
            vcl = builder.call(vmin, [builder.call(vmax, [vcand, vlo]), vhi])
            emit_vec_store(builder, vcl, out_ptr, iv, dtype, w)
        start_tail = vec_end
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    with emit_counted_loop(builder, start_tail, n_val, 1, f"{tag}_p") as iv:
        xv = builder.load(builder.gep(x_ptr, [iv]))
        dv = builder.load(builder.gep(d_ptr, [iv]))
        cand = builder.fadd(xv, builder.fmul(alpha, dv))
        lo = builder.load(builder.gep(lb_ptr, [iv]))
        hi = builder.load(builder.gep(ub_ptr, [iv]))
        clamped = builder.call(min_fn, [builder.call(max_fn, [cand, lo]), hi])
        builder.store(clamped, builder.gep(out_ptr, [iv]))


def emit_proj_grad_norm(
    builder: Any,
    module: ir.Module,
    x_ptr: Any,
    g_ptr: Any,
    lb_ptr: Any,
    ub_ptr: Any,
    n_val: Any,
    dtype: np.dtype,
    has_bounds: bool,
    tag: str,
) -> Any:
    ty = dtype_to_llvm(dtype)
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    if not has_bounds:
        return builder.call(sqrt_fn, [emit_vec_dot(builder, g_ptr, g_ptr, n_val, dtype, tag)])
    i64 = ir.IntType(64)
    w = detect_simd_width(dtype, module=builder.function.module)
    start_tail: Any = ir.Constant(i64, 0)
    acc_init: Any = llvm_const(dtype, 0.0)

    if w > 1:
        vec_end = builder.and_(n_val, ir.Constant(i64, -w))
        fma_fn = declare_vec_fmuladd(module, dtype, w)
        vmax = declare_vec_maxnum(module, dtype, w)
        vmin = declare_vec_minnum(module, dtype, w)
        red_fn = declare_vec_reduce_fadd(module, dtype, w)

        def _vpg(iv: Any, vacc: Any) -> Any:
            vx = emit_vec_load(builder, x_ptr, iv, dtype, w)
            vg = emit_vec_load(builder, g_ptr, iv, dtype, w)
            vlo = emit_vec_load(builder, lb_ptr, iv, dtype, w)
            vhi = emit_vec_load(builder, ub_ptr, iv, dtype, w)
            vproj = builder.call(vmin, [builder.call(vmax, [builder.fsub(vx, vg), vlo]), vhi])
            vpg = builder.fsub(vx, vproj)
            return builder.call(fma_fn, [vpg, vpg, vacc])

        vacc_out = emit_reduction_loop(
            builder, 0, vec_end, w, vec_const(dtype, w, 0.0), f"{tag}_vpg", _vpg
        )
        acc_init = builder.call(red_fn, [llvm_const(dtype, 0.0), vacc_out])
        start_tail = vec_end

    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    def _spg(iv: Any, acc: Any) -> Any:
        xv = builder.load(builder.gep(x_ptr, [iv]))
        gv = builder.load(builder.gep(g_ptr, [iv]))
        lo = builder.load(builder.gep(lb_ptr, [iv]))
        hi = builder.load(builder.gep(ub_ptr, [iv]))
        proj = builder.call(min_fn, [builder.call(max_fn, [builder.fsub(xv, gv), lo]), hi])
        pg = builder.fsub(xv, proj)
        return builder.fadd(acc, builder.fmul(pg, pg))

    acc_out = emit_reduction_loop(builder, start_tail, n_val, 1, acc_init, f"{tag}_pg", _spg)
    return builder.call(sqrt_fn, [acc_out])


def emit_call_fg(
    builder: Any,
    fg_fn: ir.Function,
    flat_layout: FlatLayout,
    block_offsets: list[Any],
    sym_arg: Any,
    extra_args: Any,
    n_extra: int,
    x_ptr: Any,
    f_slot: Any,
    g_ptr: Any,
    in_ptrs: Any,
    out_ptrs: Any,
    oracle_ws: Any,
    oracle_ws_bytes: Any,
) -> tuple[Any, Any]:
    i64 = ir.IntType(64)
    i8p = ir.IntType(8).as_pointer()
    n_blocks = len(flat_layout.blocks)
    for k in range(n_blocks):
        xp = builder.bitcast(builder.gep(x_ptr, [block_offsets[k]]), i8p)
        gp = builder.bitcast(builder.gep(g_ptr, [block_offsets[k]]), i8p)
        builder.store(xp, builder.gep(in_ptrs, [ir.Constant(i64, k)]))
        builder.store(gp, builder.gep(out_ptrs, [ir.Constant(i64, 1 + k)]))
    for p in range(n_extra):
        ep = builder.load(builder.gep(extra_args, [ir.Constant(i64, p)]))
        builder.store(ep, builder.gep(in_ptrs, [ir.Constant(i64, n_blocks + p)]))
    builder.store(builder.bitcast(f_slot, i8p), builder.gep(out_ptrs, [ir.Constant(i64, 0)]))
    status = builder.call(fg_fn, [sym_arg, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes])
    return status, builder.load(f_slot)


__all__ = [
    "align64_int",
    "emit_align64",
    "emit_dim_expr",
    "emit_ws_slice",
    "emit_is_finite",
    "emit_vec_dot",
    "emit_vec_copy",
    "emit_vec_fill",
    "emit_vec_axpy",
    "emit_vec_waxpy",
    "emit_vec_sub",
    "emit_vec_scale",
    "emit_vec_clamp",
    "emit_proj_step",
    "emit_proj_grad_norm",
    "emit_call_fg",
]
