from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import (
    BatchLoop,
    BufferSpec,
    DirectLoad,
    GatherBound,
    GatherLoad,
    GatherWindowLoad,
    KernelIR,
    ReduceOpKind,
    ScalarLoad,
    ScatterAdd,
    WorkspaceBuf,
)
from ._batch_loop_simd import check_simd_batch_loop, emit_simd_batch_loop
from ._batch_loop_sparse import emit_bounds_check, emit_gather_load, emit_sparse_accumulations
from ._ir_kit import emit_counted_loop
from .scalar_emit import dtype_to_llvm, emit_scalar_graph, llvm_const


def shape_elem_count(builder: Any, shape: HybridShape, sym_vals: dict[SymDim, Any]) -> Any:
    i64 = ir.IntType(64)
    total: Any = ir.Constant(i64, shape.inner_size)
    for d in shape.batch_dims:
        if isinstance(d, SymDim):
            total = builder.mul(total, sym_vals[d])
        else:
            total = builder.mul(total, ir.Constant(i64, int(d)))
    return total


def horner_offset(
    builder: Any,
    shape: HybridShape,
    dim_map: tuple[int | None, ...],
    loop_vars: list[Any],
    sym_vals: dict[SymDim, Any],
) -> Any:
    i64 = ir.IntType(64)
    off: Any = ir.Constant(i64, 0)
    for d, mapped in zip(shape.batch_dims, dim_map):
        dim_len = sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        idx_v = loop_vars[mapped] if mapped is not None else ir.Constant(i64, 0)
        off = builder.add(builder.mul(off, dim_len), idx_v)
    return builder.mul(off, ir.Constant(i64, shape.inner_size))


def _load_elem(builder: Any, ptr: Any, idx: Any, dtype: np.dtype) -> Any:
    v = builder.load(builder.gep(ptr, [idx]))
    if is_bool_dtype(dtype):
        return builder.icmp_unsigned("!=", v, ir.Constant(ir.IntType(8), 0))
    return v


def _store_elem(builder: Any, val: Any, ptr: Any, idx: Any, dtype: np.dtype) -> None:
    out_v = builder.zext(val, ir.IntType(8)) if is_bool_dtype(dtype) else val
    builder.store(out_v, builder.gep(ptr, [idx]))


def emit_init_buffer(
    builder: Any,
    module: ir.Module,
    ptr_typed: Any,
    ptr_i8: Any,
    spec: BufferSpec | WorkspaceBuf,
    sym_vals: dict[SymDim, Any],
    kind: ReduceOpKind,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    i8 = ir.IntType(8)
    i8p = i8.as_pointer()
    cnt = shape_elem_count(builder, spec.shape, sym_vals)
    if kind == ReduceOpKind.SUM:
        nbytes = builder.mul(cnt, ir.Constant(i64, spec.dtype.itemsize))
        fn = builder.function
        nz_bb = fn.append_basic_block(f"{tag}_zset")
        done_bb = fn.append_basic_block(f"{tag}_zdone")
        builder.cbranch(builder.icmp_signed(">", nbytes, ir.Constant(i64, 0)), nz_bb, done_bb)
        builder.position_at_end(nz_bb)
        memset = module.declare_intrinsic("llvm.memset", [i8p, i64])
        builder.call(memset, [ptr_i8, ir.Constant(i8, 0), nbytes, ir.Constant(ir.IntType(1), 0)])
        builder.branch(done_bb)
        builder.position_at_end(done_bb)
        return

    dt = spec.dtype
    if kind == ReduceOpKind.MAX:
        init_v = (
            llvm_const(dt, float("-inf"))
            if is_float_dtype(dt)
            else llvm_const(dt, int(np.iinfo(dt).min))
            if is_int_dtype(dt)
            else llvm_const(dt, False)
        )
    else:
        init_v = (
            llvm_const(dt, float("inf"))
            if is_float_dtype(dt)
            else llvm_const(dt, int(np.iinfo(dt).max))
            if is_int_dtype(dt)
            else llvm_const(dt, True)
        )
    with emit_counted_loop(builder, 0, cnt, 1, f"{tag}_i") as iv:
        _store_elem(builder, init_v, ptr_typed, iv, dt)


def _emit_combine(
    builder: Any,
    module: ir.Module,
    old_v: Any,
    new_v: Any,
    dtype: np.dtype,
    kind: ReduceOpKind,
) -> Any:
    ty = dtype_to_llvm(dtype)
    if kind == ReduceOpKind.SUM:
        return builder.fadd(old_v, new_v) if is_float_dtype(dtype) else builder.add(old_v, new_v)
    if kind == ReduceOpKind.MAX:
        if is_float_dtype(dtype):
            intr = module.declare_intrinsic("llvm.maximum", [ty], ir.FunctionType(ty, [ty, ty]))
            return builder.call(intr, [old_v, new_v])
        if is_int_dtype(dtype):
            return builder.select(builder.icmp_signed(">", new_v, old_v), new_v, old_v)
        return builder.or_(old_v, new_v)
    if is_float_dtype(dtype):
        intr = module.declare_intrinsic("llvm.minimum", [ty], ir.FunctionType(ty, [ty, ty]))
        return builder.call(intr, [old_v, new_v])
    if is_int_dtype(dtype):
        return builder.select(builder.icmp_signed("<", new_v, old_v), new_v, old_v)
    return builder.and_(old_v, new_v)


def _emit_scalar_loop_body(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    stage: BatchLoop,
    kernel_ir: KernelIR,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_ptrs: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    loop_vars: list[Any],
) -> None:
    i64 = ir.IntType(64)
    load_vals: dict[int, Any] = {}
    for ld in stage.loads:
        if isinstance(ld, ScalarLoad):
            ptr = buf_ptrs[ld.buf_name]
            for k, nid in enumerate(ld.node_ids):
                load_vals[nid] = _load_elem(builder, ptr, ir.Constant(i64, k), ld.dtype)
        elif isinstance(ld, DirectLoad):
            ptr = buf_ptrs[ld.buf_name]
            sh = specs[ld.buf_name].shape
            base = horner_offset(builder, sh, ld.dim_map, loop_vars, sym_vals)
            for k, nid in enumerate(ld.node_ids):
                load_vals[nid] = _load_elem(
                    builder, ptr, builder.add(base, ir.Constant(i64, k)), ld.dtype
                )
        else:
            emit_gather_load(builder, ld, specs, buf_ptrs, sym_vals, loop_vars, load_vals)

    vals = emit_scalar_graph(
        builder, entry_builder, module, stage.body, load_vals, [], sym_vals, kernel_ir.custom_ops
    )

    for st in stage.stores:
        ptr = buf_ptrs[st.buf_name]
        sh = specs[st.buf_name].shape
        base = horner_offset(builder, sh, st.dim_map, loop_vars, sym_vals)
        for k, nid in enumerate(st.node_ids):
            if nid is None:
                continue
            pos = builder.add(base, ir.Constant(i64, k))
            if st.accumulate:
                old = _load_elem(builder, ptr, pos, st.dtype)
                comb = _emit_combine(builder, module, old, vals[nid], st.dtype, ReduceOpKind.SUM)
                _store_elem(builder, comb, ptr, pos, st.dtype)
            else:
                _store_elem(builder, vals[nid], ptr, pos, st.dtype)

    for red in stage.reductions:
        ptr = buf_ptrs[red.buf_name]
        r_sh = specs[red.buf_name].shape
        base = horner_offset(builder, r_sh, red.out_dim_map, loop_vars, sym_vals)
        for k, nid in enumerate(red.node_ids):
            if nid is None:
                continue
            pos = builder.add(base, ir.Constant(i64, k))
            old = _load_elem(builder, ptr, pos, red.dtype)
            comb = _emit_combine(builder, module, old, vals[nid], red.dtype, red.kind)
            _store_elem(builder, comb, ptr, pos, red.dtype)

    emit_sparse_accumulations(builder, stage, specs, buf_ptrs, sym_vals, loop_vars, vals)


def emit_batch_loop(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    stage: BatchLoop,
    kernel_ir: KernelIR,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_ptrs: dict[str, Any],
    buf_i8: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    written_bufs: set[str],
    bounds_by_idx: dict[str, list[GatherBound]],
    checked_bounds: set[tuple[str, str]],
    err_bounds_bb: ir.Block,
    *,
    outer_range: tuple[Any, Any] | None = None,
) -> None:
    i64 = ir.IntType(64)
    fn = builder.function
    tag = f"bl{stage.id}"

    idx_names: list[str] = []
    for ld in stage.loads:
        if isinstance(ld, GatherLoad):
            idx_names.append(ld.idx_buf_name)
        elif isinstance(ld, GatherWindowLoad):
            idx_names.append(ld.base_buf_name)
    for sc in stage.scatters:
        idx_names.append(sc.idx_buf_name if isinstance(sc, ScatterAdd) else sc.base_buf_name)
    for sp in stage.sparse_accums:
        idx_names.extend((sp.row_idx_buf, sp.col_idx_buf))
    for csc in stage.csc_accums:
        idx_names.append(csc.scatter_map_buf)
    for idx_name in idx_names:
        for bnd in bounds_by_idx.get(idx_name, ()):
            pair = (bnd.target_buf, bnd.index_name)
            if pair not in checked_bounds:
                emit_bounds_check(
                    builder, bnd, specs, buf_ptrs, sym_vals, err_bounds_bb, f"{tag}_bc"
                )
                checked_bounds.add(pair)

    for red in stage.reductions:
        if red.buf_name not in written_bufs or red.kind != ReduceOpKind.SUM:
            emit_init_buffer(
                builder,
                module,
                buf_ptrs[red.buf_name],
                buf_i8[red.buf_name],
                specs[red.buf_name],
                sym_vals,
                red.kind,
                f"{tag}_ri_{red.buf_name}",
            )
            written_bufs.add(red.buf_name)

    zero_init_targets = [
        *[st.buf_name for st in stage.stores if st.accumulate],
        *[sc.buf_name for sc in stage.scatters],
        *[sp.buf_name for sp in stage.sparse_accums],
        *[csc.buf_name for csc in stage.csc_accums],
    ]
    for bname in zero_init_targets:
        if bname not in written_bufs:
            emit_init_buffer(
                builder,
                module,
                buf_ptrs[bname],
                buf_i8[bname],
                specs[bname],
                sym_vals,
                ReduceOpKind.SUM,
                f"{tag}_zi_{bname}",
            )
            written_bufs.add(bname)

    skip_bb: ir.Block | None = None
    axis0_start: Any = ir.Constant(i64, 0)
    axis0_end: Any = sym_vals[stage.loop_dims[0]] if stage.loop_dims else ir.Constant(i64, 0)
    if outer_range is not None:
        axis0_start, axis0_end = outer_range
    if stage.loop_dims:
        skip_bb = fn.append_basic_block(f"{tag}_skip")
        run_bb = fn.append_basic_block(f"{tag}_run")
        has_zero: Any = builder.icmp_signed(">=", axis0_start, axis0_end)
        for sd in stage.loop_dims[1:]:
            has_zero = builder.or_(
                has_zero, builder.icmp_signed("<=", sym_vals[sd], ir.Constant(i64, 0))
            )
        builder.cbranch(has_zero, skip_bb, run_bb)
        builder.position_at_end(run_bb)

    simd_info = check_simd_batch_loop(stage, specs)
    if simd_info is not None:
        s_dt, s_w = simd_info
        axis0_start = emit_simd_batch_loop(
            builder,
            module,
            stage,
            buf_ptrs,
            sym_vals,
            axis0_start,
            axis0_end,
            s_dt,
            s_w,
            f"{tag}_simd",
        )

    loop_vars: list[Any] = []
    inc_bbs: list[ir.Block] = []
    done_bbs: list[ir.Block] = []
    for axis, sd in enumerate(stage.loop_dims):
        start_v = axis0_start if axis == 0 else ir.Constant(i64, 0)
        end_v = axis0_end if axis == 0 else sym_vals[sd]
        pre = builder.block
        cond_bb = fn.append_basic_block(f"{tag}_l{axis}_cond")
        body_bb = fn.append_basic_block(f"{tag}_l{axis}_body")
        inc_bb = fn.append_basic_block(f"{tag}_l{axis}_inc")
        done_bb = fn.append_basic_block(f"{tag}_l{axis}_done")
        builder.branch(cond_bb)
        builder.position_at_end(cond_bb)
        iv = builder.phi(i64)
        iv.add_incoming(start_v, pre)
        builder.cbranch(builder.icmp_signed("<", iv, end_v), body_bb, done_bb)
        builder.position_at_end(inc_bb)
        iv.add_incoming(builder.add(iv, ir.Constant(i64, 1)), inc_bb)
        builder.branch(cond_bb)
        builder.position_at_end(body_bb)
        loop_vars.append(iv)
        inc_bbs.append(inc_bb)
        done_bbs.append(done_bb)

    _emit_scalar_loop_body(
        builder, entry_builder, module, stage, kernel_ir, specs, buf_ptrs, sym_vals, loop_vars
    )
    for st in stage.stores:
        written_bufs.add(st.buf_name)

    for inc_bb, done_bb in zip(reversed(inc_bbs), reversed(done_bbs)):
        builder.branch(inc_bb)
        builder.position_at_end(done_bb)
    if skip_bb is not None:
        builder.branch(skip_bb)
        builder.position_at_end(skip_bb)


__all__ = [
    "shape_elem_count",
    "horner_offset",
    "emit_init_buffer",
    "emit_bounds_check",
    "emit_batch_loop",
]
