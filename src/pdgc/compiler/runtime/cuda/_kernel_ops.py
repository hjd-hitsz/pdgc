from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from ....typing.dtypes import is_bool_dtype, is_float_dtype, is_int_dtype
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import (
    BatchLoop,
    BufferSpec,
    DirectLoad,
    GatherLoad,
    GatherWindowLoad,
    KernelIR,
    ReduceOpKind,
    ScalarLoad,
    ScanStage,
    ScatterAdd,
    SmallLinalgStage,
    StridedLoad,
    WorkspaceBuf,
)
from ...ir.tensor_ir import ScalarOp
from ..abi import KernelStatus
from ..llvm._batch_loop_emit import batch_horner_offset, horner_offset
from ..llvm.scalar_emit import dtype_to_llvm, dtype_to_mem_llvm, emit_scalar_graph, llvm_const


def validate_batch_loop(stage: BatchLoop) -> None:
    if stage.sparse_accums:
        raise PDGCCompileError("SparseBlockAccum is not supported on CUDA backend")
    if stage.csc_accums:
        raise PDGCCompileError("CSCSparseAccum is not supported on CUDA backend")
    stack = [stage.body]
    while stack:
        cur = stack.pop()
        if any(n.op == ScalarOp.OPAQUE_CALL for n in cur.nodes):
            raise PDGCCompileError("Opaque CustomOp is not supported on CUDA backend")
        for reg in cur.regions:
            stack.extend((reg.true_graph, reg.false_graph))


def emit_global_tid(builder: Any, module: ir.Module) -> Any:
    i32, i64 = ir.IntType(32), ir.IntType(64)
    sreg_ty = ir.FunctionType(i32, ())
    ctaid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ctaid.x", [], sreg_ty)
    ntid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.ntid.x", [], sreg_ty)
    tid = module.declare_intrinsic("llvm.nvvm.read.ptx.sreg.tid.x", [], sreg_ty)
    blk = builder.mul(builder.call(ctaid, ()), builder.call(ntid, ()))
    return builder.zext(builder.add(blk, builder.call(tid, ())), i64)


def decode_flat_index(
    builder: Any,
    tid: Any,
    dims: Sequence[SymDim | int],
    sym_vals: dict[SymDim, Any],
) -> list[Any]:
    if not dims:
        return []
    if len(dims) == 1:
        return [tid]
    i64 = ir.IntType(64)
    coords: list[Any] = [None] * len(dims)
    rem = tid
    for axis in range(len(dims) - 1, 0, -1):
        d = dims[axis]
        d_len = sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        coords[axis] = builder.srem(rem, d_len)
        rem = builder.sdiv(rem, d_len)
    coords[0] = rem
    return coords


def emit_set_status(builder: Any, status_ptr: Any, status: KernelStatus) -> None:
    builder.atomic_rmw("max", status_ptr, ir.Constant(ir.IntType(32), int(status)), "monotonic")


def reduce_identity_mem_const(dtype: np.dtype, kind: ReduceOpKind) -> ir.Constant:
    if kind == ReduceOpKind.SUM:
        return (
            ir.Constant(ir.IntType(8), 0)
            if is_bool_dtype(dtype)
            else llvm_const(dtype, 0.0 if is_float_dtype(dtype) else 0)
        )
    if kind == ReduceOpKind.MAX:
        if is_float_dtype(dtype):
            return llvm_const(dtype, float("-inf"))
        return (
            llvm_const(dtype, int(np.iinfo(dtype).min))
            if is_int_dtype(dtype)
            else ir.Constant(ir.IntType(8), 0)
        )
    if is_float_dtype(dtype):
        return llvm_const(dtype, float("inf"))
    return (
        llvm_const(dtype, int(np.iinfo(dtype).max))
        if is_int_dtype(dtype)
        else ir.Constant(ir.IntType(8), 1)
    )


def emit_fill_kernel(module: ir.Module, dtype: np.dtype, kind: ReduceOpKind) -> str:
    entry_name = f"__pdgc_fill_{kind.value}_{dtype.name}"
    if entry_name in module.globals:
        return entry_name
    i8p, i32p, i64 = ir.IntType(8).as_pointer(), ir.IntType(32).as_pointer(), ir.IntType(64)
    fn = ir.Function(module, ir.FunctionType(ir.VoidType(), (i64, i8p, i8p, i32p)), name=entry_name)
    fn.calling_convention = "ptx_kernel"
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    body_bb, exit_bb = fn.append_basic_block("body"), fn.append_basic_block("exit")
    tid = emit_global_tid(b, module)
    b.cbranch(b.icmp_signed("<", tid, fn.args[0]), body_bb, exit_bb)
    b.position_at_end(body_bb)
    ptr = b.bitcast(fn.args[1], dtype_to_mem_llvm(dtype).as_pointer())
    b.store(reduce_identity_mem_const(dtype, kind), b.gep(ptr, [tid]))
    b.branch(exit_bb)
    b.position_at_end(exit_bb)
    b.ret_void()
    return entry_name


def emit_combine_store(
    builder: Any,
    module: ir.Module,
    ptr: Any,
    pos: Any,
    val: Any,
    dtype: np.dtype,
    kind: ReduceOpKind,
    tag: str,
    *,
    atomic: bool,
) -> None:
    i8 = ir.IntType(8)
    elem_ptr = builder.gep(ptr, [pos])
    if not atomic:
        raw_old = builder.load(elem_ptr)
        old_v = (
            builder.icmp_unsigned("!=", raw_old, ir.Constant(i8, 0))
            if is_bool_dtype(dtype)
            else raw_old
        )
        if kind == ReduceOpKind.SUM:
            comb = (
                builder.fadd(old_v, val)
                if is_float_dtype(dtype)
                else builder.add(old_v, val)
                if is_int_dtype(dtype)
                else builder.or_(old_v, val)
            )
        elif is_float_dtype(dtype):
            ty = dtype_to_llvm(dtype)
            intr_n = "llvm.maximum" if kind == ReduceOpKind.MAX else "llvm.minimum"
            intr = module.declare_intrinsic(intr_n, [ty], ir.FunctionType(ty, [ty, ty]))
            comb = builder.call(intr, [old_v, val])
        elif is_int_dtype(dtype):
            pred = ">" if kind == ReduceOpKind.MAX else "<"
            comb = builder.select(builder.icmp_signed(pred, val, old_v), val, old_v)
        else:
            comb = builder.or_(old_v, val) if kind == ReduceOpKind.MAX else builder.and_(old_v, val)
        builder.store(builder.zext(comb, i8) if is_bool_dtype(dtype) else comb, elem_ptr)
        return

    if kind == ReduceOpKind.SUM:
        if is_float_dtype(dtype):
            builder.atomic_rmw("fadd", elem_ptr, val, "monotonic")
        elif is_int_dtype(dtype):
            builder.atomic_rmw("add", elem_ptr, val, "monotonic")
        else:
            builder.atomic_rmw("or", elem_ptr, builder.zext(val, i8), "monotonic")
        return
    if is_int_dtype(dtype):
        builder.atomic_rmw("max" if kind == ReduceOpKind.MAX else "min", elem_ptr, val, "monotonic")
        return
    if is_bool_dtype(dtype):
        op = "or" if kind == ReduceOpKind.MAX else "and"
        builder.atomic_rmw(op, elem_ptr, builder.zext(val, i8), "monotonic")
        return

    fty = dtype_to_llvm(dtype)
    ity = ir.IntType(64) if dtype == np.dtype(np.float64) else ir.IntType(32)
    intr_n = "llvm.maximum" if kind == ReduceOpKind.MAX else "llvm.minimum"
    intr = module.declare_intrinsic(intr_n, [fty], ir.FunctionType(fty, [fty, fty]))
    int_ptr = builder.bitcast(elem_ptr, ity.as_pointer())
    init_bits = builder.load(int_ptr)
    pre_bb, fn = builder.block, builder.function
    loop_bb = fn.append_basic_block(f"{tag}_cl")
    try_bb = fn.append_basic_block(f"{tag}_ct")
    retry_bb = fn.append_basic_block(f"{tag}_cr")
    done_bb = fn.append_basic_block(f"{tag}_cd")
    builder.branch(loop_bb)
    builder.position_at_end(loop_bb)
    old_bits = builder.phi(ity)
    old_bits.add_incoming(init_bits, pre_bb)
    comb_bits = builder.bitcast(builder.call(intr, [builder.bitcast(old_bits, fty), val]), ity)
    builder.cbranch(builder.icmp_unsigned("==", comb_bits, old_bits), done_bb, try_bb)
    builder.position_at_end(try_bb)
    res = builder.cmpxchg(int_ptr, old_bits, comb_bits, "monotonic", "monotonic")
    builder.cbranch(builder.extract_value(res, 1), done_bb, retry_bb)
    builder.position_at_end(retry_bb)
    old_bits.add_incoming(builder.extract_value(res, 0), retry_bb)
    builder.branch(loop_bb)
    builder.position_at_end(done_bb)


def emit_batch_body_for_vars(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    stage: BatchLoop,
    kernel_ir: KernelIR,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_ptrs: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    loop_vars: list[Any],
    err_bounds_bb: ir.Block,
    *,
    atomic_accum: bool,
    thread_local_bufs: set[str],
) -> None:
    i64, i8 = ir.IntType(64), ir.IntType(8)
    z0, fn, tag = ir.Constant(i64, 0), builder.function, f"bl{stage.id}"
    load_vals: dict[int, Any] = {}

    def _load_v(ptr: Any, pos: Any, dt: np.dtype) -> Any:
        raw = builder.load(builder.gep(ptr, [pos]))
        return builder.icmp_unsigned("!=", raw, ir.Constant(i8, 0)) if is_bool_dtype(dt) else raw

    def _idx64(ptr: Any, pos: Any, dt: np.dtype) -> Any:
        raw = builder.load(builder.gep(ptr, [pos]))
        if dt == np.dtype(np.int32):
            return builder.sext(raw, i64)
        if dt == np.dtype(np.int64):
            return raw
        raise PDGCCompileError(f"Invalid index buffer dtype: {dt}")

    def _check_window(idx64: Any, lo_off: int, hi_off: int, tbl_name: str, lbl: str) -> None:
        first = specs[tbl_name].shape.dims[0]
        limit = sym_vals[first] if isinstance(first, SymDim) else ir.Constant(i64, int(first))
        lo = idx64 if lo_off == 0 else builder.add(idx64, ir.Constant(i64, lo_off))
        hi = builder.add(idx64, ir.Constant(i64, hi_off))
        bad = builder.or_(builder.icmp_signed("<", lo, z0), builder.icmp_signed(">", hi, limit))
        ok_bb = fn.append_basic_block(lbl)
        builder.cbranch(bad, err_bounds_bb, ok_bb)
        builder.position_at_end(ok_bb)

    def _strided_base(
        bname: str,
        dim_map: tuple[int | None, ...],
        inner_stride: int,
        base_offset: int,
        axis_strides: tuple[tuple[int, int], ...],
    ) -> Any:
        dmap = dim_map[1:] if bname in thread_local_bufs else dim_map
        base = batch_horner_offset(
            builder, stage.loop_dims, dmap, loop_vars, sym_vals, inner_stride
        )
        if base_offset != 0:
            base = builder.add(base, ir.Constant(i64, base_offset))
        for ax, st_v in axis_strides:
            term = (
                loop_vars[ax]
                if st_v == 1
                else builder.mul(loop_vars[ax], ir.Constant(i64, st_v))
            )
            base = builder.add(base, term)
        return base

    for ld_i, ld in enumerate(stage.loads):
        if isinstance(ld, ScalarLoad):
            for k, nid in enumerate(ld.node_ids):
                load_vals[nid] = _load_v(buf_ptrs[ld.buf_name], ir.Constant(i64, k), ld.dtype)
        elif isinstance(ld, DirectLoad):
            dmap = ld.dim_map[1:] if ld.buf_name in thread_local_bufs else ld.dim_map
            base = batch_horner_offset(
                builder, stage.loop_dims, dmap, loop_vars, sym_vals, prod(ld.inner_shape)
            )
            for k, nid in enumerate(ld.node_ids):
                load_vals[nid] = _load_v(
                    buf_ptrs[ld.buf_name], builder.add(base, ir.Constant(i64, k)), ld.dtype
                )
        elif isinstance(ld, StridedLoad):
            base = _strided_base(
                ld.buf_name, ld.dim_map, ld.batch_inner_stride, ld.base_offset, ld.axis_strides
            )
            for nid, coord in zip(ld.node_ids, np.ndindex(ld.inner_shape)):
                in_off = sum(c * s for c, s in zip(coord, ld.inner_strides))
                pos = base if in_off == 0 else builder.add(base, ir.Constant(i64, in_off))
                load_vals[nid] = _load_v(buf_ptrs[ld.buf_name], pos, ld.dtype)
        elif isinstance(ld, GatherLoad):
            tbl_ptr, t_in_sz = buf_ptrs[ld.table_name], prod(ld.table_inner_shape)
            idx_spec = specs[ld.idx_buf_name]
            loc = ld.idx_buf_name in thread_local_bufs
            idx_sh = HybridShape(idx_spec.shape.dims[1:]) if loc else idx_spec.shape
            idx_dm = ld.idx_dim_map[1:] if loc else ld.idx_dim_map
            idx_base = horner_offset(builder, idx_sh, idx_dm, loop_vars, sym_vals)
            cur = 0
            for p in range(prod(ld.idx_inner_shape)):
                pos_p = builder.add(idx_base, ir.Constant(i64, p))
                k64 = _idx64(buf_ptrs[ld.idx_buf_name], pos_p, idx_spec.dtype)
                _check_window(k64, 0, 1, ld.table_name, f"{tag}_g{ld_i}_{p}_ok")
                row = builder.mul(k64, ir.Constant(i64, t_in_sz))
                for j in range(t_in_sz):
                    load_vals[ld.node_ids[cur]] = _load_v(
                        tbl_ptr, builder.add(row, ir.Constant(i64, j)), ld.dtype
                    )
                    cur += 1
        else:
            assert isinstance(ld, GatherWindowLoad)
            tbl_ptr, t_in_sz = buf_ptrs[ld.table_name], prod(ld.table_inner_shape)
            base_spec = specs[ld.base_buf_name]
            loc = ld.base_buf_name in thread_local_bufs
            b_sh = HybridShape(base_spec.shape.dims[1:]) if loc else base_spec.shape
            b_dm = ld.base_dim_map[1:] if loc else ld.base_dim_map
            b_off = horner_offset(builder, b_sh, b_dm, loop_vars, sym_vals)
            b64 = _idx64(buf_ptrs[ld.base_buf_name], b_off, base_spec.dtype)
            _check_window(b64, ld.offset, ld.offset + ld.width, ld.table_name, f"{tag}_gw{ld_i}_ok")
            cur = 0
            for w in range(ld.width):
                row = builder.mul(
                    builder.add(b64, ir.Constant(i64, ld.offset + w)), ir.Constant(i64, t_in_sz)
                )
                for j in range(t_in_sz):
                    load_vals[ld.node_ids[cur]] = _load_v(
                        tbl_ptr, builder.add(row, ir.Constant(i64, j)), ld.dtype
                    )
                    cur += 1

    vals = emit_scalar_graph(
        builder, entry_builder, module, stage.body, load_vals, [], sym_vals, kernel_ir.custom_ops
    )

    for st_i, st in enumerate(stage.stores):
        ptr = buf_ptrs[st.buf_name]
        dmap = st.dim_map[1:] if st.buf_name in thread_local_bufs else st.dim_map
        base = batch_horner_offset(
            builder, stage.loop_dims, dmap, loop_vars, sym_vals, prod(st.inner_shape)
        )
        for k, nid in enumerate(st.node_ids):
            if nid is None:
                continue
            pos = builder.add(base, ir.Constant(i64, k))
            if st.accumulate:
                emit_combine_store(
                    builder, module, ptr, pos, vals[nid], st.dtype, ReduceOpKind.SUM,
                    f"{tag}_st{st_i}_{k}", atomic=atomic_accum,
                )
            else:
                out_v = builder.zext(vals[nid], i8) if is_bool_dtype(st.dtype) else vals[nid]
                builder.store(out_v, builder.gep(ptr, [pos]))

    for r_i, red in enumerate(stage.reductions):
        ptr = buf_ptrs[red.buf_name]
        dmap = red.out_dim_map[1:] if red.buf_name in thread_local_bufs else red.out_dim_map
        base = batch_horner_offset(
            builder, stage.loop_dims, dmap, loop_vars, sym_vals, prod(red.inner_shape)
        )
        for k, nid in enumerate(red.node_ids):
            if nid is not None:
                emit_combine_store(
                    builder, module, ptr, builder.add(base, ir.Constant(i64, k)), vals[nid],
                    red.dtype, red.kind, f"{tag}_rd{r_i}_{k}", atomic=atomic_accum,
                )

    for sc_i, sc in enumerate(stage.scatters):
        dst_ptr, t_in_sz, cur = buf_ptrs[sc.buf_name], prod(sc.table_inner_shape), 0
        if isinstance(sc, ScatterAdd):
            idx_spec = specs[sc.idx_buf_name]
            idx_base = horner_offset(builder, idx_spec.shape, sc.idx_dim_map, loop_vars, sym_vals)
            for p in range(prod(sc.idx_inner_shape)):
                pos_p = builder.add(idx_base, ir.Constant(i64, p))
                k64 = _idx64(buf_ptrs[sc.idx_buf_name], pos_p, idx_spec.dtype)
                _check_window(k64, 0, 1, sc.buf_name, f"{tag}_sc{sc_i}_{p}_ok")
                row = builder.mul(k64, ir.Constant(i64, t_in_sz))
                for j in range(t_in_sz):
                    nid = sc.node_ids[cur]
                    if nid is not None:
                        emit_combine_store(
                            builder, module, dst_ptr, builder.add(row, ir.Constant(i64, j)),
                            vals[nid], sc.dtype, ReduceOpKind.SUM, f"{tag}_sa{sc_i}_{cur}",
                            atomic=atomic_accum,
                        )
                    cur += 1
        else:
            base_spec = specs[sc.base_buf_name]
            b_off = horner_offset(builder, base_spec.shape, sc.base_dim_map, loop_vars, sym_vals)
            b64 = _idx64(buf_ptrs[sc.base_buf_name], b_off, base_spec.dtype)
            _check_window(b64, sc.offset, sc.offset + sc.width, sc.buf_name, f"{tag}_sw{sc_i}_ok")
            for w in range(sc.width):
                row = builder.mul(
                    builder.add(b64, ir.Constant(i64, sc.offset + w)), ir.Constant(i64, t_in_sz)
                )
                for j in range(t_in_sz):
                    nid = sc.node_ids[cur]
                    if nid is not None:
                        emit_combine_store(
                            builder, module, dst_ptr, builder.add(row, ir.Constant(i64, j)),
                            vals[nid], sc.dtype, ReduceOpKind.SUM, f"{tag}_saw{sc_i}_{cur}",
                            atomic=atomic_accum,
                        )
                    cur += 1

    for ss_i, ss in enumerate(stage.strided_stores):
        ptr = buf_ptrs[ss.buf_name]
        base = _strided_base(
            ss.buf_name, ss.dim_map, ss.batch_inner_stride, ss.base_offset, ss.axis_strides
        )
        for k, (nid, coord) in enumerate(zip(ss.node_ids, np.ndindex(ss.inner_shape))):
            if nid is None:
                continue
            in_off = sum(c * s for c, s in zip(coord, ss.inner_strides))
            pos = base if in_off == 0 else builder.add(base, ir.Constant(i64, in_off))
            if ss.accumulate:
                emit_combine_store(
                    builder, module, ptr, pos, vals[nid], ss.dtype, ReduceOpKind.SUM,
                    f"{tag}_ss{ss_i}_{k}", atomic=atomic_accum,
                )
            else:
                out_v = builder.zext(vals[nid], i8) if is_bool_dtype(ss.dtype) else vals[nid]
                builder.store(out_v, builder.gep(ptr, [pos]))


def detect_fused_batched_scan(stage: ScanStage) -> SymDim | None:
    bk = stage.body_kernel
    if not bk.stages:
        return None
    s0 = bk.stages[0]
    if not isinstance(s0, (BatchLoop, SmallLinalgStage)) or not s0.loop_dims:
        return None
    if not isinstance(s0.loop_dims[0], SymDim):
        return None
    batch_dim = s0.loop_dims[0]

    n_carry = len(stage.init_bufs)
    bk_specs: dict[str, BufferSpec | WorkspaceBuf] = {
        sp.name: sp for sp in (*bk.inputs, *bk.outputs, *bk.workspaces)
    }
    for sp in (*bk.inputs[:n_carry], *bk.outputs):
        if not sp.shape.dims or sp.shape.dims[0] != batch_dim:
            return None
    for bws in bk.workspaces:
        if not bws.per_thread_scratch and (not bws.shape.dims or bws.shape.dims[0] != batch_dim):
            return None

    per_batch = (
        {sp.name for sp in bk.inputs[:n_carry]}
        | {sp.name for sp in bk.outputs}
        | {ws.name for ws in bk.workspaces if not ws.per_thread_scratch}
    )

    for bs in bk.stages:
        if isinstance(bs, BatchLoop):
            validate_batch_loop(bs)
            if not bs.loop_dims or bs.loop_dims[0] != batch_dim or bs.scatters:
                return None
            for ld in bs.loads:
                if isinstance(ld, ScalarLoad) and ld.buf_name in per_batch:
                    return None
                if isinstance(ld, (DirectLoad, StridedLoad)) and ld.buf_name in per_batch:
                    if not ld.dim_map or ld.dim_map[0] != 0:
                        return None
                if isinstance(ld, (GatherLoad, GatherWindowLoad)):
                    idx_b = ld.idx_buf_name if isinstance(ld, GatherLoad) else ld.base_buf_name
                    idx_dm = ld.idx_dim_map if isinstance(ld, GatherLoad) else ld.base_dim_map
                    if ld.table_name in per_batch:
                        return None
                    if idx_b in per_batch and (not idx_dm or idx_dm[0] != 0):
                        return None
            for bname, dmap in (
                *((st.buf_name, st.dim_map) for st in bs.stores),
                *((r.buf_name, r.out_dim_map) for r in bs.reductions),
                *((ss.buf_name, ss.dim_map) for ss in bs.strided_stores),
            ):
                if not dmap or dmap[0] != 0 or bk_specs[bname].shape.dims[0] != batch_dim:
                    return None
        elif isinstance(bs, SmallLinalgStage):
            if not bs.loop_dims or bs.loop_dims[0] != batch_dim:
                return None
            if not bs.output_dim_map or bs.output_dim_map[0] != 0:
                return None
            if bk_specs[bs.output_buf].shape.dims[0] != batch_dim:
                return None
            for bname, dmap in zip(bs.input_bufs, bs.input_dim_maps):
                if bname in per_batch and (not dmap or dmap[0] != 0):
                    return None
        else:
            return None
    return batch_dim


__all__ = [
    "validate_batch_loop",
    "emit_global_tid",
    "decode_flat_index",
    "emit_set_status",
    "reduce_identity_mem_const",
    "emit_fill_kernel",
    "emit_combine_store",
    "emit_batch_body_for_vars",
    "detect_fused_batched_scan",
]
