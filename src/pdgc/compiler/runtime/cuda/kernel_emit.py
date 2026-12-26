from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from math import prod
from typing import Any

import llvmlite.ir as ir

from ....exceptions import PDGCCompileError
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import (
    BatchLoop,
    BatchPermuteStage,
    BufferSpec,
    GatherLoad,
    GatherWindowLoad,
    KernelIR,
    ReduceOpKind,
    ScanStage,
    ScatterAdd,
    SmallLinalgKind,
    SmallLinalgStage,
    WorkspaceBuf,
)
from ..abi import KernelStatus
from ..llvm._batch_loop_emit import horner_offset, shape_elem_count
from ..llvm._ir_kit import emit_counted_loop
from ..llvm._linalg_emit import emit_small_linalg_body
from ..llvm.scalar_emit import dtype_to_llvm, dtype_to_mem_llvm
from ._kernel_ops import (
    decode_flat_index,
    detect_fused_batched_scan,
    emit_batch_body_for_vars,
    emit_fill_kernel,
    emit_global_tid,
    emit_set_status,
    reduce_identity_mem_const,
    validate_batch_loop,
)


@dataclass(frozen=True)
class CUDAInitOp:
    buf_name: str
    kind: ReduceOpKind
    fill_kernel_name: str | None


@dataclass(frozen=True)
class CUDALaunchOp:
    entry_name: str
    grid_dims: tuple[SymDim | int, ...]
    arg_syms: tuple[SymDim, ...]
    arg_bufs: tuple[str, ...]


@dataclass(frozen=True)
class CUDAScanOp:
    stage_id: int
    length_dim: int | SymDim
    reverse: bool
    init_bufs: tuple[str, ...]
    xs_bufs: tuple[str, ...]
    env_bufs: tuple[str, ...]
    carry_out_bufs: tuple[str, ...]
    carry_tmp_bufs: tuple[str, ...]
    y_out_bufs: tuple[str, ...]
    body_ws_start_buf: str | None
    body_ws_bufs: tuple[str, ...]
    body_plan: CUDAKernelPlan


CUDAStageOp = CUDAInitOp | CUDALaunchOp | CUDAScanOp


@dataclass(frozen=True)
class CUDAKernelPlan:
    kernel_ir: KernelIR
    specs: dict[str, BufferSpec | WorkspaceBuf]
    entry_names: tuple[str, ...]
    ops: tuple[CUDAStageOp, ...]


def _open_flat_kernel(
    module: ir.Module,
    entry_name: str,
    arg_syms: tuple[SymDim, ...],
    arg_bufs: tuple[str, ...],
    specs: dict[str, BufferSpec | WorkspaceBuf],
    grid_dims: tuple[SymDim | int, ...],
) -> tuple[Any, Any, Any, dict[SymDim, Any], dict[str, Any], Any, ir.Block, ir.Block]:
    i64 = ir.IntType(64)
    i8p, i32p = ir.IntType(8).as_pointer(), ir.IntType(32).as_pointer()
    arg_tys: tuple[ir.Type, ...] = (
        *(i64 for _ in arg_syms),
        *(i8p for _ in arg_bufs),
        i8p,
        i32p,
    )
    fn = ir.Function(module, ir.FunctionType(ir.VoidType(), arg_tys), name=entry_name)
    fn.calling_convention = "ptx_kernel"

    entry_bb = fn.append_basic_block("entry")
    body_bb = fn.append_basic_block("body_start")
    run_bb = fn.append_basic_block("run")
    exit_bb = fn.append_basic_block("exit")

    entry_builder: Any = ir.IRBuilder(entry_bb)
    builder: Any = ir.IRBuilder(body_bb)
    ir.IRBuilder(exit_bb).ret_void()

    sym_vals = {sym: fn.args[i] for i, sym in enumerate(arg_syms)}
    buf_base = len(arg_syms)
    buf_ptrs = {
        b: builder.bitcast(fn.args[buf_base + i], dtype_to_mem_llvm(specs[b].dtype).as_pointer())
        for i, b in enumerate(arg_bufs)
    }
    status_ptr = fn.args[buf_base + len(arg_bufs) + 1]

    tid = emit_global_tid(builder, module)
    total: Any = ir.Constant(i64, 1)
    for d in grid_dims:
        d_len = sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        total = builder.mul(total, d_len)
    builder.cbranch(builder.icmp_signed("<", tid, total), run_bb, exit_bb)
    builder.position_at_end(run_bb)
    return entry_builder, builder, tid, sym_vals, buf_ptrs, status_ptr, body_bb, exit_bb


def _emit_err_block(fn: ir.Function, name: str, status_ptr: Any, status: KernelStatus) -> ir.Block:
    bb = fn.append_basic_block(name)
    eb: Any = ir.IRBuilder(bb)
    emit_set_status(eb, status_ptr, status)
    eb.ret_void()
    return bb


def _emit_batch_loop_kernel(
    module: ir.Module,
    entry_name: str,
    stage: BatchLoop,
    kernel_ir: KernelIR,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    arg_syms: tuple[SymDim, ...],
    arg_bufs: tuple[str, ...],
) -> None:
    eb, b, tid, sym_vals, buf_ptrs, status_ptr, body_bb, exit_bb = _open_flat_kernel(
        module, entry_name, arg_syms, arg_bufs, specs, stage.loop_dims
    )
    err_bb = _emit_err_block(b.function, "err_bounds", status_ptr, KernelStatus.ERR_BOUNDS)
    lvars = decode_flat_index(b, tid, stage.loop_dims, sym_vals)
    emit_batch_body_for_vars(
        b, eb, module, stage, kernel_ir, specs, buf_ptrs, sym_vals, lvars, err_bb,
        atomic_accum=True, thread_local_bufs=set(),
    )
    b.branch(exit_bb)
    eb.branch(body_bb)


def _emit_small_linalg_kernel(
    module: ir.Module,
    entry_name: str,
    stage: SmallLinalgStage,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    arg_syms: tuple[SymDim, ...],
    arg_bufs: tuple[str, ...],
) -> None:
    eb, b, tid, sym_vals, buf_ptrs, status_ptr, body_bb, exit_bb = _open_flat_kernel(
        module, entry_name, arg_syms, arg_bufs, specs, stage.loop_dims
    )
    err_bb = _emit_err_block(b.function, "err_numeric", status_ptr, KernelStatus.ERR_NUMERIC)
    work_ptr: Any = None
    if stage.kind == SmallLinalgKind.LU_SOLVE:
        n_lu = stage.input_inner_shapes[0][0]
        work_ptr = eb.alloca(dtype_to_llvm(stage.dtype), size=max(n_lu * n_lu, 1))

    lvars = decode_flat_index(b, tid, stage.loop_dims, sym_vals)
    in_ptrs = [
        b.gep(buf_ptrs[bn], [horner_offset(b, specs[bn].shape, dm, lvars, sym_vals)])
        for bn, dm in zip(stage.input_bufs, stage.input_dim_maps)
    ]
    out_sh = specs[stage.output_buf].shape
    out_off = horner_offset(b, out_sh, stage.output_dim_map, lvars, sym_vals)
    out_ptr = b.gep(buf_ptrs[stage.output_buf], [out_off])
    emit_small_linalg_body(b, eb, module, stage, in_ptrs, out_ptr, err_bb, work_ptr=work_ptr)
    b.branch(exit_bb)
    eb.branch(body_bb)


def _emit_batch_permute_kernel(
    module: ir.Module,
    entry_name: str,
    stage: BatchPermuteStage,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    arg_syms: tuple[SymDim, ...],
    arg_bufs: tuple[str, ...],
) -> None:
    i64 = ir.IntType(64)
    dst_dims = tuple(stage.src_batch_dims[p] for p in stage.perm)
    eb, b, tid, sym_vals, buf_ptrs, _status_ptr, body_bb, exit_bb = _open_flat_kernel(
        module, entry_name, arg_syms, arg_bufs, specs, dst_dims
    )
    src_ptr, dst_ptr = buf_ptrs[stage.src_buf], buf_ptrs[stage.dst_buf]
    inner_sz = prod(stage.inner_shape)
    dst_ivs = decode_flat_index(b, tid, dst_dims, sym_vals)
    src_lens = [
        sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        for d in stage.src_batch_dims
    ]
    z0 = ir.Constant(i64, 0)
    src_coords: list[Any] = [z0] * len(stage.perm)
    for dst_ax, src_ax in enumerate(stage.perm):
        src_coords[src_ax] = dst_ivs[dst_ax]
    src_off: Any = z0
    for sc, ln in zip(src_coords, src_lens):
        src_off = b.add(b.mul(src_off, ln), sc)
    c_in = ir.Constant(i64, inner_sz)
    src_off, dst_off = b.mul(src_off, c_in), b.mul(tid, c_in)
    with emit_counted_loop(b, 0, inner_sz, 1, f"perm{stage.id}_in") as kv:
        b.store(
            b.load(b.gep(src_ptr, [b.add(src_off, kv)])),
            b.gep(dst_ptr, [b.add(dst_off, kv)]),
        )
    b.branch(exit_bb)
    eb.branch(body_bb)


def _emit_fused_batched_scan_kernel(
    module: ir.Module,
    entry_name: str,
    stage: ScanStage,
    batch_dim: SymDim,
    outer_specs: dict[str, BufferSpec | WorkspaceBuf],
    arg_syms: tuple[SymDim, ...],
    arg_bufs: tuple[str, ...],
) -> None:
    i64 = ir.IntType(64)
    eb, b, b_iv, sym_vals, outer_ptrs, status_ptr, body_bb, exit_bb = _open_flat_kernel(
        module, entry_name, arg_syms, arg_bufs, outer_specs, (batch_dim,)
    )
    err_b_bb = _emit_err_block(b.function, "err_bounds", status_ptr, KernelStatus.ERR_BOUNDS)
    err_n_bb = _emit_err_block(b.function, "err_numeric", status_ptr, KernelStatus.ERR_NUMERIC)

    bk = stage.body_kernel
    bk_specs: dict[str, BufferSpec | WorkspaceBuf] = {
        sp.name: sp for sp in (*bk.inputs, *bk.outputs, *bk.workspaces)
    }
    n_carry, n_xs, tag = len(stage.init_bufs), len(stage.xs_bufs), f"fsc{stage.id}"
    bk_ptrs: dict[str, Any] = {}
    local_bufs: set[str] = set()
    carry_slots: list[tuple[bool, Any, Any, Any, Any]] = []

    for k, (ibuf, obuf, tbuf) in enumerate(
        zip(stage.init_bufs, stage.carry_out_bufs, stage.carry_tmp_bufs)
    ):
        sp = outer_specs[ibuf]
        tail_dims = sp.shape.dims[1:]
        static_tail = [d for d in tail_dims if isinstance(d, int)]
        in_name, out_name = bk.inputs[k].name, bk.outputs[k].name
        if len(static_tail) == len(tail_dims) and prod(static_tail) <= 256:
            c_elems = prod(static_tail)
            mty = dtype_to_mem_llvm(sp.dtype)
            cur_p = eb.alloca(mty, size=max(c_elems, 1))
            nxt_p = eb.alloca(mty, size=max(c_elems, 1))
            bk_ptrs[in_name], bk_ptrs[out_name] = cur_p, nxt_p
            local_bufs.update((in_name, out_name))
            c_cnt = ir.Constant(i64, c_elems)
            b_off = b.mul(b_iv, c_cnt)
            with emit_counted_loop(b, 0, c_cnt, 1, f"{tag}_ci{k}") as ci:
                b.store(b.load(b.gep(outer_ptrs[ibuf], [b.add(b_off, ci)])), b.gep(cur_p, [ci]))
            carry_slots.append((True, cur_p, nxt_p, outer_ptrs[obuf], c_cnt))
        else:
            t_cnt = shape_elem_count(b, HybridShape(tail_dims), sym_vals)
            b_off = b.mul(b_iv, t_cnt)
            with emit_counted_loop(b, 0, t_cnt, 1, f"{tag}_ci{k}") as ci:
                pos = b.add(b_off, ci)
                b.store(b.load(b.gep(outer_ptrs[ibuf], [pos])), b.gep(outer_ptrs[obuf], [pos]))
            bk_ptrs[in_name], bk_ptrs[out_name] = outer_ptrs[obuf], outer_ptrs[tbuf]
            carry_slots.append((False, outer_ptrs[obuf], outer_ptrs[tbuf], outer_ptrs[obuf], t_cnt))

    for k, ebuf in enumerate(stage.env_bufs):
        bk_ptrs[bk.inputs[n_carry + n_xs + k].name] = outer_ptrs[ebuf]
    for bws, outer_bws in zip(bk.workspaces, stage.body_ws_bufs):
        if not bws.per_thread_scratch:
            bk_ptrs[bws.name] = outer_ptrs[outer_bws]

    xs_strides = [
        shape_elem_count(b, HybridShape(outer_specs[xb].shape.dims[1:]), sym_vals)
        for xb in stage.xs_bufs
    ]
    y_strides = [
        shape_elem_count(b, HybridShape(outer_specs[yb].shape.dims[1:]), sym_vals)
        for yb in stage.y_out_bufs
    ]
    t_len = (
        sym_vals[stage.length_dim]
        if isinstance(stage.length_dim, SymDim)
        else ir.Constant(i64, int(stage.length_dim))
    )
    lu_works = {
        bs.id: eb.alloca(dtype_to_llvm(bs.dtype), size=max(bs.input_inner_shapes[0][0] ** 2, 1))
        for bs in bk.stages
        if isinstance(bs, SmallLinalgStage) and bs.kind == SmallLinalgKind.LU_SOLVE
    }

    def _init_slice(bname: str, kind: ReduceOpKind, init_tag: str) -> None:
        sp_b = bk_specs[bname]
        tail_el = shape_elem_count(b, HybridShape(sp_b.shape.dims[1:]), sym_vals)
        base_off = ir.Constant(i64, 0) if bname in local_bufs else b.mul(b_iv, tail_el)
        iv_c = reduce_identity_mem_const(sp_b.dtype, kind)
        with emit_counted_loop(b, 0, tail_el, 1, init_tag) as kv:
            b.store(iv_c, b.gep(bk_ptrs[bname], [b.add(base_off, kv)]))

    with emit_counted_loop(b, 0, t_len, 1, f"{tag}_t") as step_iv:
        idx_v = b.sub(b.sub(t_len, ir.Constant(i64, 1)), step_iv) if stage.reverse else step_iv
        for i, (xb, st_el) in enumerate(zip(stage.xs_bufs, xs_strides)):
            bk_ptrs[bk.inputs[n_carry + i].name] = b.gep(outer_ptrs[xb], [b.mul(idx_v, st_el)])
        for j, (yb, st_el) in enumerate(zip(stage.y_out_bufs, y_strides)):
            bk_ptrs[bk.outputs[n_carry + j].name] = b.gep(outer_ptrs[yb], [b.mul(idx_v, st_el)])

        step_written: set[str] = set()
        for wi, bws in enumerate(bk.workspaces):
            if bws.zero_init and not bws.per_thread_scratch:
                _init_slice(bws.name, ReduceOpKind.SUM, f"{tag}_wz{wi}")
                step_written.add(bws.name)

        for bs in bk.stages:
            if isinstance(bs, BatchLoop):
                for ri, red in enumerate(bs.reductions):
                    if red.buf_name not in step_written or red.kind != ReduceOpKind.SUM:
                        _init_slice(red.buf_name, red.kind, f"{tag}_s{bs.id}_r{ri}")
                        step_written.add(red.buf_name)
                for zi, bname in enumerate(
                    (
                        *(st.buf_name for st in bs.stores if st.accumulate),
                        *(ss.buf_name for ss in bs.strided_stores),
                    )
                ):
                    if bname not in step_written:
                        _init_slice(bname, ReduceOpKind.SUM, f"{tag}_s{bs.id}_z{zi}")
                        step_written.add(bname)
                with ExitStack() as stack:
                    lvars: list[Any] = [b_iv]
                    for ax, sd in enumerate(bs.loop_dims[1:], start=1):
                        end_v = (
                            sym_vals[sd] if isinstance(sd, SymDim) else ir.Constant(i64, int(sd))
                        )
                        lp = emit_counted_loop(b, 0, end_v, 1, f"{tag}_s{bs.id}_l{ax}")
                        lvars.append(stack.enter_context(lp))
                    emit_batch_body_for_vars(
                        b, eb, module, bs, bk, bk_specs, bk_ptrs, sym_vals, lvars, err_b_bb,
                        atomic_accum=False, thread_local_bufs=local_bufs,
                    )
                step_written.update(st.buf_name for st in bs.stores)
            else:
                assert isinstance(bs, SmallLinalgStage)
                with ExitStack() as stack:
                    lvars = [b_iv]
                    for ax, sd in enumerate(bs.loop_dims[1:], start=1):
                        lp = emit_counted_loop(b, 0, sym_vals[sd], 1, f"{tag}_la{bs.id}_l{ax}")
                        lvars.append(stack.enter_context(lp))
                    in_ptrs = []
                    for bn, dm in zip(bs.input_bufs, bs.input_dim_maps):
                        loc = bn in local_bufs
                        sp_i = bk_specs[bn].shape
                        sh_i = HybridShape(sp_i.dims[1:]) if loc else sp_i
                        off_i = horner_offset(b, sh_i, dm[1:] if loc else dm, lvars, sym_vals)
                        in_ptrs.append(b.gep(bk_ptrs[bn], [off_i]))
                    out_loc = bs.output_buf in local_bufs
                    sp_o = bk_specs[bs.output_buf].shape
                    sh_o = HybridShape(sp_o.dims[1:]) if out_loc else sp_o
                    dm_o = bs.output_dim_map[1:] if out_loc else bs.output_dim_map
                    out_off = horner_offset(b, sh_o, dm_o, lvars, sym_vals)
                    out_p = b.gep(bk_ptrs[bs.output_buf], [out_off])
                    emit_small_linalg_body(
                        b, eb, module, bs, in_ptrs, out_p, err_n_bb, work_ptr=lu_works.get(bs.id)
                    )
                step_written.add(bs.output_buf)

        for k, (is_loc, cur_p, nxt_p, _out_p, c_cnt) in enumerate(carry_slots):
            b_off = ir.Constant(i64, 0) if is_loc else b.mul(b_iv, c_cnt)
            with emit_counted_loop(b, 0, c_cnt, 1, f"{tag}_cu{k}") as ci:
                pos = ci if is_loc else b.add(b_off, ci)
                b.store(b.load(b.gep(nxt_p, [pos])), b.gep(cur_p, [pos]))

    for k, (is_loc, cur_p, _nxt_p, out_p, c_cnt) in enumerate(carry_slots):
        if is_loc:
            b_off = b.mul(b_iv, c_cnt)
            with emit_counted_loop(b, 0, c_cnt, 1, f"{tag}_co{k}") as ci:
                b.store(b.load(b.gep(cur_p, [ci])), b.gep(out_p, [b.add(b_off, ci)]))
    b.branch(exit_bb)
    eb.branch(body_bb)


def _emit_plan_into_module(
    module: ir.Module,
    kernel_ir: KernelIR,
    prefix: str,
    entry_names: list[str],
    entry_seen: set[str],
) -> CUDAKernelPlan:
    specs: dict[str, BufferSpec | WorkspaceBuf] = {
        sp.name: sp for sp in (*kernel_ir.inputs, *kernel_ir.outputs, *kernel_ir.workspaces)
    }
    ops: list[CUDAStageOp] = []
    written_bufs: set[str] = set()
    arg_syms = kernel_ir.sym_dims

    def reg_entry(name: str) -> None:
        if name not in entry_seen:
            entry_seen.add(name)
            entry_names.append(name)

    for ws in kernel_ir.workspaces:
        if ws.zero_init:
            ops.append(CUDAInitOp(ws.name, ReduceOpKind.SUM, None))
            written_bufs.add(ws.name)

    for stage in kernel_ir.stages:
        if isinstance(stage, BatchLoop):
            validate_batch_loop(stage)
            for red in stage.reductions:
                if red.buf_name not in written_bufs or red.kind != ReduceOpKind.SUM:
                    if red.kind == ReduceOpKind.SUM:
                        ops.append(CUDAInitOp(red.buf_name, ReduceOpKind.SUM, None))
                    else:
                        fname = emit_fill_kernel(module, specs[red.buf_name].dtype, red.kind)
                        reg_entry(fname)
                        ops.append(CUDAInitOp(red.buf_name, red.kind, fname))
                    written_bufs.add(red.buf_name)
            for bname in (
                *(st.buf_name for st in stage.stores if st.accumulate),
                *(sc.buf_name for sc in stage.scatters),
                *(ss.buf_name for ss in stage.strided_stores),
            ):
                if bname not in written_bufs:
                    ops.append(CUDAInitOp(bname, ReduceOpKind.SUM, None))
                    written_bufs.add(bname)
            raw_bufs: list[str] = []
            for ld in stage.loads:
                if isinstance(ld, GatherLoad):
                    raw_bufs.extend((ld.table_name, ld.idx_buf_name))
                elif isinstance(ld, GatherWindowLoad):
                    raw_bufs.extend((ld.table_name, ld.base_buf_name))
                else:
                    raw_bufs.append(ld.buf_name)
            raw_bufs.extend(st.buf_name for st in stage.stores)
            raw_bufs.extend(r.buf_name for r in stage.reductions)
            for sc in stage.scatters:
                idx_b = sc.idx_buf_name if isinstance(sc, ScatterAdd) else sc.base_buf_name
                raw_bufs.extend((sc.buf_name, idx_b))
            raw_bufs.extend(ss.buf_name for ss in stage.strided_stores)
            arg_bufs = tuple(dict.fromkeys(raw_bufs))
            entry = f"{prefix}_bl{stage.id}"
            _emit_batch_loop_kernel(module, entry, stage, kernel_ir, specs, arg_syms, arg_bufs)
            reg_entry(entry)
            ops.append(CUDALaunchOp(entry, stage.loop_dims, arg_syms, arg_bufs))
            written_bufs.update(st.buf_name for st in stage.stores)

        elif isinstance(stage, SmallLinalgStage):
            arg_bufs = tuple(dict.fromkeys((*stage.input_bufs, stage.output_buf)))
            entry = f"{prefix}_la{stage.id}"
            _emit_small_linalg_kernel(module, entry, stage, specs, arg_syms, arg_bufs)
            reg_entry(entry)
            ops.append(CUDALaunchOp(entry, stage.loop_dims, arg_syms, arg_bufs))
            written_bufs.add(stage.output_buf)

        elif isinstance(stage, BatchPermuteStage):
            dst_dims = tuple(stage.src_batch_dims[p] for p in stage.perm)
            if prod(stage.inner_shape) > 0:
                entry = f"{prefix}_pm{stage.id}"
                arg_bufs = (stage.src_buf, stage.dst_buf)
                _emit_batch_permute_kernel(module, entry, stage, specs, arg_syms, arg_bufs)
                reg_entry(entry)
                ops.append(CUDALaunchOp(entry, dst_dims, arg_syms, arg_bufs))
            written_bufs.add(stage.dst_buf)

        elif isinstance(stage, ScanStage):
            batch_dim = detect_fused_batched_scan(stage)
            if batch_dim is not None:
                arg_bufs = tuple(
                    dict.fromkeys(
                        (
                            *stage.init_bufs, *stage.xs_bufs, *stage.env_bufs,
                            *stage.carry_out_bufs, *stage.carry_tmp_bufs,
                            *stage.y_out_bufs, *stage.body_ws_bufs,
                        )
                    )
                )
                entry = f"{prefix}_fscan{stage.id}"
                _emit_fused_batched_scan_kernel(
                    module, entry, stage, batch_dim, specs, arg_syms, arg_bufs
                )
                reg_entry(entry)
                ops.append(CUDALaunchOp(entry, (batch_dim,), arg_syms, arg_bufs))
            else:
                body_plan = _emit_plan_into_module(
                    module, stage.body_kernel, f"{prefix}_sc{stage.id}", entry_names, entry_seen
                )
                ops.append(
                    CUDAScanOp(
                        stage.id, stage.length_dim, stage.reverse,
                        stage.init_bufs, stage.xs_bufs, stage.env_bufs,
                        stage.carry_out_bufs, stage.carry_tmp_bufs, stage.y_out_bufs,
                        stage.body_ws_start_buf, stage.body_ws_bufs, body_plan,
                    )
                )
            written_bufs.update(stage.carry_out_bufs)
            written_bufs.update(stage.y_out_bufs)
        else:
            raise PDGCCompileError(f"Unsupported KernelStage: {type(stage).__qualname__}")

    return CUDAKernelPlan(kernel_ir, specs, tuple(entry_names), tuple(ops))


def emit_cuda_kernel_module(kernel_ir: KernelIR) -> tuple[ir.Module, CUDAKernelPlan]:
    module = ir.Module(name=f"pdgc_cuda_{kernel_ir.name}")
    module.triple = "nvptx64-nvidia-cuda"
    entry_names: list[str] = []
    entry_seen: set[str] = set()
    plan = _emit_plan_into_module(module, kernel_ir, kernel_ir.name, entry_names, entry_seen)
    if not entry_names:
        i8p, i32p = ir.IntType(8).as_pointer(), ir.IntType(32).as_pointer()
        noop_name = f"{kernel_ir.name}_noop"
        fn = ir.Function(module, ir.FunctionType(ir.VoidType(), (i8p, i32p)), name=noop_name)
        fn.calling_convention = "ptx_kernel"
        ir.IRBuilder(fn.append_basic_block("entry")).ret_void()
        entry_names.append(noop_name)
        plan = CUDAKernelPlan(plan.kernel_ir, plan.specs, tuple(entry_names), plan.ops)
    return module, plan


__all__ = [
    "CUDAInitOp",
    "CUDALaunchOp",
    "CUDAScanOp",
    "CUDAStageOp",
    "CUDAKernelPlan",
    "emit_cuda_kernel_module",
]
