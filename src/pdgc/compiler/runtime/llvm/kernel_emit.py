from __future__ import annotations

from typing import Any

import llvmlite.ir as ir

from ....exceptions import PDGCCompileError
from ....typing.shapes import SymDim
from ...ir.kernel_ir import (
    BatchLoop,
    BatchPermuteStage,
    BufferSpec,
    GatherBound,
    KernelIR,
    ScalarGraph,
    ScanStage,
    SmallLinalgStage,
    WorkspaceBuf,
)
from ...ir.tensor_ir import ScalarOp
from ..abi import KernelStatus
from ._batch_loop_emit import emit_batch_loop, emit_bounds_check, horner_offset, shape_elem_count
from ._ir_kit import WorkspaceLayoutBuilder
from ._linalg_emit import emit_batch_permute, emit_small_linalg_body
from ._scan_emit import emit_scan_stage
from .scalar_emit import dtype_to_mem_llvm


def range_entry_name(name: str) -> str:
    return f"{name}_range"


def _graph_has_opaque(graph: ScalarGraph) -> bool:
    stack = [graph]
    while stack:
        cur = stack.pop()
        if any(n.op == ScalarOp.OPAQUE_CALL for n in cur.nodes):
            return True
        for reg in cur.regions:
            stack.append(reg.true_graph)
            stack.append(reg.false_graph)
    return False


def has_range_entry(kernel_ir: KernelIR) -> bool:
    if len(kernel_ir.stages) != 1:
        return False
    if any(not ws.per_thread_scratch for ws in kernel_ir.workspaces):
        return False
    stage = kernel_ir.stages[0]
    if isinstance(stage, BatchLoop):
        return bool(
            stage.parallelizable
            and stage.loop_dims
            and not stage.reductions
            and not stage.scatters
            and not stage.sparse_accums
            and not stage.csc_accums
            and not stage.strided_stores
            and stage.stores
            and all((not st.accumulate) and (0 in st.dim_map) for st in stage.stores)
            and not _graph_has_opaque(stage.body)
        )
    if isinstance(stage, SmallLinalgStage):
        return bool(stage.loop_dims and 0 in stage.output_dim_map and not stage.use_blas)
    return False


def _emit_small_linalg_stage(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    stage: SmallLinalgStage,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_ptrs: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    err_numeric_bb: ir.Block,
    *,
    outer_range: tuple[Any, Any] | None = None,
) -> None:
    i64 = ir.IntType(64)
    fn = builder.function
    axis0_start: Any = ir.Constant(i64, 0)
    axis0_end: Any = sym_vals[stage.loop_dims[0]] if stage.loop_dims else ir.Constant(i64, 0)
    if outer_range is not None:
        axis0_start, axis0_end = outer_range

    skip_bb: ir.Block | None = None
    if stage.loop_dims:
        skip_bb = fn.append_basic_block(f"la{stage.id}_skip")
        run_bb = fn.append_basic_block(f"la{stage.id}_run")
        hz: Any = builder.icmp_signed(">=", axis0_start, axis0_end)
        for sd in stage.loop_dims[1:]:
            hz = builder.or_(hz, builder.icmp_signed("<=", sym_vals[sd], ir.Constant(i64, 0)))
        builder.cbranch(hz, skip_bb, run_bb)
        builder.position_at_end(run_bb)

    lvars: list[Any] = []
    ibbs: list[ir.Block] = []
    dbbs: list[ir.Block] = []
    for axis, sd in enumerate(stage.loop_dims):
        start_v = axis0_start if axis == 0 else ir.Constant(i64, 0)
        end_v = axis0_end if axis == 0 else sym_vals[sd]
        pre = builder.block
        cbb = fn.append_basic_block(f"la{stage.id}_l{axis}_c")
        bbb = fn.append_basic_block(f"la{stage.id}_l{axis}_b")
        ibb = fn.append_basic_block(f"la{stage.id}_l{axis}_i")
        dbb = fn.append_basic_block(f"la{stage.id}_l{axis}_d")
        builder.branch(cbb)
        builder.position_at_end(cbb)
        iv = builder.phi(i64)
        iv.add_incoming(start_v, pre)
        builder.cbranch(builder.icmp_signed("<", iv, end_v), bbb, dbb)
        builder.position_at_end(ibb)
        iv.add_incoming(builder.add(iv, ir.Constant(i64, 1)), ibb)
        builder.branch(cbb)
        builder.position_at_end(bbb)
        lvars.append(iv)
        ibbs.append(ibb)
        dbbs.append(dbb)

    in_elem_ptrs = [
        builder.gep(
            buf_ptrs[bname],
            [horner_offset(builder, specs[bname].shape, dmap, lvars, sym_vals)],
        )
        for bname, dmap in zip(stage.input_bufs, stage.input_dim_maps)
    ]
    out_sh = specs[stage.output_buf].shape
    out_off = horner_offset(builder, out_sh, stage.output_dim_map, lvars, sym_vals)
    out_elem_ptr = builder.gep(buf_ptrs[stage.output_buf], [out_off])
    work_ptr = buf_ptrs[stage.work_buf] if stage.work_buf is not None else None
    ipiv_ptr = buf_ptrs[stage.ipiv_buf] if stage.ipiv_buf is not None else None
    rhs_work_ptr = buf_ptrs[stage.rhs_work_buf] if stage.rhs_work_buf is not None else None
    emit_small_linalg_body(
        builder,
        entry_builder,
        module,
        stage,
        in_elem_ptrs,
        out_elem_ptr,
        err_numeric_bb,
        work_ptr=work_ptr,
        ipiv_ptr=ipiv_ptr,
        rhs_work_ptr=rhs_work_ptr,
    )
    for ibb, dbb in zip(reversed(ibbs), reversed(dbbs)):
        builder.branch(ibb)
        builder.position_at_end(dbb)
    if skip_bb is not None:
        builder.branch(skip_bb)
        builder.position_at_end(skip_bb)


def _emit_kernel_common(
    module: ir.Module,
    kernel_ir: KernelIR,
    fn_name: str,
    *,
    internal: bool,
    with_range: bool,
) -> ir.Function:
    i32 = ir.IntType(32)
    i64 = ir.IntType(64)
    i8 = ir.IntType(8)
    i8p = i8.as_pointer()
    i8pp = i8p.as_pointer()
    arg_tys: list[ir.Type] = [i64.as_pointer(), i8pp, i8pp, i8p, i64]
    if with_range:
        arg_tys.extend((i64, i64))
    fn = ir.Function(module, ir.FunctionType(i32, arg_tys), name=fn_name)
    if internal:
        fn.linkage = "internal"
    for idx in range(4):
        fn.args[idx].add_attribute("noalias")

    sym_arg, in_arg, out_arg, ws_arg, ws_bytes_arg = fn.args[:5]
    outer_range: tuple[Any, Any] | None = (fn.args[5], fn.args[6]) if with_range else None

    entry_bb = fn.append_basic_block("entry")
    body_start_bb = fn.append_basic_block("kernel_body")
    err_bounds_bb = fn.append_basic_block("err_bounds")
    err_numeric_bb = fn.append_basic_block("err_numeric")
    err_ws_bb = fn.append_basic_block("err_workspace")

    entry_builder: Any = ir.IRBuilder(entry_bb)
    builder: Any = ir.IRBuilder(body_start_bb)

    ir.IRBuilder(err_bounds_bb).ret(ir.Constant(i32, int(KernelStatus.ERR_BOUNDS)))
    ir.IRBuilder(err_numeric_bb).ret(ir.Constant(i32, int(KernelStatus.ERR_NUMERIC)))
    ir.IRBuilder(err_ws_bb).ret(ir.Constant(i32, int(KernelStatus.ERR_WORKSPACE)))

    sym_vals: dict[SymDim, Any] = {}
    for i, sym in enumerate(kernel_ir.sym_dims):
        val = builder.load(builder.gep(sym_arg, [ir.Constant(i64, i)]))
        ok_bb = fn.append_basic_block(f"sym_{i}_ok")
        builder.cbranch(builder.icmp_signed("<", val, ir.Constant(i64, 0)), err_bounds_bb, ok_bb)
        builder.position_at_end(ok_bb)
        sym_vals[sym] = val

    if outer_range is not None:
        stage0 = kernel_ir.stages[0]
        assert isinstance(stage0, (BatchLoop, SmallLinalgStage))
        d0 = stage0.loop_dims[0]
        limit0 = sym_vals[d0] if isinstance(d0, SymDim) else ir.Constant(i64, int(d0))
        s_arg, e_arg = outer_range
        bad_range = builder.or_(
            builder.icmp_signed("<", s_arg, ir.Constant(i64, 0)),
            builder.or_(
                builder.icmp_signed("<", e_arg, s_arg),
                builder.icmp_signed(">", e_arg, limit0),
            ),
        )
        rng_ok_bb = fn.append_basic_block("range_ok")
        builder.cbranch(bad_range, err_bounds_bb, rng_ok_bb)
        builder.position_at_end(rng_ok_bb)

    specs: dict[str, BufferSpec | WorkspaceBuf] = {}
    buf_ptrs: dict[str, Any] = {}
    buf_i8: dict[str, Any] = {}
    input_names: set[str] = set()
    written_bufs: set[str] = set()

    for i, spec in enumerate(kernel_ir.inputs):
        raw = builder.load(builder.gep(in_arg, [ir.Constant(i64, i)]))
        specs[spec.name] = spec
        buf_i8[spec.name] = raw
        buf_ptrs[spec.name] = builder.bitcast(raw, dtype_to_mem_llvm(spec.dtype).as_pointer())
        input_names.add(spec.name)

    for i, spec in enumerate(kernel_ir.outputs):
        raw = builder.load(builder.gep(out_arg, [ir.Constant(i64, i)]))
        specs[spec.name] = spec
        buf_i8[spec.name] = raw
        buf_ptrs[spec.name] = builder.bitcast(raw, dtype_to_mem_llvm(spec.dtype).as_pointer())

    ws_layout = WorkspaceLayoutBuilder(64)
    for ws in kernel_ir.workspaces:
        ws_layout.add(ws.name, ws.shape, ws.dtype, zero_init=ws.zero_init)
    ws_ptrs, total_ws = ws_layout.emit_slices(builder, ws_arg, sym_vals)
    ws_ok_bb = fn.append_basic_block("ws_ok")
    builder.cbranch(builder.icmp_signed(">", total_ws, ws_bytes_arg), err_ws_bb, ws_ok_bb)
    builder.position_at_end(ws_ok_bb)

    memset = module.declare_intrinsic("llvm.memset", [i8p, i64])
    for idx_z, ws in enumerate(kernel_ir.workspaces):
        ptr_typed = ws_ptrs[ws.name]
        ptr_i8 = builder.bitcast(ptr_typed, i8p)
        specs[ws.name] = ws
        buf_i8[ws.name] = ptr_i8
        buf_ptrs[ws.name] = ptr_typed
        if ws.zero_init:
            nbytes = builder.mul(
                shape_elem_count(builder, ws.shape, sym_vals), ir.Constant(i64, ws.dtype.itemsize)
            )
            z_run = fn.append_basic_block(f"wsz_{idx_z}_run")
            z_done = fn.append_basic_block(f"wsz_{idx_z}_done")
            builder.cbranch(builder.icmp_signed(">", nbytes, ir.Constant(i64, 0)), z_run, z_done)
            builder.position_at_end(z_run)
            builder.call(
                memset, [ptr_i8, ir.Constant(i8, 0), nbytes, ir.Constant(ir.IntType(1), 0)]
            )
            builder.branch(z_done)
            builder.position_at_end(z_done)
            written_bufs.add(ws.name)

    bounds = kernel_ir.gather_bounds()
    bounds_by_idx: dict[str, list[GatherBound]] = {}
    checked_bounds: set[tuple[str, str]] = set()
    for bnd in bounds:
        bounds_by_idx.setdefault(bnd.index_name, []).append(bnd)
        if bnd.index_name in input_names:
            elem_rng: tuple[Any, Any] | None = None
            if outer_range is not None:
                stage0 = kernel_ir.stages[0]
                assert isinstance(stage0, (BatchLoop, SmallLinalgStage))
                bdims = bnd.index_shape.batch_dims
                if bdims and bdims[0] == stage0.loop_dims[0]:
                    stride: Any = ir.Constant(i64, bnd.index_shape.inner_size)
                    for d in bdims[1:]:
                        dlen = sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
                        stride = builder.mul(stride, dlen)
                    elem_rng = (
                        builder.mul(outer_range[0], stride),
                        builder.mul(outer_range[1], stride),
                    )
            emit_bounds_check(
                builder,
                bnd,
                specs,
                buf_ptrs,
                sym_vals,
                err_bounds_bb,
                f"eb_{bnd.target_buf}_{bnd.index_name}",
                elem_range=elem_rng,
            )
            checked_bounds.add((bnd.target_buf, bnd.index_name))

    for stage in kernel_ir.stages:
        if isinstance(stage, BatchLoop):
            emit_batch_loop(
                builder,
                entry_builder,
                module,
                stage,
                kernel_ir,
                specs,
                buf_ptrs,
                buf_i8,
                sym_vals,
                written_bufs,
                bounds_by_idx,
                checked_bounds,
                err_bounds_bb,
                outer_range=outer_range,
            )
        elif isinstance(stage, SmallLinalgStage):
            _emit_small_linalg_stage(
                builder,
                entry_builder,
                module,
                stage,
                specs,
                buf_ptrs,
                sym_vals,
                err_numeric_bb,
                outer_range=outer_range,
            )
            written_bufs.add(stage.output_buf)
        elif isinstance(stage, BatchPermuteStage):
            emit_batch_permute(
                builder, stage, buf_ptrs[stage.src_buf], buf_ptrs[stage.dst_buf], sym_vals
            )
            written_bufs.add(stage.dst_buf)
        elif isinstance(stage, ScanStage):
            emit_scan_stage(
                builder,
                entry_builder,
                module,
                stage,
                specs,
                buf_i8,
                ws_arg,
                sym_vals,
                err_bounds_bb,
                err_numeric_bb,
                err_ws_bb,
                emit_kernel_into_module,
            )
            written_bufs.update(stage.carry_out_bufs)
            written_bufs.update(stage.y_out_bufs)
        else:
            raise PDGCCompileError(f"Unsupported KernelStage: {type(stage).__qualname__}")

    builder.ret(ir.Constant(i32, int(KernelStatus.OK)))
    entry_builder.branch(body_start_bb)
    return fn


def emit_kernel_into_module(
    module: ir.Module,
    kernel_ir: KernelIR,
    *,
    fn_name: str | None = None,
    internal: bool = False,
) -> ir.Function:
    return _emit_kernel_common(
        module,
        kernel_ir,
        fn_name if fn_name is not None else kernel_ir.name,
        internal=internal,
        with_range=False,
    )


def emit_kernel_range_into_module(
    module: ir.Module,
    kernel_ir: KernelIR,
    *,
    fn_name: str | None = None,
) -> ir.Function:
    if not has_range_entry(kernel_ir):
        raise PDGCCompileError(f"Kernel {kernel_ir.name!r} is not eligible for range entry")
    return _emit_kernel_common(
        module,
        kernel_ir,
        fn_name if fn_name is not None else range_entry_name(kernel_ir.name),
        internal=False,
        with_range=True,
    )


def emit_kernel_module(kernel_ir: KernelIR) -> ir.Module:
    module = ir.Module(name=f"pdgc_{kernel_ir.name}")
    emit_kernel_into_module(module, kernel_ir, fn_name=kernel_ir.name, internal=False)
    if has_range_entry(kernel_ir):
        emit_kernel_range_into_module(module, kernel_ir)
    return module


__all__ = [
    "range_entry_name",
    "has_range_entry",
    "emit_kernel_into_module",
    "emit_kernel_range_into_module",
    "emit_kernel_module",
]
