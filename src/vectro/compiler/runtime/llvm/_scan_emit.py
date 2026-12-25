from __future__ import annotations

from collections.abc import Callable
from typing import Any

import llvmlite.ir as ir

from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import BufferSpec, ScanStage, WorkspaceBuf
from ..abi import KernelStatus
from ._batch_loop_emit import shape_elem_count
from ._ir_kit import emit_align64, emit_counted_loop


def _emit_guarded_memcpy(
    builder: Any,
    module: ir.Module,
    dst_i8: Any,
    src_i8: Any,
    nbytes: Any,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    i8p = ir.IntType(8).as_pointer()
    fn = builder.function
    run_bb = fn.append_basic_block(f"{tag}_cp_run")
    done_bb = fn.append_basic_block(f"{tag}_cp_done")
    builder.cbranch(builder.icmp_signed(">", nbytes, ir.Constant(i64, 0)), run_bb, done_bb)
    builder.position_at_end(run_bb)
    memcpy = module.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
    builder.call(memcpy, [dst_i8, src_i8, nbytes, ir.Constant(ir.IntType(1), 0)])
    builder.branch(done_bb)
    builder.position_at_end(done_bb)


def emit_scan_stage(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    stage: ScanStage,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_i8: dict[str, Any],
    ws_arg: Any,
    sym_vals: dict[SymDim, Any],
    err_bounds_bb: ir.Block,
    err_numeric_bb: ir.Block,
    err_ws_bb: ir.Block,
    emit_kernel_fn: Callable[..., ir.Function],
) -> None:
    i64 = ir.IntType(64)
    i32 = ir.IntType(32)
    i8p = ir.IntType(8).as_pointer()
    fn = builder.function
    tag = f"sc{stage.id}"

    body_fn = emit_kernel_fn(
        module,
        stage.body_kernel,
        fn_name=f"__scan_{fn.name}_{tag}",
        internal=True,
    )

    n_carry = len(stage.init_bufs)
    n_xs = len(stage.xs_bufs)
    n_env = len(stage.env_bufs)
    n_y = len(stage.y_out_bufs)
    n_in = n_carry + n_xs + n_env
    n_out = n_carry + n_y

    carry_bytes: list[Any] = []
    for k, (ibuf, obuf) in enumerate(zip(stage.init_bufs, stage.carry_out_bufs)):
        sp = specs[ibuf]
        nb = builder.mul(
            shape_elem_count(builder, sp.shape, sym_vals), ir.Constant(i64, sp.dtype.itemsize)
        )
        carry_bytes.append(nb)
        _emit_guarded_memcpy(builder, module, buf_i8[obuf], buf_i8[ibuf], nb, f"{tag}_i{k}")

    t_len: Any = (
        sym_vals[stage.length_dim]
        if isinstance(stage.length_dim, SymDim)
        else ir.Constant(i64, int(stage.length_dim))
    )

    body_sym_arr = entry_builder.alloca(i64, size=max(len(stage.body_kernel.sym_dims), 1))
    for i, sym in enumerate(stage.body_kernel.sym_dims):
        builder.store(sym_vals[sym], builder.gep(body_sym_arr, [ir.Constant(i64, i)]))

    body_in_ptrs = entry_builder.alloca(i8p, size=max(n_in, 1))
    body_out_ptrs = entry_builder.alloca(i8p, size=max(n_out, 1))

    for k, obuf in enumerate(stage.carry_out_bufs):
        builder.store(buf_i8[obuf], builder.gep(body_in_ptrs, [ir.Constant(i64, k)]))
    for k, tbuf in enumerate(stage.carry_tmp_bufs):
        builder.store(buf_i8[tbuf], builder.gep(body_out_ptrs, [ir.Constant(i64, k)]))
    for k, ebuf in enumerate(stage.env_bufs):
        builder.store(
            buf_i8[ebuf], builder.gep(body_in_ptrs, [ir.Constant(i64, n_carry + n_xs + k)])
        )

    xs_strides: list[Any] = []
    for xbuf in stage.xs_bufs:
        sp = specs[xbuf]
        step_sh = HybridShape(sp.shape.dims[1:])
        xs_strides.append(
            builder.mul(
                shape_elem_count(builder, step_sh, sym_vals), ir.Constant(i64, sp.dtype.itemsize)
            )
        )

    y_strides: list[Any] = []
    for ybuf in stage.y_out_bufs:
        sp = specs[ybuf]
        step_sh = HybridShape(sp.shape.dims[1:])
        y_strides.append(
            builder.mul(
                shape_elem_count(builder, step_sh, sym_vals), ir.Constant(i64, sp.dtype.itemsize)
            )
        )

    body_ws_ptr = (
        buf_i8[stage.body_ws_start_buf] if stage.body_ws_start_buf is not None else ws_arg
    )
    ws_cur: Any = ir.Constant(i64, 0)
    for bname in stage.body_ws_bufs:
        ws_cur = emit_align64(builder, ws_cur)
        sp = specs[bname]
        nb = builder.mul(
            shape_elem_count(builder, sp.shape, sym_vals), ir.Constant(i64, sp.dtype.itemsize)
        )
        ws_cur = builder.add(ws_cur, nb)
    body_ws_bytes = emit_align64(builder, ws_cur)

    ok_c = ir.Constant(i32, int(KernelStatus.OK))
    bnd_c = ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    num_c = ir.Constant(i32, int(KernelStatus.ERR_NUMERIC))

    with emit_counted_loop(builder, 0, t_len, 1, f"{tag}_t") as step_iv:
        idx_v = (
            builder.sub(builder.sub(t_len, ir.Constant(i64, 1)), step_iv)
            if stage.reverse
            else step_iv
        )
        for i, (xbuf, stride) in enumerate(zip(stage.xs_bufs, xs_strides)):
            xptr = builder.gep(buf_i8[xbuf], [builder.mul(idx_v, stride)])
            builder.store(xptr, builder.gep(body_in_ptrs, [ir.Constant(i64, n_carry + i)]))
        for j, (ybuf, stride) in enumerate(zip(stage.y_out_bufs, y_strides)):
            yptr = builder.gep(buf_i8[ybuf], [builder.mul(idx_v, stride)])
            builder.store(yptr, builder.gep(body_out_ptrs, [ir.Constant(i64, n_carry + j)]))

        st = builder.call(
            body_fn,
            [body_sym_arr, body_in_ptrs, body_out_ptrs, body_ws_ptr, body_ws_bytes],
        )
        ok_bb = fn.append_basic_block(f"{tag}_ok")
        err_bb = fn.append_basic_block(f"{tag}_err")
        builder.cbranch(builder.icmp_signed("==", st, ok_c), ok_bb, err_bb)

        builder.position_at_end(err_bb)
        not_bnd_bb = fn.append_basic_block(f"{tag}_nbnd")
        builder.cbranch(builder.icmp_signed("==", st, bnd_c), err_bounds_bb, not_bnd_bb)
        builder.position_at_end(not_bnd_bb)
        builder.cbranch(builder.icmp_signed("==", st, num_c), err_numeric_bb, err_ws_bb)

        builder.position_at_end(ok_bb)
        for k, (obuf, tbuf, nb) in enumerate(
            zip(stage.carry_out_bufs, stage.carry_tmp_bufs, carry_bytes)
        ):
            _emit_guarded_memcpy(builder, module, buf_i8[obuf], buf_i8[tbuf], nb, f"{tag}_u{k}")


__all__ = ["emit_scan_stage"]
