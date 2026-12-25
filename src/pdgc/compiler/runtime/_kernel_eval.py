from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import Any

import numpy as np
import scipy.linalg

from ...exceptions import PDGCCompileError, PDGCShapeError, PDGCTypeError
from ...typing.shapes import SymDim
from ..ir.kernel_ir import (
    BatchLoop,
    BatchPermuteStage,
    KernelIR,
    ScanStage,
    SmallLinalgKind,
    SmallLinalgStage,
)
from ._batch_loop_eval import exec_batch_loop, validate_dim_map
from ._scalar_eval import bind_array_input


def exec_kernel_stages(
    kernel: KernelIR,
    buffers: dict[str, np.ndarray],
    dim_values: dict[SymDim, int],
) -> None:
    for stage in kernel.stages:
        if isinstance(stage, BatchLoop):
            exec_batch_loop(stage, buffers, dim_values, kernel.custom_ops)
        elif isinstance(stage, SmallLinalgStage):
            loop_shape = tuple(dim_values[d] for d in stage.loop_dims)
            in_views: list[np.ndarray] = []
            for in_name, in_dm, in_inner in zip(
                stage.input_bufs, stage.input_dim_maps, stage.input_inner_shapes
            ):
                in_buf = buffers[in_name]
                if in_buf.dtype != stage.dtype:
                    raise PDGCTypeError(
                        f"SmallLinalgStage input {in_name!r} dtype mismatch: "
                        f"{in_buf.dtype} vs {stage.dtype}"
                    )
                in_views.append(
                    validate_dim_map(in_name, in_buf, in_dm, in_inner, stage.loop_dims, dim_values)
                )
            out_buf = buffers[stage.output_buf]
            if out_buf.dtype != stage.dtype:
                raise PDGCTypeError(
                    f"SmallLinalgStage output {stage.output_buf!r} dtype mismatch: "
                    f"{out_buf.dtype} vs {stage.dtype}"
                )
            out_view = validate_dim_map(
                stage.output_buf,
                out_buf,
                stage.output_dim_map,
                stage.output_inner_shape,
                stage.loop_dims,
                dim_values,
            )
            for loop_idx in np.ndindex(loop_shape):
                in_slices = [
                    in_v[tuple(0 if m is None else loop_idx[m] for m in in_dm)]
                    for in_v, in_dm in zip(in_views, stage.input_dim_maps)
                ]
                if stage.kind is SmallLinalgKind.MATMUL:
                    a_s = np.swapaxes(in_slices[0], -1, -2) if stage.trans_a else in_slices[0]
                    b_s = np.swapaxes(in_slices[1], -1, -2) if stage.trans_b else in_slices[1]
                    res = np.asarray(np.matmul(a_s, b_s))
                elif stage.kind is SmallLinalgKind.CHOLESKY:
                    res = np.asarray(np.linalg.cholesky(in_slices[0]))
                elif stage.kind is SmallLinalgKind.TRSM:
                    res = np.asarray(
                        scipy.linalg.solve_triangular(
                            in_slices[0],
                            in_slices[1],
                            lower=stage.lower,
                            trans=1 if stage.trans else 0,
                        )
                    )
                elif stage.kind is SmallLinalgKind.LU_SOLVE:
                    res = np.asarray(np.linalg.solve(in_slices[0], in_slices[1]))
                else:
                    raise PDGCCompileError(f"Unsupported SmallLinalgKind: {stage.kind}")
                if res.shape != stage.output_inner_shape or res.dtype != stage.dtype:
                    raise PDGCShapeError(
                        f"SmallLinalgStage output mismatch: {res.shape}/{res.dtype} vs "
                        f"{stage.output_inner_shape}/{stage.dtype}"
                    )
                out_coord = tuple(0 if m is None else loop_idx[m] for m in stage.output_dim_map)
                if stage.output_inner_shape == ():
                    out_view[out_coord] = res.item()
                else:
                    out_view[out_coord] = res
            if out_view is not out_buf and not np.shares_memory(out_view, out_buf):
                out_buf[...] = out_view.reshape(out_buf.shape)
        elif isinstance(stage, BatchPermuteStage):
            src = buffers[stage.src_buf]
            dst = buffers[stage.dst_buf]
            if src.dtype != stage.dtype or dst.dtype != stage.dtype:
                raise PDGCTypeError(
                    f"BatchPermuteStage dtype mismatch: {src.dtype}, {dst.dtype} vs {stage.dtype}"
                )
            src_batch_shape = tuple(
                dim_values[d] if isinstance(d, SymDim) else d for d in stage.src_batch_dims
            )
            expected_src = (*src_batch_shape, *stage.inner_shape)
            if src.shape != expected_src:
                sym_end = max(
                    (i + 1 for i, d in enumerate(stage.src_batch_dims) if isinstance(d, SymDim)),
                    default=0,
                )
                if (
                    src.ndim < sym_end
                    or src.shape[:sym_end] != expected_src[:sym_end]
                    or prod(src.shape[sym_end:]) != prod(expected_src[sym_end:])
                ):
                    raise PDGCShapeError(
                        f"BatchPermuteStage src shape mismatch: {src.shape} vs {expected_src}"
                    )
                src = src.reshape(expected_src)
            if sorted(stage.perm) != list(range(len(stage.src_batch_dims))):
                raise PDGCShapeError(
                    f"BatchPermuteStage invalid perm {stage.perm} for {stage.src_batch_dims}"
                )
            expected_dst = (*(src_batch_shape[p] for p in stage.perm), *stage.inner_shape)
            if dst.shape != expected_dst:
                dst_batch_dims = tuple(stage.src_batch_dims[p] for p in stage.perm)
                dst_sym_end = max(
                    (i + 1 for i, d in enumerate(dst_batch_dims) if isinstance(d, SymDim)),
                    default=0,
                )
                if (
                    dst.ndim < dst_sym_end
                    or dst.shape[:dst_sym_end] != expected_dst[:dst_sym_end]
                    or prod(dst.shape[dst_sym_end:]) != prod(expected_dst[dst_sym_end:])
                ):
                    raise PDGCShapeError(
                        f"BatchPermuteStage dst shape mismatch: {dst.shape} vs {expected_dst}"
                    )
            axes = (*stage.perm, *range(len(stage.src_batch_dims), src.ndim))
            dst[...] = np.transpose(src, axes).reshape(dst.shape)
        elif isinstance(stage, ScanStage):
            t_len = (
                dim_values[stage.length_dim]
                if isinstance(stage.length_dim, SymDim)
                else int(stage.length_dim)
            )
            for ibuf, obuf in zip(stage.init_bufs, stage.carry_out_bufs):
                buffers[obuf][...] = buffers[ibuf].reshape(buffers[obuf].shape)
            n_carry = len(stage.init_bufs)
            n_xs = len(stage.xs_bufs)
            b_inputs = stage.body_kernel.inputs
            b_outputs = stage.body_kernel.outputs
            body_bufs: dict[str, np.ndarray] = {}
            for k, obuf in enumerate(stage.carry_out_bufs):
                body_bufs[b_inputs[k].name] = buffers[obuf].reshape(
                    b_inputs[k].shape.concrete(dim_values)
                )
            for k, ebuf in enumerate(stage.env_bufs):
                body_bufs[b_inputs[n_carry + n_xs + k].name] = buffers[ebuf].reshape(
                    b_inputs[n_carry + n_xs + k].shape.concrete(dim_values)
                )
            for k, tbuf in enumerate(stage.carry_tmp_bufs):
                body_bufs[b_outputs[k].name] = buffers[tbuf].reshape(
                    b_outputs[k].shape.concrete(dim_values)
                )
            for bws, bname in zip(stage.body_kernel.workspaces, stage.body_ws_bufs):
                body_bufs[bws.name] = buffers[bname]
            for step in range(t_len):
                idx = (t_len - 1 - step) if stage.reverse else step
                for i, xbuf in enumerate(stage.xs_bufs):
                    x_arr = buffers[xbuf]
                    step_sh = b_inputs[n_carry + i].shape.concrete(dim_values)
                    body_bufs[b_inputs[n_carry + i].name] = x_arr[idx : idx + 1].reshape(step_sh)
                for tbuf in stage.carry_tmp_bufs:
                    buffers[tbuf].fill(0)
                y_views: list[tuple[np.ndarray, np.ndarray]] = []
                for j, ybuf in enumerate(stage.y_out_bufs):
                    y_arr = buffers[ybuf]
                    y_step_sh = b_outputs[n_carry + j].shape.concrete(dim_values)
                    y_slice = y_arr[idx : idx + 1]
                    y_view = y_slice.reshape(y_step_sh)
                    y_view.fill(0)
                    body_bufs[b_outputs[n_carry + j].name] = y_view
                    y_views.append((y_slice, y_view))
                for bws, bname in zip(stage.body_kernel.workspaces, stage.body_ws_bufs):
                    if bws.zero_init:
                        buffers[bname].fill(0)
                exec_kernel_stages(stage.body_kernel, body_bufs, dim_values)
                for y_slice, y_view in y_views:
                    if not np.shares_memory(y_view, y_slice):
                        y_slice[...] = y_view.reshape(y_slice.shape)
                for k, (obuf, tbuf) in enumerate(zip(stage.carry_out_bufs, stage.carry_tmp_bufs)):
                    buffers[obuf][...] = buffers[tbuf].reshape(buffers[obuf].shape)
                    body_bufs[b_inputs[k].name] = buffers[obuf].reshape(
                        b_inputs[k].shape.concrete(dim_values)
                    )
        else:
            raise PDGCCompileError(f"Unsupported KernelStage: {type(stage).__qualname__}")


def eval_kernel_ir(kernel: KernelIR, inputs: Any) -> dict[str, np.ndarray]:
    dim_values: dict[SymDim, int] = {}
    buffers: dict[str, np.ndarray] = {}
    if isinstance(inputs, dict):
        for spec in kernel.inputs:
            if spec.name not in inputs:
                raise PDGCShapeError(f"Missing kernel input {spec.name!r}")
            buffers[spec.name] = bind_array_input(
                inputs[spec.name], spec.shape, spec.dtype, dim_values, repr(spec.name)
            )
    elif isinstance(inputs, (list, tuple)):
        if len(inputs) != len(kernel.inputs):
            raise PDGCShapeError(
                f"Expected {len(kernel.inputs)} kernel inputs, got {len(inputs)}"
            )
        for spec, raw in zip(kernel.inputs, inputs):
            buffers[spec.name] = bind_array_input(
                raw, spec.shape, spec.dtype, dim_values, repr(spec.name)
            )
    else:
        raise PDGCTypeError(
            f"Kernel inputs must be dict or sequence, got {type(inputs).__qualname__}"
        )
    for sym in kernel.sym_dims:
        if sym not in dim_values:
            raise PDGCShapeError(f"Unresolved dynamic dim {sym.name} in eval_kernel_ir")
    for ws in kernel.workspaces:
        buffers[ws.name] = np.zeros(ws.shape.concrete(dim_values), dtype=ws.dtype)
    for out in kernel.outputs:
        buffers[out.name] = np.zeros(out.shape.concrete(dim_values), dtype=out.dtype)
    exec_kernel_stages(kernel, buffers, dim_values)
    return {out.name: buffers[out.name] for out in kernel.outputs}


class InterpreterKernel:
    def __init__(self, kernel_ir: KernelIR) -> None:
        self._kernel_ir = kernel_ir

    @property
    def name(self) -> str:
        return self._kernel_ir.name

    @property
    def kernel_ir(self) -> KernelIR:
        return self._kernel_ir

    @property
    def fn_address(self) -> int:
        return 0

    @property
    def llvm_ir(self) -> str | None:
        return None

    def call(
        self,
        inputs: Sequence[np.ndarray],
        dim_values: dict[SymDim, int],
        outputs: Sequence[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, ...]:
        if len(inputs) != len(self._kernel_ir.inputs):
            raise PDGCShapeError(
                f"Expected {len(self._kernel_ir.inputs)} inputs, got {len(inputs)}"
            )
        checked_dims: dict[SymDim, int] = dict(dim_values)
        buffers: dict[str, np.ndarray] = {}
        for spec, raw in zip(self._kernel_ir.inputs, inputs):
            buffers[spec.name] = bind_array_input(
                raw, spec.shape, spec.dtype, checked_dims, repr(spec.name)
            )
        for sym in self._kernel_ir.sym_dims:
            if sym not in checked_dims:
                raise PDGCShapeError(f"Missing concrete length for dynamic dim {sym.name}")
        for ws in self._kernel_ir.workspaces:
            buffers[ws.name] = np.zeros(ws.shape.concrete(checked_dims), dtype=ws.dtype)
        out_list: list[np.ndarray] = []
        if outputs is not None:
            if len(outputs) != len(self._kernel_ir.outputs):
                raise PDGCShapeError(
                    f"Expected {len(self._kernel_ir.outputs)} output buffers, got {len(outputs)}"
                )
            for spec, buf in zip(self._kernel_ir.outputs, outputs):
                if not isinstance(buf, np.ndarray):
                    raise PDGCTypeError(
                        f"Output buffer {spec.name!r} must be np.ndarray, "
                        f"got {type(buf).__qualname__}"
                    )
                if buf.dtype != spec.dtype:
                    raise PDGCTypeError(
                        f"Output buffer {spec.name!r} dtype mismatch: {buf.dtype} vs {spec.dtype}"
                    )
                exp_shape = spec.shape.concrete(checked_dims)
                if buf.shape != exp_shape:
                    raise PDGCShapeError(
                        f"Output buffer {spec.name!r} shape mismatch: {buf.shape} vs {exp_shape}"
                    )
                buf.fill(0)
                buffers[spec.name] = buf
                out_list.append(buf)
        else:
            for spec in self._kernel_ir.outputs:
                buf = np.zeros(spec.shape.concrete(checked_dims), dtype=spec.dtype)
                buffers[spec.name] = buf
                out_list.append(buf)
        exec_kernel_stages(self._kernel_ir, buffers, checked_dims)
        return tuple(out_list)


__all__ = ["exec_kernel_stages", "eval_kernel_ir", "InterpreterKernel"]
