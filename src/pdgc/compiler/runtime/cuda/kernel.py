from __future__ import annotations

import ctypes
from collections.abc import Sequence
from math import prod
from typing import Any

import numpy as np

from ....config import RuntimeConfig
from ....exceptions import (
    PDGCBoundsError,
    PDGCCompileError,
    PDGCError,
    PDGCShapeError,
    PDGCTypeError,
)
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import BufferSpec, KernelIR
from ..abi import KernelStatus, WorkspacePlan
from .device_array import DeviceArray, has_cuda_array_interface, is_device_array
from .driver import CUDAContext, CUDAFunction, CUDAModule, DeviceBuffer, get_cuda_context
from .engine import CUDAJITEngine
from .kernel_emit import (
    CUDAInitOp,
    CUDAKernelPlan,
    CUDALaunchOp,
    CUDAScanOp,
    emit_cuda_kernel_module,
)


class CUDAKernel:
    def __init__(
        self,
        kernel_ir: KernelIR,
        plan: CUDAKernelPlan,
        funcs: dict[str, CUDAFunction],
        cu_module: CUDAModule,
        ptx: str,
        device_id: int,
    ) -> None:
        self._kernel_ir = kernel_ir
        self._plan = plan
        self._funcs = funcs
        self._cu_module = cu_module
        self._ptx = ptx
        self._device_id = int(device_id)
        self._ws_plan = WorkspacePlan(kernel_ir.workspaces)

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
        return self._ptx

    @property
    def ptx(self) -> str:
        return self._ptx

    def _validate_buffer_meta(
        self,
        spec: BufferSpec,
        dtype: np.dtype,
        shape: tuple[int, ...],
        dims: dict[SymDim, int],
    ) -> None:
        if dtype != spec.dtype:
            raise PDGCTypeError(
                f"Buffer {spec.name!r} dtype mismatch: {dtype} vs {spec.dtype}"
            )
        expected = spec.shape.concrete(dims)
        if shape != expected:
            raise PDGCShapeError(
                f"Buffer {spec.name!r} shape mismatch: {shape} vs {expected}"
            )

    def _wrap_device_arg(
        self,
        raw: Any,
        spec: BufferSpec,
        dims: dict[SymDim, int],
        *,
        writable: bool,
    ) -> DeviceArray:
        if isinstance(raw, DeviceArray):
            if raw.device_id != self._device_id:
                raise PDGCTypeError(
                    f"Buffer {spec.name!r} device mismatch: {raw.device_id} vs {self._device_id}"
                )
            darr = raw
        else:
            if writable and bool(raw.__cuda_array_interface__["data"][1]):
                raise PDGCTypeError(f"Output {spec.name!r} is read-only")
            darr = DeviceArray.from_cuda_array_interface(raw, device_id=self._device_id)
        self._validate_buffer_meta(spec, darr.dtype, darr.shape, dims)
        return darr

    def _exec_plan(
        self,
        plan: CUDAKernelPlan,
        buf_ptrs: dict[str, int],
        dim_values: dict[SymDim, int],
        ws_base_ptr: int,
        status_ptr: int,
        block_size: int,
        ctx: CUDAContext,
    ) -> None:
        for op in plan.ops:
            if isinstance(op, CUDAInitOp):
                spec = plan.specs[op.buf_name]
                cnt = prod(spec.shape.concrete(dim_values))
                if cnt <= 0:
                    continue
                bptr = buf_ptrs[op.buf_name]
                if op.fill_kernel_name is None:
                    ctx.memset_zero(bptr, cnt * spec.dtype.itemsize)
                else:
                    bx = min(block_size, cnt)
                    gx = (cnt + bx - 1) // bx
                    boxes = (
                        ctypes.c_int64(cnt),
                        ctypes.c_uint64(bptr),
                        ctypes.c_uint64(ws_base_ptr),
                        ctypes.c_uint64(status_ptr),
                    )
                    params = (ctypes.c_void_p * 4)(*(ctypes.addressof(x) for x in boxes))
                    self._funcs[op.fill_kernel_name].launch(gx, bx, params)

            elif isinstance(op, CUDALaunchOp):
                total = prod(
                    dim_values[d] if isinstance(d, SymDim) else int(d) for d in op.grid_dims
                )
                if total <= 0:
                    continue
                bx = min(block_size, total)
                gx = (total + bx - 1) // bx
                lboxes: list[Any] = [ctypes.c_int64(dim_values[s]) for s in op.arg_syms]
                lboxes.extend(ctypes.c_uint64(buf_ptrs[b]) for b in op.arg_bufs)
                lboxes.extend((ctypes.c_uint64(ws_base_ptr), ctypes.c_uint64(status_ptr)))
                params = (ctypes.c_void_p * len(lboxes))(*(ctypes.addressof(x) for x in lboxes))
                self._funcs[op.entry_name].launch(gx, bx, params)

            else:
                assert isinstance(op, CUDAScanOp)
                carry_nbytes: list[int] = []
                for ibuf, obuf in zip(op.init_bufs, op.carry_out_bufs):
                    sp = plan.specs[ibuf]
                    nb = prod(sp.shape.concrete(dim_values)) * sp.dtype.itemsize
                    carry_nbytes.append(nb)
                    if nb > 0:
                        ctx.dtod(buf_ptrs[obuf], buf_ptrs[ibuf], nb)

                t_len = (
                    dim_values[op.length_dim]
                    if isinstance(op.length_dim, SymDim)
                    else int(op.length_dim)
                )
                if t_len <= 0:
                    continue

                bk = op.body_plan.kernel_ir
                n_carry, n_xs = len(op.init_bufs), len(op.xs_bufs)
                body_ptrs: dict[str, int] = {}
                for k, obuf in enumerate(op.carry_out_bufs):
                    body_ptrs[bk.inputs[k].name] = buf_ptrs[obuf]
                for k, tbuf in enumerate(op.carry_tmp_bufs):
                    body_ptrs[bk.outputs[k].name] = buf_ptrs[tbuf]
                for k, ebuf in enumerate(op.env_bufs):
                    body_ptrs[bk.inputs[n_carry + n_xs + k].name] = buf_ptrs[ebuf]
                for bws, outer_bws in zip(bk.workspaces, op.body_ws_bufs):
                    body_ptrs[bws.name] = buf_ptrs[outer_bws]

                xs_strides = [
                    prod(HybridShape(plan.specs[xb].shape.dims[1:]).concrete(dim_values))
                    * plan.specs[xb].dtype.itemsize
                    for xb in op.xs_bufs
                ]
                y_strides = [
                    prod(HybridShape(plan.specs[yb].shape.dims[1:]).concrete(dim_values))
                    * plan.specs[yb].dtype.itemsize
                    for yb in op.y_out_bufs
                ]
                body_ws_base = (
                    buf_ptrs[op.body_ws_start_buf]
                    if op.body_ws_start_buf is not None
                    else ws_base_ptr
                )

                for step in range(t_len):
                    idx = (t_len - 1 - step) if op.reverse else step
                    for i, (xb, stride) in enumerate(zip(op.xs_bufs, xs_strides)):
                        base = buf_ptrs[xb]
                        body_ptrs[bk.inputs[n_carry + i].name] = (
                            (base + idx * stride) if base != 0 else 0
                        )
                    for j, (yb, stride) in enumerate(zip(op.y_out_bufs, y_strides)):
                        base = buf_ptrs[yb]
                        body_ptrs[bk.outputs[n_carry + j].name] = (
                            (base + idx * stride) if base != 0 else 0
                        )
                    self._exec_plan(
                        op.body_plan, body_ptrs, dim_values, body_ws_base, status_ptr,
                        block_size, ctx,
                    )
                    for obuf, tbuf, nb in zip(op.carry_out_bufs, op.carry_tmp_bufs, carry_nbytes):
                        if nb > 0:
                            ctx.dtod(buf_ptrs[obuf], buf_ptrs[tbuf], nb)

    def call(
        self,
        inputs: Sequence[Any],
        dim_values: dict[SymDim, int],
        outputs: Sequence[Any] | None = None,
    ) -> tuple[Any, ...]:
        kir = self._kernel_ir
        if len(inputs) != len(kir.inputs):
            raise PDGCShapeError(
                f"Kernel {kir.name!r} expects {len(kir.inputs)} inputs, got {len(inputs)}"
            )
        if outputs is not None and len(outputs) != len(kir.outputs):
            raise PDGCShapeError(
                f"Kernel {kir.name!r} expects {len(kir.outputs)} outputs, got {len(outputs)}"
            )
        resolved_dims: dict[SymDim, int] = {}
        for sym in kir.sym_dims:
            if sym not in dim_values:
                raise PDGCShapeError(f"Missing concrete length for dynamic dim {sym.name}")
            v = int(dim_values[sym])
            if v < 0:
                raise PDGCShapeError(f"Negative concrete length for {sym.name}: {v}")
            resolved_dims[sym] = v

        in_dev = [is_device_array(x) or has_cuda_array_interface(x) for x in inputs]
        out_dev_flags = (
            [is_device_array(x) or has_cuda_array_interface(x) for x in outputs]
            if outputs is not None
            else []
        )
        device_mode = any(in_dev) or any(out_dev_flags)
        if device_mode and (not all(in_dev) or (outputs is not None and not all(out_dev_flags))):
            raise PDGCTypeError(f"Mixed host and CUDA device arrays in kernel {kir.name!r}")

        block_size = max(1, int(RuntimeConfig.snapshot().get("cuda_block_size", 128)))
        ctx = get_cuda_context(self._device_id)
        buf_ptrs: dict[str, int] = {}
        temp_bufs: list[DeviceBuffer] = []
        keep_alive: list[Any] = []
        out_host: list[np.ndarray] = []
        out_dev: list[DeviceArray] = []
        out_ptrs: list[int] = []
        synced = False

        try:
            if device_mode:
                for spec, raw in zip(kir.inputs, inputs):
                    darr = self._wrap_device_arg(raw, spec, resolved_dims, writable=False)
                    keep_alive.append(darr)
                    buf_ptrs[spec.name] = darr.ptr
                for i, spec in enumerate(kir.outputs):
                    if outputs is None:
                        darr = DeviceArray.empty(
                            spec.shape.concrete(resolved_dims), spec.dtype,
                            device_id=self._device_id,
                        )
                    else:
                        darr = self._wrap_device_arg(outputs[i], spec, resolved_dims, writable=True)
                    out_dev.append(darr)
                    buf_ptrs[spec.name] = darr.ptr
            else:
                for spec, raw in zip(kir.inputs, inputs):
                    arr = np.asarray(raw)
                    self._validate_buffer_meta(spec, arr.dtype, arr.shape, resolved_dims)
                    if not arr.flags.c_contiguous:
                        arr = np.ascontiguousarray(arr)
                    keep_alive.append(arr)
                    if arr.nbytes > 0:
                        dbuf = ctx.alloc(arr.nbytes)
                        temp_bufs.append(dbuf)
                        ctx.htod(dbuf.ptr, arr)
                        buf_ptrs[spec.name] = dbuf.ptr
                    else:
                        buf_ptrs[spec.name] = 0

                for i, spec in enumerate(kir.outputs):
                    if outputs is None:
                        arr = np.empty(spec.shape.concrete(resolved_dims), dtype=spec.dtype)
                    else:
                        arr = outputs[i]
                        if not isinstance(arr, np.ndarray):
                            raise PDGCTypeError(
                                f"Output {spec.name!r} must be a numpy.ndarray, got {type(arr)}"
                            )
                        self._validate_buffer_meta(spec, arr.dtype, arr.shape, resolved_dims)
                        if not arr.flags.c_contiguous:
                            raise PDGCShapeError(f"Output {spec.name!r} must be C-contiguous")
                    out_host.append(arr)
                    if arr.nbytes > 0:
                        dbuf = ctx.alloc(arr.nbytes)
                        temp_bufs.append(dbuf)
                        buf_ptrs[spec.name] = dbuf.ptr
                        out_ptrs.append(dbuf.ptr)
                    else:
                        buf_ptrs[spec.name] = 0
                        out_ptrs.append(0)

            ws_slices, total_ws = self._ws_plan.resolve(resolved_dims)
            ws_base_ptr = 0
            if total_ws > 0:
                ws_buf = ctx.alloc(total_ws)
                temp_bufs.append(ws_buf)
                ws_base_ptr = ws_buf.ptr
            for sl in ws_slices:
                buf_ptrs[sl.name] = (ws_base_ptr + sl.offset_bytes) if sl.nbytes > 0 else 0

            status_buf = ctx.alloc(4)
            temp_bufs.append(status_buf)
            ctx.memset_zero(status_buf.ptr, 4)

            self._exec_plan(
                self._plan, buf_ptrs, resolved_dims, ws_base_ptr, status_buf.ptr, block_size, ctx
            )

            status_host = np.empty(1, dtype=np.int32)
            ctx.dtoh(status_host, status_buf.ptr)
            synced = True
            status = int(status_host[0])
            if status == int(KernelStatus.ERR_BOUNDS):
                raise PDGCBoundsError(f"Out-of-bounds index in kernel {kir.name!r}")
            if status == int(KernelStatus.ERR_NUMERIC):
                raise PDGCError(f"Numeric failure in kernel {kir.name!r}")
            if status == int(KernelStatus.ERR_WORKSPACE):
                raise PDGCCompileError(f"Insufficient workspace buffer in kernel {kir.name!r}")
            if status != int(KernelStatus.OK):
                raise PDGCError(f"Unknown kernel status {status} in kernel {kir.name!r}")

            if device_mode:
                return tuple(out_dev)
            for arr, dptr in zip(out_host, out_ptrs):
                if arr.nbytes > 0:
                    ctx.dtoh(arr, dptr)
            return tuple(out_host)
        finally:
            if not synced and temp_bufs:
                try:
                    ctx.synchronize()
                except Exception:
                    pass
            for dbuf in temp_bufs:
                dbuf.release()


def compile_kernel_cuda(kernel_ir: KernelIR, opt_level: int = 3) -> CUDAKernel:
    cfg = RuntimeConfig.snapshot()
    device_id = int(cfg.get("cuda_device_id", 0))
    use_libdevice = bool(cfg.get("cuda_use_libdevice", False))
    module, plan = emit_cuda_kernel_module(kernel_ir)
    funcs, cu_mod, ptx = CUDAJITEngine.default().compile_module(
        module,
        plan.entry_names,
        opt_level=opt_level,
        device_id=device_id,
        use_libdevice=use_libdevice,
    )
    return CUDAKernel(kernel_ir, plan, funcs, cu_mod, ptx, device_id)


__all__ = [
    "CUDAKernel",
    "compile_kernel_cuda",
]
