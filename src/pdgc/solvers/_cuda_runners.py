from __future__ import annotations

import ctypes
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
)
from ..compiler.runtime.cuda.driver import (
    CUDAFunction,
    CUDAModule,
    DeviceBuffer,
    get_cuda_context,
)
from ..compiler.runtime.cuda.engine import CUDAJITEngine
from ..compiler.runtime.cuda.solver_emit import (
    emit_cuda_batched_bfgs_module,
    emit_cuda_batched_newton_module,
)
from ..compiler.runtime.llvm._solver_batched_newton import batched_newton_single_workspace_bytes
from ..compiler.runtime.llvm._solver_bfgs import bfgs_workspace_bytes
from ..compiler.runtime.llvm._solver_common import align64_int
from ..config import RuntimeConfig
from ..typing.pytree import FlatLayout, PyTreeDef
from ..typing.shapes import HybridShape, SymDim
from ._native_runners import decode_native_status
from .base import SolverOptions, SolverStatus
from .protocol import NativeSolveOutput, NativeSolverRunner


def _run_cuda_batched_kernel(
    kfn: CUDAFunction, cu_mod: CUDAModule, sym_dims: tuple[SymDim, ...], n_extra: int,
    batch: int, device_id: int, x_host: np.ndarray, extra_args: Sequence[Any],
    dim_values: dict[SymDim, int], ws_stride: int, scalar_c_args: tuple[Any, ...], label: str,
) -> NativeSolveOutput:
    _keep_mod = cu_mod
    if len(extra_args) != n_extra:
        raise ValueError(f"Expected {n_extra} extra args, got {len(extra_args)}")
    ctx = get_cuda_context(device_id)
    block_size = int(RuntimeConfig.snapshot().get("cuda_block_size", 128))
    x_buf, ws_buf = ctx.alloc(x_host.nbytes), ctx.alloc(batch * ws_stride)
    rc_buf, stats_buf = ctx.alloc(batch * 4), ctx.alloc(batch * 32)
    temp_bufs: list[DeviceBuffer] = [x_buf, ws_buf, rc_buf, stats_buf]
    extra_ptrs: list[int] = []
    kept_dev: list[DeviceArray] = []
    x_out = np.empty_like(x_host)
    rc_out, stats_out = np.empty(batch, dtype=np.int32), np.empty((batch, 4), dtype=np.float64)
    try:
        ctx.htod(x_buf.ptr, x_host)
        for arg in extra_args:
            if isinstance(arg, DeviceArray):
                kept_dev.append(arg)
                extra_ptrs.append(arg.ptr)
            elif has_cuda_array_interface(arg):
                wrapped = DeviceArray.from_cuda_array_interface(arg, device_id=device_id)
                kept_dev.append(wrapped)
                extra_ptrs.append(wrapped.ptr)
            else:
                a_c = np.ascontiguousarray(arg)
                if a_c.nbytes > 0:
                    ebuf = ctx.alloc(a_c.nbytes)
                    temp_bufs.append(ebuf)
                    ctx.htod(ebuf.ptr, a_c)
                    extra_ptrs.append(ebuf.ptr)
                else:
                    extra_ptrs.append(0)
        c_vals: list[Any] = [ctypes.c_int64(int(dim_values[s])) for s in sym_dims]
        c_vals.extend(ctypes.c_uint64(p) for p in extra_ptrs)
        c_vals.extend((ctypes.c_uint64(x_buf.ptr), ctypes.c_uint64(ws_buf.ptr)))
        c_vals.append(ctypes.c_int64(ws_stride))
        c_vals.extend(scalar_c_args)
        c_vals.extend((ctypes.c_uint64(rc_buf.ptr), ctypes.c_uint64(stats_buf.ptr)))
        grid_x = (batch + block_size - 1) // block_size
        kfn.launch(grid_x, block_size, [ctypes.byref(v) for v in c_vals])
        ctx.dtoh(x_out, x_buf.ptr)
        ctx.dtoh(rc_out, rc_buf.ptr)
        ctx.dtoh(stats_out, stats_buf.ptr)
    finally:
        for buf in temp_bufs:
            buf.release()
        del kept_dev, _keep_mod

    status, conv = decode_native_status(int(np.max(rc_out)), label)
    return NativeSolveOutput(
        x_out, float(np.sum(stats_out[:, 0])), float(np.max(stats_out[:, 1])), 0.0,
        int(np.max(stats_out[:, 2])), int(np.sum(stats_out[:, 3])),
        status, conv, 0, 1, "cuda_fused",
    )


def build_cuda_batched_bfgs_runner(
    fg_ir: KernelIR, batch_dim: SymDim, local_dim: int, flat_layout: FlatLayout,
    *, opt_level: int = 3,
) -> NativeSolverRunner:
    device_id = int(RuntimeConfig.snapshot().get("cuda_device_id", 0))
    entry = f"pdgc_cuda_bbfgs_{fg_ir.name}"
    mod = emit_cuda_batched_bfgs_module(fg_ir, batch_dim, local_dim, entry_name=entry)
    funcs, cu_mod, _ptx = CUDAJITEngine.default().compile_module(
        mod, (entry,), opt_level=opt_level, device_id=device_id
    )
    kfn, dt, n_ex = funcs[entry], flat_layout.dtype, len(fg_ir.inputs) - 1
    single = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((int(local_dim),))], [dt])

    def runner(
        x0_flat: np.ndarray, extra_args: tuple[np.ndarray, ...], dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None, options: SolverOptions,
    ) -> NativeSolveOutput:
        batch = int(dim_values[batch_dim])
        x_host = np.ascontiguousarray(x0_flat, dtype=dt)
        if batch == 0 or local_dim == 0:
            return NativeSolveOutput(
                x_host.copy(), 0.0, 0.0, 0.0, 0, 0, SolverStatus.CONVERGED, True, 0, 0, "cuda_fused"
            )
        ws_b = bfgs_workspace_bytes(fg_ir, single, {**dim_values, batch_dim: 1})
        gtol = min(float(options.tol), float(options.gtol))
        scalars = (ctypes.c_int32(int(options.max_iter)), ctypes.c_double(gtol))
        return _run_cuda_batched_kernel(
            kfn, cu_mod, fg_ir.sym_dims, n_ex, batch, device_id, x_host, extra_args, dim_values,
            max(align64_int(ws_b), 64), scalars, "cuda_batched_bfgs",
        )

    return runner


def build_cuda_batched_newton_runner(
    fgh_ir: KernelIR, batch_dim: SymDim, local_dim: int, flat_layout: FlatLayout,
    *, init_reg: float = 1e-8, opt_level: int = 3,
) -> NativeSolverRunner:
    device_id = int(RuntimeConfig.snapshot().get("cuda_device_id", 0))
    entry = f"pdgc_cuda_bnewton_{fgh_ir.name}"
    mod = emit_cuda_batched_newton_module(fgh_ir, batch_dim, local_dim, entry_name=entry)
    funcs, cu_mod, _ptx = CUDAJITEngine.default().compile_module(
        mod, (entry,), opt_level=opt_level, device_id=device_id
    )
    kfn, dt, n_ex = funcs[entry], flat_layout.dtype, len(fgh_ir.inputs) - 1

    def runner(
        x0_flat: np.ndarray, extra_args: tuple[np.ndarray, ...], dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None, options: SolverOptions,
    ) -> NativeSolveOutput:
        batch = int(dim_values[batch_dim])
        x_host = np.ascontiguousarray(x0_flat, dtype=dt)
        if batch == 0 or local_dim == 0:
            return NativeSolveOutput(
                x_host.copy(), 0.0, 0.0, 0.0, 0, 0, SolverStatus.CONVERGED, True, 0, 0, "cuda_fused"
            )
        ws_b = batched_newton_single_workspace_bytes(fgh_ir, batch_dim, local_dim, dt, dim_values)
        gtol = min(float(options.tol), float(options.gtol))
        scalars = (
            ctypes.c_int32(int(options.max_iter)),
            ctypes.c_double(gtol),
            ctypes.c_double(float(init_reg)),
        )
        return _run_cuda_batched_kernel(
            kfn, cu_mod, fgh_ir.sym_dims, n_ex, batch, device_id, x_host, extra_args, dim_values,
            max(align64_int(ws_b), 64), scalars, "cuda_batched_newton",
        )

    return runner


__all__ = [
    "build_cuda_batched_bfgs_runner",
    "build_cuda_batched_newton_runner",
]
