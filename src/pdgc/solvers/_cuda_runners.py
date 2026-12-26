from __future__ import annotations

import ctypes
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.runtime.cache import ShapePolyCache
from ..compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
    to_host,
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
    emit_cuda_batched_qp_module,
)
from ..compiler.runtime.llvm._solver_batched_newton import batched_newton_single_workspace_bytes
from ..compiler.runtime.llvm._solver_bfgs import bfgs_workspace_bytes
from ..compiler.runtime.llvm._solver_common import align64_int
from ..compiler.runtime.llvm._solver_qp_dense import qp_dense_workspace_bytes
from ..config import RuntimeConfig
from ..typing.pytree import FlatLayout, PyTreeDef
from ..typing.shapes import HybridShape, SymDim
from ._native_runners import decode_native_status
from .base import SolverOptions, SolverStatus
from .protocol import NativeSolveOutput, NativeSolverRunner
from .qp.types import BatchedQPResult, QPOptions, QPWarmStart, decode_qp_status


class _CUDAQPRegistry:
    _lock = threading.RLock()
    _batched_cache: ShapePolyCache[tuple[CUDAFunction, CUDAModule]] = ShapePolyCache()

    @classmethod
    def get_batched(
        cls, n: int, m: int, dtype: np.dtype, device_id: int
    ) -> tuple[CUDAFunction, CUDAModule, int]:
        dt = np.dtype(dtype)
        ni, mi, dev = int(n), int(m), int(device_id)
        key = (ni, mi, dt.name, dev)
        with cls._lock:
            cached = cls._batched_cache.get(key)
            if cached is not None:
                return cached[0], cached[1], 0
            entry = f"pdgc_cuda_bqp_{ni}_{mi}_{dt.name}"
            mod = emit_cuda_batched_qp_module(ni, mi, dt, entry_name=entry)
            funcs, cu_mod, _ptx = CUDAJITEngine.default().compile_module(
                mod, (entry,), opt_level=3, device_id=dev
            )
            kfn = funcs[entry]
            cls._batched_cache.put(key, (kfn, cu_mod))
            return kfn, cu_mod, 1


def _as_device_input(
    arr: Any, expected_shape: tuple[int, ...], dtype: np.dtype, device_id: int, label: str
) -> DeviceArray:
    if isinstance(arr, DeviceArray) or has_cuda_array_interface(arr):
        darr = (
            arr
            if isinstance(arr, DeviceArray)
            else DeviceArray.from_cuda_array_interface(arr, device_id=device_id)
        )
        if darr.device_id != device_id:
            raise ValueError(f"{label} device_id {darr.device_id} != active device_id {device_id}")
        if darr.dtype != dtype or darr.shape != expected_shape:
            raise ValueError(
                f"Expected {label} shape/dtype {expected_shape}/{dtype}, "
                f"got {darr.shape}/{darr.dtype}"
            )
        return darr
    host = np.ascontiguousarray(arr, dtype=dtype)
    if host.shape != expected_shape:
        raise ValueError(f"Expected {label} shape {expected_shape}, got {host.shape}")
    return DeviceArray.from_numpy(host, device_id=device_id)


def _prepare_warm_device(
    val: Any, expected_shape: tuple[int, ...], dtype: np.dtype, device_id: int
) -> DeviceArray:
    if val is None:
        return DeviceArray.zeros(expected_shape, dtype, device_id=device_id)
    darr = _as_device_input(val, expected_shape, dtype, device_id, "warm_start")
    return darr.copy() if (isinstance(val, DeviceArray) or has_cuda_array_interface(val)) else darr


def run_cuda_batched_qp(
    n: int, m: int, P: Any, q: Any, A: Any, l: Any, u: Any, lx: Any, ux: Any,
    options: QPOptions, *, warm_start: QPWarmStart | None = None, compile_count: int = 1,
) -> tuple[BatchedQPResult, int]:
    if options.solve_mode != "ssn":
        raise ValueError(f"CUDA BatchedQP supports solve_mode='ssn', got {options.solve_mode!r}")
    snap = RuntimeConfig.snapshot()
    device_id = int(snap.get("cuda_device_id", 0))
    block_size = int(snap.get("cuda_block_size", 128))
    device_mode = is_device_array(q) or has_cuda_array_interface(q)

    if isinstance(q, DeviceArray):
        dt, q_shape = np.dtype(q.dtype), q.shape
    elif has_cuda_array_interface(q):
        q_w = DeviceArray.from_cuda_array_interface(q, device_id=device_id)
        dt, q_shape = np.dtype(q_w.dtype), q_w.shape
    else:
        q_h = np.asarray(q)
        dt, q_shape = np.dtype(q_h.dtype), q_h.shape

    if dt not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError(f"CUDA BatchedQP dtype must be float64 or float32, got {dt}")
    if len(q_shape) != 2 or q_shape[1] != n:
        raise ValueError(f"Expected q shape (B, {n}), got {q_shape}")
    batch_size = int(q_shape[0])

    if batch_size == 0 or n == 0:
        if batch_size > 0 and m > 0:
            l_arr = np.ascontiguousarray(to_host(l), dtype=dt)
            u_arr = np.ascontiguousarray(to_host(u), dtype=dt)
            if l_arr.shape != (batch_size, m) or u_arr.shape != (batch_size, m):
                raise ValueError(f"Expected l/u shape ({batch_size}, {m})")
            bad = (
                np.any(np.isnan(l_arr), axis=1)
                | np.any(np.isnan(u_arr), axis=1)
                | np.any(l_arr > u_arr, axis=1)
            )
            pr = np.max(np.abs(np.clip(0.0, l_arr, u_arr)), axis=1)
        else:
            bad = np.zeros(batch_size, dtype=bool)
            pr = np.zeros(batch_size, dtype=np.float64)
        rc_z = np.where(bad, 5, np.where(pr <= options.eps_abs, 0, 2)).astype(np.int32)
        if device_mode:
            x_z: Any = DeviceArray.empty((batch_size, n), dt, device_id=device_id)
            y_z: Any = DeviceArray.zeros((batch_size, m), dt, device_id=device_id)
            z_z: Any = DeviceArray.empty((batch_size, n), dt, device_id=device_id)
        else:
            x_z = np.empty((batch_size, n), dtype=dt)
            y_z = np.zeros((batch_size, m), dtype=dt)
            z_z = np.empty((batch_size, n), dtype=dt)
        return BatchedQPResult(
            x=x_z, y=y_z, z=z_z, values=np.zeros(batch_size, dtype=np.float64),
            primal_residuals=np.where(bad, 0.0, pr).astype(np.float64),
            dual_residuals=np.zeros(batch_size, dtype=np.float64),
            num_outer_iters=np.zeros(batch_size, dtype=np.int64),
            num_inner_iters=np.zeros(batch_size, dtype=np.int64),
            statuses=tuple(decode_qp_status(int(rc))[0] for rc in rc_z),
            converged=(rc_z == 0), compile_count=0, python_callbacks=0, ffi_calls=0,
            execution_mode="cuda_fused",
        ), 0

    kfn, _cu_mod, compiled = _CUDAQPRegistry.get_batched(n, m, dt, device_id)
    p_dev = _as_device_input(P, (batch_size, n, n), dt, device_id, "P")
    q_dev = _as_device_input(q, (batch_size, n), dt, device_id, "q")
    lx_dev = _as_device_input(lx, (batch_size, n), dt, device_id, "lx")
    ux_dev = _as_device_input(ux, (batch_size, n), dt, device_id, "ux")
    if m > 0:
        a_dev = _as_device_input(A, (batch_size, m, n), dt, device_id, "A")
        l_dev = _as_device_input(l, (batch_size, m), dt, device_id, "l")
        u_dev = _as_device_input(u, (batch_size, m), dt, device_id, "u")
        a_ptr, l_ptr, u_ptr = a_dev.ptr, l_dev.ptr, u_dev.ptr
    else:
        a_dev = l_dev = u_dev = None
        a_ptr = l_ptr = u_ptr = 0

    ws_x = None if warm_start is None else warm_start.x
    ws_y = None if warm_start is None else warm_start.y
    ws_z = None if warm_start is None else warm_start.z
    x_dev = _prepare_warm_device(ws_x, (batch_size, n), dt, device_id)
    y_dev = _prepare_warm_device(ws_y, (batch_size, m), dt, device_id)
    z_dev = _prepare_warm_device(ws_z, (batch_size, n), dt, device_id)

    ctx = get_cuda_context(device_id)
    ws_stride = max(align64_int(qp_dense_workspace_bytes(n, m, dt)), 64)
    ws_buf, rc_buf, stats_buf = (
        ctx.alloc(batch_size * ws_stride), ctx.alloc(batch_size * 4), ctx.alloc(batch_size * 48)
    )
    rc_out, stats_out = np.empty(batch_size, dtype=np.int32), np.empty((batch_size, 6), np.float64)
    try:
        c_vals: tuple[Any, ...] = (
            ctypes.c_uint64(p_dev.ptr), ctypes.c_uint64(q_dev.ptr),
            ctypes.c_uint64(a_ptr), ctypes.c_uint64(l_ptr), ctypes.c_uint64(u_ptr),
            ctypes.c_uint64(lx_dev.ptr), ctypes.c_uint64(ux_dev.ptr),
            ctypes.c_uint64(x_dev.ptr), ctypes.c_uint64(y_dev.ptr), ctypes.c_uint64(z_dev.ptr),
            ctypes.c_uint64(ws_buf.ptr), ctypes.c_int64(ws_stride),
            ctypes.c_int32(int(options.max_outer)), ctypes.c_int32(int(options.max_inner)),
            ctypes.c_double(float(options.eps_abs)), ctypes.c_double(float(options.eps_rel)),
            ctypes.c_double(float(options.sigma_init)), ctypes.c_double(float(options.rho_init)),
            ctypes.c_double(float(options.delta_init)), ctypes.c_int32(int(options.ruiz_iters)),
            ctypes.c_uint64(rc_buf.ptr), ctypes.c_uint64(stats_buf.ptr), ctypes.c_int64(batch_size),
        )
        grid_x = (batch_size + block_size - 1) // block_size
        kfn.launch(grid_x, block_size, [ctypes.byref(v) for v in c_vals])
        ctx.dtoh(rc_out, rc_buf.ptr)
        ctx.dtoh(stats_out, stats_buf.ptr)
        if device_mode:
            x_out: Any = x_dev
            y_out: Any = y_dev
            z_out: Any = z_dev
        else:
            x_out, y_out, z_out = x_dev.to_numpy(), y_dev.to_numpy(), z_dev.to_numpy()
    finally:
        ws_buf.release()
        rc_buf.release()
        stats_buf.release()
        del a_dev, l_dev, u_dev

    return BatchedQPResult(
        x=x_out, y=y_out, z=z_out, values=stats_out[:, 0].copy(),
        primal_residuals=stats_out[:, 1].copy(), dual_residuals=stats_out[:, 2].copy(),
        num_outer_iters=stats_out[:, 3].astype(np.int64),
        num_inner_iters=stats_out[:, 4].astype(np.int64),
        statuses=tuple(decode_qp_status(int(rc))[0] for rc in rc_out),
        converged=(rc_out == 0),
        compile_count=compile_count if compiled == 0 else max(compile_count, 1),
        python_callbacks=0, ffi_calls=1, execution_mode="cuda_fused",
    ), compiled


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
    "run_cuda_batched_qp",
    "build_cuda_batched_bfgs_runner",
    "build_cuda_batched_newton_runner",
]
