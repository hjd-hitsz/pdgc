from __future__ import annotations

import ctypes
import threading

import numpy as np

from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.runtime.abi import WorkspacePool
from ..compiler.runtime.llvm import (
    batched_bfgs_workspace_bytes,
    bfgs_workspace_bytes,
    compile_module_function,
    dense_newton_workspace_bytes,
    emit_batched_bfgs_module,
    emit_bfgs_module,
    emit_dense_newton_module,
    emit_trust_region_newton_cg_module,
    trust_region_newton_cg_workspace_bytes,
)
from ..compiler.runtime.llvm.engine import LLVMJITEngine
from ..compiler.runtime.parallel import dispatch_range_chunks
from ..config import RuntimeConfig
from ..typing.pytree import FlatLayout
from ..typing.shapes import SymDim
from ._native_runners import decode_native_status, pack_sym_and_extra
from .base import SolverOptions, SolverStatus
from .protocol import NativeSolveOutput, NativeSolverRunner


def build_native_bfgs_runner(
    fg_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    has_bounds: bool = False,
    use_strong_wolfe: bool = True,
    opt_level: int = 3,
) -> NativeSolverRunner:
    entry = f"vectro_bfgs_{fg_ir.name}"
    mod = emit_bfgs_module(
        fg_ir,
        flat_layout,
        entry_name=entry,
        has_bounds=has_bounds,
        use_strong_wolfe=use_strong_wolfe and not has_bounds,
    )
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, vp, vp, i64, i32, f64, f64, f64, vp)(addr)
    pool, dt = WorkspacePool(64), flat_layout.dtype

    def runner(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None,
        options: SolverOptions,
    ) -> NativeSolveOutput:
        _keep_jit = handle
        x = np.ascontiguousarray(x0_flat, dtype=dt).copy()
        x_buf = np.zeros(1, dtype=dt) if x.size == 0 else x
        dummy = np.zeros(1, dtype=dt)
        if has_bounds and bounds_flat is not None and x.size > 0:
            lb_buf = np.ascontiguousarray(bounds_flat[0], dtype=dt)
            ub_buf = np.ascontiguousarray(bounds_flat[1], dtype=dt)
        else:
            lb_buf = ub_buf = dummy
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(fg_ir.sym_dims, dim_values, extra_args)
        ws_bytes = bfgs_workspace_bytes(fg_ir, flat_layout, dim_values)
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(4, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        rc = int(
            cfn(
                sym_arr.ctypes.data, ctypes.cast(extra_ptrs, vp), x_buf.ctypes.data,
                lb_buf.ctypes.data, ub_buf.ctypes.data, ws.ctypes.data, ws_bytes,
                int(options.max_iter), gtol, 0.0, float(options.xtol), stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = decode_native_status(rc, "bfgs")
        return NativeSolveOutput(
            x, float(stats[0]), float(stats[1]), 0.0, int(stats[2]), int(stats[3]),
            status, conv, 0, 1, "native_fused",
        )

    return runner


def build_native_batched_bfgs_runner(
    fg_ir: KernelIR,
    batch_dim: SymDim,
    local_dim: int,
    flat_layout: FlatLayout,
    *,
    opt_level: int = 3,
) -> NativeSolverRunner:
    entry = f"vectro_bbfgs_{fg_ir.name}"
    range_entry = f"{entry}_range"
    mod = emit_batched_bfgs_module(
        fg_ir, batch_dim, local_dim, entry_name=entry, range_entry_name=range_entry
    )
    addrs, handle = LLVMJITEngine.default().compile_module(
        mod, (entry, range_entry), opt_level=opt_level
    )
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64, vp)(addrs[entry])
    rcfn = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64, vp, i64, i64)(addrs[range_entry])
    pool, dt = WorkspacePool(64), flat_layout.dtype

    def runner(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None,
        options: SolverOptions,
    ) -> NativeSolveOutput:
        _keep_jit = handle
        x = np.ascontiguousarray(x0_flat, dtype=dt).copy()
        batch = int(dim_values[batch_dim])
        if batch == 0 or local_dim == 0:
            del _keep_jit
            return NativeSolveOutput(
                x, 0.0, 0.0, 0.0, 0, 0, SolverStatus.CONVERGED, True, 0, 0, "native_fused"
            )
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(fg_ir.sym_dims, dim_values, extra_args)
        gtol = min(float(options.tol), float(options.gtol))
        if RuntimeConfig.effective_threads(batch) <= 1:
            ws_bytes = batched_bfgs_workspace_bytes(fg_ir, batch_dim, local_dim, dt, dim_values)
            ws = pool.acquire(ws_bytes)
            stats = np.zeros(4, dtype=np.float64)
            rc = int(
                cfn(
                    sym_arr.ctypes.data, ctypes.cast(extra_ptrs, vp), x.ctypes.data,
                    ws.ctypes.data, ws_bytes, int(options.max_iter), gtol, stats.ctypes.data,
                )
            )
            sum_f, max_gn, max_it, tot_fev, ffi_calls = (
                float(stats[0]), float(stats[1]), int(stats[2]), int(stats[3]), 1,
            )
        else:
            sym_p, ex_p, x_p = sym_arr.ctypes.data, ctypes.addressof(extra_ptrs), x.ctypes.data
            res_lock = threading.Lock()
            chunk_results: list[tuple[int, float, float, int, int]] = []

            def worker(b_start: int, b_end: int) -> int:
                c_dims = {**dim_values, batch_dim: b_end - b_start}
                c_ws_b = batched_bfgs_workspace_bytes(fg_ir, batch_dim, local_dim, dt, c_dims)
                c_ws = pool.acquire(c_ws_b)
                c_st = np.zeros(4, dtype=np.float64)
                c_rc = int(
                    rcfn(
                        sym_p, ex_p, x_p, c_ws.ctypes.data, c_ws_b,
                        int(options.max_iter), gtol, c_st.ctypes.data, b_start, b_end,
                    )
                )
                with res_lock:
                    chunk_results.append(
                        (c_rc, float(c_st[0]), float(c_st[1]), int(c_st[2]), int(c_st[3]))
                    )
                return 0

            dispatch_range_chunks(batch, 1, worker)
            rc = max((r[0] for r in chunk_results), default=0)
            sum_f = sum(r[1] for r in chunk_results)
            max_gn = max((r[2] for r in chunk_results), default=0.0)
            max_it = max((r[3] for r in chunk_results), default=0)
            tot_fev = sum(r[4] for r in chunk_results)
            ffi_calls = len(chunk_results)

        del _keep_jit
        status, conv = decode_native_status(rc, "batched_bfgs")
        return NativeSolveOutput(
            x, sum_f, max_gn, 0.0, max_it, tot_fev, status, conv, 0, ffi_calls, "native_fused"
        )

    return runner


def build_native_dense_newton_runner(
    fgh_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    init_reg: float = 1e-8,
    opt_level: int = 3,
) -> NativeSolverRunner:
    entry = f"vectro_dnewton_{fgh_ir.name}"
    mod = emit_dense_newton_module(fgh_ir, flat_layout, entry_name=entry)
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, f64, f64, f64, f64, vp)(addr)
    pool, dt = WorkspacePool(64), flat_layout.dtype

    def runner(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None,
        options: SolverOptions,
    ) -> NativeSolveOutput:
        _keep_jit = handle
        x = np.ascontiguousarray(x0_flat, dtype=dt).copy()
        x_buf = np.zeros(1, dtype=dt) if x.size == 0 else x
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(fgh_ir.sym_dims, dim_values, extra_args)
        ws_bytes = dense_newton_workspace_bytes(fgh_ir, flat_layout, dim_values)
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(4, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        rc = int(
            cfn(
                sym_arr.ctypes.data, ctypes.cast(extra_ptrs, vp), x_buf.ctypes.data,
                ws.ctypes.data, ws_bytes, int(options.max_iter), gtol, 0.0,
                float(options.xtol), float(init_reg), stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = decode_native_status(rc, "dense_newton")
        return NativeSolveOutput(
            x, float(stats[0]), float(stats[1]), 0.0, int(stats[2]), int(stats[3]),
            status, conv, 0, 1, "native_fused",
        )

    return runner


def build_native_tr_ncg_runner(
    fg_ir: KernelIR,
    hvp_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    init_radius: float = 1.0,
    max_radius: float = 1e3,
    min_radius: float = 1e-12,
    eta: float = 1e-4,
    cg_max_iter: int | None = None,
    opt_level: int = 3,
) -> NativeSolverRunner:
    entry = f"vectro_trncg_{fg_ir.name}"
    mod = emit_trust_region_newton_cg_module(fg_ir, hvp_ir, flat_layout, entry_name=entry)
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32, vp, vp, vp, vp, i64, i32, i32, f64, f64, f64, f64, f64, f64, f64, vp
    )(addr)
    pool, dt = WorkspacePool(64), flat_layout.dtype

    def runner(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None,
        options: SolverOptions,
    ) -> NativeSolveOutput:
        _keep_jit = handle
        x = np.ascontiguousarray(x0_flat, dtype=dt).copy()
        x_buf = np.zeros(1, dtype=dt) if x.size == 0 else x
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(fg_ir.sym_dims, dim_values, extra_args)
        ws_bytes = trust_region_newton_cg_workspace_bytes(fg_ir, hvp_ir, flat_layout, dim_values)
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(5, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        cg_iters = int(cg_max_iter) if cg_max_iter is not None else max(2 * x.size, 20)
        rc = int(
            cfn(
                sym_arr.ctypes.data, ctypes.cast(extra_ptrs, vp), x_buf.ctypes.data,
                ws.ctypes.data, ws_bytes, int(options.max_iter), cg_iters, gtol, 0.0,
                float(options.xtol), float(init_radius), float(max_radius),
                float(min_radius), float(eta), stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = decode_native_status(rc, "trust_region_newton_cg")
        return NativeSolveOutput(
            x, float(stats[0]), float(stats[1]), 0.0, int(stats[2]), int(stats[3]),
            status, conv, 0, 1, "native_fused",
        )

    return runner


__all__ = [
    "build_native_bfgs_runner",
    "build_native_batched_bfgs_runner",
    "build_native_dense_newton_runner",
    "build_native_tr_ncg_runner",
]
