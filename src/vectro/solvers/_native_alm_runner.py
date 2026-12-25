from __future__ import annotations

import ctypes

import numpy as np

from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.runtime.abi import CompiledKernel, WorkspacePool
from ..compiler.runtime.llvm import (
    alm_workspace_bytes,
    compile_module_function,
    emit_alm_module,
)
from ..typing.pytree import FlatLayout
from ..typing.shapes import DimExpr, SymDim
from ._native_runners import decode_native_status, pack_sym_and_extra
from .base import SolverOptions
from .protocol import NativeSolveOutput, NativeSolverRunner


def build_native_alm_runner(
    alm_fg_ir: KernelIR,
    con_ir: KernelIR,
    f_kernel: CompiledKernel | None,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    *,
    inner_method: str = "lbfgs",
    alm_hvp_ir: KernelIR | None = None,
    history_size: int = 10,
    has_bounds: bool = False,
    inner_max_iter: int = 100,
    init_rho: float = 1.0,
    rho_scale: float = 5.0,
    max_rho: float = 1e8,
    constraint_tol: float | None = None,
    cg_max_iter: int = 50,
    opt_level: int = 3,
) -> NativeSolverRunner:
    entry = f"vectro_alm_{inner_method}_{alm_fg_ir.name}"
    mod = emit_alm_module(
        alm_fg_ir,
        con_ir,
        flat_layout,
        eq_dim_expr,
        ineq_dim_expr,
        inner_method=inner_method,
        alm_hvp_ir=alm_hvp_ir,
        entry_name=entry,
        history_size=history_size,
        has_bounds=has_bounds,
        cg_max_iter=cg_max_iter,
    )
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32, vp, vp, vp, vp, vp, vp, i64, i32, i32, f64, f64, f64, f64, f64, vp
    )(addr)
    pool = WorkspacePool(64)
    dt = flat_layout.dtype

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
            lb_buf = dummy
            ub_buf = dummy
        sym_arr, kept_extra, extra_ptrs = pack_sym_and_extra(
            alm_fg_ir.sym_dims, dim_values, extra_args
        )
        ws_bytes = alm_workspace_bytes(
            alm_fg_ir,
            con_ir,
            flat_layout,
            eq_dim_expr,
            ineq_dim_expr,
            dim_values,
            inner_method=inner_method,
            history_size=history_size,
            alm_hvp_ir=alm_hvp_ir,
        )
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(6, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        ctol = float(options.tol if constraint_tol is None else constraint_tol)
        rc = int(
            cfn(
                sym_arr.ctypes.data,
                ctypes.cast(extra_ptrs, vp),
                x_buf.ctypes.data,
                lb_buf.ctypes.data,
                ub_buf.ctypes.data,
                ws.ctypes.data,
                ws_bytes,
                int(options.max_iter),
                int(inner_max_iter),
                gtol,
                ctol,
                float(init_rho),
                float(rho_scale),
                float(max_rho),
                stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = decode_native_status(rc, f"alm_{inner_method}")
        f_val = float(stats[0])
        if f_kernel is not None:
            x_leaves = [
                np.ascontiguousarray(
                    x[
                        blk.offset_expr.eval(dim_values) : blk.offset_expr.eval(dim_values)
                        + blk.size_expr.eval(dim_values)
                    ].reshape(blk.shape.concrete(dim_values))
                )
                for blk in flat_layout.blocks
            ]
            f_outs = f_kernel.call([*x_leaves, *kept_extra], dim_values)
            f_val = float(np.asarray(f_outs[0]).reshape(-1)[0])
        return NativeSolveOutput(
            x_flat=x,
            value=f_val,
            grad_norm=float(stats[1]),
            constraint_violation=float(stats[2]),
            num_iters=int(stats[3]),
            num_fev=int(stats[4]),
            status=status,
            converged=conv,
            python_callbacks=0,
            ffi_calls=1,
            execution_mode="native_fused",
        )

    return runner


def build_native_alm_lbfgs_runner(
    alm_fg_ir: KernelIR,
    con_ir: KernelIR,
    f_kernel: CompiledKernel | None,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    *,
    history_size: int = 10,
    has_bounds: bool = False,
    inner_max_iter: int = 100,
    init_rho: float = 1.0,
    rho_scale: float = 5.0,
    max_rho: float = 1e8,
    constraint_tol: float | None = None,
    opt_level: int = 3,
) -> NativeSolverRunner:
    return build_native_alm_runner(
        alm_fg_ir,
        con_ir,
        f_kernel,
        flat_layout,
        eq_dim_expr,
        ineq_dim_expr,
        inner_method="lbfgsb" if has_bounds else "lbfgs",
        history_size=history_size,
        has_bounds=has_bounds,
        inner_max_iter=inner_max_iter,
        init_rho=init_rho,
        rho_scale=rho_scale,
        max_rho=max_rho,
        constraint_tol=constraint_tol,
        opt_level=opt_level,
    )


__all__ = ["build_native_alm_runner", "build_native_alm_lbfgs_runner"]
