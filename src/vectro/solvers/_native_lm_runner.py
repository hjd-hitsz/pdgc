from __future__ import annotations

import ctypes

import numpy as np

from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.passes._sparse_symbolic import SparseGNPlan, SymbolicSparseFactor
from ..compiler.runtime.abi import WorkspacePool
from ..compiler.runtime.cache import ShapePolyCache, freeze_static_value
from ..compiler.runtime.llvm import (
    compile_module_function,
    emit_lm_dense_module,
    emit_lm_sparse_module,
    lm_dense_workspace_bytes,
    lm_sparse_workspace_bytes,
)
from ..typing.pytree import FlatLayout
from ..typing.shapes import SymDim
from ._native_runners import decode_native_status, pack_sym_and_extra
from .base import SolverOptions, SolverStatus
from .protocol import NativeSolveOutput, NativeSolverRunner


def build_native_lm_sparse_runner(
    plan: SparseGNPlan,
    gn_ir: KernelIR,
    cost_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    solver_mode: int,
    lin_mode: int,
    tau: float,
    max_inner_steps: int = 20,
    cg_max_iter: int | None = None,
    cg_tol: float = 1e-6,
    opt_level: int = 3,
) -> NativeSolverRunner:
    entry = f"vectro_lm_sp_{gn_ir.name}"
    mod = emit_lm_sparse_module(gn_ir, cost_ir, entry_name=entry)
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32,
        vp,
        vp,
        vp,
        i64,
        i64,
        i64,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        i64,
        i32,
        i32,
        i32,
        i32,
        i32,
        f64,
        f64,
        f64,
        f64,
        f64,
        vp,
    )(addr)
    pool = WorkspacePool(64)
    dt = flat_layout.dtype
    sym_cache: ShapePolyCache[SymbolicSparseFactor] = ShapePolyCache(max_entries=16)
    idx_positions = tuple(
        sorted(
            {
                acc.idx_input_pos - 1
                for term in plan.active_terms()
                for acc in term.accesses
                if acc.idx_input_pos is not None
            }
        )
    )
    batch_syms = tuple(t.batch_dim for t in plan.active_terms() if t.batch_dim is not None)
    topo_syms = tuple(dict.fromkeys((plan.vertex_dim, *batch_syms)))
    label = "levenberg_marquardt" if solver_mode == 0 else "gauss_newton"

    def runner(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None,
        options: SolverOptions,
    ) -> NativeSolveOutput:
        _keep_jit = handle
        x = np.ascontiguousarray(x0_flat, dtype=dt).copy()
        topo_key = (
            tuple(int(dim_values[s]) for s in topo_syms),
            *(freeze_static_value(extra_args[pos]) for pos in idx_positions),
        )
        fac = sym_cache.get(topo_key)
        if fac is None:
            fac = plan.analyze(dim_values, extra_args, use_rcm=True)
            sym_cache.put(topo_key, fac)
        if fac.n == 0:
            del _keep_jit
            return NativeSolveOutput(
                x_flat=x,
                value=0.0,
                grad_norm=0.0,
                constraint_violation=0.0,
                num_iters=0,
                num_fev=0,
                status=SolverStatus.CONVERGED,
                converged=True,
                python_callbacks=0,
                ffi_calls=0,
                execution_mode="native_fused",
            )
        full_dims = {**dim_values, plan.h_len_sym: fac.h_buf_size}
        all_extra = (*extra_args, *fac.scatter_maps)
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(gn_ir.sym_dims, full_dims, all_extra)
        ws_bytes = lm_sparse_workspace_bytes(
            gn_ir, cost_ir, fac.n, fac.h_buf_size, fac.lnnz, dt, full_dims
        )
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(6, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        cg_iters = int(cg_max_iter) if cg_max_iter is not None else max(2 * fac.n, 50)
        dummy_i64 = np.zeros(1, dtype=np.int64)
        p_perm = fac.perm.ctypes.data if fac.perm.size > 0 else dummy_i64.ctypes.data
        p_ap = fac.Ap.ctypes.data if fac.Ap.size > 0 else dummy_i64.ctypes.data
        p_ai = fac.Ai.ctypes.data if fac.Ai.size > 0 else dummy_i64.ctypes.data
        p_dpos = fac.diag_pos.ctypes.data if fac.diag_pos.size > 0 else dummy_i64.ctypes.data
        p_etree = fac.etree.ctypes.data if fac.etree.size > 0 else dummy_i64.ctypes.data
        p_lnz = fac.Lnz.ctypes.data if fac.Lnz.size > 0 else dummy_i64.ctypes.data
        p_lp = fac.Lp.ctypes.data if fac.Lp.size > 0 else dummy_i64.ctypes.data
        rc = int(
            cfn(
                sym_arr.ctypes.data,
                ctypes.cast(extra_ptrs, vp),
                x.ctypes.data,
                fac.n,
                fac.h_buf_size,
                fac.lnnz,
                p_perm,
                p_ap,
                p_ai,
                p_dpos,
                p_etree,
                p_lnz,
                p_lp,
                ws.ctypes.data,
                ws_bytes,
                int(solver_mode),
                int(lin_mode),
                int(options.max_iter),
                int(max_inner_steps),
                cg_iters,
                gtol,
                float(options.xtol),
                float(options.ftol),
                float(tau),
                float(cg_tol),
                stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = decode_native_status(rc, label)
        return NativeSolveOutput(
            x_flat=x,
            value=float(stats[0]),
            grad_norm=float(stats[1]),
            constraint_violation=0.0,
            num_iters=int(stats[2]),
            num_fev=int(stats[3]),
            status=status,
            converged=conv,
            python_callbacks=0,
            ffi_calls=1,
            execution_mode="native_fused",
        )

    return runner


def build_native_lm_dense_runner(
    gn_ir: KernelIR,
    r_ir: KernelIR,
    flat_layout: FlatLayout,
    *,
    solver_mode: int,
    tau: float,
    max_inner_steps: int = 20,
    opt_level: int = 3,
) -> NativeSolverRunner:
    entry = f"vectro_lm_dn_{gn_ir.name}"
    mod = emit_lm_dense_module(gn_ir, r_ir, flat_layout, entry_name=entry)
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(i32, vp, vp, vp, vp, i64, i32, i32, i32, f64, f64, f64, f64, vp)(addr)
    pool = WorkspacePool(64)
    dt = flat_layout.dtype
    label = "levenberg_marquardt" if solver_mode == 0 else "gauss_newton"

    def runner(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None,
        options: SolverOptions,
    ) -> NativeSolveOutput:
        _keep_jit = handle
        x = np.ascontiguousarray(x0_flat, dtype=dt).copy()
        if x.size == 0 or r_ir.outputs[0].shape.total_size_expr().eval(dim_values) == 0:
            del _keep_jit
            return NativeSolveOutput(
                x_flat=x,
                value=0.0,
                grad_norm=0.0,
                constraint_violation=0.0,
                num_iters=0,
                num_fev=0,
                status=SolverStatus.CONVERGED,
                converged=True,
                python_callbacks=0,
                ffi_calls=0,
                execution_mode="native_fused",
            )
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(gn_ir.sym_dims, dim_values, extra_args)
        ws_bytes = lm_dense_workspace_bytes(gn_ir, r_ir, flat_layout, dim_values)
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(5, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        rc = int(
            cfn(
                sym_arr.ctypes.data,
                ctypes.cast(extra_ptrs, vp),
                x.ctypes.data,
                ws.ctypes.data,
                ws_bytes,
                int(solver_mode),
                int(options.max_iter),
                int(max_inner_steps),
                gtol,
                float(options.xtol),
                float(options.ftol),
                float(tau),
                stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = decode_native_status(rc, label)
        return NativeSolveOutput(
            x_flat=x,
            value=float(stats[0]),
            grad_norm=float(stats[1]),
            constraint_violation=0.0,
            num_iters=int(stats[2]),
            num_fev=int(stats[3]),
            status=status,
            converged=conv,
            python_callbacks=0,
            ffi_calls=1,
            execution_mode="native_fused",
        )

    return runner


__all__ = ["build_native_lm_sparse_runner", "build_native_lm_dense_runner"]
