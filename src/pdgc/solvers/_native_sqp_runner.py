from __future__ import annotations

import ctypes

import numpy as np

from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.passes._sparse_symbolic import SparseGNPlan
from ..compiler.runtime.abi import WorkspacePool
from ..compiler.runtime.cache import ShapePolyCache, freeze_static_value
from ..compiler.runtime.llvm import compile_module_function
from ..compiler.runtime.llvm._solver_sqp import (
    SparseSQPConstraintPlan,
    SparseSQPTopology,
    analyze_sparse_sqp_topology,
    emit_sqp_dense_module,
    emit_sqp_sparse_module,
    sqp_dense_workspace_bytes,
    sqp_sparse_workspace_bytes,
)
from ..typing.pytree import FlatLayout
from ..typing.shapes import DimExpr, SymDim
from ._native_runners import decode_native_status, pack_sym_and_extra
from .base import SolverOptions, SolverStatus
from .protocol import NativeSolveOutput, NativeSolverRunner


def _decode_sqp_status(code: int, label: str) -> tuple[SolverStatus, bool]:
    if code == 5:
        return SolverStatus.INFEASIBLE, False
    return decode_native_status(code, label)


def _resolve_qp_tols(
    dtype: np.dtype, gtol: float, ctol: float, qp_tol: float | None
) -> tuple[float, float]:
    if qp_tol is not None:
        v = float(qp_tol)
        return v, v
    if dtype == np.dtype(np.float32):
        return max(1e-6, min(1e-5, 0.1 * min(gtol, ctol))), 1e-5
    t = max(1e-11, min(1e-9, 1e-3 * min(gtol, ctol)))
    return t, t


def build_native_sqp_dense_runner(
    fg_ir: KernelIR,
    val_ir: KernelIR,
    eq_ir: KernelIR | None,
    ineq_ir: KernelIR | None,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    *,
    has_bounds: bool = False,
    constraint_tol: float | None = None,
    merit_eta: float = 1e-4,
    merit_tau: float = 0.5,
    merit_rho: float = 0.5,
    max_ls_iter: int = 25,
    qp_max_outer: int = 50,
    qp_max_inner: int = 40,
    qp_tol: float | None = None,
    opt_level: int = 3,
) -> NativeSolverRunner:
    all_sym_dims = tuple(
        dict.fromkeys(
            (
                *fg_ir.sym_dims,
                *val_ir.sym_dims,
                *(eq_ir.sym_dims if eq_ir is not None else ()),
                *(ineq_ir.sym_dims if ineq_ir is not None else ()),
                *(
                    d
                    for expr in (flat_layout.total_size, eq_dim_expr, ineq_dim_expr)
                    for t in expr.terms
                    for d in t.dims
                ),
            )
        )
    )
    entry = f"pdgc_sqp_dn_{fg_ir.name}"
    mod = emit_sqp_dense_module(
        fg_ir,
        val_ir,
        eq_ir,
        ineq_ir,
        flat_layout,
        eq_dim_expr,
        ineq_dim_expr,
        all_sym_dims,
        entry_name=entry,
        has_bounds=has_bounds,
    )
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32,
        vp, vp, vp, vp, vp, vp, i64, i32, i32,
        f64, f64, f64, f64, f64, f64, i32, i32, f64, f64, vp,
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
            lb_buf = ub_buf = dummy
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(all_sym_dims, dim_values, extra_args)
        ws_bytes = sqp_dense_workspace_bytes(
            fg_ir, val_ir, eq_ir, ineq_ir, flat_layout, eq_dim_expr, ineq_dim_expr, dim_values
        )
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(6, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        ctol = float(options.tol if constraint_tol is None else constraint_tol)
        q_ea, q_er = _resolve_qp_tols(dt, gtol, ctol, qp_tol)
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
                int(max_ls_iter),
                gtol,
                ctol,
                float(options.xtol),
                float(merit_eta),
                float(merit_tau),
                float(merit_rho),
                int(qp_max_outer),
                int(qp_max_inner),
                q_ea,
                q_er,
                stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = _decode_sqp_status(rc, "sqp_dense")
        return NativeSolveOutput(
            x_flat=x,
            value=float(stats[0]),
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


def build_native_sqp_sparse_runner(
    gn_plan: SparseGNPlan,
    con_plan: SparseSQPConstraintPlan,
    gn_ir: KernelIR,
    val_ir: KernelIR,
    con_jac_ir: KernelIR | None,
    flat_layout: FlatLayout,
    *,
    has_bounds: bool = False,
    constraint_tol: float | None = None,
    merit_eta: float = 1e-4,
    merit_tau: float = 0.5,
    merit_rho: float = 0.5,
    max_ls_iter: int = 25,
    qp_max_outer: int = 50,
    qp_max_inner: int = 40,
    qp_tol: float | None = None,
    opt_level: int = 3,
) -> NativeSolverRunner:
    all_sym_dims = tuple(
        dict.fromkeys(
            (
                gn_plan.vertex_dim,
                *gn_ir.sym_dims,
                *val_ir.sym_dims,
                *(con_jac_ir.sym_dims if con_jac_ir is not None else ()),
                *(t.batch_dim for t in con_plan.terms if t.batch_dim is not None),
            )
        )
    )
    entry = f"pdgc_sqp_sp_{gn_ir.name}"
    mod = emit_sqp_sparse_module(
        gn_ir,
        val_ir,
        con_jac_ir,
        gn_plan,
        con_plan,
        all_sym_dims,
        entry_name=entry,
        has_bounds=has_bounds,
    )
    addr, handle = compile_module_function(mod, entry, opt_level=opt_level)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32,
        vp, vp, vp, vp, vp,
        i64, i64, i64, i64, i64, i64,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, i64, i32, i32,
        f64, f64, f64, f64, f64, f64, i32, i32, f64, f64, vp,
    )(addr)
    pool = WorkspacePool(64)
    dt = flat_layout.dtype
    topo_cache: ShapePolyCache[SparseSQPTopology] = ShapePolyCache(max_entries=16)
    idx_positions = tuple(
        sorted(
            {
                acc.idx_input_pos - 1
                for term in (*gn_plan.active_terms(), *con_plan.active_terms())
                for acc in term.accesses
                if acc.idx_input_pos is not None
            }
        )
    )
    batch_syms = tuple(
        t.batch_dim
        for t in (*gn_plan.active_terms(), *con_plan.terms)
        if t.batch_dim is not None
    )
    topo_syms = tuple(dict.fromkeys((gn_plan.vertex_dim, *batch_syms)))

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
        topo = topo_cache.get(topo_key)
        if topo is None:
            topo = analyze_sparse_sqp_topology(
                gn_plan, con_plan, dim_values, extra_args, use_rcm=True
            )
            topo_cache.put(topo_key, topo)
        if topo.n == 0:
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
        dummy_f = np.zeros(1, dtype=dt)
        dummy_i64 = np.zeros(1, dtype=np.int64)
        dummy_i32 = np.zeros(1, dtype=np.int32)
        dummy_i8 = np.zeros(1, dtype=np.int8)
        if has_bounds and bounds_flat is not None:
            lb_buf = np.ascontiguousarray(bounds_flat[0], dtype=dt)
            ub_buf = np.ascontiguousarray(bounds_flat[1], dtype=dt)
        else:
            lb_buf = ub_buf = dummy_f
        full_dims = {
            **dim_values,
            gn_plan.h_len_sym: topo.p_fac.h_buf_size,
            con_plan.a_len_sym: topo.a_nnz,
        }
        gn_smaps = tuple(s if s.size > 0 else dummy_i32 for s in topo.p_fac.scatter_maps)
        a_smaps = tuple(s if s.size > 0 else dummy_i32 for s in topo.a_smaps)
        all_extra = (*extra_args, *gn_smaps, *a_smaps)
        sym_arr, _kept, extra_ptrs = pack_sym_and_extra(all_sym_dims, full_dims, all_extra)
        kkt = topo.kkt_sym
        ws_bytes = sqp_sparse_workspace_bytes(
            gn_ir,
            val_ir,
            con_jac_ir,
            topo.n,
            topo.m,
            topo.p_fac.nnz,
            topo.p_fac.h_buf_size,
            topo.a_nnz,
            kkt.kkt_nnz,
            kkt.kkt_lnnz,
            dt,
            full_dims,
        )
        ws = pool.acquire(ws_bytes)
        stats = np.zeros(6, dtype=np.float64)
        gtol = min(float(options.tol), float(options.gtol))
        ctol = float(options.tol if constraint_tol is None else constraint_tol)
        q_ea, q_er = _resolve_qp_tols(dt, gtol, ctol, qp_tol)

        def _p64(arr: np.ndarray) -> int:
            return arr.ctypes.data if arr.size > 0 else dummy_i64.ctypes.data

        def _p8(arr: np.ndarray) -> int:
            return arr.ctypes.data if arr.size > 0 else dummy_i8.ctypes.data

        rc = int(
            cfn(
                sym_arr.ctypes.data,
                ctypes.cast(extra_ptrs, vp),
                x.ctypes.data,
                lb_buf.ctypes.data,
                ub_buf.ctypes.data,
                topo.n,
                topo.p_fac.nnz,
                topo.p_fac.h_buf_size,
                topo.a_nnz,
                kkt.kkt_nnz,
                kkt.kkt_lnnz,
                _p64(topo.p_fac.Ap),
                _p64(topo.p_fac.Ai),
                _p64(topo.p_fac.diag_pos),
                _p64(topo.a_ap),
                _p64(topo.a_ai),
                _p64(kkt.Ap),
                _p64(kkt.Ai),
                _p64(kkt.etree),
                _p64(kkt.Lnz),
                _p64(kkt.Lp),
                _p64(kkt.Li),
                _p64(kkt.perm),
                _p8(kkt.col_signs),
                _p64(kkt.p_to_kkt),
                _p64(kkt.a_to_kkt),
                _p64(kkt.a_row_idx),
                ws.ctypes.data,
                ws_bytes,
                int(options.max_iter),
                int(max_ls_iter),
                gtol,
                ctol,
                float(options.xtol),
                float(merit_eta),
                float(merit_tau),
                float(merit_rho),
                int(qp_max_outer),
                int(qp_max_inner),
                q_ea,
                q_er,
                stats.ctypes.data,
            )
        )
        del _keep_jit
        status, conv = _decode_sqp_status(rc, "sqp_sparse")
        return NativeSolveOutput(
            x_flat=x,
            value=float(stats[0]),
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


__all__ = ["build_native_sqp_dense_runner", "build_native_sqp_sparse_runner"]
