from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ...compiler.passes._qp_plan_types import (
    QPBandedPlan,
    QPChainPlan,
    QPDensePlan,
    QPSparsePlan,
)
from ...compiler.runtime.abi import WorkspacePool
from ...compiler.runtime.cache import ShapePolyCache
from ...compiler.runtime.interpreter import InterpreterKernel
from ...compiler.runtime.llvm._solver_qp_fused import (
    emit_qp_fused_banded_module,
    emit_qp_fused_chain_module,
    emit_qp_fused_dense_module,
    emit_qp_fused_sparse_module,
    qp_fused_banded_workspace_bytes,
    qp_fused_chain_workspace_bytes,
    qp_fused_dense_workspace_bytes,
    qp_fused_sparse_workspace_bytes,
)
from ...compiler.runtime.llvm._solver_qp_fused_sparse_kkt import (
    SparseFusedSymbolic,
    build_sparse_fused_symbolic,
)
from ...compiler.runtime.llvm.engine import compile_module_function
from ...exceptions import PDGCShapeError
from ...typing.pytree import FlatLayout
from ...typing.shapes import SymDim
from .types import QPOptions, QPResult, QPWarmStart, decode_qp_status


def _ptr_or_dummy(arr: np.ndarray, dummy: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data if arr.size > 0 else dummy.ctypes.data)


def _prepare_io_buffers(
    flat_layout: FlatLayout,
    dim_values: dict[SymDim, int],
    x0_flat: np.ndarray,
    m_tot: int,
    warm_start: QPWarmStart | None,
    bounds_const: tuple[np.ndarray, np.ndarray],
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    dt = flat_layout.dtype
    n = int(x0_flat.size)
    if warm_start is not None and warm_start.x is not None:
        x_io = np.ascontiguousarray(flat_layout.pack(warm_start.x, dim_values), dtype=dt).copy()
    else:
        x_io = np.ascontiguousarray(x0_flat, dtype=dt).copy()
    if warm_start is not None and warm_start.y is not None:
        y_raw = np.asarray(warm_start.y, dtype=dt).reshape(-1)
        if y_raw.size != m_tot:
            raise PDGCShapeError(f"warm_start.y length {y_raw.size} != {m_tot}")
        y_io = np.ascontiguousarray(y_raw, dtype=dt).copy()
    else:
        y_io = np.zeros(m_tot, dtype=dt)
    if warm_start is not None and warm_start.z is not None:
        ws_z = warm_start.z
        if isinstance(ws_z, np.ndarray) and ws_z.ndim == 1 and ws_z.size == n:
            z_io = np.ascontiguousarray(ws_z, dtype=dt).copy()
        else:
            z_io = np.ascontiguousarray(flat_layout.pack(ws_z, dim_values), dtype=dt).copy()
    else:
        z_io = np.zeros(n, dtype=dt)
    lx_c = np.ascontiguousarray(bounds_const[0], dtype=dt)
    ux_c = np.ascontiguousarray(bounds_const[1], dtype=dt)
    act_in = np.zeros(m_tot, dtype=np.int8)
    act_box = np.zeros(n, dtype=np.int8)
    stats = np.zeros(6, dtype=np.float64)
    dummy = np.zeros(1, dtype=dt)
    return x_io, y_io, z_io, lx_c, ux_c, act_in, act_box, stats, dummy


def _build_sym_and_theta(
    sym_dims: tuple[SymDim, ...],
    dim_values: dict[SymDim, int],
    extra_args: Sequence[np.ndarray],
) -> tuple[np.ndarray, Any, list[np.ndarray], np.ndarray]:
    sym_arr = np.empty(max(len(sym_dims), 1), dtype=np.int64)
    for i, s in enumerate(sym_dims):
        sym_arr[i] = int(dim_values[s])
    dummy = np.zeros(1, dtype=np.int64)
    kept: list[np.ndarray] = []
    ptrs = (ctypes.c_void_p * max(len(extra_args), 1))()
    for i, a in enumerate(extra_args):
        c_arr = np.ascontiguousarray(a)
        kept.append(c_arr)
        ptrs[i] = ctypes.c_void_p(c_arr.ctypes.data if c_arr.size > 0 else dummy.ctypes.data)
    return sym_arr, ptrs, kept, dummy


def _pack_qp_result(
    rc: int,
    flat_layout: FlatLayout,
    dim_values: dict[SymDim, int],
    x_io: np.ndarray,
    y_io: np.ndarray,
    z_io: np.ndarray,
    act_in: np.ndarray,
    act_box: np.ndarray,
    stats: np.ndarray,
    compile_count: int,
) -> QPResult:
    status, converged = decode_qp_status(rc)
    return QPResult(
        x=flat_layout.unpack(x_io, dim_values),
        y=y_io,
        z=flat_layout.unpack(z_io, dim_values),
        value=float(stats[0]),
        primal_residual=float(stats[1]),
        dual_residual=float(stats[2]),
        num_outer_iters=int(round(float(stats[3]))),
        num_inner_iters=int(round(float(stats[4]))),
        status=status,
        converged=converged,
        active_in=act_in,
        active_box=act_box,
        compile_count=compile_count,
        python_callbacks=0,
        ffi_calls=1,
        execution_mode="native_fused",
    )


def build_dense_fused_runner(
    plan: QPDensePlan,
    flat_layout: FlatLayout,
) -> Callable[..., QPResult]:
    dt = plan.dtype
    mod = emit_qp_fused_dense_module(plan)
    fn_addr, jit_handle = compile_module_function(mod, "pdgc_qp_fused_dense")
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i64, i32, i32, i32,
        f64, f64, f64, f64, f64, vp,
    )(fn_addr)

    const_p = (
        np.ascontiguousarray(InterpreterKernel(plan.const_p_ir).call((), {})[0], dtype=dt)
        if plan.const_p_ir is not None
        else np.zeros(1, dtype=dt)
    )
    const_a_arrs: list[np.ndarray] = []
    const_a_ptrs = (vp * max(len(plan.channels), 1))()
    for k, ch in enumerate(plan.channels):
        arr_k = (
            np.ascontiguousarray(InterpreterKernel(ch.const_a_ir).call((), {})[0], dtype=dt)
            if ch.const_a_ir is not None
            else np.zeros(1, dtype=dt)
        )
        const_a_arrs.append(arr_k)
        const_a_ptrs[k] = _ptr_or_dummy(arr_k, const_p)

    ws_pool = WorkspacePool(64)

    def _run(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_const: tuple[np.ndarray, np.ndarray],
        options: QPOptions,
        warm_start: QPWarmStart | None,
        compile_count: int,
    ) -> QPResult:
        _keep = (jit_handle, const_p, const_a_arrs)
        m_tot = plan.eq_count_expr.eval(dim_values) + plan.in_count_expr.eval(dim_values)
        x_io, y_io, z_io, lx_c, ux_c, act_in, act_box, stats, dummy = _prepare_io_buffers(
            flat_layout, dim_values, x0_flat, m_tot, warm_start, bounds_const
        )
        sym_arr, theta_ptrs, _kept, _tdum = _build_sym_and_theta(
            plan.sym_dims, dim_values, extra_args
        )
        ws_bytes = qp_fused_dense_workspace_bytes(plan, dim_values)
        ws_buf = ws_pool.acquire(ws_bytes)
        rc = int(
            cfn(
                vp(sym_arr.ctypes.data), ctypes.cast(theta_ptrs, vp), _ptr_or_dummy(const_p, dummy),
                ctypes.cast(const_a_ptrs, vp), _ptr_or_dummy(lx_c, dummy),
                _ptr_or_dummy(ux_c, dummy), _ptr_or_dummy(x_io, dummy), _ptr_or_dummy(y_io, dummy),
                _ptr_or_dummy(z_io, dummy), _ptr_or_dummy(act_in, dummy),
                _ptr_or_dummy(act_box, dummy), vp(ws_buf.ctypes.data), ws_bytes,
                int(options.max_outer), int(options.max_inner), int(options.ruiz_iters),
                float(options.eps_abs), float(options.eps_rel), float(options.sigma_init),
                float(options.rho_init), float(options.delta_init), vp(stats.ctypes.data),
            )
        )
        del _keep, _kept, _tdum
        return _pack_qp_result(
            rc, flat_layout, dim_values, x_io, y_io, z_io, act_in, act_box, stats, compile_count
        )

    return _run


def build_zero_symbolic_fused_runner(
    plan: QPBandedPlan | QPChainPlan,
    flat_layout: FlatLayout,
) -> Callable[..., QPResult]:
    if isinstance(plan, QPBandedPlan):
        mod = emit_qp_fused_banded_module(plan)
        entry = "pdgc_qp_fused_banded"
    else:
        mod = emit_qp_fused_chain_module(plan)
        entry = "pdgc_qp_fused_chain"
    fn_addr, jit_handle = compile_module_function(mod, entry)
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, i64, i32, i32, i32, f64, f64, f64, f64, f64, vp,
    )(fn_addr)
    ws_pool = WorkspacePool(64)

    def _run(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_const: tuple[np.ndarray, np.ndarray],
        options: QPOptions,
        warm_start: QPWarmStart | None,
        compile_count: int,
    ) -> QPResult:
        _keep = jit_handle
        if isinstance(plan, QPBandedPlan):
            m_tot = sum(
                (1 if t.batch_dim is None else int(dim_values[t.batch_dim])) * t.res_dim
                for t in plan.local_terms
            )
            ws_bytes = qp_fused_banded_workspace_bytes(plan, dim_values)
        else:
            t_n, tp1_n = int(dim_values[plan.t_dim]), int(dim_values[plan.tp1_dim])
            if tp1_n != t_n + 1:
                raise PDGCShapeError(
                    f"Sequential chain requires Tp1 == T + 1, got {tp1_n} vs {t_n}"
                )
            eq_m = tp1_n * plan.d_z if plan.fix_z0 else t_n * plan.d_z
            m_tot = eq_m + t_n * plan.stage_m + plan.term_m + plan.init_m
            ws_bytes = qp_fused_chain_workspace_bytes(plan, dim_values)
        x_io, y_io, z_io, lx_c, ux_c, act_in, act_box, stats, dummy = _prepare_io_buffers(
            flat_layout, dim_values, x0_flat, m_tot, warm_start, bounds_const
        )
        sym_arr, theta_ptrs, _kept, _tdum = _build_sym_and_theta(
            plan.sym_dims, dim_values, extra_args
        )
        ws_buf = ws_pool.acquire(ws_bytes)
        rc = int(
            cfn(
                vp(sym_arr.ctypes.data), ctypes.cast(theta_ptrs, vp), _ptr_or_dummy(lx_c, dummy),
                _ptr_or_dummy(ux_c, dummy), _ptr_or_dummy(x_io, dummy), _ptr_or_dummy(y_io, dummy),
                _ptr_or_dummy(z_io, dummy), _ptr_or_dummy(act_in, dummy),
                _ptr_or_dummy(act_box, dummy), vp(ws_buf.ctypes.data), ws_bytes,
                int(options.max_outer), int(options.max_inner), int(options.ruiz_iters),
                float(options.eps_abs), float(options.eps_rel), float(options.sigma_init),
                float(options.rho_init), float(options.delta_init), vp(stats.ctypes.data),
            )
        )
        del _keep, _kept, _tdum
        return _pack_qp_result(
            rc, flat_layout, dim_values, x_io, y_io, z_io, act_in, act_box, stats, compile_count
        )

    return _run


def build_sparse_fused_runner(
    plan: QPSparsePlan,
    flat_layout: FlatLayout,
) -> Callable[..., QPResult]:
    mod = emit_qp_fused_sparse_module(plan)
    fn_addr, jit_handle = compile_module_function(mod, "pdgc_qp_fused_sparse")
    vp, i64, i32, f64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    cfn = ctypes.CFUNCTYPE(
        i32,
        vp, vp, vp, vp, vp, i64, i64, i64, i64, i64, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, i64, i32, i32, i32, f64, f64, f64, f64, f64, vp,
    )(fn_addr)

    idx_positions: list[int] = []
    for t in plan.base_terms:
        for acc in t.accesses:
            if acc.idx_input_pos is not None:
                p_i = acc.idx_input_pos - 1
                if p_i not in idx_positions:
                    idx_positions.append(p_i)
    for lt in (*plan.local_terms, *plan.saddle_terms):
        for tpos, _ in lt.acc_theta_info:
            if tpos is not None and tpos not in idx_positions:
                idx_positions.append(tpos)
    topo_dims = tuple(
        dict.fromkeys(
            [plan.vertex_dim]
            + [
                t.batch_dim
                for t in (*plan.base_terms, *plan.local_terms, *plan.saddle_terms)
                if t.batch_dim is not None
            ]
        )
    )
    sym_cache: ShapePolyCache[SparseFusedSymbolic] = ShapePolyCache(max_entries=16)
    ws_pool = WorkspacePool(64)

    def _run(
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_const: tuple[np.ndarray, np.ndarray],
        options: QPOptions,
        warm_start: QPWarmStart | None,
        compile_count: int,
    ) -> QPResult:
        _keep = jit_handle
        topo_key = (
            tuple(int(dim_values[d]) for d in topo_dims),
            tuple((extra_args[p].shape, extra_args[p].tobytes()) for p in idx_positions),
        )
        sym = sym_cache.get(topo_key)
        if sym is None:
            sym = build_sparse_fused_symbolic(plan, dim_values, extra_args, use_rcm=True)
            sym_cache.put(topo_key, sym)

        m_tot = sum(
            (1 if t.batch_dim is None else int(dim_values[t.batch_dim])) * t.res_dim
            for t in (*plan.saddle_terms, *plan.local_terms)
        )
        x_io, y_io, z_io, lx_c, ux_c, act_in, act_box, stats, dummy = _prepare_io_buffers(
            flat_layout, dim_values, x0_flat, m_tot, warm_start, bounds_const
        )
        fdims = {**dim_values, plan.h_len_sym: sym.p_buf_size}
        sym_arr, theta_ptrs, kept_theta, tdum = _build_sym_and_theta(
            plan.sym_dims, fdims, extra_args
        )
        n_base_in = len(kept_theta) + len(sym.base_smaps)
        base_in_ptrs = (vp * max(n_base_in, 1))()
        for i, arr in enumerate(kept_theta):
            base_in_ptrs[i] = _ptr_or_dummy(arr, tdum)
        for i, sm in enumerate(sym.base_smaps):
            base_in_ptrs[len(kept_theta) + i] = _ptr_or_dummy(sm, tdum)
        loc_smap_ptrs = (vp * max(len(sym.local_kkt_smaps), 1))()
        for i, sm in enumerate(sym.local_kkt_smaps):
            loc_smap_ptrs[i] = _ptr_or_dummy(sm, tdum)
        sad_smap_ptrs = (vp * max(len(sym.saddle_smaps), 1))()
        for i, sm in enumerate(sym.saddle_smaps):
            sad_smap_ptrs[i] = _ptr_or_dummy(sm, tdum)

        ws_bytes = qp_fused_sparse_workspace_bytes(plan, sym, dim_values)
        ws_buf = ws_pool.acquire(ws_bytes)
        k = sym.kkt
        rc = int(
            cfn(
                vp(sym_arr.ctypes.data), ctypes.cast(base_in_ptrs, vp), ctypes.cast(theta_ptrs, vp),
                ctypes.cast(loc_smap_ptrs, vp), ctypes.cast(sad_smap_ptrs, vp),
                sym.p_nnz, sym.p_buf_size, sym.a_nnz, k.kkt_nnz, k.kkt_lnnz,
                _ptr_or_dummy(sym.p_ap, tdum), _ptr_or_dummy(sym.p_ai, tdum),
                _ptr_or_dummy(sym.a_ap, tdum), _ptr_or_dummy(sym.a_ai, tdum),
                _ptr_or_dummy(k.Ap, tdum), _ptr_or_dummy(k.Ai, tdum),
                _ptr_or_dummy(k.etree, tdum), _ptr_or_dummy(k.Lnz, tdum),
                _ptr_or_dummy(k.Lp, tdum), _ptr_or_dummy(k.perm, tdum),
                _ptr_or_dummy(k.col_signs, tdum), _ptr_or_dummy(k.p_to_kkt, tdum),
                _ptr_or_dummy(k.a_to_kkt, tdum), _ptr_or_dummy(k.a_row_idx, tdum),
                _ptr_or_dummy(lx_c, dummy), _ptr_or_dummy(ux_c, dummy),
                _ptr_or_dummy(x_io, dummy), _ptr_or_dummy(y_io, dummy),
                _ptr_or_dummy(z_io, dummy), _ptr_or_dummy(act_in, dummy),
                _ptr_or_dummy(act_box, dummy), vp(ws_buf.ctypes.data),
                ws_bytes, int(options.max_outer), int(options.max_inner), int(options.ruiz_iters),
                float(options.eps_abs), float(options.eps_rel), float(options.sigma_init),
                float(options.rho_init), float(options.delta_init), vp(stats.ctypes.data),
            )
        )
        del _keep, kept_theta
        return _pack_qp_result(
            rc, flat_layout, dim_values, x_io, y_io, z_io, act_in, act_box, stats, compile_count
        )

    return _run


__all__ = [
    "build_dense_fused_runner",
    "build_zero_symbolic_fused_runner",
    "build_sparse_fused_runner",
]
