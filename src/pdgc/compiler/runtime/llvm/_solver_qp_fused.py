from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPDensePlan
from ..abi import WorkspacePlan
from ._ir_kit import WorkspaceLayoutBuilder, emit_counted_loop, emit_dim_expr
from ._solver_qp_dense import emit_qp_dense_core_fn, qp_dense_workspace_bytes
from ._solver_qp_fused_banded import emit_qp_fused_banded_module
from ._solver_qp_fused_banded_ops import qp_fused_banded_workspace_bytes
from ._solver_qp_fused_chain import emit_qp_fused_chain_module, qp_fused_chain_workspace_bytes
from ._solver_qp_fused_sparse import emit_qp_fused_sparse_module
from ._solver_qp_fused_sparse_setup import qp_fused_sparse_workspace_bytes
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def _build_dense_fused_ws(
    plan: QPDensePlan,
    m_c: Any,
    mn_c: Any,
    min_c: Any,
) -> WorkspaceLayoutBuilder:
    dt = plan.dtype
    n_c = max(plan.n, 1)
    wb = WorkspaceLayoutBuilder(64)
    wb.add("c0", 1, dt)
    wb.add("q", n_c, dt)
    if not plan.p_is_const and plan.n > 0:
        wb.add("p", plan.n * plan.n, dt)
    wb.add("a", mn_c, dt)
    wb.add("b", m_c, dt)
    wb.add("l", m_c, dt)
    wb.add("u", m_c, dt)
    if plan.has_dyn_ineq_l:
        wb.add("l_raw", min_c, dt)
    if plan.has_dyn_ineq_u:
        wb.add("u_raw", min_c, dt)
    if plan.lx_out_idx is not None:
        wb.add("lx", n_c, dt)
    if plan.ux_out_idx is not None:
        wb.add("ux", n_c, dt)
    return wb


def qp_fused_dense_workspace_bytes(
    plan: QPDensePlan,
    dim_values: dict[Any, int],
) -> int:
    m_eq = plan.eq_count_expr.eval(dim_values)
    m_in = plan.in_count_expr.eval(dim_values)
    m_tot = m_eq + m_in
    m_c = max(m_tot, 1)
    mn_c = max(m_tot * plan.n, 1)
    min_c = max(m_in, 1)
    wb = _build_dense_fused_ws(plan, m_c, mn_c, min_c)
    _, eval_ws = WorkspacePlan(plan.eval_ir.workspaces).resolve(dim_values)
    dense_ws = qp_dense_workspace_bytes(plan.n, m_tot, plan.dtype)
    return wb.total_bytes(extra_tail_bytes=max(eval_ws, dense_ws))


def emit_qp_fused_dense_module(
    plan: QPDensePlan,
    *,
    entry_name: str = "pdgc_qp_fused_dense",
    lapack_min_n: int | None = None,
) -> ir.Module:
    dt = plan.dtype
    f32 = dt == np.dtype(np.float32)
    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i8pp, i64p, tp, f64p = (
        i8.as_pointer(),
        i8.as_pointer().as_pointer(),
        i64.as_pointer(),
        ty.as_pointer(),
        f64.as_pointer(),
    )

    mod = ir.Module(name=f"pdgc_{entry_name}")
    eval_fn = emit_kernel_into_module(
        mod, plan.eval_ir, fn_name="__qp_dense_eval_theta", internal=True
    )
    core_fn = emit_qp_dense_core_fn(
        mod, dt, fn_name="__qp_dense_core", internal=True, lapack_min_n=lapack_min_n
    )

    fnty = ir.FunctionType(
        i32,
        [
            i64p, i8pp, tp, i8pp, tp, tp, tp, tp, tp, i8p, i8p,
            i8p, i64, i32, i32, i32, f64, f64, f64, f64, f64, f64p,
        ],
    )
    fn = ir.Function(mod, fnty, name=entry_name)
    (
        sym_arg, theta_ptrs, const_p_ptr, const_a_ptrs, lx_const, ux_const,
        x_io, y_io, z_io, act_in_out, act_box_out, ws_arg, ws_bytes,
        max_out, max_in, ruiz_it, eps_a, eps_r, sig_i, rho_i, dlt_i, stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_n = ir.Constant(i64, plan.n)
    zf, neg_inf_f = llvm_const(dt, 0.0), llvm_const(dt, float("-inf"))
    esz = ir.Constant(i64, dt.itemsize)
    memcpy = mod.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
    vol_f = ir.Constant(ir.IntType(1), 0)

    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(plan.sym_dims)
    }
    eval_sym = b.alloca(i64, size=max(len(plan.eval_ir.sym_dims), 1))
    for i, s in enumerate(plan.eval_ir.sym_dims):
        b.store(sym_vals[s], b.gep(eval_sym, [ir.Constant(i64, i)]))

    ch_rows: list[Any] = [emit_dim_expr(b, ch.rows_expr, sym_vals) for ch in plan.channels]
    m_tot: Any = z0
    m_in: Any = z0
    for ch, r_v in zip(plan.channels, ch_rows):
        m_tot = b.add(m_tot, r_v)
        if not ch.is_eq:
            m_in = b.add(m_in, r_v)

    m_c = b.select(b.icmp_signed(">", m_tot, z0), m_tot, z1)
    mn_raw = b.mul(m_tot, c_n)
    mn_c = b.select(b.icmp_signed(">", mn_raw, z0), mn_raw, z1)
    min_c = b.select(b.icmp_signed(">", m_in, z0), m_in, z1)
    ws, req_top = _build_dense_fused_ws(plan, m_c, mn_c, min_c).emit_slices(b, ws_arg)

    err_bb = fn.append_basic_block("err_ws")
    eval_bb = fn.append_basic_block("eval_ok")
    solve_bb = fn.append_basic_block("do_solve")
    b.cbranch(b.icmp_signed("<", ws_bytes, req_top), err_bb, eval_bb)

    b.position_at_end(err_bb)
    for idx in range(6):
        b.store(ir.Constant(f64, 0.0), b.gep(stats_p, [ir.Constant(i64, idx)]))
    b.ret(ir.Constant(i32, 4))

    b.position_at_end(eval_bb)
    tail_ws = b.gep(ws_arg, [req_top])
    tail_bytes = b.sub(ws_bytes, req_top)

    n_outs = len(plan.eval_ir.outputs)
    out_ptrs = b.alloca(i8p, size=max(n_outs, 1))
    b.store(b.bitcast(ws["c0"], i8p), b.gep(out_ptrs, [ir.Constant(i64, plan.c0_out_idx)]))
    b.store(b.bitcast(ws["q"], i8p), b.gep(out_ptrs, [ir.Constant(i64, plan.q_out_idx)]))
    if plan.p_out_idx is not None:
        b.store(b.bitcast(ws["p"], i8p), b.gep(out_ptrs, [ir.Constant(i64, plan.p_out_idx)]))

    row_off: Any = z0
    in_off: Any = z0
    ch_offsets: list[tuple[Any, Any]] = []
    for ch, r_v in zip(plan.channels, ch_rows):
        ch_offsets.append((row_off, in_off))
        b_dst = b.gep(ws["b"], [row_off])
        b.store(b.bitcast(b_dst, i8p), b.gep(out_ptrs, [ir.Constant(i64, ch.b_out_idx)]))
        if ch.a_out_idx is not None:
            a_dst = b.gep(ws["a"], [b.mul(row_off, c_n)])
            b.store(b.bitcast(a_dst, i8p), b.gep(out_ptrs, [ir.Constant(i64, ch.a_out_idx)]))
        if not ch.is_eq:
            if ch.l_out_idx is not None:
                l_dst = b.gep(ws["l_raw"], [in_off])
                b.store(b.bitcast(l_dst, i8p), b.gep(out_ptrs, [ir.Constant(i64, ch.l_out_idx)]))
            if ch.u_out_idx is not None:
                u_dst = b.gep(ws["u_raw"], [in_off])
                b.store(b.bitcast(u_dst, i8p), b.gep(out_ptrs, [ir.Constant(i64, ch.u_out_idx)]))
            in_off = b.add(in_off, r_v)
        row_off = b.add(row_off, r_v)

    if plan.lx_out_idx is not None:
        b.store(b.bitcast(ws["lx"], i8p), b.gep(out_ptrs, [ir.Constant(i64, plan.lx_out_idx)]))
    if plan.ux_out_idx is not None:
        b.store(b.bitcast(ws["ux"], i8p), b.gep(out_ptrs, [ir.Constant(i64, plan.ux_out_idx)]))

    ev_st = b.call(eval_fn, [eval_sym, theta_ptrs, out_ptrs, tail_ws, tail_bytes])
    b.cbranch(b.icmp_signed("==", ev_st, ir.Constant(i32, 0)), solve_bb, err_bb)

    b.position_at_end(solve_bb)
    for k, (ch, r_v, (r_off, i_off)) in enumerate(zip(plan.channels, ch_rows, ch_offsets)):
        if ch.a_is_const and plan.n > 0:
            src_a = b.load(b.gep(const_a_ptrs, [ir.Constant(i64, k)]))
            dst_a = b.bitcast(b.gep(ws["a"], [b.mul(r_off, c_n)]), i8p)
            nbytes = b.mul(b.mul(r_v, c_n), esz)
            b.call(memcpy, [dst_a, src_a, nbytes, vol_f])
        with emit_counted_loop(b, z0, r_v, 1, f"fb_{k}") as iv:
            r_idx = b.add(r_off, iv)
            bv = b.load(b.gep(ws["b"], [r_idx]))
            if ch.is_eq:
                nb = b.fneg(bv)
                b.store(nb, b.gep(ws["l"], [r_idx]))
                b.store(nb, b.gep(ws["u"], [r_idx]))
            else:
                in_idx = b.add(i_off, iv)
                lv = (
                    b.load(b.gep(ws["l_raw"], [in_idx]))
                    if ch.l_out_idx is not None
                    else neg_inf_f
                )
                uv = b.load(b.gep(ws["u_raw"], [in_idx])) if ch.u_out_idx is not None else zf
                b.store(b.fsub(lv, bv), b.gep(ws["l"], [r_idx]))
                b.store(b.fsub(uv, bv), b.gep(ws["u"], [r_idx]))

    p_ptr = const_p_ptr if (plan.p_is_const or plan.n == 0) else ws["p"]
    lx_ptr = ws["lx"] if plan.lx_out_idx is not None else lx_const
    ux_ptr = ws["ux"] if plan.ux_out_idx is not None else ux_const
    null_tp = ir.Constant(tp, None)

    rc = b.call(
        core_fn,
        [
            c_n, m_tot, p_ptr, ws["q"], ws["a"], ws["l"], ws["u"], lx_ptr, ux_ptr,
            x_io, y_io, z_io, tail_ws, tail_bytes, max_out, max_in,
            eps_a, eps_r, sig_i, rho_i, dlt_i, ruiz_it,
            act_in_out, act_box_out, null_tp, null_tp, stats_p,
        ],
    )
    c0_v = b.load(ws["c0"])
    c0_64 = b.fpext(c0_v, f64) if f32 else c0_v
    st0 = b.load(b.gep(stats_p, [z0]))
    b.store(b.fadd(st0, c0_64), b.gep(stats_p, [z0]))
    b.ret(rc)
    return mod


__all__ = [
    "qp_fused_dense_workspace_bytes",
    "emit_qp_fused_dense_module",
    "qp_fused_banded_workspace_bytes",
    "emit_qp_fused_banded_module",
    "qp_fused_sparse_workspace_bytes",
    "emit_qp_fused_sparse_module",
    "qp_fused_chain_workspace_bytes",
    "emit_qp_fused_chain_module",
]
