from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import VectroCompileError
from ....typing.pytree import FlatLayout
from ....typing.shapes import DimExpr, SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from ._solver_common import (
    align64_int,
    emit_align64,
    emit_dim_expr,
    emit_vec_fill,
    emit_ws_slice,
)
from ._solver_lbfgs import emit_lbfgs_fn, lbfgs_workspace_bytes
from ._solver_newton_cg import emit_newton_cg_fn, newton_cg_workspace_bytes
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def alm_workspace_bytes(
    alm_fg_ir: KernelIR,
    con_ir: KernelIR,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    dim_values: dict[SymDim, int],
    *,
    inner_method: str = "lbfgs",
    history_size: int = 10,
    alm_hvp_ir: KernelIR | None = None,
) -> int:
    m_e, m_i = eq_dim_expr.eval(dim_values), ineq_dim_expr.eval(dim_values)
    esz = flat_layout.dtype.itemsize
    cursor = 0
    for count in (m_e, m_i, m_e, m_i):
        cursor = align64_int(cursor) + count * esz
    if inner_method in ("lbfgs", "lbfgsb"):
        inner_ws = lbfgs_workspace_bytes(
            alm_fg_ir, flat_layout, dim_values, history_size=history_size
        )
    elif inner_method == "newton_cg":
        if alm_hvp_ir is None:
            raise VectroCompileError("ALM newton_cg requires alm_hvp_ir")
        inner_ws = newton_cg_workspace_bytes(alm_fg_ir, alm_hvp_ir, flat_layout, dim_values)
    else:
        raise VectroCompileError(f"Unsupported native ALM inner_method: {inner_method!r}")
    _, con_ws = WorkspacePlan(con_ir.workspaces).resolve(dim_values)
    return align64_int(align64_int(cursor) + max(inner_ws, con_ws))


def alm_lbfgs_workspace_bytes(
    alm_fg_ir: KernelIR,
    con_ir: KernelIR,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    dim_values: dict[SymDim, int],
    *,
    history_size: int = 10,
) -> int:
    return alm_workspace_bytes(
        alm_fg_ir, con_ir, flat_layout, eq_dim_expr, ineq_dim_expr, dim_values,
        inner_method="lbfgs", history_size=history_size,
    )


def alm_newton_cg_workspace_bytes(
    alm_fg_ir: KernelIR,
    alm_hvp_ir: KernelIR,
    con_ir: KernelIR,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    dim_values: dict[SymDim, int],
) -> int:
    return alm_workspace_bytes(
        alm_fg_ir, con_ir, flat_layout, eq_dim_expr, ineq_dim_expr, dim_values,
        inner_method="newton_cg", alm_hvp_ir=alm_hvp_ir,
    )


def emit_alm_module(
    alm_fg_ir: KernelIR,
    con_ir: KernelIR,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    *,
    inner_method: str = "lbfgs",
    alm_hvp_ir: KernelIR | None = None,
    entry_name: str | None = None,
    history_size: int = 10,
    has_bounds: bool = False,
    cg_max_iter: int = 50,
) -> ir.Module:
    if inner_method not in ("lbfgs", "lbfgsb", "newton_cg"):
        raise VectroCompileError(f"Unsupported native ALM inner_method: {inner_method!r}")
    use_ncg = inner_method == "newton_cg"
    if use_ncg and alm_hvp_ir is None:
        raise VectroCompileError("ALM newton_cg requires alm_hvp_ir")
    if use_ncg and has_bounds:
        raise VectroCompileError("Native ALM newton_cg does not support box bounds")
    ename = entry_name or (
        "vectro_alm_newton_cg_solve" if use_ncg else "vectro_alm_lbfgs_solve"
    )
    module = ir.Module(name=f"vectro_{ename}")
    alm_fg_fn = emit_kernel_into_module(module, alm_fg_ir, fn_name="__oracle_alm_fg", internal=True)
    con_fn = emit_kernel_into_module(module, con_ir, fn_name="__oracle_con", internal=True)
    if use_ncg:
        assert alm_hvp_ir is not None
        alm_hv_fn = emit_kernel_into_module(
            module, alm_hvp_ir, fn_name="__oracle_alm_hvp", internal=True
        )
        inner_fn = emit_newton_cg_fn(
            module, alm_fg_fn, alm_hv_fn, alm_fg_ir, alm_hvp_ir, flat_layout,
            entry_name="__inner_ncg", internal=True,
        )
    else:
        inner_fn = emit_lbfgs_fn(
            module, alm_fg_fn, alm_fg_ir, flat_layout,
            entry_name="__inner_lbfgs", history_size=history_size,
            has_bounds=has_bounds, use_strong_wolfe=not has_bounds, internal=True,
        )

    dtype = flat_layout.dtype
    ty, f64, i32, i64 = dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(32), ir.IntType(64)
    i8p, tp = ir.IntType(8).as_pointer(), ty.as_pointer()
    n_blk, n_uex = len(flat_layout.blocks), len(con_ir.inputs) - len(flat_layout.blocks)

    fnty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, tp, tp, i8p, i64, i32, i32,
         f64, f64, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=ename)
    (
        sym_arg, extra_arg, x_ptr, lb_ptr, ub_ptr, ws_arg, ws_bytes,
        max_outer_arg, max_inner_arg, gtol_arg, ctol_arg,
        rho_init_arg, rho_scale_arg, rho_max_arg, stats_ptr,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(alm_fg_ir.sym_dims)
    }
    con_sym_arr = b.alloca(i64, size=max(len(con_ir.sym_dims), 1))
    for i, sym in enumerate(con_ir.sym_dims):
        b.store(sym_vals[sym], b.gep(con_sym_arr, [ir.Constant(i64, i)]))

    m_e, m_i = emit_dim_expr(b, eq_dim_expr, sym_vals), emit_dim_expr(b, ineq_dim_expr, sym_vals)
    boffs = [emit_dim_expr(b, blk.offset_expr, sym_vals) for blk in flat_layout.blocks]
    cur: Any = z0
    lam_ptr, cur = emit_ws_slice(b, ws_arg, cur, m_e, dtype)
    mu_ptr, cur = emit_ws_slice(b, ws_arg, cur, m_i, dtype)
    h_ptr, cur = emit_ws_slice(b, ws_arg, cur, m_e, dtype)
    c_ptr, cur = emit_ws_slice(b, ws_arg, cur, m_i, dtype)
    cur = emit_align64(b, cur)
    inner_ws, inner_ws_bytes = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)

    rho_slot = b.alloca(ty)
    alm_extra = b.alloca(i8p, size=max(3 + n_uex, 1))
    con_in = b.alloca(i8p, size=max(n_blk + n_uex, 1))
    con_out = b.alloca(i8p, size=2)
    inner_stats = b.alloca(f64, size=5)
    outer_it_a, tot_fev_a = b.alloca(i64), b.alloca(i64)
    prev_viol_a, last_viol_a = b.alloca(ty), b.alloca(ty)
    in_tol_a, ret_code_a = b.alloca(f64), b.alloca(i32)

    f32 = dtype == np.dtype(np.float32)
    zero_f = llvm_const(dtype, 0.0)
    rho0, rho_sc, rho_mx, ctol = (
        b.fptrunc(v, ty) if f32 else v for v in (rho_init_arg, rho_scale_arg, rho_max_arg, ctol_arg)
    )
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    emit_vec_fill(b, lam_ptr, zero_f, m_e, "zlam")
    emit_vec_fill(b, mu_ptr, zero_f, m_i, "zmu")
    b.store(rho0, rho_slot)
    b.store(z0, outer_it_a)
    b.store(z0, tot_fev_a)
    b.store(llvm_const(dtype, float("inf")), prev_viol_a)
    b.store(zero_f, last_viol_a)
    c_1e2 = ir.Constant(f64, 1e-2)
    b.store(b.select(b.fcmp_ordered(">", c_1e2, gtol_arg), c_1e2, gtol_arg), in_tol_a)
    b.store(ir.Constant(i32, 1), ret_code_a)

    for idx_e, ptr_e in enumerate((lam_ptr, mu_ptr, rho_slot)):
        b.store(b.bitcast(ptr_e, i8p), b.gep(alm_extra, [ir.Constant(i64, idx_e)]))
    for p in range(n_uex):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(alm_extra, [ir.Constant(i64, 3 + p)]))
        b.store(ep, b.gep(con_in, [ir.Constant(i64, n_blk + p)]))
    for k in range(n_blk):
        b.store(b.bitcast(b.gep(x_ptr, [boffs[k]]), i8p), b.gep(con_in, [ir.Constant(i64, k)]))
    b.store(b.bitcast(h_ptr, i8p), b.gep(con_out, [z0]))
    b.store(b.bitcast(c_ptr, i8p), b.gep(con_out, [z1]))

    o_cond, o_body, o_done = (fn.append_basic_block(s) for s in ("alm_c", "alm_b", "alm_d"))
    b.branch(o_cond)
    b.position_at_end(o_cond)
    oit = b.load(outer_it_a)
    b.cbranch(b.icmp_signed("<", oit, b.sext(max_outer_arg, i64)), o_body, o_done)

    b.position_at_end(o_body)
    rho_v = b.load(rho_slot)
    rho_d = b.fpext(rho_v, f64) if f32 else rho_v
    in_tol_cur = b.load(in_tol_a)
    in_gtol_rho = b.fdiv(ir.Constant(f64, 0.1), b.fadd(ir.Constant(f64, 1.0), rho_d))
    in_gtol_min = b.select(b.fcmp_ordered("<", in_tol_cur, in_gtol_rho), in_tol_cur, in_gtol_rho)
    in_gtol = b.select(b.fcmp_ordered(">", in_gtol_min, gtol_arg), in_gtol_min, gtol_arg)
    zf64 = ir.Constant(f64, 0.0)
    if use_ncg:
        b.call(
            inner_fn,
            [sym_arg, alm_extra, x_ptr, inner_ws, inner_ws_bytes, max_inner_arg,
             ir.Constant(i32, max(int(cg_max_iter), 1)), in_gtol, zf64, zf64, inner_stats],
        )
    else:
        b.call(
            inner_fn,
            [sym_arg, alm_extra, x_ptr, lb_ptr, ub_ptr, inner_ws, inner_ws_bytes,
             max_inner_arg, in_gtol, zf64, zf64, inner_stats],
        )
    fev_step = b.fptosi(b.load(b.gep(inner_stats, [ir.Constant(i64, 3)])), i64)
    b.store(b.add(b.load(tot_fev_a), fev_step), tot_fev_a)
    b.store(b.add(oit, z1), outer_it_a)

    con_st = b.call(con_fn, [con_sym_arr, con_in, con_out, inner_ws, inner_ws_bytes])
    con_ok, con_err = fn.append_basic_block("con_ok"), fn.append_basic_block("con_err")
    b.cbranch(b.icmp_signed("==", con_st, ir.Constant(i32, int(KernelStatus.OK))), con_ok, con_err)
    b.position_at_end(con_err)
    b.store(ir.Constant(i32, 3), ret_code_a)
    b.branch(o_done)

    b.position_at_end(con_ok)
    ec_c, ec_b, ec_d, ic_c, ic_b, ic_d = (
        fn.append_basic_block(s) for s in ("ev_c", "ev_b", "ev_d", "iv_c", "iv_b", "iv_d")
    )
    b.branch(ec_c)
    b.position_at_end(ec_c)
    ei, ev = b.phi(i64), b.phi(ty)
    ei.add_incoming(z0, con_ok)
    ev.add_incoming(zero_f, con_ok)
    b.cbranch(b.icmp_signed("<", ei, m_e), ec_b, ec_d)
    b.position_at_end(ec_b)
    hv = b.call(fabs_fn, [b.load(b.gep(h_ptr, [ei]))])
    ei.add_incoming(b.add(ei, z1), ec_b)
    ev.add_incoming(b.call(max_fn, [ev, hv]), ec_b)
    b.branch(ec_c)

    b.position_at_end(ec_d)
    b.branch(ic_c)
    b.position_at_end(ic_c)
    ii, iv_v = b.phi(i64), b.phi(ty)
    ii.add_incoming(z0, ec_d)
    iv_v.add_incoming(ev, ec_d)
    b.cbranch(b.icmp_signed("<", ii, m_i), ic_b, ic_d)
    b.position_at_end(ic_b)
    cv = b.call(max_fn, [zero_f, b.load(b.gep(c_ptr, [ii]))])
    ii.add_incoming(b.add(ii, z1), ic_b)
    iv_v.add_incoming(b.call(max_fn, [iv_v, cv]), ic_b)
    b.branch(ic_c)

    b.position_at_end(ic_d)
    b.store(iv_v, last_viol_a)
    in_gn = b.load(b.gep(inner_stats, [z1]))
    alm_conv = b.and_(b.fcmp_ordered("<=", iv_v, ctol), b.fcmp_ordered("<=", in_gn, gtol_arg))
    alm_ok_bb, alm_upd_bb = fn.append_basic_block("alm_conv"), fn.append_basic_block("alm_upd")
    b.cbranch(alm_conv, alm_ok_bb, alm_upd_bb)
    b.position_at_end(alm_ok_bb)
    b.store(ir.Constant(i32, 0), ret_code_a)
    b.branch(o_done)

    b.position_at_end(alm_upd_bb)
    cap_hi, cap_lo = llvm_const(dtype, 1e8), llvm_const(dtype, -1e8)
    ul_c, ul_b, ul_d, um_c, um_b, um_d = (
        fn.append_basic_block(s) for s in ("ul_c", "ul_b", "ul_d", "um_c", "um_b", "um_d")
    )
    b.branch(ul_c)
    b.position_at_end(ul_c)
    li = b.phi(i64)
    li.add_incoming(z0, alm_upd_bb)
    b.cbranch(b.icmp_signed("<", li, m_e), ul_b, ul_d)
    b.position_at_end(ul_b)
    lp = b.gep(lam_ptr, [li])
    nl = b.fadd(b.load(lp), b.fmul(rho_v, b.load(b.gep(h_ptr, [li]))))
    b.store(b.call(min_fn, [b.call(max_fn, [nl, cap_lo]), cap_hi]), lp)
    li.add_incoming(b.add(li, z1), ul_b)
    b.branch(ul_c)

    b.position_at_end(ul_d)
    b.branch(um_c)
    b.position_at_end(um_c)
    mi = b.phi(i64)
    mi.add_incoming(z0, ul_d)
    b.cbranch(b.icmp_signed("<", mi, m_i), um_b, um_d)
    b.position_at_end(um_b)
    mp = b.gep(mu_ptr, [mi])
    nm = b.fadd(b.load(mp), b.fmul(rho_v, b.load(b.gep(c_ptr, [mi]))))
    b.store(b.call(min_fn, [b.call(max_fn, [nm, zero_f]), cap_hi]), mp)
    mi.add_incoming(b.add(mi, z1), um_b)
    b.branch(um_c)

    b.position_at_end(um_d)
    not_feas = b.fcmp_ordered(">", iv_v, ctol)
    slow = b.and_(
        not_feas,
        b.fcmp_ordered(">", iv_v, b.fmul(llvm_const(dtype, 0.25), b.load(prev_viol_a))),
    )
    rho_nxt = b.call(min_fn, [b.fmul(rho_v, rho_sc), rho_mx])
    b.store(b.select(slow, rho_nxt, rho_v), rho_slot)
    b.store(iv_v, prev_viol_a)
    nxt_tol = b.fmul(in_tol_cur, ir.Constant(f64, 0.1))
    b.store(b.select(b.fcmp_ordered(">", nxt_tol, gtol_arg), nxt_tol, gtol_arg), in_tol_a)
    b.branch(o_cond)

    b.position_at_end(o_done)
    f_fin, g_fin = b.load(b.gep(inner_stats, [z0])), b.load(b.gep(inner_stats, [z1]))
    v_fin, r_fin = b.load(last_viol_a), b.load(rho_slot)
    v_d = b.fpext(v_fin, f64) if f32 else v_fin
    r_d = b.fpext(r_fin, f64) if f32 else r_fin
    oit_d = b.sitofp(b.load(outer_it_a), f64)
    fev_d = b.sitofp(b.load(tot_fev_a), f64)
    for idx_s, val_s in enumerate((f_fin, g_fin, v_d, oit_d, fev_d, r_d)):
        b.store(val_s, b.gep(stats_ptr, [ir.Constant(i64, idx_s)]))
    b.ret(b.load(ret_code_a))
    return module


def emit_alm_lbfgs_module(
    alm_fg_ir: KernelIR,
    con_ir: KernelIR,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    *,
    entry_name: str = "vectro_alm_lbfgs_solve",
    history_size: int = 10,
    has_bounds: bool = False,
) -> ir.Module:
    return emit_alm_module(
        alm_fg_ir, con_ir, flat_layout, eq_dim_expr, ineq_dim_expr,
        inner_method="lbfgs", entry_name=entry_name,
        history_size=history_size, has_bounds=has_bounds,
    )


def emit_alm_newton_cg_module(
    alm_fg_ir: KernelIR,
    alm_hvp_ir: KernelIR,
    con_ir: KernelIR,
    flat_layout: FlatLayout,
    eq_dim_expr: DimExpr,
    ineq_dim_expr: DimExpr,
    *,
    entry_name: str = "vectro_alm_newton_cg_solve",
    cg_max_iter: int = 50,
) -> ir.Module:
    return emit_alm_module(
        alm_fg_ir, con_ir, flat_layout, eq_dim_expr, ineq_dim_expr,
        inner_method="newton_cg", alm_hvp_ir=alm_hvp_ir,
        entry_name=entry_name, cg_max_iter=cg_max_iter,
    )


__all__ = [
    "alm_lbfgs_workspace_bytes",
    "alm_newton_cg_workspace_bytes",
    "alm_workspace_bytes",
    "emit_alm_module",
    "emit_alm_lbfgs_module",
    "emit_alm_newton_cg_module",
]
