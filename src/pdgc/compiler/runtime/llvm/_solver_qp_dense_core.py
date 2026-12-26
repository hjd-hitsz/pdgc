from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....config import RuntimeConfig
from ._blas_symbols import declare_getrf, declare_getrs, declare_potrf, declare_potrs
from ._ir_kit import emit_counted_loop
from ._simd_emit import is_nvptx_module
from ._solver_common import emit_is_finite, emit_vec_axpy, emit_vec_copy, emit_vec_dot
from ._solver_qp_dense_scaling import emit_qp_line_search_fn, emit_ruiz_equilibrate_fn
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_sqd_ldl_factor_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_sqd_ldl_factor",
    *,
    internal: bool = True,
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i32, i64 = dtype_to_llvm(dtype), ir.IntType(32), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(module, ir.FunctionType(i32, [i64, i64, tp, tp, tp, tp]), name=fn_name)
    if internal:
        fn.linkage = "internal"
    n_v, meq_v, k_p, l_p, dinv_p, vrow_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    pe = 1e-6 if dtype == np.dtype(np.float32) else 1e-13
    piv_pos, piv_neg = llvm_const(dtype, pe), llvm_const(dtype, -pe)
    tot_n = b.add(n_v, meq_v)
    fail_bb = fn.append_basic_block("ldl_fail")

    with emit_counted_loop(b, z0, tot_n, 1, "ldl_i") as iv:
        i_row = b.mul(iv, tot_n)
        li_p = b.gep(l_p, [i_row])
        with emit_counted_loop(b, z0, iv, 1, "ldl_j") as jv:
            lj_p = b.gep(l_p, [b.mul(jv, tot_n)])
            t_v = b.fsub(
                b.load(b.gep(k_p, [b.add(i_row, jv)])),
                emit_vec_dot(b, lj_p, vrow_p, jv, dtype, "ldlj"),
            )
            b.store(t_v, b.gep(vrow_p, [jv]))
            b.store(b.fmul(t_v, b.load(b.gep(dinv_p, [jv]))), b.gep(li_p, [jv]))

        d_raw = b.fsub(
            b.load(b.gep(k_p, [b.add(i_row, iv)])),
            emit_vec_dot(b, li_p, vrow_p, iv, dtype, "ldld"),
        )
        ok_fin = fn.append_basic_block("ldl_fin")
        b.cbranch(emit_is_finite(b, module, d_raw, dtype), ok_fin, fail_bb)
        b.position_at_end(ok_fin)
        d_p = b.select(b.fcmp_ordered("<", d_raw, piv_pos), piv_pos, d_raw)
        d_n = b.select(b.fcmp_ordered(">", d_raw, piv_neg), piv_neg, d_raw)
        d_inv = b.fdiv(one_f, b.select(b.icmp_signed("<", iv, n_v), d_p, d_n))
        ok_inv = fn.append_basic_block("ldl_inv")
        b.cbranch(emit_is_finite(b, module, d_inv, dtype), ok_inv, fail_bb)
        b.position_at_end(ok_inv)
        b.store(d_inv, b.gep(dinv_p, [iv]))
        b.store(one_f, b.gep(li_p, [iv]))
        with emit_counted_loop(b, b.add(iv, z1), tot_n, 1, "ldl_u") as uv:
            b.store(zf, b.gep(li_p, [uv]))

    b.ret(ir.Constant(i32, 0))
    b.position_at_end(fail_bb)
    b.ret(ir.Constant(i32, 1))
    return fn


def emit_sqd_ldl_solve_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_sqd_ldl_solve",
    *,
    internal: bool = True,
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fn = ir.Function(module, ir.FunctionType(ir.VoidType(), [i64, tp, tp, tp]), name=fn_name)
    if internal:
        fn.linkage = "internal"
    tot_n, l_p, dinv_p, x_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)

    with emit_counted_loop(b, z0, tot_n, 1, "lds_f") as iv:
        li_p = b.gep(l_p, [b.mul(iv, tot_n)])
        xp = b.gep(x_p, [iv])
        b.store(b.fsub(b.load(xp), emit_vec_dot(b, li_p, x_p, iv, dtype, "ldsf")), xp)
    with emit_counted_loop(b, z0, tot_n, 1, "lds_d") as iv:
        xp = b.gep(x_p, [iv])
        b.store(b.fmul(b.load(xp), b.load(b.gep(dinv_p, [iv]))), xp)
    with emit_counted_loop(b, b.sub(tot_n, z1), ir.Constant(i64, -1), -1, "lds_b") as iv:
        li_p = b.gep(l_p, [b.mul(iv, tot_n)])
        emit_vec_axpy(b, x_p, b.fneg(b.load(b.gep(x_p, [iv]))), li_p, iv, "ldsb")
    b.ret_void()
    return fn


def emit_qp_kkt_solve_fn(
    module: ir.Module,
    dtype: np.dtype,
    ldl_fac_fn: ir.Function,
    ldl_sol_fn: ir.Function,
    *,
    lapack_min_n: int | None = None,
    fn_name: str = "__qp_kkt_solve",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i32, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i32p, tp = i8.as_pointer(), i32.as_pointer(), ty.as_pointer()
    fn = ir.Function(
        module, ir.FunctionType(i32, [i64, i64, tp, tp, tp, tp, i32p, tp, tp]), name=fn_name
    )
    fn.linkage = "internal"
    n_v, meq_v, k_p, l_p, dinv_p, vrow_p, ipiv_p, rhs_p, sol_p = fn.args
    entry_bb = fn.append_basic_block("entry")
    b: Any = ir.IRBuilder(entry_bb)
    z0, zf = ir.Constant(i64, 0), llvm_const(dtype, 0.0)

    tot_n = b.add(n_v, meq_v)
    zero_bb, go_bb = fn.append_basic_block("kkt_z"), fn.append_basic_block("kkt_go")
    b.cbranch(b.icmp_signed("<=", tot_n, z0), zero_bb, go_bb)
    b.position_at_end(zero_bb)
    b.ret(ir.Constant(i32, 1))

    b.position_at_end(go_bb)
    inl_bb, fail_bb = fn.append_basic_block("k_inl"), fn.append_basic_block("k_fl")
    if is_nvptx_module(module):
        b.branch(inl_bb)
    else:
        entry_b: Any = ir.IRBuilder(entry_bb)
        entry_b.position_at_start(entry_bb)
        uplo_p, tr_p = entry_b.alloca(i8), entry_b.alloca(i8)
        n32_p, one32_p = entry_b.alloca(i32), entry_b.alloca(i32)
        info_p, kind_p = entry_b.alloca(i32), entry_b.alloca(i32)
        esz, vol_f = ir.Constant(i64, dtype.itemsize), ir.Constant(ir.IntType(1), 0)
        memcpy = module.declare_intrinsic("llvm.memcpy", [i8p, i8p, i64])
        lap_n = (
            int(RuntimeConfig.get("lapack_min_n")) if lapack_min_n is None else int(lapack_min_n)
        )
        use_lap = b.and_(
            b.icmp_signed(">=", tot_n, ir.Constant(i64, lap_n)),
            b.icmp_signed("<=", tot_n, ir.Constant(i64, (1 << 31) - 1)),
        )
        lap_bb, pot_bb, get_bb, lap_ck = (
            fn.append_basic_block(s) for s in ("k_lap", "k_pot", "k_get", "k_lck")
        )
        b.cbranch(use_lap, lap_bb, inl_bb)

        b.position_at_end(lap_bb)
        b.store(ir.Constant(i8, ord("U")), uplo_p)
        b.store(ir.Constant(i8, ord("T")), tr_p)
        b.store(b.trunc(tot_n, i32), n32_p)
        b.store(ir.Constant(i32, 1), one32_p)
        mat_b = b.mul(b.mul(tot_n, tot_n), esz)
        vec_b = b.mul(tot_n, esz)
        b.call(memcpy, [b.bitcast(l_p, i8p), b.bitcast(k_p, i8p), mat_b, vol_f])
        b.call(memcpy, [b.bitcast(sol_p, i8p), b.bitcast(rhs_p, i8p), vec_b, vol_f])
        b.cbranch(b.icmp_signed("==", meq_v, z0), pot_bb, get_bb)

        b.position_at_end(pot_bb)
        b.call(declare_potrf(module, dtype), [uplo_p, n32_p, l_p, n32_p, info_p])
        pot_ok = fn.append_basic_block("pot_rf")
        b.cbranch(b.icmp_signed("==", b.load(info_p), ir.Constant(i32, 0)), pot_ok, inl_bb)
        b.position_at_end(pot_ok)
        with emit_counted_loop(b, z0, tot_n, 1, "pot_dc") as dv:
            dval = b.load(b.gep(l_p, [b.add(b.mul(dv, tot_n), dv)]))
            dok = fn.append_basic_block("pot_dok")
            b.cbranch(
                b.and_(emit_is_finite(b, module, dval, dtype), b.fcmp_ordered(">", dval, zf)),
                dok,
                inl_bb,
            )
            b.position_at_end(dok)
        b.call(
            declare_potrs(module, dtype),
            [uplo_p, n32_p, one32_p, l_p, n32_p, sol_p, n32_p, info_p],
        )
        b.store(ir.Constant(i32, 2), kind_p)
        b.branch(lap_ck)

        b.position_at_end(get_bb)
        b.call(declare_getrf(module, dtype), [n32_p, n32_p, l_p, n32_p, ipiv_p, info_p])
        get_ok = fn.append_basic_block("get_rf")
        b.cbranch(b.icmp_signed("==", b.load(info_p), ir.Constant(i32, 0)), get_ok, inl_bb)
        b.position_at_end(get_ok)
        b.call(
            declare_getrs(module, dtype),
            [tr_p, n32_p, one32_p, l_p, n32_p, ipiv_p, sol_p, n32_p, info_p],
        )
        b.store(ir.Constant(i32, 3), kind_p)
        b.branch(lap_ck)

        b.position_at_end(lap_ck)
        rs_ok = fn.append_basic_block("lap_rs")
        b.cbranch(b.icmp_signed("==", b.load(info_p), ir.Constant(i32, 0)), rs_ok, inl_bb)
        b.position_at_end(rs_ok)
        with emit_counted_loop(b, z0, tot_n, 1, "lap_fc") as fv:
            fok = fn.append_basic_block("lap_fok")
            b.cbranch(emit_is_finite(b, module, b.load(b.gep(sol_p, [fv])), dtype), fok, inl_bb)
            b.position_at_end(fok)
        b.ret(b.load(kind_p))

    b.position_at_end(inl_bb)
    inl_ok = fn.append_basic_block("inl_ok")
    fac_st = b.call(ldl_fac_fn, [n_v, meq_v, k_p, l_p, dinv_p, vrow_p])
    b.cbranch(b.icmp_signed("==", fac_st, ir.Constant(i32, 0)), inl_ok, fail_bb)
    b.position_at_end(inl_ok)
    emit_vec_copy(b, rhs_p, sol_p, tot_n, "kkt_cp")
    b.call(ldl_sol_fn, [tot_n, l_p, dinv_p, sol_p])
    with emit_counted_loop(b, z0, tot_n, 1, "inl_fc") as fv:
        fok = fn.append_basic_block("inl_fok")
        b.cbranch(emit_is_finite(b, module, b.load(b.gep(sol_p, [fv])), dtype), fok, fail_bb)
        b.position_at_end(fok)
    b.ret(ir.Constant(i32, 1))

    b.position_at_end(fail_bb)
    b.ret(ir.Constant(i32, 0))
    return fn


def emit_qp_dual_active_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_dual_active",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i8, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(64)
    tp, i8p, i64p = ty.as_pointer(), i8.as_pointer(), i64.as_pointer()
    fn = ir.Function(
        module,
        ir.FunctionType(ir.VoidType(), [i64, i64, i64, ty, *([tp] * 11), i8p, i64p, i8p, i8p]),
        name=fn_name,
    )
    fn.linkage = "internal"
    (
        n_v, m_v, meq_v, rho_v, x_c, ax_p, nu_c, y_bar, z_bar, l_s, u_s, lx_s, ux_s,
        y_hat, z_hat, is_eq, eq_idx, act_in, act_box,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, zf, one_f = ir.Constant(i64, 0), llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    inv_r = b.fdiv(one_f, rho_v)

    with emit_counted_loop(b, z0, m_v, 1, "da_m") as iv:
        ieq = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        in_b, eq_b, nx_b = (fn.append_basic_block(s) for s in ("da_mi", "da_me", "da_mn"))
        b.cbranch(ieq, eq_b, in_b)
        b.position_at_end(eq_b)
        b.store(ir.Constant(i8, 2), b.gep(act_in, [iv]))
        b.branch(nx_b)
        b.position_at_end(in_b)
        w = b.fadd(b.load(b.gep(ax_p, [iv])), b.fmul(inv_r, b.load(b.gep(y_bar, [iv]))))
        li, ui = b.load(b.gep(l_s, [iv])), b.load(b.gep(u_s, [iv]))
        hi_b, ck_l, lo_b, zr_b = (
            fn.append_basic_block(s) for s in ("da_h", "da_c", "da_l", "da_z")
        )
        b.cbranch(b.fcmp_ordered(">", w, ui), hi_b, ck_l)
        b.position_at_end(hi_b)
        b.store(ir.Constant(i8, 1), b.gep(act_in, [iv]))
        b.store(b.fmul(rho_v, b.fsub(w, ui)), b.gep(y_hat, [iv]))
        b.branch(nx_b)
        b.position_at_end(ck_l)
        b.cbranch(b.fcmp_ordered("<", w, li), lo_b, zr_b)
        b.position_at_end(lo_b)
        b.store(ir.Constant(i8, -1), b.gep(act_in, [iv]))
        b.store(b.fmul(rho_v, b.fsub(w, li)), b.gep(y_hat, [iv]))
        b.branch(nx_b)
        b.position_at_end(zr_b)
        b.store(ir.Constant(i8, 0), b.gep(act_in, [iv]))
        b.store(zf, b.gep(y_hat, [iv]))
        b.branch(nx_b)
        b.position_at_end(nx_b)

    with emit_counted_loop(b, z0, meq_v, 1, "da_eq") as kv:
        ri = b.load(b.gep(eq_idx, [kv]))
        b.store(b.load(b.gep(nu_c, [kv])), b.gep(y_hat, [ri]))

    with emit_counted_loop(b, z0, n_v, 1, "da_n") as jv:
        wx = b.fadd(b.load(b.gep(x_c, [jv])), b.fmul(inv_r, b.load(b.gep(z_bar, [jv]))))
        lxj, uxj = b.load(b.gep(lx_s, [jv])), b.load(b.gep(ux_s, [jv]))
        fx_b, c1_b, hi_b, c2_b, lo_b, zr_b, nx_b2 = (
            fn.append_basic_block(s)
            for s in ("db_f", "db_1", "db_h", "db_2", "db_l", "db_z", "db_n")
        )
        b.cbranch(b.fcmp_ordered("==", lxj, uxj), fx_b, c1_b)
        b.position_at_end(fx_b)
        b.store(ir.Constant(i8, 2), b.gep(act_box, [jv]))
        b.store(b.fmul(rho_v, b.fsub(wx, lxj)), b.gep(z_hat, [jv]))
        b.branch(nx_b2)
        b.position_at_end(c1_b)
        b.cbranch(b.fcmp_ordered(">", wx, uxj), hi_b, c2_b)
        b.position_at_end(hi_b)
        b.store(ir.Constant(i8, 1), b.gep(act_box, [jv]))
        b.store(b.fmul(rho_v, b.fsub(wx, uxj)), b.gep(z_hat, [jv]))
        b.branch(nx_b2)
        b.position_at_end(c2_b)
        b.cbranch(b.fcmp_ordered("<", wx, lxj), lo_b, zr_b)
        b.position_at_end(lo_b)
        b.store(ir.Constant(i8, -1), b.gep(act_box, [jv]))
        b.store(b.fmul(rho_v, b.fsub(wx, lxj)), b.gep(z_hat, [jv]))
        b.branch(nx_b2)
        b.position_at_end(zr_b)
        b.store(ir.Constant(i8, 0), b.gep(act_box, [jv]))
        b.store(zf, b.gep(z_hat, [jv]))
        b.branch(nx_b2)
        b.position_at_end(nx_b2)

    b.ret_void()
    return fn


def emit_qp_n0_solve_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_n0_solve",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    tp, i8p, f64p = ty.as_pointer(), i8.as_pointer(), f64.as_pointer()
    f32 = dtype == np.dtype(np.float32)
    fn = ir.Function(
        module,
        ir.FunctionType(i32, [i64, tp, tp, tp, i8p, i8p, ty, ty, f64p]),
        name=fn_name,
    )
    fn.linkage = "internal"
    m_v, l_p, u_p, y_p, is_eq, act_in_out, eps_a, rho0, stats_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, zf, z64f = ir.Constant(i64, 0), llvm_const(dtype, 0.0), ir.Constant(f64, 0.0)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    pr_a = b.alloca(ty)
    b.store(zf, pr_a)
    with emit_counted_loop(b, z0, m_v, 1, "n0_m") as iv:
        b.store(zf, b.gep(y_p, [iv]))
        li, ui = b.load(b.gep(l_p, [iv])), b.load(b.gep(u_p, [iv]))
        p_hi = b.select(b.fcmp_ordered(">", zf, ui), ui, zf)
        prj = b.select(b.fcmp_ordered("<", zf, li), li, p_hi)
        b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [prj])]), pr_a)
    a_bb, r_bb = fn.append_basic_block("n0_a"), fn.append_basic_block("n0_r")
    b.cbranch(b.icmp_unsigned("!=", act_in_out, ir.Constant(i8p, None)), a_bb, r_bb)
    b.position_at_end(a_bb)
    with emit_counted_loop(b, z0, m_v, 1, "n0_am") as iv:
        ieq = b.icmp_signed("!=", b.load(b.gep(is_eq, [iv])), ir.Constant(i8, 0))
        b.store(b.select(ieq, ir.Constant(i8, 2), ir.Constant(i8, 0)), b.gep(act_in_out, [iv]))
    b.branch(r_bb)
    b.position_at_end(r_bb)
    pr0 = b.load(pr_a)
    pr64 = b.fpext(pr0, f64) if f32 else pr0
    rh64 = b.fpext(rho0, f64) if f32 else rho0
    for idx, sv in enumerate((z64f, pr64, z64f, z64f, z64f, rh64)):
        b.store(sv, b.gep(stats_p, [ir.Constant(i64, idx)]))
    b.ret(b.select(b.fcmp_ordered("<=", pr0, eps_a), ir.Constant(i32, 0), ir.Constant(i32, 2)))
    return fn


__all__ = [
    "emit_sqd_ldl_factor_fn",
    "emit_sqd_ldl_solve_fn",
    "emit_qp_kkt_solve_fn",
    "emit_qp_dual_active_fn",
    "emit_qp_n0_solve_fn",
    "emit_ruiz_equilibrate_fn",
    "emit_qp_line_search_fn",
]
