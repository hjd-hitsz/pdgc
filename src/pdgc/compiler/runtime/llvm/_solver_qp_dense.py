from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import WorkspaceLayoutBuilder, emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_copy, emit_vec_dot, emit_vec_sub
from ._solver_qp_batched import emit_batched_qp_entries
from ._solver_qp_dense_core import (
    emit_qp_dual_active_fn,
    emit_qp_kkt_solve_fn,
    emit_qp_line_search_fn,
    emit_qp_n0_solve_fn,
    emit_ruiz_equilibrate_fn,
    emit_sqd_ldl_factor_fn,
    emit_sqd_ldl_solve_fn,
)
from ._solver_qp_dense_inner import (
    emit_qp_infeas_check_fn,
    emit_qp_inner_ssn_fn,
    emit_qp_validate_bounds_fn,
)
from ._solver_qp_dense_ops import (
    emit_qp_export_factors_fn,
    emit_qp_kkt_assemble_fn,
    emit_qp_residuals_fn,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def _qp_dense_ws_layout(
    n: Any, m: Any, nn: Any, mn: Any, nm: Any, nmnm: Any, dtype: np.dtype
) -> WorkspaceLayoutBuilder:
    dt = np.dtype(dtype)
    lb = WorkspaceLayoutBuilder(64)
    for name, cnt in (
        ("p_s", nn), ("q_s", n), ("a_s", mn), ("l_s", m), ("u_s", m), ("lx_s", n), ("ux_s", n),
        ("dx_sc", n), ("dy_sc", m), ("x_bar", n), ("y_bar", m), ("z_bar", n),
        ("x_cur", n), ("nu_cur", m), ("y_hat", m), ("z_hat", n),
        ("px", n), ("ax", m), ("rp", n), ("rd", m), ("rhs", nm), ("sol", nm),
        ("p_dx", n), ("a_dx", m), ("k_mat", nmnm), ("l_mat", nmnm), ("dinv", nm), ("v_row", nm),
        ("work_n", n), ("work_m", m),
    ):
        lb.add(name, cnt, dt)
    lb.add("eq_idx", m, np.int64)
    lb.add("ipiv", nm, np.int32)
    lb.add("is_eq", m, np.uint8)
    lb.add("act_in", m, np.uint8)
    lb.add("act_box", n, np.uint8)
    return lb


def qp_dense_workspace_bytes(n: int, m: int, dtype: np.dtype) -> int:
    nv, mv = int(n), int(m)
    nm = nv + mv
    return _qp_dense_ws_layout(nv, mv, nv * nv, mv * nv, nm, nm * nm, np.dtype(dtype)).total_bytes()


def batched_qp_workspace_bytes(n: int, m: int, dtype: np.dtype) -> int:
    return qp_dense_workspace_bytes(n, m, dtype)


def emit_qp_dense_core_fn(
    module: ir.Module,
    dtype: np.dtype,
    *,
    fn_name: str = "__qp_dense_core",
    internal: bool = True,
    lapack_min_n: int | None = None,
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    dt = np.dtype(dtype)
    f32 = dt == np.dtype(np.float32)
    ty, f64 = dtype_to_llvm(dt), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    tp, i8p, f64p = ty.as_pointer(), i8.as_pointer(), f64.as_pointer()

    ldl_fac = emit_sqd_ldl_factor_fn(module, dt, f"__qp_sqd_ldl_fac_{dt.name}")
    ldl_sol = emit_sqd_ldl_solve_fn(module, dt, f"__qp_sqd_ldl_sol_{dt.name}")
    kkt_slv = emit_qp_kkt_solve_fn(
        module, dt, ldl_fac, ldl_sol, lapack_min_n=lapack_min_n, fn_name=f"__qp_kkt_slv_{dt.name}"
    )
    ruiz_fn = emit_ruiz_equilibrate_fn(module, dt, f"__qp_ruiz_{dt.name}")
    ls_fn = emit_qp_line_search_fn(module, dt, f"__qp_ls_{dt.name}")
    asm_fn = emit_qp_kkt_assemble_fn(module, dt, f"__qp_asm_{dt.name}")
    res_fn = emit_qp_residuals_fn(module, dt, f"__qp_res_{dt.name}")
    dact_fn = emit_qp_dual_active_fn(module, dt, f"__qp_dact_{dt.name}")
    n0_fn = emit_qp_n0_solve_fn(module, dt, f"__qp_n0_{dt.name}")
    vb_fn = emit_qp_validate_bounds_fn(module, dt, f"__qp_vb_{dt.name}")
    ssn_fn = emit_qp_inner_ssn_fn(
        module, dt, dact_fn, asm_fn, kkt_slv, ls_fn, f"__qp_ssn_{dt.name}"
    )
    inf_fn = emit_qp_infeas_check_fn(module, dt, f"__qp_inf_{dt.name}")
    exp_fn = emit_qp_export_factors_fn(module, dt, asm_fn, ldl_fac, f"__qp_exp_{dt.name}")

    fn = ir.Function(
        module,
        ir.FunctionType(
            i32,
            [
                i64, i64, *([tp] * 10), i8p, i64, i32, i32,
                f64, f64, f64, f64, f64, i32, i8p, i8p, tp, tp, f64p,
            ],
        ),
        name=fn_name,
    )
    if internal:
        fn.linkage = "internal"
    (
        n_v, m_v, p_p, q_p, a_p, l_p, u_p, lx_p, ux_p, x_p, y_p, z_p,
        ws_p, ws_b, max_out, max_in, eps_a_d, eps_r_d, sig_d, rho_d, dlt_d,
        ruiz_it, act_in_out, act_box_out, l_out, dinv_out, stats_p,
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, z64f = llvm_const(dt, 0.0), ir.Constant(f64, 0.0)
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    def _to_f64(val: Any) -> Any:
        return b.fpext(val, f64) if f32 else val

    def _to_ty(val: Any) -> Any:
        return b.fptrunc(val, ty) if f32 else val

    def _emit_mv(mat_p: Any, vec_p: Any, out_p: Any, rows: Any, tg: str) -> None:
        with emit_counted_loop(b, z0, rows, 1, tg) as rv:
            dv = emit_vec_dot(b, b.gep(mat_p, [b.mul(rv, n_v)]), vec_p, n_v, dt, f"{tg}d")
            b.store(dv, b.gep(out_p, [rv]))

    res_buf = b.alloca(ty, size=7)
    meq_a, out_it_a, tot_in_a = b.alloca(i64), b.alloca(i64), b.alloca(i64)
    rc_a, last_k_a = b.alloca(i32), b.alloca(i32)
    rho_a, dlt_a, prev_pr_a, prev_eq_a = (b.alloca(ty) for _ in range(4))

    bad_num, bad_bnd, ok_p = (fn.append_basic_block(s) for s in ("qp_bn", "qp_bb", "qp_okp"))
    eps_a, eps_r, sig, rho0, dlt0 = (_to_ty(v) for v in (eps_a_d, eps_r_d, sig_d, rho_d, dlt_d))
    ok_dims = b.and_(b.icmp_signed(">=", n_v, z0), b.icmp_signed(">=", m_v, z0))
    ok_tols = b.and_(
        b.and_(emit_is_finite(b, module, eps_a, dt), b.fcmp_ordered(">=", eps_a, zf)),
        b.and_(emit_is_finite(b, module, eps_r, dt), b.fcmp_ordered(">=", eps_r, zf)),
    )
    ok_pen = b.and_(
        b.and_(emit_is_finite(b, module, sig, dt), b.fcmp_ordered(">", sig, zf)),
        b.and_(
            b.and_(emit_is_finite(b, module, rho0, dt), b.fcmp_ordered(">", rho0, zf)),
            b.and_(emit_is_finite(b, module, dlt0, dt), b.fcmp_ordered(">", dlt0, zf)),
        ),
    )
    b.cbranch(b.and_(ok_dims, b.and_(ok_tols, ok_pen)), ok_p, bad_num)

    for bb_e, code_e in ((bad_num, 4), (bad_bnd, 5)):
        b.position_at_end(bb_e)
        for idx in range(6):
            b.store(z64f, b.gep(stats_p, [ir.Constant(i64, idx)]))
        b.ret(ir.Constant(i32, code_e))

    b.position_at_end(ok_p)
    nn, mn, nm = b.mul(n_v, n_v), b.mul(m_v, n_v), b.add(n_v, m_v)
    ws, req_ws = _qp_dense_ws_layout(n_v, m_v, nn, mn, nm, b.mul(nm, nm), dt).emit_slices(b, ws_p)
    ok_ws, ok_vb = fn.append_basic_block("qp_ows"), fn.append_basic_block("qp_ovb")
    b.cbranch(b.icmp_signed("<", ws_b, req_ws), bad_num, ok_ws)
    b.position_at_end(ok_ws)
    vb_st = b.call(vb_fn, [n_v, m_v, l_p, u_p, lx_p, ux_p, ws["is_eq"], ws["eq_idx"], meq_a])
    b.cbranch(b.icmp_signed("==", vb_st, ir.Constant(i32, 0)), ok_vb, bad_bnd)

    b.position_at_end(ok_vb)
    n0_bb, main_bb = fn.append_basic_block("qp_n0"), fn.append_basic_block("qp_mn")
    b.cbranch(b.icmp_signed("==", n_v, z0), n0_bb, main_bb)
    b.position_at_end(n0_bb)
    b.ret(b.call(n0_fn, [m_v, l_p, u_p, y_p, ws["is_eq"], act_in_out, eps_a, rho0, stats_p]))

    b.position_at_end(main_bb)
    meq_v = b.load(meq_a)
    c_sc = b.call(
        ruiz_fn,
        [
            n_v, m_v, ruiz_it, p_p, q_p, a_p, l_p, u_p, lx_p, ux_p,
            *(ws[k] for k in (
                "p_s", "q_s", "a_s", "l_s", "u_s", "lx_s", "ux_s",
                "dx_sc", "dy_sc", "work_n", "work_m",
            )),
        ],
    )
    with emit_counted_loop(b, z0, n_v, 1, "qp_sx") as jv:
        dxj = b.load(b.gep(ws["dx_sc"], [jv]))
        xs = b.fdiv(b.load(b.gep(x_p, [jv])), dxj)
        b.store(xs, b.gep(ws["x_bar"], [jv]))
        b.store(xs, b.gep(ws["x_cur"], [jv]))
        b.store(b.fmul(b.fmul(c_sc, dxj), b.load(b.gep(z_p, [jv]))), b.gep(ws["z_bar"], [jv]))
    with emit_counted_loop(b, z0, m_v, 1, "qp_sy") as iv:
        ys = b.fmul(b.fdiv(c_sc, b.load(b.gep(ws["dy_sc"], [iv]))), b.load(b.gep(y_p, [iv])))
        b.store(ys, b.gep(ws["y_bar"], [iv]))
    with emit_counted_loop(b, z0, meq_v, 1, "qp_sn") as kv:
        ri = b.load(b.gep(ws["eq_idx"], [kv]))
        b.store(b.load(b.gep(ws["y_bar"], [ri])), b.gep(ws["nu_cur"], [kv]))

    _emit_mv(ws["p_s"], ws["x_cur"], ws["px"], n_v, "mv_p0")
    _emit_mv(ws["a_s"], ws["x_cur"], ws["ax"], m_v, "mv_a0")
    emit_vec_copy(b, ws["y_bar"], ws["y_hat"], m_v, "cp_y0")
    emit_vec_copy(b, ws["z_bar"], ws["z_hat"], n_v, "cp_z0")
    for slot, val in (
        (rho_a, rho0), (dlt_a, dlt0), (out_it_a, z0), (tot_in_a, z0),
        (rc_a, ir.Constant(i32, 1)), (last_k_a, ir.Constant(i32, 0)),
        (prev_pr_a, llvm_const(dt, float("inf"))), (prev_eq_a, llvm_const(dt, float("inf"))),
    ):
        b.store(val, slot)

    res_args = [
        n_v, m_v, ws["q_s"], ws["a_s"], l_p, u_p, lx_p, ux_p, ws["x_cur"],
        ws["y_hat"], ws["z_hat"], ws["px"], ws["ax"], ws["work_n"], ws["is_eq"],
        ws["dx_sc"], ws["dy_sc"], c_sc, eps_a, eps_r, res_buf,
    ]
    dact_tail = [
        ws["x_cur"], ws["ax"], ws["nu_cur"], ws["y_bar"], ws["z_bar"],
        ws["l_s"], ws["u_s"], ws["lx_s"], ws["ux_s"], ws["y_hat"], ws["z_hat"],
        ws["is_eq"], ws["eq_idx"], ws["act_in"], ws["act_box"],
    ]
    b.call(res_fn, res_args)
    pr_0, dr_0, cp_0, pt_0, dt_0 = (
        b.load(b.gep(res_buf, [ir.Constant(i64, i)])) for i in (1, 3, 4, 5, 6)
    )
    conv0 = b.and_(
        b.and_(b.fcmp_ordered("<=", pr_0, pt_0), b.fcmp_ordered("<=", dr_0, dt_0)),
        b.fcmp_ordered("<=", cp_0, b.call(max_fn, [pt_0, dt_0])),
    )
    c0_bb, out_c, out_b, fin_bb = (
        fn.append_basic_block(s) for s in ("qp_c0", "qp_oc", "qp_ob", "qp_fn")
    )
    b.cbranch(conv0, c0_bb, out_c)
    b.position_at_end(c0_bb)
    b.call(dact_fn, [n_v, m_v, meq_v, rho0, *dact_tail])
    emit_vec_copy(b, ws["y_bar"], ws["y_hat"], m_v, "ry0")
    emit_vec_copy(b, ws["z_bar"], ws["z_hat"], n_v, "rz0")
    b.store(ir.Constant(i32, 0), rc_a)
    b.branch(fin_bb)

    rho_min, rho_max = llvm_const(dt, 1e-4), llvm_const(dt, 1e5 if f32 else 1e8)
    dlt_min, in_flr = llvm_const(dt, 1e-5 if f32 else 1e-9), llvm_const(dt, 1e-5 if f32 else 1e-12)
    c_02, c_001, c_10, c_025, c_05, c_01 = (
        llvm_const(dt, v) for v in (0.02, 1e-2, 10.0, 0.25, 0.5, 0.1)
    )

    b.position_at_end(out_c)
    oi_v = b.load(out_it_a)
    b.cbranch(b.icmp_signed("<", oi_v, b.sext(max_out, i64)), out_b, fin_bb)

    b.position_at_end(out_b)
    rho_v, dlt_v = b.load(rho_a), b.load(dlt_a)
    pr_l = b.load(b.gep(res_buf, [ir.Constant(i64, 1)]))
    dr_l = b.load(b.gep(res_buf, [ir.Constant(i64, 3)]))
    in_tol = b.call(
        max_fn, [in_flr, b.call(min_fn, [c_001, b.fmul(c_02, b.call(max_fn, [pr_l, dr_l]))])]
    )
    ssn_keys = (
        "p_s", "q_s", "a_s", "l_s", "u_s", "lx_s", "ux_s", "x_bar", "y_bar", "z_bar",
        "x_cur", "nu_cur", "y_hat", "z_hat", "px", "ax", "rp", "rd", "rhs", "sol",
        "p_dx", "a_dx", "k_mat", "l_mat", "dinv", "v_row", "work_n",
        "eq_idx", "ipiv", "is_eq", "act_in", "act_box",
    )
    ssn_rc = b.call(
        ssn_fn,
        [n_v, m_v, meq_v, max_in, sig, rho_v, dlt_v, in_tol, *(ws[k] for k in ssn_keys),
         tot_in_a, last_k_a],
    )
    ssn_ok, nf_bb = fn.append_basic_block("o_sok"), fn.append_basic_block("o_nf")
    b.cbranch(b.icmp_signed("==", ssn_rc, ir.Constant(i32, 0)), ssn_ok, nf_bb)
    b.position_at_end(nf_bb)
    b.store(ir.Constant(i32, 4), rc_a)
    b.branch(fin_bb)

    b.position_at_end(ssn_ok)
    b.store(b.add(oi_v, z1), out_it_a)
    _emit_mv(ws["p_s"], ws["x_cur"], ws["px"], n_v, "mv_pf")
    _emit_mv(ws["a_s"], ws["x_cur"], ws["ax"], m_v, "mv_af")
    b.call(dact_fn, [n_v, m_v, meq_v, rho_v, *dact_tail])
    b.call(res_fn, res_args)
    ob_v, pr_v, eq_v, dr_v, cp_v, pt_v, dt_v = (
        b.load(b.gep(res_buf, [ir.Constant(i64, i)])) for i in range(7)
    )
    is_fin = b.and_(
        emit_is_finite(b, module, ob_v, dt),
        b.and_(emit_is_finite(b, module, pr_v, dt), emit_is_finite(b, module, dr_v, dt)),
    )
    ok_res, cv_bb, inf_ck, adp_bb = (
        fn.append_basic_block(s) for s in ("o_ok", "o_cv", "o_if", "o_ad")
    )
    b.cbranch(is_fin, ok_res, nf_bb)
    b.position_at_end(ok_res)
    is_cv = b.and_(
        b.and_(b.fcmp_ordered("<=", pr_v, pt_v), b.fcmp_ordered("<=", dr_v, dt_v)),
        b.fcmp_ordered("<=", cp_v, b.call(max_fn, [pt_v, dt_v])),
    )
    b.cbranch(is_cv, cv_bb, inf_ck)
    b.position_at_end(cv_bb)
    b.store(ir.Constant(i32, 0), rc_a)
    b.branch(fin_bb)

    b.position_at_end(inf_ck)
    inf_do, inf_hit = fn.append_basic_block("o_ifd"), fn.append_basic_block("o_ifh")
    b.cbranch(b.icmp_signed(">=", oi_v, z1), inf_do, adp_bb)
    b.position_at_end(inf_do)
    emit_vec_sub(b, ws["sol"], ws["x_cur"], ws["x_bar"], n_v, "dl_x")
    emit_vec_sub(b, ws["work_m"], ws["y_hat"], ws["y_bar"], m_v, "dl_y")
    emit_vec_sub(b, ws["rp"], ws["z_hat"], ws["z_bar"], n_v, "dl_z")
    inf_a = [
        n_v, m_v, ws["p_s"], ws["q_s"], ws["a_s"], l_p, u_p, lx_p, ux_p, ws["x_cur"],
        ws["sol"], ws["work_m"], ws["rp"], ws["dx_sc"], ws["dy_sc"],
        ws["p_dx"], ws["a_dx"], ws["work_n"], c_sc,
    ]
    irc = b.call(inf_fn, inf_a)
    b.cbranch(b.icmp_signed("!=", irc, ir.Constant(i32, 0)), inf_hit, adp_bb)
    b.position_at_end(inf_hit)
    b.store(irc, rc_a)
    b.branch(fin_bb)

    b.position_at_end(adp_bb)
    emit_vec_copy(b, ws["x_cur"], ws["x_bar"], n_v, "an_x")
    emit_vec_copy(b, ws["y_hat"], ws["y_bar"], m_v, "an_y")
    emit_vec_copy(b, ws["z_hat"], ws["z_bar"], n_v, "an_z")
    p_eff = b.call(max_fn, [pr_v, cp_v])
    p_gt = b.fcmp_ordered(">", p_eff, pt_v)
    stall = b.and_(b.fcmp_ordered(">", p_eff, b.fmul(c_025, b.load(prev_pr_a))), p_gt)
    eq_st = b.and_(
        b.fcmp_ordered(">", eq_v, b.fmul(c_025, b.load(prev_eq_a))), b.fcmp_ordered(">", eq_v, pt_v)
    )
    d_lag = b.and_(
        b.and_(b.fcmp_ordered(">", dr_v, dt_v), b.fcmp_ordered(">", dr_v, b.fmul(c_10, p_eff))),
        b.not_(p_gt),
    )
    r_up = b.call(min_fn, [b.fmul(rho_v, c_10), rho_max])
    r_dn = b.call(max_fn, [b.fmul(rho_v, c_05), rho_min])
    d_dn = b.call(max_fn, [b.fmul(dlt_v, c_01), dlt_min])
    b.store(b.select(stall, r_up, b.select(d_lag, r_dn, rho_v)), rho_a)
    b.store(b.select(b.and_(stall, eq_st), d_dn, dlt_v), dlt_a)
    b.store(p_eff, prev_pr_a)
    b.store(eq_v, prev_eq_a)
    b.branch(out_c)

    b.position_at_end(fin_bb)
    b.call(exp_fn, [
        n_v, m_v, meq_v, b.load(last_k_a), ws["p_s"], ws["a_s"], sig, b.load(rho_a), b.load(dlt_a),
        ws["act_in"], ws["act_box"], ws["eq_idx"], ws["dx_sc"], ws["dy_sc"], c_sc,
        *(ws[k] for k in ("rp", "rd", "k_mat", "l_mat", "dinv", "v_row", "rhs")),
        l_out, dinv_out, ws["x_cur"], ws["y_hat"], ws["z_hat"], x_p, y_p, z_p,
        act_in_out, act_box_out,
    ])
    rb0, rb1, rb3 = (b.load(b.gep(res_buf, [ir.Constant(i64, i)])) for i in (0, 1, 3))
    st_vals = (
        _to_f64(rb0), _to_f64(rb1), _to_f64(rb3),
        b.sitofp(b.load(out_it_a), f64), b.sitofp(b.load(tot_in_a), f64), _to_f64(b.load(rho_a)),
    )
    for idx, sv in enumerate(st_vals):
        b.store(sv, b.gep(stats_p, [ir.Constant(i64, idx)]))
    b.ret(b.load(rc_a))
    return fn


def emit_qp_dense_module(
    dtype: np.dtype, *, entry_name: str = "pdgc_qp_dense_solve", lapack_min_n: int | None = None
) -> ir.Module:
    mod = ir.Module(name=f"pdgc_{entry_name}")
    emit_qp_dense_core_fn(
        mod, np.dtype(dtype), fn_name=entry_name, internal=False, lapack_min_n=lapack_min_n
    )
    return mod


def emit_batched_qp_module(
    n: int, m: int, dtype: np.dtype, *,
    entry_name: str = "pdgc_batched_qp_solve",
    range_entry_name: str | None = None,
    lapack_min_n: int | None = None,
) -> ir.Module:
    dt = np.dtype(dtype)
    rname = range_entry_name if range_entry_name is not None else f"{entry_name}_range"
    mod = ir.Module(name=f"pdgc_{entry_name}")
    core_fn = emit_qp_dense_core_fn(
        mod, dt, fn_name="__qp_dense_core", internal=True, lapack_min_n=lapack_min_n
    )
    emit_batched_qp_entries(
        mod, core_fn, int(n), int(m), dt, entry_name, rname, qp_dense_workspace_bytes(n, m, dt)
    )
    return mod


__all__ = [
    "qp_dense_workspace_bytes",
    "emit_qp_dense_core_fn",
    "emit_qp_dense_module",
    "batched_qp_workspace_bytes",
    "emit_batched_qp_module",
]
