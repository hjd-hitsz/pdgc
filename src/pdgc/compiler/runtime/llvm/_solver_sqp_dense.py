from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.pytree import FlatLayout
from ....typing.shapes import DimExpr, SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from ._ir_kit import WorkspaceLayoutBuilder, emit_dim_expr
from ._solver_common import (
    emit_call_fg,
    emit_is_finite,
    emit_vec_clamp,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_fill,
    emit_vec_sub,
)
from ._solver_qp_dense import emit_qp_dense_core_fn, qp_dense_workspace_bytes
from ._solver_sqp_ls import (
    emit_all_finite_vec,
    emit_qp_is_bad,
    emit_sqp_merit_and_ls,
    emit_sqp_step_check,
    emit_vec_inf_norm,
)
from ._solver_sqp_ops import (
    emit_sqp_bounds_shift_fn,
    emit_sqp_dense_elastic_build_fn,
    emit_sqp_dense_mv_fn,
    emit_sqp_dense_mvt_add_fn,
    emit_sqp_eye_fn,
    emit_sqp_kkt_metrics_fn,
    emit_sqp_l1_lin_fn,
    emit_sqp_powell_bfgs_fn,
    emit_sqp_viol_merit_fn,
)
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def _sqp_dense_ws_builder(
    n_c: Any, me_c: Any, mi_c: Any, m_c: Any, nn_c: Any, mn_c: Any, dtype: np.dtype
) -> WorkspaceLayoutBuilder:
    wb = WorkspaceLayoutBuilder(64)
    for nm, cnt in (
        ("b_mat", nn_c), ("p_qp", nn_c), ("q_qp", n_c), ("g", n_c), ("old_lg", n_c),
        ("new_lg", n_c), ("x_try", n_c), ("p_step", n_c), ("s_vec", n_c), ("y_vec", n_c),
        ("bs_vec", n_c), ("r_vec", n_c), ("lx_p", n_c), ("ux_p", n_c), ("z_qp", n_c),
        ("z_cur", n_c), ("a_qp", mn_c), ("h_val", me_c), ("c_val", mi_c), ("h_try", me_c),
        ("c_try", mi_c), ("ap_tmp", m_c), ("l_qp", m_c), ("u_qp", m_c), ("y_cur", m_c),
        ("y_qp", m_c),
    ):
        wb.add(nm, cnt, dtype)
    return wb


def sqp_dense_workspace_bytes(
    fg_ir: KernelIR, val_ir: KernelIR, eq_ir: KernelIR | None, ineq_ir: KernelIR | None,
    flat_layout: FlatLayout, eq_dim_expr: DimExpr, ineq_dim_expr: DimExpr,
    dim_values: dict[SymDim, int],
) -> int:
    dt, n = flat_layout.dtype, flat_layout.total_elems(dim_values)
    me, mi = eq_dim_expr.eval(dim_values), ineq_dim_expr.eval(dim_values)
    m = me + mi
    n_c, me_c, mi_c, m_c = max(n, 1), max(me, 1), max(mi, 1), max(m, 1)
    wb = _sqp_dense_ws_builder(n_c, me_c, mi_c, m_c, n_c * n_c, m_c * n_c, dt)
    tail = qp_dense_workspace_bytes(n, m, dt)
    for kir in (fg_ir, val_ir, eq_ir, ineq_ir):
        if kir is not None:
            tail = max(tail, WorkspacePlan(kir.workspaces).resolve(dim_values)[1])
    return wb.total_bytes(extra_tail_bytes=tail)


def emit_sqp_dense_module(
    fg_ir: KernelIR, val_ir: KernelIR, eq_ir: KernelIR | None, ineq_ir: KernelIR | None,
    flat_layout: FlatLayout, eq_dim_expr: DimExpr, ineq_dim_expr: DimExpr,
    all_sym_dims: tuple[SymDim, ...], *,
    entry_name: str = "pdgc_sqp_dense_solve", has_bounds: bool = False,
) -> ir.Module:
    dt = flat_layout.dtype
    f32 = dt == np.dtype(np.float32)
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dt), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    n_blk, n_ex = len(flat_layout.blocks), len(fg_ir.inputs) - len(flat_layout.blocks)

    module = ir.Module(name=f"pdgc_{entry_name}")
    emit_k = emit_kernel_into_module
    fg_fn = emit_k(module, fg_ir, fn_name="__sqp_fg", internal=True)
    val_fn = emit_k(module, val_ir, fn_name="__sqp_val", internal=True)
    eq_fn = emit_k(module, eq_ir, fn_name="__sqp_eq", internal=True) if eq_ir else None
    ineq_fn = emit_k(module, ineq_ir, fn_name="__sqp_ineq", internal=True) if ineq_ir else None
    qp_fn = emit_qp_dense_core_fn(module, dt, fn_name="__qp_dense_core", internal=True)
    eye_fn, mv_fn = emit_sqp_eye_fn(module, dt), emit_sqp_dense_mv_fn(module, dt)
    mvt_fn, viol_fn = emit_sqp_dense_mvt_add_fn(module, dt), emit_sqp_viol_merit_fn(module, dt)
    kkt_fn = emit_sqp_kkt_metrics_fn(module, dt, has_bounds)
    l1_fn, bsh_fn = emit_sqp_l1_lin_fn(module, dt), emit_sqp_bounds_shift_fn(module, dt, has_bounds)
    bfgs_fn = emit_sqp_powell_bfgs_fn(module, dt, mv_fn)
    elb_fn = emit_sqp_dense_elastic_build_fn(module, dt)

    fnty = ir.FunctionType(
        i32,
        [i64p, i8p.as_pointer(), tp, tp, tp, i8p, i64, i32, i32,
         f64, f64, f64, f64, f64, f64, i32, i32, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        sym_a, ex_a, x_p, lb_p, ub_p, ws_a, ws_b, max_it, max_ls,
        gtol_d, ctol_d, xtol_d, eta_d, tau_d, rho_d,
        qp_mo, qp_mi, qp_ea, qp_er, stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    gtol, ctol, xtol, m_eta, m_tau, m_rho = (
        b.fptrunc(v, ty) if f32 else v for v in (gtol_d, ctol_d, xtol_d, eta_d, tau_d, rho_d)
    )
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    bnd_st = ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    null_tp, null_i8p = ir.Constant(tp, None), ir.Constant(i8p, None)
    svals = {s: b.load(b.gep(sym_a, [ir.Constant(i64, i)])) for i, s in enumerate(all_sym_dims)}

    def _pack_sym(kir: KernelIR | None) -> Any:
        arr = b.alloca(i64, size=max(len(kir.sym_dims) if kir is not None else 0, 1))
        if kir is not None:
            for i_s, sym_s in enumerate(kir.sym_dims):
                b.store(svals[sym_s], b.gep(arr, [ir.Constant(i64, i_s)]))
        return arr

    fg_sym, val_sym = _pack_sym(fg_ir), _pack_sym(val_ir)
    eq_sym, ineq_sym = _pack_sym(eq_ir), _pack_sym(ineq_ir)
    n_v, me_v, mi_v = (
        emit_dim_expr(b, e, svals) for e in (flat_layout.total_size, eq_dim_expr, ineq_dim_expr)
    )
    m_v = b.add(me_v, mi_v)
    boffs = [emit_dim_expr(b, blk.offset_expr, svals) for blk in flat_layout.blocks]
    n_c, me_c, mi_c, m_c = (
        b.select(b.icmp_signed(">", v, z0), v, z1) for v in (n_v, me_v, mi_v, m_v)
    )
    ws, cur = _sqp_dense_ws_builder(
        n_c, me_c, mi_c, m_c, b.mul(n_c, n_c), b.mul(m_c, n_c), dt
    ).emit_slices(b, ws_a)
    ows, ows_b = b.gep(ws_a, [cur]), b.sub(ws_b, cur)

    f_sl, ft_sl, f_a, gn_a, cv_a, l1_a, l2_a = (b.alloca(ty) for _ in range(7))
    mu_a, muel_a, eldg_a, del_a, alp_a = (b.alloca(ty) for _ in range(5))
    it_a, fev_a, elc_a = (b.alloca(i64) for _ in range(3))
    rc_a, kst_a, is_el_a = (b.alloca(i32) for _ in range(3))
    v4_buf, k2_buf, qp_st = b.alloca(ty, size=4), b.alloca(ty, size=2), b.alloca(f64, size=6)
    in_p = b.alloca(i8p, size=max(n_blk + n_ex, 1))
    fg_out = b.alloca(i8p, size=max(1 + n_blk, 1))
    val_out, eq_out, in_out = (b.alloca(i8p, size=k) for k in (3, 2, 2))
    for sl, val in ((f_a, zf), (gn_a, zf), (cv_a, zf), (mu_a, one_f),
                    (muel_a, llvm_const(dt, 1e3)), (eldg_a, zf), (it_a, z0), (fev_a, z0),
                    (elc_a, z0), (rc_a, ir.Constant(i32, 3)), (kst_a, ok_st),
                    (is_el_a, ir.Constant(i32, 0))):
        b.store(val, sl)

    for p in range(n_ex):
        ep = b.load(b.gep(ex_a, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(in_p, [ir.Constant(i64, n_blk + p)]))
    b.store(b.bitcast(ft_sl, i8p), b.gep(val_out, [z0]))
    b.store(b.bitcast(ws["h_try"], i8p), b.gep(val_out, [z1]))
    b.store(b.bitcast(ws["c_try"], i8p), b.gep(val_out, [ir.Constant(i64, 2)]))
    for arr_o, p0, p1 in (
        (eq_out, ws["h_val"], ws["a_qp"]),
        (in_out, ws["c_val"], b.gep(ws["a_qp"], [b.mul(me_v, n_v)])),
    ):
        b.store(b.bitcast(p0, i8p), b.gep(arr_o, [z0]))
        b.store(b.bitcast(p1, i8p), b.gep(arr_o, [z1]))

    fin_bb, kerr_bb, ws_ok, n0_bb, nz_bb = (
        fn.append_basic_block(s) for s in ("fin", "kerr", "wsok", "n0", "nz")
    )
    b.cbranch(b.icmp_signed("<", ows_b, z0), fin_bb, ws_ok)
    b.position_at_end(kerr_bb)
    is_b = b.icmp_signed("==", b.load(kst_a), bnd_st)
    b.store(b.select(is_b, ir.Constant(i32, 4), ir.Constant(i32, 3)), rc_a)
    b.branch(fin_bb)

    def _set_x_in(xp_v: Any) -> None:
        for k_i in range(n_blk):
            b.store(b.bitcast(b.gep(xp_v, [boffs[k_i]]), i8p), b.gep(in_p, [ir.Constant(i64, k_i)]))

    def _eval_all_at_x(tag: str) -> Any:
        st_fg, fv = emit_call_fg(
            b, fg_fn, flat_layout, boffs, fg_sym, ex_a, n_ex, x_p, f_sl, ws["g"],
            in_p, fg_out, ows, ows_b,
        )
        b.store(b.add(b.load(fev_a), z1), fev_a)
        b.store(st_fg, kst_a)
        b.store(fv, f_a)
        ok_f = b.and_(b.icmp_signed("==", st_fg, ok_st), emit_is_finite(b, module, fv, dt))
        ok_a = b.alloca(ir.IntType(1))
        b.store(emit_all_finite_vec(b, module, ws["g"], n_v, dt, ok_f, f"{tag}_gf"), ok_a)
        for c_fn, c_sym, c_out, c_cnt, c_tg in (
            (eq_fn, eq_sym, eq_out, me_v, "e"), (ineq_fn, ineq_sym, in_out, mi_v, "i"),
        ):
            if c_fn is not None:
                r_bb = fn.append_basic_block(f"{tag}_{c_tg}r")
                d_bb = fn.append_basic_block(f"{tag}_{c_tg}d")
                b.cbranch(b.and_(b.load(ok_a), b.icmp_signed(">", c_cnt, z0)), r_bb, d_bb)
                b.position_at_end(r_bb)
                _set_x_in(x_p)
                st_c = b.call(c_fn, [c_sym, in_p, c_out, ows, ows_b])
                b.store(st_c, kst_a)
                b.store(b.icmp_signed("==", st_c, ok_st), ok_a)
                b.branch(d_bb)
                b.position_at_end(d_bb)
        return b.load(ok_a)

    b.position_at_end(ws_ok)
    b.cbranch(b.icmp_signed("<=", n_v, z0), n0_bb, nz_bb)
    b.position_at_end(n0_bb)
    _set_x_in(x_p)
    st_n0 = b.call(val_fn, [val_sym, in_p, val_out, ows, ows_b])
    b.store(z1, fev_a)
    b.store(st_n0, kst_a)
    n0_ok = fn.append_basic_block("n0_ok")
    b.cbranch(b.icmp_signed("==", st_n0, ok_st), n0_ok, kerr_bb)
    b.position_at_end(n0_ok)
    b.store(b.load(ft_sl), f_a)
    b.call(viol_fn, [ws["h_try"], me_v, ws["c_try"], mi_v, v4_buf])
    v_n0 = b.load(b.gep(v4_buf, [z0]))
    b.store(v_n0, cv_a)
    b.store(b.select(b.fcmp_ordered("<=", v_n0, ctol), ir.Constant(i32, 0), ir.Constant(i32, 5)),
            rc_a)
    b.branch(fin_bb)

    b.position_at_end(nz_bb)
    if has_bounds:
        emit_vec_clamp(b, module, x_p, lb_p, ub_p, n_v, dt, "init_cl")
    else:
        for nm, v_inf in (("lx_p", float("-inf")), ("ux_p", float("inf"))):
            emit_vec_fill(b, ws[nm], llvm_const(dt, v_inf), n_v, f"inf_{nm}")
    ok0_bb = fn.append_basic_block("ok0")
    b.cbranch(_eval_all_at_x("e0"), ok0_bb, kerr_bb)
    b.position_at_end(ok0_bb)
    b.call(eye_fn, [n_v, ws["b_mat"]])
    for nm, cnt, tg in (
        ("y_cur", m_v, "zyc"), ("y_qp", m_v, "zyq"), ("z_cur", n_v, "zzc"), ("z_qp", n_v, "zzq"),
    ):
        emit_vec_fill(b, ws[nm], zf, cnt, tg)

    oc, it_chk, ob, el_bb, stp_chk, mer_bb, ls_acc, ls_fl, acc_ok = (
        fn.append_basic_block(s)
        for s in ("oc", "itck", "ob", "el", "stpc", "mer", "lsac", "lsfl", "acok")
    )
    conv_bb, max_bb, inf_bb = (fn.append_basic_block(s) for s in ("conv", "maxd", "infd"))
    ctol_10 = b.fmul(llvm_const(dt, 10.0), b.call(max_fn, [ctol, gtol]))
    sig_d, rho0_d, dlt0_d = ir.Constant(f64, 1e-6), ir.Constant(f64, 1.0), ir.Constant(f64, 1e-4)
    ruiz_10 = ir.Constant(i32, 10)
    y_cur_in = b.gep(ws["y_cur"], [me_v])

    b.branch(oc)
    b.position_at_end(oc)
    b.call(viol_fn, [ws["h_val"], me_v, ws["c_val"], mi_v, v4_buf])
    cv_v, l1_v, l2_v = (b.load(b.gep(v4_buf, [ir.Constant(i64, i)])) for i in range(3))
    for sl, val in ((cv_a, cv_v), (l1_a, l1_v), (l2_a, l2_v)):
        b.store(val, sl)
    b.call(mvt_fn, [m_v, n_v, ws["a_qp"], ws["y_cur"], ws["g"], ws["old_lg"]])
    b.call(kkt_fn, [n_v, mi_v, x_p, ws["old_lg"], lb_p, ub_p, ws["c_val"], y_cur_in, k2_buf])
    gn_v, cp_v = b.load(b.gep(k2_buf, [z0])), b.load(b.gep(k2_buf, [z1]))
    b.store(gn_v, gn_a)
    kkt_ok = b.and_(
        b.and_(b.fcmp_ordered("<=", cv_v, ctol), b.fcmp_ordered("<=", gn_v, gtol)),
        b.fcmp_ordered("<=", cp_v, ctol_10),
    )
    b.cbranch(kkt_ok, conv_bb, it_chk)
    b.position_at_end(it_chk)
    cur_it = b.load(it_a)
    b.cbranch(b.icmp_signed("<", cur_it, b.sext(max_it, i64)), ob, max_bb)

    b.position_at_end(ob)
    b.store(b.add(cur_it, z1), it_a)
    b.store(ir.Constant(i32, 0), is_el_a)
    emit_vec_copy(b, ws["b_mat"], ws["p_qp"], b.mul(n_v, n_v), "cp_p")
    emit_vec_copy(b, ws["g"], ws["q_qp"], n_v, "cp_q")
    b.call(bsh_fn, [
        n_v, me_v, mi_v, ws["h_val"], ws["c_val"], x_p, lb_p, ub_p,
        ws["l_qp"], ws["u_qp"], ws["lx_p"], ws["ux_p"],
    ])
    emit_vec_fill(b, ws["p_step"], zf, n_v, "zp_s")
    emit_vec_copy(b, ws["y_cur"], ws["y_qp"], m_v, "ws_y")
    emit_vec_copy(b, ws["z_cur"], ws["z_qp"], n_v, "ws_z")
    qprc = b.call(qp_fn, [
        n_v, m_v, ws["p_qp"], ws["q_qp"], ws["a_qp"], ws["l_qp"], ws["u_qp"], ws["lx_p"],
        ws["ux_p"], ws["p_step"], ws["y_qp"], ws["z_qp"], ows, ows_b, qp_mo, qp_mi,
        qp_ea, qp_er, sig_d, rho0_d, dlt0_d, ruiz_10, null_i8p, null_i8p, null_tp, null_tp, qp_st,
    ])
    qp_bad = emit_qp_is_bad(b, module, ws["p_step"], n_v, dt, qprc, qp_st, ctol_d, "dn")
    qp_fc = fn.append_basic_block("qpfc")
    b.cbranch(qp_bad, qp_fc, stp_chk)
    b.position_at_end(qp_fc)
    b.cbranch(b.icmp_signed(">", m_v, z0), el_bb, kerr_bb)

    b.position_at_end(el_bb)
    b.store(ir.Constant(i32, 1), is_el_a)
    b.store(b.add(b.load(elc_a), z1), elc_a)
    g_inf = emit_vec_inf_norm(b, module, ws["g"], n_v, dt, "el_gi")
    mu_e0 = b.call(max_fn, [b.load(muel_a), b.fmul(llvm_const(dt, 10.0), b.load(mu_a))])
    mu_el = b.call(max_fn, [mu_e0, b.fmul(llvm_const(dt, 10.0), b.fadd(g_inf, one_f))])
    b.store(mu_el, muel_a)
    b.call(elb_fn, [
        n_v, me_v, mi_v, ws["b_mat"], ws["g"], ws["a_qp"], ws["h_val"], ws["c_val"],
        mu_el, b.load(eldg_a), ws["p_qp"], ws["q_qp"],
    ])
    emit_vec_fill(b, ws["p_step"], zf, n_v, "zp_el")
    emit_vec_fill(b, ws["z_qp"], zf, n_v, "zz_el")
    el_rc = b.call(qp_fn, [
        n_v, z0, ws["p_qp"], ws["q_qp"], ws["a_qp"], ws["l_qp"], ws["u_qp"], ws["lx_p"],
        ws["ux_p"], ws["p_step"], ws["y_qp"], ws["z_qp"], ows, ows_b, qp_mo, qp_mi,
        qp_ea, qp_er, sig_d, rho0_d, dlt0_d, ruiz_10, null_i8p, null_i8p, null_tp, null_tp, qp_st,
    ])
    b.store(emit_vec_dot(b, ws["q_qp"], ws["p_step"], n_v, dt, "el_dg"), del_a)
    el_ok = b.and_(
        b.icmp_signed("<=", el_rc, ir.Constant(i32, 1)),
        emit_is_finite(b, module, b.load(del_a), dt),
    )
    b.cbranch(el_ok, stp_chk, kerr_bb)

    b.position_at_end(stp_chk)
    is_el = b.icmp_signed("!=", b.load(is_el_a), ir.Constant(i32, 0))
    emit_sqp_step_check(
        b, module, fn, dt, n_v, mi_v, m_v, x_p, lb_p, ub_p, ws["c_val"], ws["y_cur"], y_cur_in,
        ws["y_qp"], ws["p_step"], ws["old_lg"], cv_a, gn_a, muel_a, is_el, xtol, ctol, k2_buf,
        kkt_fn, lambda: b.call(mvt_fn, [m_v, n_v, ws["a_qp"], ws["y_cur"], ws["g"], ws["old_lg"]]),
        mer_bb, conv_bb, inf_bb, oc,
    )

    b.position_at_end(mer_bb)
    b.call(mv_fn, [m_v, n_v, ws["a_qp"], ws["p_step"], ws["ap_tmp"]])
    b.call(mv_fn, [n_v, n_v, ws["b_mat"], ws["p_step"], ws["bs_vec"]])
    pbp_v = emit_vec_dot(b, ws["p_step"], ws["bs_vec"], n_v, dt, "pbp")

    def _eval_dn_val() -> Any:
        _set_x_in(ws["x_try"])
        return b.call(val_fn, [val_sym, in_p, val_out, ows, ows_b])

    emit_sqp_merit_and_ls(
        b, module, fn, dt, has_bounds, n_v, me_v, mi_v, m_v, x_p, ws["x_try"], ws["p_step"],
        ws["g"], lb_p, ub_p, ws["h_val"], ws["c_val"], ws["h_try"], ws["c_try"], ws["ap_tmp"],
        ws["y_qp"], pbp_v, f_a, l1_a, l2_a, mu_a, muel_a, del_a, alp_a, fev_a, kst_a, ft_sl,
        v4_buf, is_el, max_ls, m_eta, m_tau, m_rho, viol_fn, l1_fn, _eval_dn_val,
        ls_acc, ls_fl, kerr_bb,
    )

    b.position_at_end(ls_acc)
    emit_vec_sub(b, ws["s_vec"], ws["x_try"], x_p, n_v, "s_df")
    up_y, el_dg, sk_y = (fn.append_basic_block(s) for s in ("upy", "eldg", "sky"))
    b.cbranch(is_el, el_dg, up_y)
    b.position_at_end(el_dg)
    ed_v, mel_v, al_v = b.load(eldg_a), b.load(muel_a), b.load(alp_a)
    ed_up = b.call(max_fn, [b.fmul(llvm_const(dt, 0.05), mel_v), b.fmul(ed_v, llvm_const(dt, 3.0))])
    ed_dn = b.fmul(ed_v, llvm_const(dt, 0.75))
    b.store(b.select(b.fcmp_ordered("<", al_v, llvm_const(dt, 0.5)), ed_up, ed_dn), eldg_a)
    b.branch(sk_y)
    b.position_at_end(up_y)
    emit_vec_copy(b, ws["y_qp"], ws["y_cur"], m_v, "ac_y")
    emit_vec_copy(b, ws["z_qp"], ws["z_cur"], n_v, "ac_z")
    b.store(zf, eldg_a)
    b.branch(sk_y)
    b.position_at_end(sk_y)
    b.call(mvt_fn, [m_v, n_v, ws["a_qp"], ws["y_cur"], ws["g"], ws["old_lg"]])
    emit_vec_copy(b, ws["x_try"], x_p, n_v, "ac_x")
    b.cbranch(_eval_all_at_x("en"), acc_ok, kerr_bb)
    b.position_at_end(acc_ok)
    bf_do = fn.append_basic_block("bfdo")
    b.cbranch(is_el, oc, bf_do)
    b.position_at_end(bf_do)
    b.call(mvt_fn, [m_v, n_v, ws["a_qp"], ws["y_cur"], ws["g"], ws["new_lg"]])
    emit_vec_sub(b, ws["y_vec"], ws["new_lg"], ws["old_lg"], n_v, "y_df")
    b.call(bfgs_fn, [n_v, ws["b_mat"], ws["s_vec"], ws["y_vec"], ws["bs_vec"], ws["r_vec"]])
    b.branch(oc)

    for bb_t, c_t in ((conv_bb, 0), (max_bb, 1), (ls_fl, 2), (inf_bb, 5)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, c_t), rc_a)
        b.branch(fin_bb)

    b.position_at_end(fin_bb)
    for idx_s, slot_s in ((0, f_a), (1, gn_a), (2, cv_a)):
        vs = b.load(slot_s)
        b.store(b.fpext(vs, f64) if f32 else vs, b.gep(stats_p, [ir.Constant(i64, idx_s)]))
    for idx_s, slot_s in ((3, it_a), (4, fev_a), (5, elc_a)):
        b.store(b.sitofp(b.load(slot_s), f64), b.gep(stats_p, [ir.Constant(i64, idx_s)]))
    b.ret(b.load(rc_a))
    return module


__all__ = ["sqp_dense_workspace_bytes", "emit_sqp_dense_module"]
