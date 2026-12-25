from __future__ import annotations

from typing import TYPE_CHECKING, Any

import llvmlite.ir as ir
import numpy as np

from ....typing.shapes import SymDim
from ...ir.kernel_ir import KernelIR
from ...passes._sparse_symbolic import SparseGNPlan
from ..abi import KernelStatus, WorkspacePlan
from ._ir_kit import WorkspaceLayoutBuilder, emit_counted_loop
from ._solver_common import (
    emit_is_finite,
    emit_vec_clamp,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_fill,
)
from ._solver_lm_pcg import emit_csc_sym_spmv_fn
from ._solver_qp_sparse import emit_qp_sparse_core_fn, qp_sparse_workspace_bytes
from ._solver_sqp_ls import (
    emit_all_finite_vec,
    emit_qp_is_bad,
    emit_sqp_merit_and_ls,
    emit_sqp_sparse_elastic_body,
    emit_sqp_step_check,
)
from ._solver_sqp_ops import (
    emit_sqp_bounds_shift_fn,
    emit_sqp_kkt_metrics_fn,
    emit_sqp_l1_lin_fn,
    emit_sqp_viol_merit_fn,
)
from ._sparse_qp_ops import emit_csc_spmv_fn, emit_csc_spmv_t_fn
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const

if TYPE_CHECKING:
    from ._solver_sqp_sparse_ir import SparseSQPConstraintPlan


def _sqp_sparse_ws_builder(
    n_c: Any, m_c: Any, nt_c: Any, p_c: Any, pbuf_c: Any, a_c: Any, kl_c: Any, dtype: np.dtype
) -> WorkspaceLayoutBuilder:
    wb = WorkspaceLayoutBuilder(64)
    for nm, cnt in (
        ("g", n_c), ("lag_g", n_c), ("x_try", n_c), ("p_step", n_c), ("px_tmp", n_c),
        ("aty_tmp", n_c), ("lx_p", n_c), ("ux_p", n_c), ("z_cur", n_c), ("z_qp", n_c),
        ("c_all", m_c), ("c_try", m_c), ("ap_tmp", m_c), ("l_qp", m_c), ("u_qp", m_c),
        ("y_cur", m_c), ("y_qp", m_c), ("p_ax", pbuf_c), ("p_reg", p_c), ("a_ax", a_c),
        ("lx_out", kl_c), ("dinv_out", nt_c), ("lx_c", kl_c), ("dinv_c", nt_c),
    ):
        wb.add(nm, cnt, dtype)
    wb.add("act_in", m_c, np.uint8)
    wb.add("act_bx", n_c, np.uint8)
    return wb


def sqp_sparse_workspace_bytes(
    gn_ir: KernelIR, val_ir: KernelIR, con_jac_ir: KernelIR | None,
    n: int, m: int, p_nnz: int, p_buf_sz: int, a_nnz: int, kkt_nnz: int, kkt_lnnz: int,
    dtype: np.dtype, dim_values: dict[SymDim, int],
) -> int:
    dt = np.dtype(dtype)
    n_c, m_c, nt_c = max(int(n), 1), max(int(m), 1), max(int(n) + int(m), 1)
    p_c, pb_c, a_c, kl_c = (
        max(int(p_nnz), 1), max(int(p_buf_sz), 1), max(int(a_nnz), 1), max(int(kkt_lnnz), 1)
    )
    wb = _sqp_sparse_ws_builder(n_c, m_c, nt_c, p_c, pb_c, a_c, kl_c, dt)
    tail = qp_sparse_workspace_bytes(n, m, p_nnz, a_nnz, kkt_nnz, kkt_lnnz, dt)
    for kir in (gn_ir, val_ir, con_jac_ir):
        if kir is not None:
            _, kw = WorkspacePlan(kir.workspaces).resolve(dim_values)
            tail = max(tail, kw)
    return wb.total_bytes(extra_tail_bytes=tail)


def emit_sqp_sparse_module(
    gn_ir: KernelIR, val_ir: KernelIR, con_jac_ir: KernelIR | None,
    gn_plan: SparseGNPlan, con_plan: SparseSQPConstraintPlan,
    all_sym_dims: tuple[SymDim, ...], *,
    entry_name: str = "pdgc_sqp_sparse_solve", has_bounds: bool = False,
) -> ir.Module:
    dt = gn_plan.dtype
    f32 = dt == np.dtype(np.float32)
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dt), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    n_base_ex = len(gn_plan.orig_inputs) - 1
    n_gn_sm = len(gn_ir.inputs) - 1 - n_base_ex
    n_c_sm = (len(con_jac_ir.inputs) - 1 - n_base_ex) if con_jac_ir is not None else 0
    n_cterms = len(con_plan.terms)

    module = ir.Module(name=f"pdgc_{entry_name}")
    gn_fn = emit_kernel_into_module(module, gn_ir, fn_name="__sqp_sp_gn", internal=True)
    val_fn = emit_kernel_into_module(module, val_ir, fn_name="__sqp_sp_val", internal=True)
    cjac_fn = (
        emit_kernel_into_module(module, con_jac_ir, fn_name="__sqp_sp_cjac", internal=True)
        if con_jac_ir is not None else None
    )
    qp_fn = emit_qp_sparse_core_fn(module, dt, fn_name="__qp_sparse_core", internal=True)
    sym_spmv = emit_csc_sym_spmv_fn(module, dt, "__sqp_pspmv", internal=True)
    spmv = emit_csc_spmv_fn(module, dt, "__sqp_spmv", internal=True)
    spmv_t = emit_csc_spmv_t_fn(module, dt, "__sqp_spmvt", internal=True)
    viol_fn = emit_sqp_viol_merit_fn(module, dt)
    kkt_fn = emit_sqp_kkt_metrics_fn(module, dt, has_bounds)
    l1_fn, bsh_fn = emit_sqp_l1_lin_fn(module, dt), emit_sqp_bounds_shift_fn(module, dt, has_bounds)

    fnty = ir.FunctionType(
        i32,
        [i64p, i8p.as_pointer(), tp, tp, tp,
         i64, i64, i64, i64, i64, i64,
         i64p, i64p, i64p, i64p, i64p,
         i64p, i64p, i64p, i64p, i64p, i64p, i64p, i8p, i64p, i64p, i64p,
         i8p, i64, i32, i32,
         f64, f64, f64, f64, f64, f64, i32, i32, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        sym_a, ex_a, x_p, lb_p, ub_p,
        n_v, p_nnz, p_buf_sz, a_nnz, kkt_nnz, kkt_lnnz,
        p_ap, p_ai, p_dpos, a_ap, a_ai,
        kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_li, kkt_perm, kkt_sgn,
        p_to_k, a_to_k, a_row,
        ws_a, ws_b, max_it, max_ls,
        gtol_d, ctol_d, xtol_d, eta_d, tau_d, rho_d,
        qp_mo, qp_mi, qp_ea, qp_er, stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    reg_min = llvm_const(dt, 1e-6 if f32 else 1e-9)
    gtol, ctol, xtol, m_eta, m_tau, m_rho = (
        b.fptrunc(v, ty) if f32 else v for v in (gtol_d, ctol_d, xtol_d, eta_d, tau_d, rho_d)
    )
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    bnd_st = ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    svals = {s: b.load(b.gep(sym_a, [ir.Constant(i64, i)])) for i, s in enumerate(all_sym_dims)}

    def _pack_sym(kir: KernelIR | None) -> Any:
        arr = b.alloca(i64, size=max(len(kir.sym_dims) if kir is not None else 0, 1))
        if kir is not None:
            for i_s, sym_s in enumerate(kir.sym_dims):
                b.store(svals[sym_s], b.gep(arr, [ir.Constant(i64, i_s)]))
        return arr

    gn_sym, val_sym, cj_sym = _pack_sym(gn_ir), _pack_sym(val_ir), _pack_sym(con_jac_ir)
    row_offs: list[Any] = []
    cur_r: Any = z0
    me_v: Any = z0
    for t_i, term in enumerate(con_plan.terms):
        row_offs.append(cur_r)
        cnt_t = (
            b.mul(svals[term.batch_dim], ir.Constant(i64, term.res_dim))
            if term.batch_dim is not None else ir.Constant(i64, term.res_dim)
        )
        cur_r = b.add(cur_r, cnt_t)
        if t_i + 1 == con_plan.n_eq_terms:
            me_v = cur_r
    m_v = cur_r
    mi_v, nt_v = b.sub(m_v, me_v), b.add(n_v, m_v)
    n_c, m_c, nt_c, p_c, pb_c, a_c, kl_c = (
        b.select(b.icmp_signed(">", v, z0), v, z1)
        for v in (n_v, m_v, nt_v, p_nnz, p_buf_sz, a_nnz, kkt_lnnz)
    )
    ws, cur = _sqp_sparse_ws_builder(n_c, m_c, nt_c, p_c, pb_c, a_c, kl_c, dt).emit_slices(b, ws_a)
    ows, ows_b = b.gep(ws_a, [cur]), b.sub(ws_b, cur)
    c_ineq_p, c_try_in_p = b.gep(ws["c_all"], [me_v]), b.gep(ws["c_try"], [me_v])
    y_cur_in_p = b.gep(ws["y_cur"], [me_v])

    f_sl, ft_sl = b.alloca(ty), b.alloca(ty)
    f_a, gn_a, cv_a, l1_a, l2_a = (b.alloca(ty) for _ in range(5))
    mu_a, muel_a, reg_a, del_a, alp_a = (b.alloca(ty) for _ in range(5))
    it_a, fev_a, elc_a = b.alloca(i64), b.alloca(i64), b.alloca(i64)
    rc_a, kst_a, is_el_a, damp_a = b.alloca(i32), b.alloca(i32), b.alloca(i32), b.alloca(i32)
    v4_buf, k2_buf, qp_st = b.alloca(ty, size=4), b.alloca(ty, size=2), b.alloca(f64, size=6)
    gn_in, gn_out = b.alloca(i8p, size=max(1 + n_base_ex + n_gn_sm, 1)), b.alloca(i8p, size=3)
    val_in = b.alloca(i8p, size=max(1 + n_base_ex, 1))
    val_out = b.alloca(i8p, size=max(1 + n_cterms, 1))
    cj_in = b.alloca(i8p, size=max(1 + n_base_ex + n_c_sm, 1))
    cj_out = b.alloca(i8p, size=max(1 + n_cterms, 1))
    for slot, val in (
        (f_a, zf), (gn_a, zf), (cv_a, zf), (mu_a, one_f), (muel_a, llvm_const(dt, 1e3)),
        (reg_a, reg_min), (it_a, z0), (fev_a, z0), (elc_a, z0),
        (rc_a, ir.Constant(i32, 3)), (kst_a, ok_st), (is_el_a, ir.Constant(i32, 0)),
    ):
        b.store(val, slot)

    b.store(b.bitcast(x_p, i8p), b.gep(gn_in, [z0]))
    b.store(b.bitcast(ws["x_try"], i8p), b.gep(val_in, [z0]))
    b.store(b.bitcast(x_p, i8p), b.gep(cj_in, [z0]))
    for p in range(n_base_ex):
        ep, idx_i = b.load(b.gep(ex_a, [ir.Constant(i64, p)])), ir.Constant(i64, 1 + p)
        b.store(ep, b.gep(gn_in, [idx_i]))
        b.store(ep, b.gep(val_in, [idx_i]))
        b.store(ep, b.gep(cj_in, [idx_i]))
    for p in range(n_gn_sm):
        ep = b.load(b.gep(ex_a, [ir.Constant(i64, n_base_ex + p)]))
        b.store(ep, b.gep(gn_in, [ir.Constant(i64, 1 + n_base_ex + p)]))
    for p in range(n_c_sm):
        ep = b.load(b.gep(ex_a, [ir.Constant(i64, n_base_ex + n_gn_sm + p)]))
        b.store(ep, b.gep(cj_in, [ir.Constant(i64, 1 + n_base_ex + p)]))
    for i_o, p_o in enumerate((f_sl, ws["g"], ws["p_ax"])):
        b.store(b.bitcast(p_o, i8p), b.gep(gn_out, [ir.Constant(i64, i_o)]))
    b.store(b.bitcast(ft_sl, i8p), b.gep(val_out, [z0]))
    b.store(b.bitcast(ws["a_ax"], i8p), b.gep(cj_out, [z0]))
    for t_i in range(n_cterms):
        r_i = ir.Constant(i64, 1 + t_i)
        b.store(b.bitcast(b.gep(ws["c_try"], [row_offs[t_i]]), i8p), b.gep(val_out, [r_i]))
        b.store(b.bitcast(b.gep(ws["c_all"], [row_offs[t_i]]), i8p), b.gep(cj_out, [r_i]))

    fin_bb, kerr_bb, ws_ok, nz_bb, conv_bb = (
        fn.append_basic_block(s) for s in ("fin", "kerr", "wsok", "nz", "conv")
    )
    b.cbranch(b.icmp_signed("<", ows_b, z0), fin_bb, ws_ok)
    b.position_at_end(kerr_bb)
    is_b = b.icmp_signed("==", b.load(kst_a), bnd_st)
    b.store(b.select(is_b, ir.Constant(i32, 4), ir.Constant(i32, 3)), rc_a)
    b.branch(fin_bb)

    def _eval_sp_all(tag: str) -> Any:
        st_g = b.call(gn_fn, [gn_sym, gn_in, gn_out, ows, ows_b])
        b.store(b.add(b.load(fev_a), z1), fev_a)
        b.store(st_g, kst_a)
        fv = b.load(f_sl)
        b.store(fv, f_a)
        ok_f = b.and_(b.icmp_signed("==", st_g, ok_st), emit_is_finite(b, module, fv, dt))
        ok_a = b.alloca(ir.IntType(1))
        b.store(emit_all_finite_vec(b, module, ws["g"], n_v, dt, ok_f, f"{tag}_gf"), ok_a)
        if cjac_fn is not None:
            cr_bb, cd_bb = fn.append_basic_block(f"{tag}_cr"), fn.append_basic_block(f"{tag}_cd")
            b.cbranch(b.and_(b.load(ok_a), b.icmp_signed(">", m_v, z0)), cr_bb, cd_bb)
            b.position_at_end(cr_bb)
            stc = b.call(cjac_fn, [cj_sym, cj_in, cj_out, ows, ows_b])
            b.store(stc, kst_a)
            b.store(b.icmp_signed("==", stc, ok_st), ok_a)
            b.branch(cd_bb)
            b.position_at_end(cd_bb)
        return b.load(ok_a)

    b.position_at_end(ws_ok)
    b.cbranch(b.icmp_signed("<=", n_v, z0), conv_bb, nz_bb)
    b.position_at_end(nz_bb)
    if has_bounds:
        emit_vec_clamp(b, module, x_p, lb_p, ub_p, n_v, dt, "init_cl")
    else:
        emit_vec_fill(b, ws["lx_p"], llvm_const(dt, float("-inf")), n_v, "ninf_lx")
        emit_vec_fill(b, ws["ux_p"], llvm_const(dt, float("inf")), n_v, "pinf_ux")
    ok0_bb = fn.append_basic_block("ok0")
    b.cbranch(_eval_sp_all("e0"), ok0_bb, kerr_bb)
    b.position_at_end(ok0_bb)
    emit_vec_fill(b, ws["y_cur"], zf, m_v, "zy_c")
    emit_vec_fill(b, ws["z_cur"], zf, n_v, "zz_c")

    oc, it_chk, ob, qp_try, el_bb, stp_chk, mer_bb = (
        fn.append_basic_block(s) for s in ("oc", "itck", "ob", "qpt", "el", "stpc", "mer")
    )
    ls_acc, ls_fl, ls_dmp, acc_ok, max_bb, inf_bb, lsf_ret = (
        fn.append_basic_block(s) for s in ("lsac", "lsfl", "lsdm", "acok", "maxd", "infd", "lsfr")
    )
    ctol_10 = b.fmul(llvm_const(dt, 10.0), b.call(max_fn, [ctol, gtol]))
    sig_d, rho0_d, dlt0_d = ir.Constant(f64, 1e-6), ir.Constant(f64, 1.0), ir.Constant(f64, 1e-4)
    qp_base_args = [
        n_v, m_v, p_nnz, a_nnz, kkt_nnz, kkt_lnnz,
        p_ap, p_ai, ws["p_reg"], ws["g"], a_ap, a_ai, ws["a_ax"],
        ws["l_qp"], ws["u_qp"], ws["lx_p"], ws["ux_p"],
        kkt_ap, kkt_ai, kkt_et, kkt_lnz, kkt_lp, kkt_li, kkt_perm, kkt_sgn, p_to_k, a_to_k, a_row,
        ws["p_step"], ws["y_qp"], ws["z_qp"], ws["act_in"], ws["act_bx"],
        ws["lx_out"], ws["dinv_out"], ws["lx_c"], ws["dinv_c"], ir.Constant(i32, 0), ows, ows_b,
    ]

    def _compute_lag_g(tag: str) -> None:
        b.call(spmv_t, [m_v, n_v, a_ap, a_ai, ws["a_ax"], ws["y_cur"], ws["aty_tmp"]])
        with emit_counted_loop(b, 0, n_v, 1, f"{tag}_lg") as jv:
            v = b.fadd(b.load(b.gep(ws["g"], [jv])), b.load(b.gep(ws["aty_tmp"], [jv])))
            b.store(v, b.gep(ws["lag_g"], [jv]))

    b.branch(oc)
    b.position_at_end(oc)
    b.call(viol_fn, [ws["c_all"], me_v, c_ineq_p, mi_v, v4_buf])
    cv_v, l1_v, l2_v = (b.load(b.gep(v4_buf, [ir.Constant(i64, i)])) for i in range(3))
    for sl, val in ((cv_a, cv_v), (l1_a, l1_v), (l2_a, l2_v)):
        b.store(val, sl)
    _compute_lag_g("oc")
    b.call(kkt_fn, [n_v, mi_v, x_p, ws["lag_g"], lb_p, ub_p, c_ineq_p, y_cur_in_p, k2_buf])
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
    b.store(ir.Constant(i32, 0), damp_a)
    b.call(bsh_fn, [
        n_v, me_v, mi_v, ws["c_all"], c_ineq_p, x_p, lb_p, ub_p,
        ws["l_qp"], ws["u_qp"], ws["lx_p"], ws["ux_p"],
    ])
    b.branch(qp_try)

    b.position_at_end(qp_try)
    b.store(ir.Constant(i32, 0), is_el_a)
    emit_vec_copy(b, ws["p_ax"], ws["p_reg"], p_nnz, "cp_pr")
    reg_v = b.load(reg_a)
    with emit_counted_loop(b, 0, n_v, 1, "add_rg") as jv:
        dp = b.gep(ws["p_reg"], [b.load(b.gep(p_dpos, [jv]))])
        b.store(b.fadd(b.load(dp), reg_v), dp)
    emit_vec_fill(b, ws["p_step"], zf, n_v, "zp_s")
    emit_vec_copy(b, ws["y_cur"], ws["y_qp"], m_v, "ws_y")
    emit_vec_copy(b, ws["z_cur"], ws["z_qp"], n_v, "ws_z")
    qprc = b.call(qp_fn, [
        *qp_base_args, ir.Constant(i32, 0), qp_mo, qp_mi, ir.Constant(i32, 10),
        qp_ea, qp_er, sig_d, rho0_d, dlt0_d, qp_st,
    ])
    qp_bad = emit_qp_is_bad(b, module, ws["p_step"], n_v, dt, qprc, qp_st, ctol_d, "sp")
    qp_fc = fn.append_basic_block("qpfc")
    b.cbranch(qp_bad, qp_fc, stp_chk)
    b.position_at_end(qp_fc)
    b.cbranch(b.icmp_signed(">", m_v, z0), el_bb, kerr_bb)

    b.position_at_end(el_bb)
    emit_sqp_sparse_elastic_body(
        b, module, fn, dt, has_bounds, n_v, me_v, mi_v, m_v, a_ap, a_ai, ws, c_ineq_p,
        qp_fn, qp_base_args, spmv, spmv_t, mu_a, muel_a, del_a, elc_a, is_el_a,
        qp_mi, qp_ea, qp_er, qp_st, stp_chk,
    )

    b.position_at_end(stp_chk)
    is_el = b.icmp_signed("!=", b.load(is_el_a), ir.Constant(i32, 0))
    emit_sqp_step_check(
        b, module, fn, dt, n_v, mi_v, m_v, x_p, lb_p, ub_p, c_ineq_p, ws["y_cur"], y_cur_in_p,
        ws["y_qp"], ws["p_step"], ws["lag_g"], cv_a, gn_a, muel_a, is_el, xtol, ctol, k2_buf,
        kkt_fn, lambda: _compute_lag_g("scv"), mer_bb, conv_bb, inf_bb, oc,
    )

    b.position_at_end(mer_bb)
    b.call(spmv, [m_v, n_v, a_ap, a_ai, ws["a_ax"], ws["p_step"], ws["ap_tmp"]])
    b.call(sym_spmv, [n_v, p_ap, p_ai, ws["p_reg"], zf, ws["p_step"], ws["px_tmp"]])
    pbp_v = emit_vec_dot(b, ws["p_step"], ws["px_tmp"], n_v, dt, "pbp")
    emit_sqp_merit_and_ls(
        b, module, fn, dt, has_bounds, n_v, me_v, mi_v, m_v, x_p, ws["x_try"], ws["p_step"],
        ws["g"], lb_p, ub_p, ws["c_all"], c_ineq_p, ws["c_try"], c_try_in_p, ws["ap_tmp"],
        ws["y_qp"], pbp_v, f_a, l1_a, l2_a, mu_a, muel_a, del_a, alp_a, fev_a, kst_a, ft_sl,
        v4_buf, is_el, max_ls, m_eta, m_tau, m_rho, viol_fn, l1_fn,
        lambda: b.call(val_fn, [val_sym, val_in, val_out, ows, ows_b]),
        ls_acc, ls_fl, kerr_bb,
    )

    b.position_at_end(ls_fl)
    can_dmp = b.and_(b.not_(is_el), b.icmp_signed("<", b.load(damp_a), ir.Constant(i32, 4)))
    b.cbranch(can_dmp, ls_dmp, lsf_ret)
    b.position_at_end(ls_dmp)
    r_up = b.call(min_fn, [
        llvm_const(dt, 1e6),
        b.call(max_fn, [llvm_const(dt, 1e-4), b.fmul(b.load(reg_a), llvm_const(dt, 100.0))]),
    ])
    b.store(r_up, reg_a)
    b.store(b.add(b.load(damp_a), ir.Constant(i32, 1)), damp_a)
    b.branch(qp_try)

    b.position_at_end(ls_acc)
    up_y, sk_y = fn.append_basic_block("upy"), fn.append_basic_block("sky")
    b.cbranch(is_el, sk_y, up_y)
    b.position_at_end(up_y)
    emit_vec_copy(b, ws["y_qp"], ws["y_cur"], m_v, "ac_y")
    emit_vec_copy(b, ws["z_qp"], ws["z_cur"], n_v, "ac_z")
    b.store(b.call(max_fn, [reg_min, b.fmul(b.load(reg_a), llvm_const(dt, 0.2))]), reg_a)
    b.branch(sk_y)
    b.position_at_end(sk_y)
    emit_vec_copy(b, ws["x_try"], x_p, n_v, "ac_x")
    b.cbranch(_eval_sp_all("en"), acc_ok, kerr_bb)
    b.position_at_end(acc_ok)
    b.branch(oc)

    for bb_t, c_t in ((conv_bb, 0), (max_bb, 1), (lsf_ret, 2), (inf_bb, 5)):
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


__all__ = ["sqp_sparse_workspace_bytes", "emit_sqp_sparse_module"]
