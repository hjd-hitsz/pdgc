from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.shapes import SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from ._solver_common import (
    align64_int,
    emit_align64,
    emit_is_finite,
    emit_vec_copy,
    emit_vec_dot,
    emit_vec_scale,
    emit_vec_waxpy,
    emit_ws_slice,
)
from ._solver_lm_pcg import (
    emit_csc_sym_pcg_fn,
    emit_csc_sym_spmv_fn,
    emit_lm_dense_module,
    lm_dense_workspace_bytes,
)
from ._sparse_ldl_emit import (
    emit_qdldl_factor_fn,
    emit_qdldl_solve_fn,
    emit_sparse_lin_dispatch,
)
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def lm_sparse_workspace_bytes(
    gn_ir: KernelIR,
    cost_ir: KernelIR,
    n: int,
    h_buf_size: int,
    lnnz: int,
    dtype: np.dtype,
    dim_values: dict[SymDim, int],
) -> int:
    esz = dtype.itemsize
    n_c, h_c, lnz_c = max(int(n), 1), max(int(h_buf_size), 1), max(int(lnnz), 1)
    cur = 0
    for cnt in (n_c, n_c, n_c, n_c, h_c, lnz_c, n_c, n_c, n_c, n_c, n_c, n_c):
        cur = align64_int(cur) + cnt * esz
    for cnt in (lnz_c, n_c, n_c):
        cur = align64_int(cur) + cnt * 8
    cur = align64_int(align64_int(cur) + n_c)
    _, ws_gn = WorkspacePlan(gn_ir.workspaces).resolve(dim_values)
    _, ws_c = WorkspacePlan(cost_ir.workspaces).resolve(dim_values)
    return align64_int(cur + max(ws_gn, ws_c))


def emit_lm_sparse_module(
    gn_ir: KernelIR,
    cost_ir: KernelIR,
    *,
    entry_name: str = "vectro_lm_sparse_solve",
) -> ir.Module:
    dtype = gn_ir.inputs[0].dtype
    ty, f64 = dtype_to_llvm(dtype), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    n_gn_ex, n_c_ex = len(gn_ir.inputs) - 1, len(cost_ir.inputs) - 1

    module = ir.Module(name=f"vectro_{entry_name}")
    gn_fn = emit_kernel_into_module(module, gn_ir, fn_name="__oracle_sparse_gn", internal=True)
    cost_fn = emit_kernel_into_module(module, cost_ir, fn_name="__oracle_sparse_c", internal=True)
    fac_fn = emit_qdldl_factor_fn(module, dtype, "__qdldl_factor", internal=True)
    sol_fn = emit_qdldl_solve_fn(module, dtype, "__qdldl_solve", internal=True)
    spmv_fn = emit_csc_sym_spmv_fn(module, dtype, "__csc_sym_spmv", internal=True)
    pcg_fn = emit_csc_sym_pcg_fn(module, dtype, spmv_fn, "__csc_sym_pcg", internal=True)
    lin_fn = emit_sparse_lin_dispatch(module, dtype, fac_fn, sol_fn, pcg_fn)

    fnty = ir.FunctionType(
        i32,
        [i64p, i8p.as_pointer(), tp, i64, i64, i64, i64p, i64p, i64p, i64p, i64p, i64p, i64p,
         i8p, i64, i32, i32, i32, i32, i32, f64, f64, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        sym_arg, extra_arg, x_ptr, n_val, h_sz, lnnz_val, perm_p, ap_p, ai_p, dpos_p,
        etree_p, lnz_p, lp_p, ws_arg, ws_bytes, solver_mode, lin_mode, max_iter, max_inner,
        cg_max_it, gtol_a, xtol_a, ftol_a, tau_a, cgtol_a, stats_p,
    ) = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    sym_vals = {
        s: b.load(b.gep(sym_arg, [ir.Constant(i64, i)])) for i, s in enumerate(gn_ir.sym_dims)
    }
    cost_sym = b.alloca(i64, size=max(len(cost_ir.sym_dims), 1))
    for i, s in enumerate(cost_ir.sym_dims):
        b.store(sym_vals[s], b.gep(cost_sym, [ir.Constant(i64, i)]))

    f_slot, ft_slot = b.alloca(ty), b.alloca(ty)
    f_a, gn_a, mu_a, nu_a = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    lam_a, dg_a, alp_a, step_n_a = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    it_a, fev_a, lcnt_a = b.alloca(i64), b.alloca(i64), b.alloca(i64)
    rc_a, kst_a, att_a, gatt_a = b.alloca(i32), b.alloca(i32), b.alloca(i32), b.alloca(i32)
    gn_in, gn_out = b.alloca(i8p, size=max(1 + n_gn_ex, 1)), b.alloca(i8p, size=3)
    c_in, c_out = b.alloca(i8p, size=max(1 + n_c_ex, 1)), b.alloca(i8p, size=1)

    n_c = b.select(b.icmp_signed(">", n_val, z0), n_val, z1)
    h_c = b.select(b.icmp_signed(">", h_sz, z0), h_sz, z1)
    lnz_c = b.select(b.icmp_signed(">", lnnz_val, z0), lnnz_val, z1)
    cur: Any = z0
    f_ptrs: list[Any] = []
    for cnt in (n_c, n_c, n_c, n_c, h_c, lnz_c, n_c, n_c, n_c, n_c, n_c, n_c):
        sp_p, cur = emit_ws_slice(b, ws_arg, cur, cnt, dtype)
        f_ptrs.append(sp_p)
    g_p, xt_p, dx_p, rhsp_p, hdat_p, lx_p, d_p, dinv_p, yw_p, pcg_p, zcg_p, apcg_p = f_ptrs
    i64_dt = np.dtype(np.int64)
    li_p, cur = emit_ws_slice(b, ws_arg, cur, lnz_c, i64_dt)
    iw_p, cur = emit_ws_slice(b, ws_arg, cur, n_c, i64_dt)
    lnx_p, cur = emit_ws_slice(b, ws_arg, cur, n_c, i64_dt)
    cur = emit_align64(b, cur)
    bw_p = b.gep(ws_arg, [cur])
    cur = emit_align64(b, b.add(cur, n_c))
    ows, ows_b = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)

    for i_o, p_o in enumerate((f_slot, g_p, hdat_p)):
        b.store(b.bitcast(p_o, i8p), b.gep(gn_out, [ir.Constant(i64, i_o)]))
    b.store(b.bitcast(x_ptr, i8p), b.gep(gn_in, [z0]))
    b.store(b.bitcast(xt_p, i8p), b.gep(c_in, [z0]))
    b.store(b.bitcast(ft_slot, i8p), b.gep(c_out, [z0]))
    for p in range(n_gn_ex):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(gn_in, [ir.Constant(i64, 1 + p)]))
        if p < n_c_ex:
            b.store(ep, b.gep(c_in, [ir.Constant(i64, 1 + p)]))

    f32 = dtype == np.dtype(np.float32)
    gtol, xtol, ftol, tau, cgtol = (
        b.fptrunc(v, ty) if f32 else v for v in (gtol_a, xtol_a, ftol_a, tau_a, cgtol_a)
    )
    z_f, one_f, half_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    bnd_st = ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    for slot, val in ((f_a, z_f), (gn_a, z_f), (mu_a, tau), (nu_a, llvm_const(dtype, 2.0))):
        b.store(val, slot)
    for slot in (it_a, fev_a, lcnt_a):
        b.store(z0, slot)
    b.store(ir.Constant(i32, 3), rc_a)
    fin_bb, kerr_bb, ws_ok, nz_bb, conv_bb = (
        fn.append_basic_block(s) for s in ("fin", "kerr", "wsok", "nz", "conv")
    )
    b.cbranch(b.icmp_signed("<", ows_b, z0), fin_bb, ws_ok)
    b.position_at_end(kerr_bb)
    is_b = b.icmp_signed("==", b.load(kst_a), bnd_st)
    b.store(b.select(is_b, ir.Constant(i32, 4), ir.Constant(i32, 3)), rc_a)
    b.branch(fin_bb)
    b.position_at_end(ws_ok)
    b.cbranch(b.icmp_signed("<=", n_val, z0), conv_bb, nz_bb)
    b.position_at_end(nz_bb)
    st0 = b.call(gn_fn, [sym_arg, gn_in, gn_out, ows, ows_b])
    b.store(z1, fev_a)
    b.store(st0, kst_a)
    f0 = b.load(f_slot)
    b.store(f0, f_a)
    ok0 = fn.append_basic_block("ok0")
    ok_init = b.and_(b.icmp_signed("==", st0, ok_st), emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok_init, ok0, kerr_bb)
    b.position_at_end(ok0)
    dc, db, dd = (fn.append_basic_block(s) for s in ("mdc", "mdb", "mdd"))
    b.branch(dc)
    b.position_at_end(dc)
    di, md = b.phi(i64), b.phi(ty)
    di.add_incoming(z0, ok0)
    md.add_incoming(z_f, ok0)
    b.cbranch(b.icmp_signed("<", di, n_val), db, dd)
    b.position_at_end(db)
    dv = b.load(b.gep(hdat_p, [b.load(b.gep(dpos_p, [di]))]))
    di.add_incoming(b.add(di, z1), db)
    md.add_incoming(b.call(max_fn, [md, dv]), db)
    b.branch(dc)
    b.position_at_end(dd)
    md_pos = b.select(b.fcmp_ordered(">", md, z_f), md, one_f)
    mu_lm = b.call(max_fn, [llvm_const(dtype, 1e-12), b.fmul(tau, md_pos)])
    mu_gn = b.call(max_fn, [tau, llvm_const(dtype, 1e-12)])
    b.store(b.select(b.icmp_signed("==", solver_mode, ir.Constant(i32, 0)), mu_lm, mu_gn), mu_a)
    oc, gc, gb, gd, chkm, ob, acc_cmn, acc_ok, maxed_bb, lsfl_bb = (
        fn.append_basic_block(s)
        for s in ("oc", "gc", "gb", "gd", "chkm", "ob", "accm", "acok", "maxd", "lsfl")
    )
    b.branch(oc)
    b.position_at_end(oc)
    b.branch(gc)
    b.position_at_end(gc)
    gi, gn_v = b.phi(i64), b.phi(ty)
    gi.add_incoming(z0, oc)
    gn_v.add_incoming(z_f, oc)
    b.cbranch(b.icmp_signed("<", gi, n_val), gb, gd)
    b.position_at_end(gb)
    ga = b.call(fabs_fn, [b.load(b.gep(g_p, [gi]))])
    gi.add_incoming(b.add(gi, z1), gb)
    gn_v.add_incoming(b.call(max_fn, [gn_v, ga]), gb)
    b.branch(gc)
    b.position_at_end(gd)
    b.store(gn_v, gn_a)
    b.cbranch(b.fcmp_ordered("<=", gn_v, gtol), conv_bb, chkm)
    b.position_at_end(chkm)
    b.cbranch(b.icmp_signed("<", b.load(it_a), b.sext(max_iter, i64)), ob, maxed_bb)
    b.position_at_end(ob)
    lm_bb, gn_bb = fn.append_basic_block("lm"), fn.append_basic_block("gn")
    b.cbranch(b.icmp_signed("==", solver_mode, ir.Constant(i32, 0)), lm_bb, gn_bb)
    lin_base = [
        n_val, perm_p, ap_p, ai_p, hdat_p, dpos_p, etree_p, lnz_p, lp_p, li_p, lx_p, d_p, dinv_p,
        yw_p, iw_p, lnx_p, bw_p, pcg_p, zcg_p, apcg_p, g_p, rhsp_p, dx_p,
    ]
    b.position_at_end(lm_bb)
    b.store(ir.Constant(i32, 0), att_a)
    ic, ib, sol_ok, stp_go, cst_ok, lm_acc, rej_bb = (
        fn.append_basic_block(s) for s in ("lic", "lib", "lok", "lgo", "lcok", "lacc", "lrej")
    )
    b.branch(ic)
    b.position_at_end(ic)
    av = b.load(att_a)
    b.cbranch(b.icmp_signed("<", av, max_inner), ib, lsfl_bb)
    b.position_at_end(ib)
    mu_v = b.load(mu_a)
    lst = b.call(lin_fn, [*lin_base, mu_v, lin_mode, cg_max_it, cgtol])
    b.store(b.add(b.load(lcnt_a), z1), lcnt_a)
    b.cbranch(b.icmp_signed("==", lst, ir.Constant(i32, 0)), sol_ok, rej_bb)
    b.position_at_end(sol_ok)
    dx_n = b.call(sqrt_fn, [emit_vec_dot(b, dx_p, dx_p, n_val, dtype, "lm_dxn")])
    x_n = b.call(sqrt_fn, [emit_vec_dot(b, x_ptr, x_ptr, n_val, dtype, "lm_xn")])
    b.cbranch(b.fcmp_ordered("<=", dx_n, b.fmul(xtol, b.fadd(x_n, xtol))), conv_bb, stp_go)
    b.position_at_end(stp_go)
    emit_vec_waxpy(b, xt_p, x_ptr, one_f, dx_p, n_val, "lm_xt")
    stc = b.call(cost_fn, [cost_sym, c_in, c_out, ows, ows_b])
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(stc, kst_a)
    b.cbranch(b.icmp_signed("==", stc, ok_st), cst_ok, kerr_bb)
    b.position_at_end(cst_ok)
    f_tr, f_cur = b.load(ft_slot), b.load(f_a)
    actual = b.fsub(f_cur, f_tr)
    emit_vec_waxpy(b, yw_p, g_p, b.fneg(mu_v), dx_p, n_val, "lm_mg")
    pred = b.fmul(llvm_const(dtype, -0.5), emit_vec_dot(b, dx_p, yw_p, n_val, dtype, "lm_pr"))
    fin_l = b.and_(emit_is_finite(b, module, f_tr, dtype), b.fcmp_ordered(">", pred, z_f))
    b.cbranch(b.and_(fin_l, b.fcmp_ordered(">", actual, z_f)), lm_acc, rej_bb)
    b.position_at_end(lm_acc)
    tg = b.fsub(b.fmul(llvm_const(dtype, 2.0), b.fdiv(actual, pred)), one_f)
    fac = b.call(max_fn, [llvm_const(dtype, 1.0 / 3.0), b.fsub(one_f, b.fmul(tg, b.fmul(tg, tg)))])
    b.store(b.call(max_fn, [llvm_const(dtype, 1e-12), b.fmul(mu_v, fac)]), mu_a)
    b.store(llvm_const(dtype, 2.0), nu_a)
    b.store(dx_n, step_n_a)
    b.branch(acc_cmn)
    b.position_at_end(rej_bb)
    nu_v = b.load(nu_a)
    nmu = b.call(min_fn, [b.fmul(mu_v, nu_v), llvm_const(dtype, 1e16)])
    b.store(nmu, mu_a)
    b.store(b.fmul(nu_v, llvm_const(dtype, 2.0)), nu_a)
    b.store(b.add(av, ir.Constant(i32, 1)), att_a)
    b.cbranch(b.fcmp_ordered(">=", nmu, llvm_const(dtype, 1e16)), lsfl_bb, ic)

    b.position_at_end(gn_bb)
    b.store(b.load(mu_a), lam_a)
    b.store(ir.Constant(i32, 0), gatt_a)
    gn_bbs = (
        "gsc", "gsb", "gfl", "gfb", "gok", "gdok", "gdfx", "glsc", "glsb", "glso", "glsh", "glsa",
    )
    gsc, gsb, gfl, gfb, gok, gdok, gdfx, glsc, glsb, glsok, glssh, glsac = (
        fn.append_basic_block(s) for s in gn_bbs
    )
    b.branch(gsc)
    b.position_at_end(gsc)
    ga_i = b.load(gatt_a)
    b.cbranch(b.icmp_signed("<", ga_i, ir.Constant(i32, 10)), gsb, gfb)
    b.position_at_end(gsb)
    glst = b.call(lin_fn, [*lin_base, b.load(lam_a), lin_mode, cg_max_it, cgtol])
    b.store(b.add(b.load(lcnt_a), z1), lcnt_a)
    b.cbranch(b.icmp_signed("==", glst, ir.Constant(i32, 0)), gok, gfl)
    b.position_at_end(gfl)
    lam_s = b.fmul(b.load(lam_a), llvm_const(dtype, 10.0))
    b.store(b.call(max_fn, [lam_s, llvm_const(dtype, 1e-6)]), lam_a)
    b.store(b.add(ga_i, ir.Constant(i32, 1)), gatt_a)
    b.branch(gsc)
    b.position_at_end(gfb)
    emit_vec_scale(b, dx_p, g_p, llvm_const(dtype, -1.0), n_val, "gn_sd")
    b.branch(gok)

    b.position_at_end(gok)
    dg_v = emit_vec_dot(b, g_p, dx_p, n_val, dtype, "gn_dg")
    b.store(dg_v, dg_a)
    b.store(one_f, alp_a)
    b.cbranch(b.fcmp_ordered("<", dg_v, z_f), gdok, gdfx)
    b.position_at_end(gdfx)
    emit_vec_scale(b, dx_p, g_p, llvm_const(dtype, -1.0), n_val, "gn_sd2")
    b.store(b.fneg(emit_vec_dot(b, g_p, g_p, n_val, dtype, "gn_gg")), dg_a)
    b.branch(gdok)

    b.position_at_end(gdok)
    f_cur_g, dg_c = b.load(f_a), b.load(dg_a)
    b.branch(glsc)
    b.position_at_end(glsc)
    glk = b.phi(i32)
    glk.add_incoming(ir.Constant(i32, 0), gdok)
    b.cbranch(b.icmp_signed("<", glk, max_inner), glsb, lsfl_bb)
    b.position_at_end(glsb)
    al = b.load(alp_a)
    emit_vec_waxpy(b, xt_p, x_ptr, al, dx_p, n_val, "gn_xt")
    stcg = b.call(cost_fn, [cost_sym, c_in, c_out, ows, ows_b])
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(stcg, kst_a)
    b.cbranch(b.icmp_signed("==", stcg, ok_st), glsok, kerr_bb)
    b.position_at_end(glsok)
    f_tg = b.load(ft_slot)
    arm_r = b.fadd(f_cur_g, b.fmul(llvm_const(dtype, 1e-4), b.fmul(al, dg_c)))
    arm_ok = b.and_(emit_is_finite(b, module, f_tg, dtype), b.fcmp_ordered("<=", f_tg, arm_r))
    b.cbranch(arm_ok, glsac, glssh)
    b.position_at_end(glssh)
    b.store(b.fmul(al, half_f), alp_a)
    glk.add_incoming(b.add(glk, ir.Constant(i32, 1)), glssh)
    b.branch(glsc)
    b.position_at_end(glsac)
    gdx_n = b.fmul(al, b.call(sqrt_fn, [emit_vec_dot(b, dx_p, dx_p, n_val, dtype, "gn_dxn")]))
    b.store(gdx_n, step_n_a)
    b.branch(acc_cmn)

    b.position_at_end(acc_cmn)
    f_prev = b.load(f_a)
    emit_vec_copy(b, xt_p, x_ptr, n_val, "cpx_a")
    stn = b.call(gn_fn, [sym_arg, gn_in, gn_out, ows, ows_b])
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(stn, kst_a)
    b.cbranch(b.icmp_signed("==", stn, ok_st), acc_ok, kerr_bb)
    b.position_at_end(acc_ok)
    f_new = b.load(f_slot)
    b.store(f_new, f_a)
    b.store(b.add(b.load(it_a), z1), it_a)
    df_c = b.call(fabs_fn, [b.fsub(f_prev, f_new)])
    ft_r = b.fmul(ftol, b.fadd(one_f, b.call(fabs_fn, [f_new])))
    sn_v = b.load(step_n_a)
    s_small = b.fcmp_ordered("<=", sn_v, llvm_const(dtype, 1e-6))
    b.cbranch(b.and_(b.fcmp_ordered("<=", df_c, ft_r), s_small), conv_bb, oc)

    for bb_t, code_t in ((conv_bb, 0), (maxed_bb, 1), (lsfl_bb, 2)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, code_t), rc_a)
        b.branch(fin_bb)

    b.position_at_end(fin_bb)
    for i_s, v_s in enumerate((b.load(f_a), b.load(gn_a))):
        b.store(
            b.fpext(v_s, f64) if dtype == np.dtype(np.float32) else v_s,
            b.gep(stats_p, [ir.Constant(i64, i_s)]),
        )
    for i_s, v_s in ((2, it_a), (3, fev_a), (4, lcnt_a)):
        b.store(b.sitofp(b.load(v_s), f64), b.gep(stats_p, [ir.Constant(i64, i_s)]))
    mu_o = b.load(mu_a)
    b.store(
        b.fpext(mu_o, f64) if dtype == np.dtype(np.float32) else mu_o,
        b.gep(stats_p, [ir.Constant(i64, 5)]),
    )
    b.ret(b.load(rc_a))
    return module


__all__ = [
    "lm_sparse_workspace_bytes", "emit_lm_sparse_module",
    "lm_dense_workspace_bytes", "emit_lm_dense_module",
]
