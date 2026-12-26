from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.shapes import SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from ._block_ldl_emit import (
    block_sqd_ldl_workspace_bytes,
    emit_block_sqd_ldl_factor_fn,
    emit_block_sqd_ldl_solve_fn,
)
from ._ir_kit import emit_counted_loop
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
from ._solver_lm_pcg import emit_csc_sym_pcg_diag_fn, emit_csc_sym_spmv_diag_fn
from ._sparse_ldl_emit import (
    emit_permute_vec,
    emit_qdldl_diag_factor_fn,
    emit_qdldl_solve_fn,
    emit_unpermute_vec,
)
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def lm_block_sparse_workspace_bytes(
    gn_ir: KernelIR,
    cost_ir: KernelIR,
    n_state: int,
    n_tan: int,
    h_buf_size: int,
    block_size: int,
    v_blk: int,
    bnnz: int,
    blnnz: int,
    slnnz: int,
    dtype: np.dtype,
    dim_values: dict[SymDim, int],
    *,
    retract_ir: KernelIR | None = None,
) -> int:
    esz = dtype.itemsize
    ns_c = max(int(n_state), 1)
    nt_c = max(int(n_tan), 1)
    h_c = max(int(h_buf_size), 1)
    cur = 0
    for cnt in (ns_c, nt_c, nt_c, nt_c, nt_c, nt_c, nt_c, h_c, nt_c, nt_c, nt_c, nt_c):
        cur = align64_int(cur) + cnt * esz
    if block_size >= 2:
        vb_c = max(int(v_blk), 1)
        bnnz_c = max(int(bnnz), 1)
        cur = align64_int(cur) + bnnz_c * block_size * block_size * esz
        cur = align64_int(cur) + vb_c
        cur = align64_int(cur) + block_sqd_ldl_workspace_bytes(v_blk, block_size, blnnz, dtype)
    else:
        lnz_c = max(int(slnnz), 1)
        for cnt in (lnz_c, nt_c, nt_c):
            cur = align64_int(cur) + cnt * esz
        for cnt in (lnz_c, nt_c, nt_c):
            cur = align64_int(cur) + cnt * 8
        cur = align64_int(align64_int(cur) + nt_c)
    _, ws_gn = WorkspacePlan(gn_ir.workspaces).resolve(dim_values)
    _, ws_c = WorkspacePlan(cost_ir.workspaces).resolve(dim_values)
    ws_r = (
        WorkspacePlan(retract_ir.workspaces).resolve(dim_values)[1]
        if retract_ir is not None
        else 0
    )
    return align64_int(cur + max(ws_gn, ws_c, ws_r))


def _emit_pack_csc_to_block(
    b: Any,
    v_blk: Any,
    bap_p: Any,
    hdat_p: Any,
    bax_p: Any,
    d: int,
) -> None:
    i64 = ir.IntType(64)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_d, c_dd = ir.Constant(i64, d), ir.Constant(i64, d * d)
    pos_a = b.alloca(i64)
    b.store(z0, pos_a)
    with emit_counted_loop(b, 0, v_blk, 1, "pk_bc") as bc:
        bs = b.load(b.gep(bap_p, [bc]))
        be = b.load(b.gep(bap_p, [b.add(bc, z1)]))
        diag_bp = b.sub(be, z1)
        with emit_counted_loop(b, 0, d, 1, "pk_c") as cv:
            with emit_counted_loop(b, bs, diag_bp, 1, "pk_bp") as bp:
                blk_base = b.add(b.mul(bp, c_dd), cv)
                with emit_counted_loop(b, 0, d, 1, "pk_r") as rv:
                    p_cur = b.load(pos_a)
                    val = b.load(b.gep(hdat_p, [p_cur]))
                    b.store(val, b.gep(bax_p, [b.add(blk_base, b.mul(rv, c_d))]))
                    b.store(b.add(p_cur, z1), pos_a)
            dblk_base = b.add(b.mul(diag_bp, c_dd), cv)
            cp1 = b.add(cv, z1)
            with emit_counted_loop(b, 0, cp1, 1, "pk_dr") as rv:
                p_cur = b.load(pos_a)
                val = b.load(b.gep(hdat_p, [p_cur]))
                b.store(val, b.gep(bax_p, [b.add(dblk_base, b.mul(rv, c_d))]))
                b.store(b.add(p_cur, z1), pos_a)


def emit_lm_block_sparse_module(
    gn_ir: KernelIR,
    cost_ir: KernelIR,
    block_size: int,
    *,
    n_leaves: int = 1,
    retract_ir: KernelIR | None = None,
    entry_name: str = "pdgc_lm_block_sparse_solve",
) -> ir.Module:
    dtype = gn_ir.inputs[0].dtype
    d = int(block_size)
    use_blk = d >= 2
    ty, f64 = dtype_to_llvm(dtype), ir.DoubleType()
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    n_gn_ex = len(gn_ir.inputs) - n_leaves
    n_c_ex = len(cost_ir.inputs) - n_leaves

    module = ir.Module(name=f"pdgc_{entry_name}")
    gn_fn = emit_kernel_into_module(module, gn_ir, fn_name="__oracle_bsp_gn", internal=True)
    cost_fn = emit_kernel_into_module(module, cost_ir, fn_name="__oracle_bsp_c", internal=True)
    ret_fn = (
        emit_kernel_into_module(module, retract_ir, fn_name="__oracle_bsp_ret", internal=True)
        if retract_ir is not None
        else None
    )
    spmv_fn = emit_csc_sym_spmv_diag_fn(module, dtype, "__bsp_spmv", internal=True)
    pcg_fn = emit_csc_sym_pcg_diag_fn(module, dtype, spmv_fn, "__bsp_pcg", internal=True)
    if use_blk:
        bfac_fn = emit_block_sqd_ldl_factor_fn(
            module, d, dtype, fn_name="__bsp_bfac", internal=True
        )
        bsol_fn = emit_block_sqd_ldl_solve_fn(
            module, d, dtype, fn_name="__bsp_bsol", internal=True
        )
        sfac_fn = ssol_fn = None
    else:
        bfac_fn = bsol_fn = None
        sfac_fn = emit_qdldl_diag_factor_fn(module, dtype, "__bsp_sfac", internal=True)
        ssol_fn = emit_qdldl_solve_fn(module, dtype, "__bsp_ssol", internal=True)

    fnty = ir.FunctionType(
        i32,
        [
            i64p, i8p.as_pointer(), tp, i64, i64, i64p, i64p, i64,
            i64, i64, i64, i64, i64p, i64p, i64p, i64p, i64p, i64p, i64p, i64p, i64p, i64p, i64p,
            i8p, i64, i32, i32, i32, i32, i32, i32, f64, f64, f64, f64, f64, f64.as_pointer(),
        ],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        sym_arg, extra_arg, x_ptr, n_state, n_tan, st_offs_p, tn_offs_p, h_sz,
        v_blk, bnnz_val, blnnz_val, slnnz_val, perm_p, ap_p, ai_p, dpos_p,
        bap_p, bai_p, betree_p, blp_p, setree_p, slnz_p, slp_p,
        ws_arg, ws_bytes, solver_mode, damping_mode, lin_mode, max_iter, max_inner,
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
    ret_sym = None
    if retract_ir is not None:
        ret_sym = b.alloca(i64, size=max(len(retract_ir.sym_dims), 1))
        for i, s in enumerate(retract_ir.sym_dims):
            b.store(sym_vals[s], b.gep(ret_sym, [ir.Constant(i64, i)]))

    f_slot, ft_slot = b.alloca(ty), b.alloca(ty)
    f_a, gn_a, mu_a, nu_a = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    lam_a, dg_a, alp_a, step_n_a = b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty)
    it_a, fev_a, lcnt_a = b.alloca(i64), b.alloca(i64), b.alloca(i64)
    rc_a, kst_a, att_a, gatt_a = b.alloca(i32), b.alloca(i32), b.alloca(i32), b.alloca(i32)
    ft_hit_a = b.alloca(ir.IntType(1))

    gn_in = b.alloca(i8p, size=max(n_leaves + n_gn_ex, 1))
    gn_out = b.alloca(i8p, size=2 + n_leaves)
    c_in = b.alloca(i8p, size=max(n_leaves + n_c_ex, 1))
    c_out = b.alloca(i8p, size=1)
    ret_in = b.alloca(i8p, size=max(2 * n_leaves, 1)) if ret_fn is not None else None
    ret_out = b.alloca(i8p, size=max(n_leaves, 1)) if ret_fn is not None else None

    ns_c = b.select(b.icmp_signed(">", n_state, z0), n_state, z1)
    nt_c = b.select(b.icmp_signed(">", n_tan, z0), n_tan, z1)
    h_c = b.select(b.icmp_signed(">", h_sz, z0), h_sz, z1)
    cur: Any = z0
    xt_p, cur = emit_ws_slice(b, ws_arg, cur, ns_c, dtype)
    g_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    dx_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    rhsp_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    dscale_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    dsc_orig_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    shift_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    hdat_p, cur = emit_ws_slice(b, ws_arg, cur, h_c, dtype)
    yw_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    pcg_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    zcg_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
    apcg_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)

    bax_p = bsign_p = bws_p = bws_b = None
    lx_p = d_p = dinv_p = li_p = iw_p = lnx_p = bw_p = None
    i64_dt = np.dtype(np.int64)
    if use_blk:
        vb_c = b.select(b.icmp_signed(">", v_blk, z0), v_blk, z1)
        bnnz_c = b.select(b.icmp_signed(">", bnnz_val, z0), bnnz_val, z1)
        bl_c = b.select(b.icmp_signed(">", blnnz_val, z0), blnnz_val, z1)
        bax_p, cur = emit_ws_slice(b, ws_arg, cur, b.mul(bnnz_c, ir.Constant(i64, d * d)), dtype)
        cur = emit_align64(b, cur)
        bsign_p = b.gep(ws_arg, [cur])
        cur = emit_align64(b, b.add(cur, vb_c))
        bws_p = b.gep(ws_arg, [cur])
        esz_c = ir.Constant(i64, dtype.itemsize)
        dd_c, d_c = ir.Constant(i64, d * d), ir.Constant(i64, d)
        b_cur: Any = z0
        b_cur = b.add(emit_align64(b, b_cur), b.mul(bl_c, ir.Constant(i64, 8)))
        b_cur = b.add(emit_align64(b, b_cur), b.mul(b.mul(bl_c, dd_c), esz_c))
        b_cur = b.add(emit_align64(b, b_cur), b.mul(b.mul(vb_c, dd_c), esz_c))
        b_cur = b.add(emit_align64(b, b_cur), b.mul(b.mul(vb_c, d_c), esz_c))
        b_cur = b.add(emit_align64(b, b_cur), b.mul(b.mul(vb_c, dd_c), esz_c))
        b_cur = b.add(emit_align64(b, b_cur), b.mul(dd_c, esz_c))
        b_cur = b.add(emit_align64(b, b_cur), b.mul(vb_c, ir.Constant(i64, 8)))
        b_cur = b.add(emit_align64(b, b_cur), b.mul(vb_c, ir.Constant(i64, 8)))
        b_cur = b.add(emit_align64(b, b_cur), vb_c)
        b_cur = b.add(emit_align64(b, b_cur), b.mul(b.mul(vb_c, d_c), esz_c))
        bws_b = emit_align64(b, b_cur)
        cur = emit_align64(b, b.add(cur, bws_b))
    else:
        lnz_c = b.select(b.icmp_signed(">", slnnz_val, z0), slnnz_val, z1)
        lx_p, cur = emit_ws_slice(b, ws_arg, cur, lnz_c, dtype)
        d_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
        dinv_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, dtype)
        li_p, cur = emit_ws_slice(b, ws_arg, cur, lnz_c, i64_dt)
        iw_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, i64_dt)
        lnx_p, cur = emit_ws_slice(b, ws_arg, cur, nt_c, i64_dt)
        cur = emit_align64(b, cur)
        bw_p = b.gep(ws_arg, [cur])
        cur = emit_align64(b, b.add(cur, nt_c))

    ows, ows_b = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)

    b.store(b.bitcast(f_slot, i8p), b.gep(gn_out, [z0]))
    b.store(b.bitcast(ft_slot, i8p), b.gep(c_out, [z0]))
    for lf in range(n_leaves):
        s_off = b.load(b.gep(st_offs_p, [ir.Constant(i64, lf)]))
        t_off = b.load(b.gep(tn_offs_p, [ir.Constant(i64, lf)]))
        xp_l = b.gep(x_ptr, [s_off])
        xt_l = b.gep(xt_p, [s_off])
        gp_l = b.gep(g_p, [t_off])
        b.store(b.bitcast(xp_l, i8p), b.gep(gn_in, [ir.Constant(i64, lf)]))
        b.store(b.bitcast(xt_l, i8p), b.gep(c_in, [ir.Constant(i64, lf)]))
        b.store(b.bitcast(gp_l, i8p), b.gep(gn_out, [ir.Constant(i64, 1 + lf)]))
        if ret_in is not None and ret_out is not None:
            dx_l = b.gep(dx_p, [t_off])
            b.store(b.bitcast(xp_l, i8p), b.gep(ret_in, [ir.Constant(i64, lf)]))
            b.store(b.bitcast(dx_l, i8p), b.gep(ret_in, [ir.Constant(i64, n_leaves + lf)]))
            b.store(b.bitcast(xt_l, i8p), b.gep(ret_out, [ir.Constant(i64, lf)]))
    b.store(b.bitcast(hdat_p, i8p), b.gep(gn_out, [ir.Constant(i64, 1 + n_leaves)]))
    for p in range(n_gn_ex):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(gn_in, [ir.Constant(i64, n_leaves + p)]))
        if p < n_c_ex:
            b.store(ep, b.gep(c_in, [ir.Constant(i64, n_leaves + p)]))

    f32 = dtype == np.dtype(np.float32)
    gtol, xtol, ftol, tau, cgtol = (
        b.fptrunc(v, ty) if f32 else v for v in (gtol_a, xtol_a, ftol_a, tau_a, cgtol_a)
    )
    z_f, one_f, half_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0), llvm_const(dtype, 0.5)
    dmin_f, dmax_f = llvm_const(dtype, 1e-6), llvm_const(dtype, 1e32)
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
    b.store(ir.Constant(ir.IntType(1), 0), ft_hit_a)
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
    b.cbranch(b.icmp_signed("<=", n_tan, z0), conv_bb, nz_bb)

    b.position_at_end(nz_bb)
    if use_blk and bsign_p is not None:
        with emit_counted_loop(b, 0, v_blk, 1, "init_bsgn") as si:
            b.store(ir.Constant(i8, 1), b.gep(bsign_p, [si]))

    st0 = b.call(gn_fn, [sym_arg, gn_in, gn_out, ows, ows_b])
    b.store(z1, fev_a)
    b.store(st0, kst_a)
    f0 = b.load(f_slot)
    b.store(f0, f_a)
    ok0 = fn.append_basic_block("ok0")
    ok_init = b.and_(b.icmp_signed("==", st0, ok_st), emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok_init, ok0, kerr_bb)

    b.position_at_end(ok0)
    md_a = b.alloca(ty)
    b.store(z_f, md_a)
    with emit_counted_loop(b, 0, n_tan, 1, "init_md") as di:
        dv = b.load(b.gep(hdat_p, [b.load(b.gep(dpos_p, [di]))]))
        b.store(b.call(max_fn, [b.load(md_a), dv]), md_a)
    md_v = b.load(md_a)
    md_pos = b.select(b.fcmp_ordered(">", md_v, z_f), md_v, one_f)
    is_diag_d = b.icmp_signed("==", damping_mode, ir.Constant(i32, 1))
    mu_lm_id = b.call(max_fn, [llvm_const(dtype, 1e-12), b.fmul(tau, md_pos)])
    mu_lm_dg = b.call(max_fn, [llvm_const(dtype, 1e-12), tau])
    mu_lm = b.select(is_diag_d, mu_lm_dg, mu_lm_id)
    mu_gn = b.call(max_fn, [tau, llvm_const(dtype, 1e-12)])
    b.store(b.select(b.icmp_signed("==", solver_mode, ir.Constant(i32, 0)), mu_lm, mu_gn), mu_a)

    oc, chkm, ob, acc_cmn, acc_ok, maxed_bb, lsfl_bb = (
        fn.append_basic_block(s) for s in ("oc", "chkm", "ob", "accm", "acok", "maxd", "lsfl")
    )
    b.branch(oc)
    b.position_at_end(oc)
    gn_tmp = b.alloca(ty)
    b.store(z_f, gn_tmp)
    with emit_counted_loop(b, 0, n_tan, 1, "gn_lp") as gi:
        ga = b.call(fabs_fn, [b.load(b.gep(g_p, [gi]))])
        b.store(b.call(max_fn, [b.load(gn_tmp), ga]), gn_tmp)
    gn_v = b.load(gn_tmp)
    b.store(gn_v, gn_a)
    stop_ok = b.or_(b.fcmp_ordered("<=", gn_v, gtol), b.load(ft_hit_a))
    b.cbranch(stop_ok, conv_bb, chkm)

    b.position_at_end(chkm)
    b.cbranch(b.icmp_signed("<", b.load(it_a), b.sext(max_iter, i64)), ob, maxed_bb)

    b.position_at_end(ob)
    with emit_counted_loop(b, 0, n_tan, 1, "dsc_lp") as di:
        h_kk = b.load(b.gep(hdat_p, [b.load(b.gep(dpos_p, [di]))]))
        clamped = b.call(min_fn, [b.call(max_fn, [h_kk, dmin_f]), dmax_f])
        ds_v = b.select(is_diag_d, clamped, one_f)
        b.store(ds_v, b.gep(dscale_p, [di]))
        orig_i = b.load(b.gep(perm_p, [di]))
        b.store(ds_v, b.gep(dsc_orig_p, [orig_i]))
    if use_blk and bax_p is not None:
        pk_bb, pk_done = fn.append_basic_block("pk_do"), fn.append_basic_block("pk_dn")
        b.cbranch(b.icmp_signed("==", lin_mode, ir.Constant(i32, 0)), pk_bb, pk_done)
        b.position_at_end(pk_bb)
        _emit_pack_csc_to_block(b, v_blk, bap_p, hdat_p, bax_p, d)
        b.branch(pk_done)
        b.position_at_end(pk_done)

    def _emit_solve_step(mu_val: Any, tag: str) -> Any:
        with emit_counted_loop(b, 0, n_tan, 1, f"{tag}_sh") as ki:
            b.store(
                b.fmul(mu_val, b.load(b.gep(dscale_p, [ki]))),
                b.gep(shift_p, [ki]),
            )
        emit_permute_vec(b, perm_p, g_p, rhsp_p, n_tan, f"{tag}_pg", negate=True)
        res_a = b.alloca(i32)
        dir_bb, sol_bb, pcg_bb, unp_bb, end_bb = (
            fn.append_basic_block(f"{tag}_{s}") for s in ("dir", "sol", "pcg", "unp", "end")
        )
        b.cbranch(b.icmp_signed("==", lin_mode, ir.Constant(i32, 0)), dir_bb, pcg_bb)
        b.position_at_end(dir_bb)
        if use_blk and bfac_fn is not None and bsol_fn is not None:
            rc_f = b.call(
                bfac_fn,
                [
                    v_blk, blnnz_val, bap_p, bai_p, bax_p, shift_p, bsign_p, betree_p, blp_p,
                    z_f, z_f, bws_p, bws_b,
                ],
            )
            b.store(rc_f, res_a)
            b.cbranch(b.icmp_signed("==", rc_f, ir.Constant(i32, 0)), sol_bb, end_bb)
            b.position_at_end(sol_bb)
            b.call(bsol_fn, [v_blk, blnnz_val, blp_p, rhsp_p, bws_p])
            b.branch(unp_bb)
        else:
            assert sfac_fn is not None and ssol_fn is not None
            rc_f = b.call(
                sfac_fn,
                [
                    n_tan, ap_p, ai_p, hdat_p, shift_p,
                    setree_p, slnz_p, slp_p, li_p, lx_p, d_p, dinv_p, yw_p, iw_p, lnx_p, bw_p,
                ],
            )
            b.store(rc_f, res_a)
            b.cbranch(b.icmp_signed("==", rc_f, ir.Constant(i32, 0)), sol_bb, end_bb)
            b.position_at_end(sol_bb)
            b.call(ssol_fn, [n_tan, slp_p, li_p, lx_p, dinv_p, rhsp_p])
            b.branch(unp_bb)
        b.position_at_end(pcg_bb)
        b.call(
            pcg_fn,
            [
                n_tan, ap_p, ai_p, hdat_p, dpos_p, shift_p, rhsp_p,
                yw_p, pcg_p, zcg_p, apcg_p, cg_max_it, cgtol,
            ],
        )
        b.store(ir.Constant(i32, 0), res_a)
        b.branch(unp_bb)
        b.position_at_end(unp_bb)
        emit_unpermute_vec(b, perm_p, rhsp_p, dx_p, n_tan, f"{tag}_udx")
        b.branch(end_bb)
        b.position_at_end(end_bb)
        return b.load(res_a)

    lm_bb, gn_bb = fn.append_basic_block("lm"), fn.append_basic_block("gn")
    b.cbranch(b.icmp_signed("==", solver_mode, ir.Constant(i32, 0)), lm_bb, gn_bb)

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
    lst = _emit_solve_step(mu_v, "lm")
    b.store(b.add(b.load(lcnt_a), z1), lcnt_a)
    b.cbranch(b.icmp_signed("==", lst, ir.Constant(i32, 0)), sol_ok, rej_bb)
    b.position_at_end(sol_ok)
    dx_n = b.call(sqrt_fn, [emit_vec_dot(b, dx_p, dx_p, n_tan, dtype, "lm_dxn")])
    x_n = b.call(sqrt_fn, [emit_vec_dot(b, x_ptr, x_ptr, n_state, dtype, "lm_xn")])
    b.cbranch(b.fcmp_ordered("<=", dx_n, b.fmul(xtol, b.fadd(x_n, xtol))), conv_bb, stp_go)
    b.position_at_end(stp_go)
    if ret_fn is not None and ret_sym is not None and ret_in is not None and ret_out is not None:
        st_r = b.call(ret_fn, [ret_sym, ret_in, ret_out, ows, ows_b])
        b.store(st_r, kst_a)
        ret_ok = fn.append_basic_block("lm_rok")
        b.cbranch(b.icmp_signed("==", st_r, ok_st), ret_ok, kerr_bb)
        b.position_at_end(ret_ok)
    else:
        emit_vec_waxpy(b, xt_p, x_ptr, one_f, dx_p, n_state, "lm_xt")
    stc = b.call(cost_fn, [cost_sym, c_in, c_out, ows, ows_b])
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(stc, kst_a)
    b.cbranch(b.icmp_signed("==", stc, ok_st), cst_ok, kerr_bb)
    b.position_at_end(cst_ok)
    f_tr, f_cur = b.load(ft_slot), b.load(f_a)
    actual = b.fsub(f_cur, f_tr)
    with emit_counted_loop(b, 0, n_tan, 1, "lm_pr_w") as pi:
        gv = b.load(b.gep(g_p, [pi]))
        dv = b.load(b.gep(dx_p, [pi]))
        dsv = b.load(b.gep(dsc_orig_p, [pi]))
        b.store(b.fsub(gv, b.fmul(mu_v, b.fmul(dsv, dv))), b.gep(yw_p, [pi]))
    pred = b.fmul(llvm_const(dtype, -0.5), emit_vec_dot(b, dx_p, yw_p, n_tan, dtype, "lm_pr"))
    fin_l = b.and_(emit_is_finite(b, module, f_tr, dtype), b.fcmp_ordered(">", pred, z_f))
    b.cbranch(b.and_(fin_l, b.fcmp_ordered(">", actual, z_f)), lm_acc, rej_bb)
    b.position_at_end(lm_acc)
    tg = b.fsub(b.fmul(llvm_const(dtype, 2.0), b.fdiv(actual, pred)), one_f)
    fac_floor = b.select(is_diag_d, llvm_const(dtype, 0.1), llvm_const(dtype, 1.0 / 3.0))
    fac = b.call(max_fn, [fac_floor, b.fsub(one_f, b.fmul(tg, b.fmul(tg, tg)))])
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
    gsc, gsb, gfl, gfb, gok, gdok, gdfx, glsc, glsb, glsok, glssh, glsac = (
        fn.append_basic_block(s)
        for s in (
            "gsc", "gsb", "gfl", "gfb", "gok", "gdok",
            "gdfx", "glsc", "glsb", "glso", "glsh", "glsa",
        )
    )
    b.branch(gsc)
    b.position_at_end(gsc)
    ga_i = b.load(gatt_a)
    b.cbranch(b.icmp_signed("<", ga_i, ir.Constant(i32, 10)), gsb, gfb)
    b.position_at_end(gsb)
    glst = _emit_solve_step(b.load(lam_a), "gn")
    b.store(b.add(b.load(lcnt_a), z1), lcnt_a)
    b.cbranch(b.icmp_signed("==", glst, ir.Constant(i32, 0)), gok, gfl)
    b.position_at_end(gfl)
    lam_s = b.fmul(b.load(lam_a), llvm_const(dtype, 10.0))
    b.store(b.call(max_fn, [lam_s, llvm_const(dtype, 1e-6)]), lam_a)
    b.store(b.add(ga_i, ir.Constant(i32, 1)), gatt_a)
    b.branch(gsc)
    b.position_at_end(gfb)
    emit_vec_scale(b, dx_p, g_p, llvm_const(dtype, -1.0), n_tan, "gn_sd")
    b.branch(gok)
    b.position_at_end(gok)
    dg_v = emit_vec_dot(b, g_p, dx_p, n_tan, dtype, "gn_dg")
    b.store(dg_v, dg_a)
    b.store(one_f, alp_a)
    b.cbranch(b.fcmp_ordered("<", dg_v, z_f), gdok, gdfx)
    b.position_at_end(gdfx)
    emit_vec_scale(b, dx_p, g_p, llvm_const(dtype, -1.0), n_tan, "gn_sd2")
    b.store(b.fneg(emit_vec_dot(b, g_p, g_p, n_tan, dtype, "gn_gg")), dg_a)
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
    if ret_fn is not None and ret_sym is not None and ret_in is not None and ret_out is not None:
        emit_vec_scale(b, yw_p, dx_p, al, n_tan, "gn_sdx")
        for lf in range(n_leaves):
            t_off = b.load(b.gep(tn_offs_p, [ir.Constant(i64, lf)]))
            slot_p = b.gep(ret_in, [ir.Constant(i64, n_leaves + lf)])
            b.store(b.bitcast(b.gep(yw_p, [t_off]), i8p), slot_p)
        st_rg = b.call(ret_fn, [ret_sym, ret_in, ret_out, ows, ows_b])
        for lf in range(n_leaves):
            t_off = b.load(b.gep(tn_offs_p, [ir.Constant(i64, lf)]))
            slot_p = b.gep(ret_in, [ir.Constant(i64, n_leaves + lf)])
            b.store(b.bitcast(b.gep(dx_p, [t_off]), i8p), slot_p)
        b.store(st_rg, kst_a)
        gn_rok = fn.append_basic_block("gn_rok")
        b.cbranch(b.icmp_signed("==", st_rg, ok_st), gn_rok, kerr_bb)
        b.position_at_end(gn_rok)
    else:
        emit_vec_waxpy(b, xt_p, x_ptr, al, dx_p, n_state, "gn_xt")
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
    gdx_n = b.fmul(al, b.call(sqrt_fn, [emit_vec_dot(b, dx_p, dx_p, n_tan, dtype, "gn_dxn")]))
    b.store(gdx_n, step_n_a)
    b.branch(acc_cmn)

    b.position_at_end(acc_cmn)
    f_prev = b.load(f_a)
    emit_vec_copy(b, xt_p, x_ptr, n_state, "cpx_a")
    stn = b.call(gn_fn, [sym_arg, gn_in, gn_out, ows, ows_b])
    b.store(b.add(b.load(fev_a), z1), fev_a)
    b.store(stn, kst_a)
    b.cbranch(b.icmp_signed("==", stn, ok_st), acc_ok, kerr_bb)
    b.position_at_end(acc_ok)
    f_new = b.load(f_slot)
    b.store(f_new, f_a)
    b.store(b.add(b.load(it_a), z1), it_a)
    df_c = b.call(fabs_fn, [b.fsub(f_prev, f_new)])
    ft_r = b.fmul(ftol, b.call(max_fn, [one_f, b.call(fabs_fn, [f_prev])]))
    ft_pos = b.fcmp_ordered(">", ftol, z_f)
    b.store(b.and_(ft_pos, b.fcmp_ordered("<=", df_c, ft_r)), ft_hit_a)
    b.branch(oc)

    for bb_t, code_t in ((conv_bb, 0), (maxed_bb, 1), (lsfl_bb, 2)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, code_t), rc_a)
        b.branch(fin_bb)

    b.position_at_end(fin_bb)
    for i_s, v_s in enumerate((b.load(f_a), b.load(gn_a))):
        b.store(
            b.fpext(v_s, f64) if f32 else v_s,
            b.gep(stats_p, [ir.Constant(i64, i_s)]),
        )
    for i_s, v_s in ((2, it_a), (3, fev_a), (4, lcnt_a)):
        b.store(b.sitofp(b.load(v_s), f64), b.gep(stats_p, [ir.Constant(i64, i_s)]))
    mu_o = b.load(mu_a)
    b.store(b.fpext(mu_o, f64) if f32 else mu_o, b.gep(stats_p, [ir.Constant(i64, 5)]))
    b.ret(b.load(rc_a))
    return module


__all__ = [
    "lm_block_sparse_workspace_bytes",
    "emit_lm_block_sparse_module",
]
