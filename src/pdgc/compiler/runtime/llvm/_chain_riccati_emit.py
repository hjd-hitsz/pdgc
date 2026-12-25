from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.dtypes import is_float_dtype
from ..abi import KernelStatus
from ._chain_riccati_bwd_emit import emit_riccati_backward_sweep
from ._dense_ldlt_emit import emit_dense_signed_ldlt_factor, emit_dense_signed_ldlt_solve_vec
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._solver_common import align64_int, emit_align64, emit_ws_slice
from .scalar_emit import dtype_to_llvm, llvm_const


def chain_riccati_workspace_bytes(
    seq_len: int,
    d_z: int,
    d_w: int,
    dtype: np.dtype,
) -> int:
    dt = np.dtype(dtype)
    if not is_float_dtype(dt):
        raise ValueError(f"Expected float dtype, got {dt}")
    t_n, dz, dw = int(seq_len), int(d_z), int(d_w)
    if t_n < 0 or dz <= 0 or dw <= 0:
        raise ValueError(f"Invalid chain Riccati parameters: T={t_n}, d_z={dz}, d_w={dw}")
    t_c = max(t_n, 1)
    esz = dt.itemsize
    counts = (
        t_c * dz * dw,
        t_c * dw,
        t_c * dz * dz,
        t_c * dz,
        dz * dz,
        dz,
        dz * dz,
        dz,
        dz * dz,
        dz * dw,
        dz,
        dw * dw,
        dw,
        dz * dw,
        dw,
        dz * dz,
        dz,
        dz,
    )
    cur = 0
    for cnt in counts:
        cur = align64_int(cur) + cnt * esz
    return align64_int(cur)


def emit_chain_riccati_solve_fn(
    module: ir.Module,
    d_z: int,
    d_w: int,
    dtype: np.dtype,
    *,
    fn_name: str = "__chain_riccati_solve",
    internal: bool = True,
) -> ir.Function:
    dt = np.dtype(dtype)
    dz, dw = int(d_z), int(d_w)
    if not is_float_dtype(dt) or dz <= 0 or dw <= 0:
        raise ValueError(f"Invalid chain Riccati emit config: d_z={dz}, d_w={dw}, dtype={dt}")
    ty = dtype_to_llvm(dt)
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, i32, ty, ty, tp, tp, tp, i8p, i64],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        t_val, q_mat_p, s_mat_p, r_mat_p, q_vec_p, r_vec_p, f_mat_p, g_mat_p, c_vec_p,
        z_init_p, nu_bar_p, fix_z0, sigma, delta, z_out_p, w_out_p, nu_out_p, ws_p, ws_bytes,
    ) = fn.args

    bb_entry = fn.append_basic_block("entry")
    bb_ws = fn.append_basic_block("ws_chk")
    bb_body = fn.append_basic_block("body")
    bb_ok = fn.append_basic_block("ok")
    bb_ws_err = fn.append_basic_block("ws_err")
    bb_num_err = fn.append_basic_block("num_err")

    b_ir: Any = ir.IRBuilder(bb_entry)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_dz, c_dw = ir.Constant(i64, dz), ir.Constant(i64, dw)
    c_dz2, c_dw2 = ir.Constant(i64, dz * dz), ir.Constant(i64, dw * dw)
    c_dzdw = ir.Constant(i64, dz * dw)
    zero_f, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    pos_sgn = ir.Constant(i8, 1)

    bad_args = b_ir.or_(
        b_ir.icmp_signed("<", t_val, z0),
        b_ir.or_(
            b_ir.fcmp_unordered("<", sigma, zero_f),
            b_ir.fcmp_unordered("<", delta, zero_f),
        ),
    )
    b_ir.cbranch(bad_args, bb_num_err, bb_ws)

    b_ir.position_at_end(bb_ws)
    t_c = b_ir.select(b_ir.icmp_signed(">", t_val, z0), t_val, z1)
    cur: Any = z0
    k_mat_buf, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(t_c, c_dzdw), dt)
    k_vec_buf, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(t_c, c_dw), dt)
    ptilde_buf, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(t_c, c_dz2), dt)
    pvec_tilde_buf, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(t_c, c_dz), dt)
    p_cur, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz2, dt)
    pv_cur, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz, dt)
    a_m, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz2, dt)
    m_dinv, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz, dt)
    pf_buf, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz2, dt)
    pg_buf, cur = emit_ws_slice(b_ir, ws_p, cur, c_dzdw, dt)
    pcp_buf, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz, dt)
    h_ww, cur = emit_ws_slice(b_ir, ws_p, cur, c_dw2, dt)
    h_ww_dinv, cur = emit_ws_slice(b_ir, ws_p, cur, c_dw, dt)
    h_zw, cur = emit_ws_slice(b_ir, ws_p, cur, c_dzdw, dt)
    g_w, cur = emit_ws_slice(b_ir, ws_p, cur, c_dw, dt)
    h_zz, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz2, dt)
    g_z, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz, dt)
    z_hat, cur = emit_ws_slice(b_ir, ws_p, cur, c_dz, dt)
    req_bytes = emit_align64(b_ir, cur)
    b_ir.cbranch(b_ir.icmp_signed("<", ws_bytes, req_bytes), bb_ws_err, bb_body)

    b_ir.position_at_end(bb_body)
    has_delta = b_ir.fcmp_ordered(">", delta, zero_f)
    inputs = {
        "Q": q_mat_p,
        "S": s_mat_p,
        "R": r_mat_p,
        "q": q_vec_p,
        "r": r_vec_p,
        "F": f_mat_p,
        "G": g_mat_p,
        "c": c_vec_p,
        "nu_bar": nu_bar_p,
    }
    ws = {
        "K": k_mat_buf,
        "k": k_vec_buf,
        "Ptilde": ptilde_buf,
        "ptilde": pvec_tilde_buf,
        "P_cur": p_cur,
        "p_cur": pv_cur,
        "A_M": a_m,
        "M_dinv": m_dinv,
        "PF": pf_buf,
        "PG": pg_buf,
        "Pc_p": pcp_buf,
        "H_ww": h_ww,
        "H_ww_dinv": h_ww_dinv,
        "H_zw": h_zw,
        "g_w": g_w,
        "H_zz": h_zz,
        "g_z": g_z,
    }
    emit_riccati_backward_sweep(
        b_ir, module, t_val, dz, dw, dt, inputs, ws, sigma, delta, has_delta, bb_num_err
    )

    bb_fix = fn.append_basic_block("z0_fix")
    bb_fix_d = fn.append_basic_block("z0_fix_d")
    bb_fix_0 = fn.append_basic_block("z0_fix_0")
    bb_fix_nu = fn.append_basic_block("z0_fix_nu")
    bb_free = fn.append_basic_block("z0_free")
    bb_fwd = fn.append_basic_block("fwd")
    b_ir.cbranch(b_ir.icmp_signed("!=", fix_z0, ir.Constant(i32, 0)), bb_fix, bb_free)

    b_ir.position_at_end(bb_fix)
    b_ir.cbranch(has_delta, bb_fix_d, bb_fix_0)

    b_ir.position_at_end(bb_fix_0)
    with emit_counted_loop(b_ir, 0, dz, 1, "z0cp") as av:
        b_ir.store(b_ir.load(b_ir.gep(z_init_p, [av])), b_ir.gep(z_out_p, [av]))
    b_ir.branch(bb_fix_nu)

    b_ir.position_at_end(bb_fix_d)
    with emit_counted_loop(b_ir, 0, dz, 1, "z0am_a") as av:
        a_off = b_ir.mul(av, c_dz)
        ap1 = b_ir.add(av, z1)
        with emit_counted_loop(b_ir, 0, ap1, 1, "z0am_b") as bv:
            ab = b_ir.add(a_off, bv)
            sc = b_ir.fmul(delta, b_ir.load(b_ir.gep(p_cur, [ab])))
            am_v = b_ir.select(b_ir.icmp_signed("==", av, bv), b_ir.fadd(one_f, sc), sc)
            b_ir.store(am_v, b_ir.gep(a_m, [ab]))
        rhs0 = b_ir.fsub(
            b_ir.load(b_ir.gep(z_init_p, [av])),
            b_ir.fmul(
                delta,
                b_ir.fadd(b_ir.load(b_ir.gep(pv_cur, [av])), b_ir.load(b_ir.gep(nu_bar_p, [av]))),
            ),
        )
        b_ir.store(rhs0, b_ir.gep(z_out_p, [av]))
    emit_dense_signed_ldlt_factor(
        b_ir, module, a_m, m_dinv, dz, dt, pos_sgn, zero_f, zero_f, bb_num_err, "z0_am"
    )
    emit_dense_signed_ldlt_solve_vec(b_ir, a_m, m_dinv, z_out_p, dz, dt, "z0_slv")
    b_ir.branch(bb_fix_nu)

    b_ir.position_at_end(bb_fix_nu)
    with emit_counted_loop(b_ir, 0, dz, 1, "nu0_a") as av:
        a_off = b_ir.mul(av, c_dz)

        def _p0z0(bv: Any, acc: Any) -> Any:
            return b_ir.fadd(
                acc,
                b_ir.fmul(
                    b_ir.load(b_ir.gep(p_cur, [b_ir.add(a_off, bv)])),
                    b_ir.load(b_ir.gep(z_out_p, [bv])),
                ),
            )

        pz = emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "nu0_b", _p0z0)
        nu0 = b_ir.fneg(b_ir.fadd(pz, b_ir.load(b_ir.gep(pv_cur, [av]))))
        b_ir.store(nu0, b_ir.gep(nu_out_p, [av]))
    b_ir.branch(bb_fwd)

    b_ir.position_at_end(bb_free)
    with emit_counted_loop(b_ir, 0, dz, 1, "fr_a") as av:
        a_off = b_ir.mul(av, c_dz)
        ap1 = b_ir.add(av, z1)
        with emit_counted_loop(b_ir, 0, ap1, 1, "fr_b") as bv:
            ab = b_ir.add(a_off, bv)
            b_ir.store(b_ir.load(b_ir.gep(p_cur, [ab])), b_ir.gep(a_m, [ab]))
        b_ir.store(b_ir.fneg(b_ir.load(b_ir.gep(pv_cur, [av]))), b_ir.gep(z_out_p, [av]))
        b_ir.store(zero_f, b_ir.gep(nu_out_p, [av]))
    emit_dense_signed_ldlt_factor(
        b_ir, module, a_m, m_dinv, dz, dt, pos_sgn, zero_f, zero_f, bb_num_err, "z0_p0"
    )
    emit_dense_signed_ldlt_solve_vec(b_ir, a_m, m_dinv, z_out_p, dz, dt, "z0_fslv")
    b_ir.branch(bb_fwd)

    b_ir.position_at_end(bb_fwd)
    with emit_counted_loop(b_ir, 0, t_val, 1, "fwd") as tv:
        zt_p = b_ir.gep(z_out_p, [b_ir.mul(tv, c_dz)])
        tp1 = b_ir.add(tv, z1)
        ztp1_p = b_ir.gep(z_out_p, [b_ir.mul(tp1, c_dz)])
        wt_p = b_ir.gep(w_out_p, [b_ir.mul(tv, c_dw)])
        nutp1_p = b_ir.gep(nu_out_p, [b_ir.mul(tp1, c_dz)])
        nubar_tp1 = b_ir.gep(nu_bar_p, [b_ir.mul(tp1, c_dz)])
        kt_p = b_ir.gep(k_mat_buf, [b_ir.mul(tv, c_dzdw)])
        kvt_p = b_ir.gep(k_vec_buf, [b_ir.mul(tv, c_dw)])
        pt_p = b_ir.gep(ptilde_buf, [b_ir.mul(tv, c_dz2)])
        pvt_p = b_ir.gep(pvec_tilde_buf, [b_ir.mul(tv, c_dz)])
        ft_p = b_ir.gep(f_mat_p, [b_ir.mul(tv, c_dz2)])
        gt_p = b_ir.gep(g_mat_p, [b_ir.mul(tv, c_dzdw)])
        ct_p = b_ir.gep(c_vec_p, [b_ir.mul(tv, c_dz)])

        with emit_counted_loop(b_ir, 0, dw, 1, "fw_i") as iv:
            def _kz(av: Any, acc: Any) -> Any:
                zv = b_ir.load(b_ir.gep(zt_p, [av]))
                kv = b_ir.load(b_ir.gep(kt_p, [b_ir.add(b_ir.mul(av, c_dw), iv)]))
                return b_ir.fadd(acc, b_ir.fmul(zv, kv))

            w_v = b_ir.fadd(
                b_ir.load(b_ir.gep(kvt_p, [iv])),
                emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "fw_a", _kz),
            )
            b_ir.store(w_v, b_ir.gep(wt_p, [iv]))

        with emit_counted_loop(b_ir, 0, dz, 1, "fzh_a") as av:
            a_z = b_ir.mul(av, c_dz)
            a_w = b_ir.mul(av, c_dw)

            def _fz(bv: Any, acc: Any) -> Any:
                return b_ir.fadd(
                    acc,
                    b_ir.fmul(
                        b_ir.load(b_ir.gep(ft_p, [b_ir.add(a_z, bv)])),
                        b_ir.load(b_ir.gep(zt_p, [bv])),
                    ),
                )

            def _gw2(iv: Any, acc: Any) -> Any:
                return b_ir.fadd(
                    acc,
                    b_ir.fmul(
                        b_ir.load(b_ir.gep(gt_p, [b_ir.add(a_w, iv)])),
                        b_ir.load(b_ir.gep(wt_p, [iv])),
                    ),
                )

            zh_v = b_ir.fadd(
                b_ir.load(b_ir.gep(ct_p, [av])),
                b_ir.fadd(
                    emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "ffz", _fz),
                    emit_reduction_loop(b_ir, 0, dw, 1, zero_f, "fgw", _gw2),
                ),
            )
            b_ir.store(zh_v, b_ir.gep(z_hat, [av]))

        with emit_counted_loop(b_ir, 0, dz, 1, "fnu_a") as av:
            a_z = b_ir.mul(av, c_dz)

            def _ptzh(bv: Any, acc: Any) -> Any:
                return b_ir.fadd(
                    acc,
                    b_ir.fmul(
                        b_ir.load(b_ir.gep(pt_p, [b_ir.add(a_z, bv)])),
                        b_ir.load(b_ir.gep(z_hat, [bv])),
                    ),
                )

            nu_v = b_ir.fneg(
                b_ir.fadd(
                    b_ir.load(b_ir.gep(pvt_p, [av])),
                    emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "fnu_b", _ptzh),
                )
            )
            b_ir.store(nu_v, b_ir.gep(nutp1_p, [av]))

        bb_fd = fn.append_basic_block("fwd_d")
        bb_f0 = fn.append_basic_block("fwd_0")
        bb_fnx = fn.append_basic_block("fwd_nx")
        b_ir.cbranch(has_delta, bb_fd, bb_f0)

        b_ir.position_at_end(bb_fd)
        with emit_counted_loop(b_ir, 0, dz, 1, "fzd_a") as av:
            diff = b_ir.fsub(
                b_ir.load(b_ir.gep(nutp1_p, [av])), b_ir.load(b_ir.gep(nubar_tp1, [av]))
            )
            z_next = b_ir.fadd(b_ir.load(b_ir.gep(z_hat, [av])), b_ir.fmul(delta, diff))
            b_ir.store(z_next, b_ir.gep(ztp1_p, [av]))
        b_ir.branch(bb_fnx)

        b_ir.position_at_end(bb_f0)
        with emit_counted_loop(b_ir, 0, dz, 1, "fz0_a") as av:
            b_ir.store(b_ir.load(b_ir.gep(z_hat, [av])), b_ir.gep(ztp1_p, [av]))
        b_ir.branch(bb_fnx)
        b_ir.position_at_end(bb_fnx)

    b_ir.branch(bb_ok)
    b_ir.position_at_end(bb_ok)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.OK)))
    b_ir.position_at_end(bb_ws_err)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.ERR_WORKSPACE)))
    b_ir.position_at_end(bb_num_err)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.ERR_NUMERIC)))
    return fn


def emit_chain_riccati_module(
    d_z: int,
    d_w: int,
    dtype: np.dtype,
    *,
    entry_name: str = "pdgc_chain_riccati_solve",
) -> ir.Module:
    dt = np.dtype(dtype)
    module = ir.Module(name=f"pdgc_{entry_name}")
    emit_chain_riccati_solve_fn(module, d_z, d_w, dt, fn_name=entry_name, internal=False)
    return module


__all__ = [
    "chain_riccati_workspace_bytes",
    "emit_chain_riccati_solve_fn",
    "emit_chain_riccati_module",
]
