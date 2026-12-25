from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._dense_ldlt_emit import emit_dense_signed_ldlt_factor, emit_dense_signed_ldlt_solve_vec
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from .scalar_emit import llvm_const


def emit_riccati_backward_sweep(
    b_ir: Any,
    module: ir.Module,
    t_val: Any,
    dz: int,
    dw: int,
    dt: np.dtype,
    inputs: dict[str, Any],
    ws: dict[str, Any],
    sigma: Any,
    delta: Any,
    has_delta: Any,
    bb_num_err: ir.Block,
) -> None:
    i8, i64 = ir.IntType(8), ir.IntType(64)
    z1 = ir.Constant(i64, 1)
    c_dz, c_dw = ir.Constant(i64, dz), ir.Constant(i64, dw)
    c_dz2, c_dw2 = ir.Constant(i64, dz * dz), ir.Constant(i64, dw * dw)
    c_dzdw = ir.Constant(i64, dz * dw)
    zero_f, half_f, one_f = llvm_const(dt, 0.0), llvm_const(dt, 0.5), llvm_const(dt, 1.0)
    pos_sgn = ir.Constant(i8, 1)
    fn = b_ir.function

    q_mat_p, s_mat_p, r_mat_p = inputs["Q"], inputs["S"], inputs["R"]
    q_vec_p, r_vec_p = inputs["q"], inputs["r"]
    f_mat_p, g_mat_p, c_vec_p, nu_bar_p = inputs["F"], inputs["G"], inputs["c"], inputs["nu_bar"]

    k_mat_buf, k_vec_buf = ws["K"], ws["k"]
    ptilde_buf, pvec_tilde_buf = ws["Ptilde"], ws["ptilde"]
    p_cur, pv_cur = ws["P_cur"], ws["p_cur"]
    a_m, m_dinv = ws["A_M"], ws["M_dinv"]
    pf_buf, pg_buf, pcp_buf = ws["PF"], ws["PG"], ws["Pc_p"]
    h_ww, h_ww_dinv, h_zw = ws["H_ww"], ws["H_ww_dinv"], ws["H_zw"]
    g_w, h_zz, g_z = ws["g_w"], ws["H_zz"], ws["g_z"]

    qt_end = b_ir.gep(q_mat_p, [b_ir.mul(t_val, c_dz2)])
    qvt_end = b_ir.gep(q_vec_p, [b_ir.mul(t_val, c_dz)])
    with emit_counted_loop(b_ir, 0, dz, 1, "init_a") as av:
        a_off = b_ir.mul(av, c_dz)
        ap1 = b_ir.add(av, z1)
        with emit_counted_loop(b_ir, 0, ap1, 1, "init_b") as bv:
            ab = b_ir.add(a_off, bv)
            ba = b_ir.add(b_ir.mul(bv, c_dz), av)
            avg = b_ir.fmul(
                half_f,
                b_ir.fadd(b_ir.load(b_ir.gep(qt_end, [ab])), b_ir.load(b_ir.gep(qt_end, [ba]))),
            )
            val = b_ir.select(b_ir.icmp_signed("==", av, bv), b_ir.fadd(avg, sigma), avg)
            b_ir.store(val, b_ir.gep(p_cur, [ab]))
            b_ir.store(val, b_ir.gep(p_cur, [ba]))
        b_ir.store(b_ir.load(b_ir.gep(qvt_end, [av])), b_ir.gep(pv_cur, [av]))

    tm1 = b_ir.sub(t_val, z1)
    with emit_counted_loop(b_ir, tm1, -1, -1, "bwd") as tv:
        qt_p = b_ir.gep(q_mat_p, [b_ir.mul(tv, c_dz2)])
        st_p = b_ir.gep(s_mat_p, [b_ir.mul(tv, c_dzdw)])
        rt_p = b_ir.gep(r_mat_p, [b_ir.mul(tv, c_dw2)])
        qvt_p = b_ir.gep(q_vec_p, [b_ir.mul(tv, c_dz)])
        rvt_p = b_ir.gep(r_vec_p, [b_ir.mul(tv, c_dw)])
        ft_p = b_ir.gep(f_mat_p, [b_ir.mul(tv, c_dz2)])
        gt_p = b_ir.gep(g_mat_p, [b_ir.mul(tv, c_dzdw)])
        ct_p = b_ir.gep(c_vec_p, [b_ir.mul(tv, c_dz)])
        nubar_tp1 = b_ir.gep(nu_bar_p, [b_ir.mul(b_ir.add(tv, z1), c_dz)])
        pt_p = b_ir.gep(ptilde_buf, [b_ir.mul(tv, c_dz2)])
        pvt_p = b_ir.gep(pvec_tilde_buf, [b_ir.mul(tv, c_dz)])
        kt_p = b_ir.gep(k_mat_buf, [b_ir.mul(tv, c_dzdw)])
        kvt_p = b_ir.gep(k_vec_buf, [b_ir.mul(tv, c_dw)])

        bb_dreg = fn.append_basic_block("bwd_dreg")
        bb_dzero = fn.append_basic_block("bwd_dzero")
        bb_daft = fn.append_basic_block("bwd_daft")
        b_ir.cbranch(has_delta, bb_dreg, bb_dzero)

        b_ir.position_at_end(bb_dzero)
        with emit_counted_loop(b_ir, 0, dz * dz, 1, "cp_pt") as ev:
            b_ir.store(b_ir.load(b_ir.gep(p_cur, [ev])), b_ir.gep(pt_p, [ev]))
        with emit_counted_loop(b_ir, 0, dz, 1, "cp_pv") as ev:
            b_ir.store(b_ir.load(b_ir.gep(pv_cur, [ev])), b_ir.gep(pvt_p, [ev]))
        b_ir.branch(bb_daft)

        b_ir.position_at_end(bb_dreg)
        with emit_counted_loop(b_ir, 0, dz, 1, "am_a") as av:
            a_off = b_ir.mul(av, c_dz)
            ap1 = b_ir.add(av, z1)
            with emit_counted_loop(b_ir, 0, ap1, 1, "am_b") as bv:
                ab = b_ir.add(a_off, bv)
                scaled = b_ir.fmul(delta, b_ir.load(b_ir.gep(p_cur, [ab])))
                am_v = b_ir.select(b_ir.icmp_signed("==", av, bv), b_ir.fadd(one_f, scaled), scaled)
                b_ir.store(am_v, b_ir.gep(a_m, [ab]))
        emit_dense_signed_ldlt_factor(
            b_ir, module, a_m, m_dinv, dz, dt, pos_sgn, zero_f, zero_f, bb_num_err, "bwd_am"
        )
        with emit_counted_loop(b_ir, 0, dz * dz, 1, "cp_pt2") as ev:
            b_ir.store(b_ir.load(b_ir.gep(p_cur, [ev])), b_ir.gep(pt_p, [ev]))
        with emit_counted_loop(b_ir, 0, dz, 1, "slv_pt") as jv:
            emit_dense_signed_ldlt_solve_vec(
                b_ir, a_m, m_dinv, b_ir.gep(pt_p, [b_ir.mul(jv, c_dz)]), dz, dt, "bwd_pt"
            )
        with emit_counted_loop(b_ir, 0, dz, 1, "sym_a") as av:
            a_off = b_ir.mul(av, c_dz)
            with emit_counted_loop(b_ir, 0, av, 1, "sym_b") as bv:
                ab = b_ir.add(a_off, bv)
                ba = b_ir.add(b_ir.mul(bv, c_dz), av)
                avg = b_ir.fmul(
                    half_f,
                    b_ir.fadd(b_ir.load(b_ir.gep(pt_p, [ab])), b_ir.load(b_ir.gep(pt_p, [ba]))),
                )
                b_ir.store(avg, b_ir.gep(pt_p, [ab]))
                b_ir.store(avg, b_ir.gep(pt_p, [ba]))
        with emit_counted_loop(b_ir, 0, dz, 1, "prhs_a") as av:
            a_off = b_ir.mul(av, c_dz)

            def _pnb(bv: Any, acc: Any) -> Any:
                pv = b_ir.load(b_ir.gep(p_cur, [b_ir.add(a_off, bv)]))
                nv = b_ir.load(b_ir.gep(nubar_tp1, [bv]))
                return b_ir.fadd(acc, b_ir.fmul(pv, nv))

            pnb = emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "prhs_b", _pnb)
            rhs_v = b_ir.fsub(b_ir.load(b_ir.gep(pv_cur, [av])), b_ir.fmul(delta, pnb))
            b_ir.store(rhs_v, b_ir.gep(pvt_p, [av]))
        emit_dense_signed_ldlt_solve_vec(b_ir, a_m, m_dinv, pvt_p, dz, dt, "bwd_pv")
        b_ir.branch(bb_daft)

        b_ir.position_at_end(bb_daft)
        with emit_counted_loop(b_ir, 0, dz, 1, "pf_a") as av:
            a_off = b_ir.mul(av, c_dz)
            with emit_counted_loop(b_ir, 0, dz, 1, "pf_b") as bv:
                def _pf(mv: Any, acc: Any) -> Any:
                    p_v = b_ir.load(b_ir.gep(pt_p, [b_ir.add(a_off, mv)]))
                    f_v = b_ir.load(b_ir.gep(ft_p, [b_ir.add(b_ir.mul(mv, c_dz), bv)]))
                    return b_ir.fadd(acc, b_ir.fmul(p_v, f_v))

                b_ir.store(
                    emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "pf_m", _pf),
                    b_ir.gep(pf_buf, [b_ir.add(a_off, bv)]),
                )
            with emit_counted_loop(b_ir, 0, dw, 1, "pg_i") as iv:
                def _pg(mv: Any, acc: Any) -> Any:
                    p_v = b_ir.load(b_ir.gep(pt_p, [b_ir.add(a_off, mv)]))
                    g_v = b_ir.load(b_ir.gep(gt_p, [b_ir.add(b_ir.mul(mv, c_dw), iv)]))
                    return b_ir.fadd(acc, b_ir.fmul(p_v, g_v))

                b_ir.store(
                    emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "pg_m", _pg),
                    b_ir.gep(pg_buf, [b_ir.add(b_ir.mul(av, c_dw), iv)]),
                )

            def _pc(mv: Any, acc: Any) -> Any:
                p_v = b_ir.load(b_ir.gep(pt_p, [b_ir.add(a_off, mv)]))
                c_v = b_ir.load(b_ir.gep(ct_p, [mv]))
                return b_ir.fadd(acc, b_ir.fmul(p_v, c_v))

            pc_v = emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "pc_m", _pc)
            b_ir.store(b_ir.fadd(b_ir.load(b_ir.gep(pvt_p, [av])), pc_v), b_ir.gep(pcp_buf, [av]))

        with emit_counted_loop(b_ir, 0, dw, 1, "hww_i") as iv:
            i_off = b_ir.mul(iv, c_dw)
            ip1 = b_ir.add(iv, z1)
            with emit_counted_loop(b_ir, 0, ip1, 1, "hww_j") as jv:
                def _hww(mv: Any, acc: Any) -> Any:
                    gv = b_ir.load(b_ir.gep(gt_p, [b_ir.add(b_ir.mul(mv, c_dw), iv)]))
                    pgv = b_ir.load(b_ir.gep(pg_buf, [b_ir.add(b_ir.mul(mv, c_dw), jv)]))
                    return b_ir.fadd(acc, b_ir.fmul(gv, pgv))

                gtpg = emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "hww_m", _hww)
                rij = b_ir.load(b_ir.gep(rt_p, [b_ir.add(i_off, jv)]))
                val = b_ir.fadd(rij, gtpg)
                val = b_ir.select(b_ir.icmp_signed("==", iv, jv), b_ir.fadd(val, sigma), val)
                b_ir.store(val, b_ir.gep(h_ww, [b_ir.add(i_off, jv)]))

            def _gw(mv: Any, acc: Any) -> Any:
                gv = b_ir.load(b_ir.gep(gt_p, [b_ir.add(b_ir.mul(mv, c_dw), iv)]))
                return b_ir.fadd(acc, b_ir.fmul(gv, b_ir.load(b_ir.gep(pcp_buf, [mv]))))

            gw_v = b_ir.fadd(
                b_ir.load(b_ir.gep(rvt_p, [iv])),
                emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "gw_m", _gw),
            )
            b_ir.store(gw_v, b_ir.gep(g_w, [iv]))
            b_ir.store(b_ir.fneg(gw_v), b_ir.gep(kvt_p, [iv]))

        with emit_counted_loop(b_ir, 0, dz, 1, "hzw_a") as av:
            a_off = b_ir.mul(av, c_dz)
            a_w_off = b_ir.mul(av, c_dw)
            with emit_counted_loop(b_ir, 0, dw, 1, "hzw_i") as iv:
                def _hzw(mv: Any, acc: Any) -> Any:
                    fv = b_ir.load(b_ir.gep(ft_p, [b_ir.add(b_ir.mul(mv, c_dz), av)]))
                    pgv = b_ir.load(b_ir.gep(pg_buf, [b_ir.add(b_ir.mul(mv, c_dw), iv)]))
                    return b_ir.fadd(acc, b_ir.fmul(fv, pgv))

                ftpg = emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "hzw_m", _hzw)
                sia = b_ir.load(b_ir.gep(st_p, [b_ir.add(b_ir.mul(iv, c_dz), av)]))
                h_v = b_ir.fadd(sia, ftpg)
                idx = b_ir.add(a_w_off, iv)
                b_ir.store(h_v, b_ir.gep(h_zw, [idx]))
                b_ir.store(b_ir.fneg(h_v), b_ir.gep(kt_p, [idx]))

            ap1 = b_ir.add(av, z1)
            with emit_counted_loop(b_ir, 0, ap1, 1, "hzz_b") as bv:
                def _hzz(mv: Any, acc: Any) -> Any:
                    fv = b_ir.load(b_ir.gep(ft_p, [b_ir.add(b_ir.mul(mv, c_dz), av)]))
                    pfv = b_ir.load(b_ir.gep(pf_buf, [b_ir.add(b_ir.mul(mv, c_dz), bv)]))
                    return b_ir.fadd(acc, b_ir.fmul(fv, pfv))

                ftpf = emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "hzz_m", _hzz)
                qab = b_ir.load(b_ir.gep(qt_p, [b_ir.add(a_off, bv)]))
                val = b_ir.fadd(qab, ftpf)
                val = b_ir.select(b_ir.icmp_signed("==", av, bv), b_ir.fadd(val, sigma), val)
                b_ir.store(val, b_ir.gep(h_zz, [b_ir.add(a_off, bv)]))

            def _gz(mv: Any, acc: Any) -> Any:
                fv = b_ir.load(b_ir.gep(ft_p, [b_ir.add(b_ir.mul(mv, c_dz), av)]))
                return b_ir.fadd(acc, b_ir.fmul(fv, b_ir.load(b_ir.gep(pcp_buf, [mv]))))

            gz_v = b_ir.fadd(
                b_ir.load(b_ir.gep(qvt_p, [av])),
                emit_reduction_loop(b_ir, 0, dz, 1, zero_f, "gz_m", _gz),
            )
            b_ir.store(gz_v, b_ir.gep(g_z, [av]))

        emit_dense_signed_ldlt_factor(
            b_ir, module, h_ww, h_ww_dinv, dw, dt, pos_sgn, zero_f, zero_f, bb_num_err, "bwd_hw"
        )
        with emit_counted_loop(b_ir, 0, dz, 1, "slv_k") as av:
            emit_dense_signed_ldlt_solve_vec(
                b_ir, h_ww, h_ww_dinv, b_ir.gep(kt_p, [b_ir.mul(av, c_dw)]), dw, dt, "bwd_km"
            )
        emit_dense_signed_ldlt_solve_vec(b_ir, h_ww, h_ww_dinv, kvt_p, dw, dt, "bwd_kv")

        with emit_counted_loop(b_ir, 0, dz, 1, "upd_a") as av:
            a_off = b_ir.mul(av, c_dz)
            a_w_off = b_ir.mul(av, c_dw)
            ap1 = b_ir.add(av, z1)
            with emit_counted_loop(b_ir, 0, ap1, 1, "upd_b") as bv:
                b_w_off = b_ir.mul(bv, c_dw)

                def _hk(iv: Any, acc: Any) -> Any:
                    hv = b_ir.load(b_ir.gep(h_zw, [b_ir.add(a_w_off, iv)]))
                    kv = b_ir.load(b_ir.gep(kt_p, [b_ir.add(b_w_off, iv)]))
                    return b_ir.fadd(acc, b_ir.fmul(hv, kv))

                p_new = b_ir.fadd(
                    b_ir.load(b_ir.gep(h_zz, [b_ir.add(a_off, bv)])),
                    emit_reduction_loop(b_ir, 0, dw, 1, zero_f, "upd_i", _hk),
                )
                b_ir.store(p_new, b_ir.gep(p_cur, [b_ir.add(a_off, bv)]))
                b_ir.store(p_new, b_ir.gep(p_cur, [b_ir.add(b_ir.mul(bv, c_dz), av)]))

            def _hkv(iv: Any, acc: Any) -> Any:
                hv = b_ir.load(b_ir.gep(h_zw, [b_ir.add(a_w_off, iv)]))
                kv = b_ir.load(b_ir.gep(kvt_p, [iv]))
                return b_ir.fadd(acc, b_ir.fmul(hv, kv))

            pv_new = b_ir.fadd(
                b_ir.load(b_ir.gep(g_z, [av])),
                emit_reduction_loop(b_ir, 0, dw, 1, zero_f, "upv_i", _hkv),
            )
            b_ir.store(pv_new, b_ir.gep(pv_cur, [av]))


__all__ = ["emit_riccati_backward_sweep"]
