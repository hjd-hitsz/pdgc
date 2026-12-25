from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPChainPlan
from ._ir_kit import emit_counted_loop
from ._solver_common import emit_vec_copy, emit_vec_fill
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_chain_p_matvec(
    b: Any,
    t_val: Any,
    d_z: int,
    d_w: int,
    q_mat: Any,
    s_mat: Any,
    r_mat: Any,
    z_vec: Any,
    w_vec: Any,
    pz_out: Any,
    pw_out: Any,
    dtype: np.dtype,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    c_dz, c_dw = ir.Constant(i64, d_z), ir.Constant(i64, d_w)
    c_dz2, c_dw2, c_dzdw = (
        ir.Constant(i64, d_z * d_z), ir.Constant(i64, d_w * d_w), ir.Constant(i64, d_z * d_w)
    )
    zf = llvm_const(dtype, 0.0)
    with emit_counted_loop(b, z0, t_val, 1, f"{tag}_t") as tv:
        qt, st, rt = (
            b.gep(q_mat, [b.mul(tv, c_dz2)]),
            b.gep(s_mat, [b.mul(tv, c_dzdw)]),
            b.gep(r_mat, [b.mul(tv, c_dw2)]),
        )
        zt, wt = b.gep(z_vec, [b.mul(tv, c_dz)]), b.gep(w_vec, [b.mul(tv, c_dw)])
        pzt, pwt = b.gep(pz_out, [b.mul(tv, c_dz)]), b.gep(pw_out, [b.mul(tv, c_dw)])
        for a in range(d_z):
            acc: Any = zf
            for c in range(d_z):
                acc = b.fadd(
                    acc,
                    b.fmul(
                        b.load(b.gep(qt, [ir.Constant(i64, a * d_z + c)])),
                        b.load(b.gep(zt, [ir.Constant(i64, c)])),
                    ),
                )
            for i in range(d_w):
                acc = b.fadd(
                    acc,
                    b.fmul(
                        b.load(b.gep(st, [ir.Constant(i64, i * d_z + a)])),
                        b.load(b.gep(wt, [ir.Constant(i64, i)])),
                    ),
                )
            b.store(acc, b.gep(pzt, [ir.Constant(i64, a)]))
        for i in range(d_w):
            acc_w: Any = zf
            for j in range(d_w):
                acc_w = b.fadd(
                    acc_w,
                    b.fmul(
                        b.load(b.gep(rt, [ir.Constant(i64, i * d_w + j)])),
                        b.load(b.gep(wt, [ir.Constant(i64, j)])),
                    ),
                )
            for a in range(d_z):
                acc_w = b.fadd(
                    acc_w,
                    b.fmul(
                        b.load(b.gep(st, [ir.Constant(i64, i * d_z + a)])),
                        b.load(b.gep(zt, [ir.Constant(i64, a)])),
                    ),
                )
            b.store(acc_w, b.gep(pwt, [ir.Constant(i64, i)]))
    q_end = b.gep(q_mat, [b.mul(t_val, c_dz2)])
    z_end = b.gep(z_vec, [b.mul(t_val, c_dz)])
    pz_end = b.gep(pz_out, [b.mul(t_val, c_dz)])
    for a in range(d_z):
        acc_e: Any = zf
        for c in range(d_z):
            acc_e = b.fadd(
                acc_e,
                b.fmul(
                    b.load(b.gep(q_end, [ir.Constant(i64, a * d_z + c)])),
                    b.load(b.gep(z_end, [ir.Constant(i64, c)])),
                ),
            )
        b.store(acc_e, b.gep(pz_end, [ir.Constant(i64, a)]))


def emit_chain_ineq_ax(
    b: Any,
    plan: QPChainPlan,
    t_val: Any,
    z_vec: Any,
    w_vec: Any,
    st_c: Any,
    st_d: Any,
    tm_c: Any,
    in_c: Any,
    ax_out: Any,
    tag: str,
) -> None:
    dt, d_z, d_w = plan.dtype, plan.d_z, plan.d_w
    i64 = ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    c_dz, c_dw = ir.Constant(i64, d_z), ir.Constant(i64, d_w)
    zf = llvm_const(dt, 0.0)
    off: Any = z0
    if plan.stage_m > 0:
        sm = plan.stage_m
        c_sm = ir.Constant(i64, sm)
        with emit_counted_loop(b, z0, t_val, 1, f"{tag}_st") as tv:
            zt, wt = b.gep(z_vec, [b.mul(tv, c_dz)]), b.gep(w_vec, [b.mul(tv, c_dw)])
            ct = b.gep(st_c, [b.mul(tv, ir.Constant(i64, sm * d_z))])
            dtp = b.gep(st_d, [b.mul(tv, ir.Constant(i64, sm * d_w))])
            at = b.gep(ax_out, [b.mul(tv, c_sm)])
            for r in range(sm):
                acc: Any = zf
                for a in range(d_z):
                    acc = b.fadd(
                        acc,
                        b.fmul(
                            b.load(b.gep(ct, [ir.Constant(i64, r * d_z + a)])),
                            b.load(b.gep(zt, [ir.Constant(i64, a)])),
                        ),
                    )
                for i in range(d_w):
                    acc = b.fadd(
                        acc,
                        b.fmul(
                            b.load(b.gep(dtp, [ir.Constant(i64, r * d_w + i)])),
                            b.load(b.gep(wt, [ir.Constant(i64, i)])),
                        ),
                    )
                b.store(acc, b.gep(at, [ir.Constant(i64, r)]))
        off = b.mul(t_val, c_sm)
    if plan.term_m > 0:
        z_end = b.gep(z_vec, [b.mul(t_val, c_dz)])
        for r in range(plan.term_m):
            acc_t: Any = zf
            for a in range(d_z):
                acc_t = b.fadd(
                    acc_t,
                    b.fmul(
                        b.load(b.gep(tm_c, [ir.Constant(i64, r * d_z + a)])),
                        b.load(b.gep(z_end, [ir.Constant(i64, a)])),
                    ),
                )
            b.store(acc_t, b.gep(ax_out, [b.add(off, ir.Constant(i64, r))]))
        off = b.add(off, ir.Constant(i64, plan.term_m))
    if plan.init_m > 0:
        for r in range(plan.init_m):
            acc_i: Any = zf
            for a in range(d_z):
                acc_i = b.fadd(
                    acc_i,
                    b.fmul(
                        b.load(b.gep(in_c, [ir.Constant(i64, r * d_z + a)])),
                        b.load(b.gep(z_vec, [ir.Constant(i64, a)])),
                    ),
                )
            b.store(acc_i, b.gep(ax_out, [b.add(off, ir.Constant(i64, r))]))


def emit_chain_active_grad_and_fold(
    b: Any,
    plan: QPChainPlan,
    t_val: Any,
    tp1_val: Any,
    st_c: Any,
    st_d: Any,
    tm_c: Any,
    in_c: Any,
    ax_in: Any,
    ybar_in: Any,
    l_in: Any,
    u_in: Any,
    y_in: Any,
    act_in: Any,
    aty_z: Any,
    aty_w: Any,
    rho_v: Any,
    tag: str,
) -> None:
    dt, d_z, d_w = plan.dtype, plan.d_z, plan.d_w
    ty, i8, i64 = dtype_to_llvm(dt), ir.IntType(8), ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    c_dz, c_dw = ir.Constant(i64, d_z), ir.Constant(i64, d_w)
    zf, one_f = llvm_const(dt, 0.0), llvm_const(dt, 1.0)
    inv_r = b.fdiv(one_f, rho_v)
    fn = b.function
    emit_vec_fill(b, aty_z, zf, b.mul(tp1_val, c_dz), f"{tag}_zz")
    emit_vec_fill(b, aty_w, zf, b.mul(t_val, c_dw), f"{tag}_zw")

    def _one_row(
        r_idx: Any, c_row: Any, d_row: Any | None, gz_p: Any, gw_p: Any | None, sub: str
    ) -> None:
        w = b.fadd(b.load(b.gep(ax_in, [r_idx])), b.fmul(inv_r, b.load(b.gep(ybar_in, [r_idx]))))
        lv, uv = b.load(b.gep(l_in, [r_idx])), b.load(b.gep(u_in, [r_idx]))
        hi_b, ck_b, lo_b, in_b, ac_b, nx_b = (
            fn.append_basic_block(f"{tag}_{sub}_{s}") for s in ("h", "c", "l", "i", "a", "n")
        )
        b.cbranch(b.fcmp_ordered(">", w, uv), hi_b, ck_b)
        b.position_at_end(hi_b)
        yh_h = b.fmul(rho_v, b.fsub(w, uv))
        b.store(ir.Constant(i8, 1), b.gep(act_in, [r_idx]))
        b.branch(ac_b)
        b.position_at_end(ck_b)
        b.cbranch(b.fcmp_ordered("<", w, lv), lo_b, in_b)
        b.position_at_end(lo_b)
        yh_l = b.fmul(rho_v, b.fsub(w, lv))
        b.store(ir.Constant(i8, -1), b.gep(act_in, [r_idx]))
        b.branch(ac_b)
        b.position_at_end(in_b)
        b.store(ir.Constant(i8, 0), b.gep(act_in, [r_idx]))
        b.store(zf, b.gep(y_in, [r_idx]))
        b.branch(nx_b)
        b.position_at_end(ac_b)
        yh = b.phi(ty)
        yh.add_incoming(yh_h, hi_b)
        yh.add_incoming(yh_l, lo_b)
        b.store(yh, b.gep(y_in, [r_idx]))
        for a in range(d_z):
            gp = b.gep(gz_p, [ir.Constant(i64, a)])
            b.store(b.fadd(b.load(gp), b.fmul(yh, b.load(b.gep(c_row, [ir.Constant(i64, a)])))), gp)
        if d_row is not None and gw_p is not None:
            for i in range(d_w):
                gp = b.gep(gw_p, [ir.Constant(i64, i)])
                b.store(
                    b.fadd(b.load(gp), b.fmul(yh, b.load(b.gep(d_row, [ir.Constant(i64, i)])))), gp
                )
        b.branch(nx_b)
        b.position_at_end(nx_b)

    off: Any = z0
    if plan.stage_m > 0:
        sm = plan.stage_m
        c_sm = ir.Constant(i64, sm)
        with emit_counted_loop(b, z0, t_val, 1, f"{tag}_st") as tv:
            gz = b.gep(aty_z, [b.mul(tv, c_dz)])
            gw = b.gep(aty_w, [b.mul(tv, c_dw)])
            ct = b.gep(st_c, [b.mul(tv, ir.Constant(i64, sm * d_z))])
            dtp = b.gep(st_d, [b.mul(tv, ir.Constant(i64, sm * d_w))])
            r_base = b.mul(tv, c_sm)
            for r in range(sm):
                _one_row(
                    b.add(r_base, ir.Constant(i64, r)),
                    b.gep(ct, [ir.Constant(i64, r * d_z)]),
                    b.gep(dtp, [ir.Constant(i64, r * d_w)]),
                    gz,
                    gw,
                    f"s{r}",
                )
        off = b.mul(t_val, c_sm)
    if plan.term_m > 0:
        gz_e = b.gep(aty_z, [b.mul(t_val, c_dz)])
        for r in range(plan.term_m):
            _one_row(
                b.add(off, ir.Constant(i64, r)),
                b.gep(tm_c, [ir.Constant(i64, r * d_z)]),
                None,
                gz_e,
                None,
                f"t{r}",
            )
        off = b.add(off, ir.Constant(i64, plan.term_m))
    if plan.init_m > 0:
        for r in range(plan.init_m):
            _one_row(
                b.add(off, ir.Constant(i64, r)),
                b.gep(in_c, [ir.Constant(i64, r * d_z)]),
                None,
                aty_z,
                None,
                f"i{r}",
            )


def emit_chain_assemble_hessian(
    b: Any,
    plan: QPChainPlan,
    t_val: Any,
    tp1_val: Any,
    q_base: Any,
    s_base: Any,
    r_base: Any,
    q_work: Any,
    s_work: Any,
    r_work: Any,
    st_c: Any,
    st_d: Any,
    tm_c: Any,
    in_c: Any,
    act_in: Any,
    act_bx_z: Any,
    act_bx_w: Any,
    rho_v: Any,
    tag: str,
) -> None:
    dt, d_z, d_w = plan.dtype, plan.d_z, plan.d_w
    i8, i64 = ir.IntType(8), ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    c_dz, c_dw = ir.Constant(i64, d_z), ir.Constant(i64, d_w)
    c_dz2, c_dw2, c_dzdw = (
        ir.Constant(i64, d_z * d_z), ir.Constant(i64, d_w * d_w), ir.Constant(i64, d_z * d_w)
    )
    zf = llvm_const(dt, 0.0)
    fn = b.function

    emit_vec_copy(b, q_base, q_work, b.mul(tp1_val, c_dz2), f"{tag}_cq")
    emit_vec_copy(b, s_base, s_work, b.mul(t_val, c_dzdw), f"{tag}_cs")
    emit_vec_copy(b, r_base, r_work, b.mul(t_val, c_dw2), f"{tag}_cr")

    with emit_counted_loop(b, z0, tp1_val, 1, f"{tag}_bz") as tv:
        qt = b.gep(q_work, [b.mul(tv, c_dz2)])
        ab = b.gep(act_bx_z, [b.mul(tv, c_dz)])
        for a in range(d_z):
            on = b.icmp_signed("!=", b.load(b.gep(ab, [ir.Constant(i64, a)])), ir.Constant(i8, 0))
            dp = b.gep(qt, [ir.Constant(i64, a * d_z + a)])
            b.store(b.fadd(b.load(dp), b.select(on, rho_v, zf)), dp)
    with emit_counted_loop(b, z0, t_val, 1, f"{tag}_bw") as tv:
        rt = b.gep(r_work, [b.mul(tv, c_dw2)])
        ab = b.gep(act_bx_w, [b.mul(tv, c_dw)])
        for i in range(d_w):
            on = b.icmp_signed("!=", b.load(b.gep(ab, [ir.Constant(i64, i)])), ir.Constant(i8, 0))
            dp = b.gep(rt, [ir.Constant(i64, i * d_w + i)])
            b.store(b.fadd(b.load(dp), b.select(on, rho_v, zf)), dp)

    off: Any = z0
    if plan.stage_m > 0:
        sm = plan.stage_m
        c_sm = ir.Constant(i64, sm)
        with emit_counted_loop(b, z0, t_val, 1, f"{tag}_st") as tv:
            qt = b.gep(q_work, [b.mul(tv, c_dz2)])
            st = b.gep(s_work, [b.mul(tv, c_dzdw)])
            rt = b.gep(r_work, [b.mul(tv, c_dw2)])
            ct = b.gep(st_c, [b.mul(tv, ir.Constant(i64, sm * d_z))])
            dtp = b.gep(st_d, [b.mul(tv, ir.Constant(i64, sm * d_w))])
            rb = b.mul(tv, c_sm)
            for r in range(sm):
                ri = b.add(rb, ir.Constant(i64, r))
                on = b.icmp_signed("!=", b.load(b.gep(act_in, [ri])), ir.Constant(i8, 0))
                db = fn.append_basic_block(f"{tag}_sd{r}")
                nb = fn.append_basic_block(f"{tag}_sn{r}")
                b.cbranch(on, db, nb)
                b.position_at_end(db)
                cv = [b.load(b.gep(ct, [ir.Constant(i64, r * d_z + a)])) for a in range(d_z)]
                dv = [b.load(b.gep(dtp, [ir.Constant(i64, r * d_w + i)])) for i in range(d_w)]
                rcv = [b.fmul(rho_v, v) for v in cv]
                rdv = [b.fmul(rho_v, v) for v in dv]
                for a in range(d_z):
                    for c in range(d_z):
                        p = b.gep(qt, [ir.Constant(i64, a * d_z + c)])
                        b.store(b.fadd(b.load(p), b.fmul(rcv[a], cv[c])), p)
                for i in range(d_w):
                    for a in range(d_z):
                        p = b.gep(st, [ir.Constant(i64, i * d_z + a)])
                        b.store(b.fadd(b.load(p), b.fmul(rdv[i], cv[a])), p)
                    for j in range(d_w):
                        p = b.gep(rt, [ir.Constant(i64, i * d_w + j)])
                        b.store(b.fadd(b.load(p), b.fmul(rdv[i], dv[j])), p)
                b.branch(nb)
                b.position_at_end(nb)
        off = b.mul(t_val, c_sm)
    for m_cnt, c_mat, q_blk, sub in (
        (plan.term_m, tm_c, b.gep(q_work, [b.mul(t_val, c_dz2)]), "tm"),
        (plan.init_m, in_c, q_work, "in"),
    ):
        for r in range(m_cnt):
            ri = b.add(off, ir.Constant(i64, r))
            on = b.icmp_signed("!=", b.load(b.gep(act_in, [ri])), ir.Constant(i8, 0))
            db = fn.append_basic_block(f"{tag}_{sub}d{r}")
            nb = fn.append_basic_block(f"{tag}_{sub}n{r}")
            b.cbranch(on, db, nb)
            b.position_at_end(db)
            cv = [b.load(b.gep(c_mat, [ir.Constant(i64, r * d_z + a)])) for a in range(d_z)]
            rcv = [b.fmul(rho_v, v) for v in cv]
            for a in range(d_z):
                for c in range(d_z):
                    p = b.gep(q_blk, [ir.Constant(i64, a * d_z + c)])
                    b.store(b.fadd(b.load(p), b.fmul(rcv[a], cv[c])), p)
            b.branch(nb)
            b.position_at_end(nb)
        off = b.add(off, ir.Constant(i64, m_cnt))


__all__ = [
    "emit_chain_p_matvec",
    "emit_chain_ineq_ax",
    "emit_chain_active_grad_and_fold",
    "emit_chain_assemble_hessian",
]
