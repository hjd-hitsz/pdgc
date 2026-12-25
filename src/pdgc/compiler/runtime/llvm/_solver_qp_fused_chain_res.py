from __future__ import annotations

from typing import Any

import llvmlite.ir as ir

from ...passes._qp_plan_types import QPChainPlan
from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_chain_kkt_residuals(
    b: Any,
    mod: ir.Module,
    plan: QPChainPlan,
    t_val: Any,
    nz_v: Any,
    n_v: Any,
    m_in: Any,
    ws: dict[str, Any],
    sig_v: Any,
    del_v: Any,
    include_prox: bool,
    tg: str,
) -> tuple[Any, Any, Any, Any, Any]:
    dt, dz, dw = plan.dtype, plan.d_z, plan.d_w
    ty, i64 = dtype_to_llvm(dt), ir.IntType(64)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_dz, c_dw = ir.Constant(i64, dz), ir.Constant(i64, dw)
    c_dz2, c_dzdw = ir.Constant(i64, dz * dz), ir.Constant(i64, dz * dw)
    zf = llvm_const(dt, 0.0)
    fabs_fn = mod.declare_intrinsic("llvm.fabs", [ty])
    max_fn = mod.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = mod.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))

    z_cur, w_cur = ws["xs"], b.gep(ws["xs"], [nz_v])
    z_bar, w_bar = ws["xbar"], b.gep(ws["xbar"], [nz_v])
    pz_p, pw_p = ws["px"], b.gep(ws["px"], [nz_v])
    q_vec_p, r_vec_p = ws["q_all"], b.gep(ws["q_all"], [nz_v])
    aty_z, aty_w = ws["aty"], b.gep(ws["aty"], [nz_v])
    rz_p, rw_p = ws["rx"], b.gep(ws["rx"], [nz_v])

    pr_a, cp_a, dr_a, ps_a, ds_a = (b.alloca(ty) for _ in range(5))
    for sl in (pr_a, cp_a, dr_a, ps_a, ds_a):
        b.store(zf, sl)

    with emit_counted_loop(b, z0, t_val, 1, f"{tg}_rz") as tv:
        zt, zbt = b.gep(z_cur, [b.mul(tv, c_dz)]), b.gep(z_bar, [b.mul(tv, c_dz)])
        pzt, qt = b.gep(pz_p, [b.mul(tv, c_dz)]), b.gep(q_vec_p, [b.mul(tv, c_dz)])
        azt, zst = b.gep(aty_z, [b.mul(tv, c_dz)]), b.gep(ws["zs"], [b.mul(tv, c_dz)])
        rzt = b.gep(rz_p, [b.mul(tv, c_dz)])
        nut = b.gep(ws["nu"], [b.mul(tv, c_dz)])
        nutp1 = b.gep(ws["nu"], [b.mul(b.add(tv, z1), c_dz)])
        ft = b.gep(ws["f_mat"], [b.mul(tv, c_dz2)])
        fix_b = ir.Constant(ir.IntType(1), 1 if plan.fix_z0 else 0)
        has_nt = b.or_(b.icmp_signed(">", tv, z0), fix_b)
        for a in range(dz):
            ftn: Any = zf
            for r in range(dz):
                f_ra = b.load(b.gep(ft, [ir.Constant(i64, r * dz + a)]))
                ftn = b.fadd(ftn, b.fmul(f_ra, b.load(b.gep(nutp1, [ir.Constant(i64, r)]))))
            nt_v = b.select(has_nt, b.load(b.gep(nut, [ir.Constant(i64, a)])), zf)
            eq_g = b.fsub(nt_v, ftn)
            p_v = b.load(b.gep(pzt, [ir.Constant(i64, a)]))
            q_v = b.load(b.gep(qt, [ir.Constant(i64, a)]))
            in_g = b.load(b.gep(azt, [ir.Constant(i64, a)]))
            bx_g = b.load(b.gep(zst, [ir.Constant(i64, a)]))
            rv = b.fadd(b.fadd(p_v, q_v), b.fadd(eq_g, b.fadd(in_g, bx_g)))
            if include_prox:
                dz_a = b.fsub(
                    b.load(b.gep(zt, [ir.Constant(i64, a)])),
                    b.load(b.gep(zbt, [ir.Constant(i64, a)])),
                )
                rv = b.fadd(rv, b.fmul(sig_v, dz_a))
            b.store(rv, b.gep(rzt, [ir.Constant(i64, a)]))
            b.store(b.call(max_fn, [b.load(dr_a), b.call(fabs_fn, [rv])]), dr_a)
            if not include_prox:
                m1 = b.call(max_fn, [b.call(fabs_fn, [p_v]), b.call(fabs_fn, [q_v])])
                eg_in = b.call(fabs_fn, [b.fadd(eq_g, in_g)])
                m2 = b.call(max_fn, [eg_in, b.call(fabs_fn, [bx_g])])
                b.store(b.call(max_fn, [b.load(ds_a), b.call(max_fn, [m1, m2])]), ds_a)

        wt, wbt = b.gep(w_cur, [b.mul(tv, c_dw)]), b.gep(w_bar, [b.mul(tv, c_dw)])
        pwt, rvt = b.gep(pw_p, [b.mul(tv, c_dw)]), b.gep(r_vec_p, [b.mul(tv, c_dw)])
        awt = b.gep(aty_w, [b.mul(tv, c_dw)])
        zsw = b.gep(ws["zs"], [b.add(nz_v, b.mul(tv, c_dw))])
        rwt = b.gep(rw_p, [b.mul(tv, c_dw)])
        gt = b.gep(ws["g_mat"], [b.mul(tv, c_dzdw)])
        for i in range(dw):
            gtn: Any = zf
            for r in range(dz):
                g_ri = b.load(b.gep(gt, [ir.Constant(i64, r * dw + i)]))
                gtn = b.fadd(gtn, b.fmul(g_ri, b.load(b.gep(nutp1, [ir.Constant(i64, r)]))))
            eq_g = b.fneg(gtn)
            p_v = b.load(b.gep(pwt, [ir.Constant(i64, i)]))
            q_v = b.load(b.gep(rvt, [ir.Constant(i64, i)]))
            in_g = b.load(b.gep(awt, [ir.Constant(i64, i)]))
            bx_g = b.load(b.gep(zsw, [ir.Constant(i64, i)]))
            rv = b.fadd(b.fadd(p_v, q_v), b.fadd(eq_g, b.fadd(in_g, bx_g)))
            if include_prox:
                dw_i = b.fsub(
                    b.load(b.gep(wt, [ir.Constant(i64, i)])),
                    b.load(b.gep(wbt, [ir.Constant(i64, i)])),
                )
                rv = b.fadd(rv, b.fmul(sig_v, dw_i))
            b.store(rv, b.gep(rwt, [ir.Constant(i64, i)]))
            b.store(b.call(max_fn, [b.load(dr_a), b.call(fabs_fn, [rv])]), dr_a)
            if not include_prox:
                m1 = b.call(max_fn, [b.call(fabs_fn, [p_v]), b.call(fabs_fn, [q_v])])
                eg_in = b.call(fabs_fn, [b.fadd(eq_g, in_g)])
                m2 = b.call(max_fn, [eg_in, b.call(fabs_fn, [bx_g])])
                b.store(b.call(max_fn, [b.load(ds_a), b.call(max_fn, [m1, m2])]), ds_a)

    ze, zbe = b.gep(z_cur, [b.mul(t_val, c_dz)]), b.gep(z_bar, [b.mul(t_val, c_dz)])
    pze, qe = b.gep(pz_p, [b.mul(t_val, c_dz)]), b.gep(q_vec_p, [b.mul(t_val, c_dz)])
    aze, zse = b.gep(aty_z, [b.mul(t_val, c_dz)]), b.gep(ws["zs"], [b.mul(t_val, c_dz)])
    rze, nue = b.gep(rz_p, [b.mul(t_val, c_dz)]), b.gep(ws["nu"], [b.mul(t_val, c_dz)])
    fix_b = ir.Constant(ir.IntType(1), 1 if plan.fix_z0 else 0)
    has_ne = b.or_(b.icmp_signed(">", t_val, z0), fix_b)
    for a in range(dz):
        nt_v = b.select(has_ne, b.load(b.gep(nue, [ir.Constant(i64, a)])), zf)
        p_v = b.load(b.gep(pze, [ir.Constant(i64, a)]))
        q_v = b.load(b.gep(qe, [ir.Constant(i64, a)]))
        in_g = b.load(b.gep(aze, [ir.Constant(i64, a)]))
        bx_g = b.load(b.gep(zse, [ir.Constant(i64, a)]))
        rv = b.fadd(b.fadd(p_v, q_v), b.fadd(nt_v, b.fadd(in_g, bx_g)))
        if include_prox:
            dz_e = b.fsub(
                b.load(b.gep(ze, [ir.Constant(i64, a)])),
                b.load(b.gep(zbe, [ir.Constant(i64, a)])),
            )
            rv = b.fadd(rv, b.fmul(sig_v, dz_e))
        b.store(rv, b.gep(rze, [ir.Constant(i64, a)]))
        b.store(b.call(max_fn, [b.load(dr_a), b.call(fabs_fn, [rv])]), dr_a)
        if not include_prox:
            m1 = b.call(max_fn, [b.call(fabs_fn, [p_v]), b.call(fabs_fn, [q_v])])
            m2 = b.call(max_fn, [b.call(fabs_fn, [b.fadd(nt_v, in_g)]), b.call(fabs_fn, [bx_g])])
            b.store(b.call(max_fn, [b.load(ds_a), b.call(max_fn, [m1, m2])]), ds_a)

    for a in range(dz):
        if plan.fix_z0:
            z0_a = b.load(b.gep(z_cur, [ir.Constant(i64, a)]))
            zi_a = b.load(b.gep(ws["z_init"], [ir.Constant(i64, a)]))
            df = b.fsub(z0_a, zi_a)
            if include_prox:
                dn0 = b.fsub(
                    b.load(b.gep(ws["nu"], [ir.Constant(i64, a)])),
                    b.load(b.gep(ws["nubar"], [ir.Constant(i64, a)])),
                )
                rn = b.fsub(df, b.fmul(del_v, dn0))
            else:
                rn = df
                sc0 = b.call(max_fn, [b.call(fabs_fn, [z0_a]), b.call(fabs_fn, [zi_a])])
                b.store(b.call(max_fn, [b.load(ps_a), sc0]), ps_a)
        else:
            rn = zf
        b.store(rn, b.gep(ws["r_nu"], [ir.Constant(i64, a)]))
        b.store(b.fneg(rn), b.gep(ws["neg_r_nu"], [ir.Constant(i64, a)]))
        b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [rn])]), pr_a)

    with emit_counted_loop(b, z0, t_val, 1, f"{tg}_rn") as tv:
        zt = b.gep(z_cur, [b.mul(tv, c_dz)])
        ztp1 = b.gep(z_cur, [b.mul(b.add(tv, z1), c_dz)])
        wt = b.gep(w_cur, [b.mul(tv, c_dw)])
        ft = b.gep(ws["f_mat"], [b.mul(tv, c_dz2)])
        gt = b.gep(ws["g_mat"], [b.mul(tv, c_dzdw)])
        ct = b.gep(ws["c_vec"], [b.mul(tv, c_dz)])
        nutp1 = b.gep(ws["nu"], [b.mul(b.add(tv, z1), c_dz)])
        nbtp1 = b.gep(ws["nubar"], [b.mul(b.add(tv, z1), c_dz)])
        rnt = b.gep(ws["r_nu"], [b.mul(b.add(tv, z1), c_dz)])
        nrnt = b.gep(ws["neg_r_nu"], [b.mul(b.add(tv, z1), c_dz)])
        for a in range(dz):
            acc: Any = b.load(b.gep(ct, [ir.Constant(i64, a)]))
            for c in range(dz):
                f_ac = b.load(b.gep(ft, [ir.Constant(i64, a * dz + c)]))
                acc = b.fadd(acc, b.fmul(f_ac, b.load(b.gep(zt, [ir.Constant(i64, c)]))))
            for i in range(dw):
                g_ai = b.load(b.gep(gt, [ir.Constant(i64, a * dw + i)]))
                acc = b.fadd(acc, b.fmul(g_ai, b.load(b.gep(wt, [ir.Constant(i64, i)]))))
            z1a = b.load(b.gep(ztp1, [ir.Constant(i64, a)]))
            df = b.fsub(z1a, acc)
            if include_prox:
                dnt = b.fsub(
                    b.load(b.gep(nutp1, [ir.Constant(i64, a)])),
                    b.load(b.gep(nbtp1, [ir.Constant(i64, a)])),
                )
                rn = b.fsub(df, b.fmul(del_v, dnt))
            else:
                rn = df
                sc_t = b.call(max_fn, [b.call(fabs_fn, [z1a]), b.call(fabs_fn, [acc])])
                b.store(b.call(max_fn, [b.load(ps_a), sc_t]), ps_a)
            b.store(rn, b.gep(rnt, [ir.Constant(i64, a)]))
            b.store(b.fneg(rn), b.gep(nrnt, [ir.Constant(i64, a)]))
            b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [rn])]), pr_a)

    if not include_prox:
        for cnt, val_p, mul_p, lo_p, hi_p, sub in (
            (m_in, ws["ax_in"], ws["y_in"], ws["l_in"], ws["u_in"], "ci"),
            (n_v, ws["xs"], ws["zs"], ws["lx_all"], ws["ux_all"], "cb"),
        ):
            with emit_counted_loop(b, z0, cnt, 1, f"{tg}_{sub}") as kv:
                xv, yv = b.load(b.gep(val_p, [kv])), b.load(b.gep(mul_p, [kv]))
                lv, uv = b.load(b.gep(lo_p, [kv])), b.load(b.gep(hi_p, [kv]))
                px = b.call(min_fn, [b.call(max_fn, [xv, lv]), uv])
                b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [b.fsub(xv, px)])]), pr_a)
                sc_v = b.call(max_fn, [b.call(fabs_fn, [xv]), b.call(fabs_fn, [px])])
                b.store(b.call(max_fn, [b.load(ps_a), sc_v]), ps_a)
                pxy = b.call(min_fn, [b.call(max_fn, [b.fadd(xv, yv), lv]), uv])
                b.store(b.call(max_fn, [b.load(cp_a), b.call(fabs_fn, [b.fsub(xv, pxy)])]), cp_a)
    return b.load(pr_a), b.load(cp_a), b.load(dr_a), b.load(ps_a), b.load(ds_a)


def emit_chain_y_io(
    b: Any,
    mod: ir.Module,
    plan: QPChainPlan,
    t_val: Any,
    tp1_val: Any,
    m_st: Any,
    m_st_tm: Any,
    eq_len: Any,
    ws: dict[str, Any],
    y_io: Any,
    act_in_out: Any | None,
    *,
    unpack: bool,
) -> None:
    dt, dz = plan.dtype, plan.d_z
    i8, i64 = ir.IntType(8), ir.IntType(64)
    z0, c_dz = ir.Constant(i64, 0), ir.Constant(i64, dz)
    zf = llvm_const(dt, 0.0)
    dyn_y_off = z0 if plan.dyn_leaf_first else (c_dz if plan.fix_z0 else z0)
    init_y_off = b.mul(t_val, c_dz) if plan.dyn_leaf_first else z0
    s_dyn_f = llvm_const(dt, float(plan.sign_dyn))
    s_init_f = llvm_const(dt, float(plan.sign_init))

    if unpack:
        with emit_counted_loop(b, z0, b.mul(t_val, c_dz), 1, "wyd") as k:
            v = b.load(b.gep(y_io, [b.add(dyn_y_off, k)]))
            vv = b.select(emit_is_finite(b, mod, v, dt), b.fmul(s_dyn_f, v), zf)
            b.store(vv, b.gep(ws["nu"], [b.add(c_dz, k)]))
        if plan.fix_z0:
            with emit_counted_loop(b, z0, c_dz, 1, "wyi") as k:
                v = b.load(b.gep(y_io, [b.add(init_y_off, k)]))
                vv = b.select(emit_is_finite(b, mod, v, dt), b.fmul(s_init_f, v), zf)
                b.store(vv, b.gep(ws["nu"], [k]))
    else:
        assert act_in_out is not None
        with emit_counted_loop(b, z0, b.mul(t_val, c_dz), 1, "oyd") as k:
            nv = b.load(b.gep(ws["nu"], [b.add(c_dz, k)]))
            b.store(b.fmul(s_dyn_f, nv), b.gep(y_io, [b.add(dyn_y_off, k)]))
            b.store(ir.Constant(i8, 2), b.gep(act_in_out, [b.add(dyn_y_off, k)]))
        if plan.fix_z0:
            with emit_counted_loop(b, z0, c_dz, 1, "oyi") as k:
                nv = b.load(b.gep(ws["nu"], [k]))
                b.store(b.fmul(s_init_f, nv), b.gep(y_io, [b.add(init_y_off, k)]))
                b.store(ir.Constant(i8, 2), b.gep(act_in_out, [b.add(init_y_off, k)]))

    def _xfer(si: Any, di: Any) -> None:
        if unpack:
            v = b.load(b.gep(y_io, [di]))
            b.store(b.select(emit_is_finite(b, mod, v, dt), v, zf), b.gep(ws["y_in"], [si]))
        else:
            assert act_in_out is not None
            b.store(b.load(b.gep(ws["y_in"], [si])), b.gep(y_io, [di]))
            b.store(b.load(b.gep(ws["act_in"], [si])), b.gep(act_in_out, [di]))

    pf = "uy" if unpack else "oy"
    y_u_off: Any = eq_len
    st_col = tm_col = in_col = 0
    for ch in plan.ineq_channels:
        r_d = ch.rows_per_item
        if ch.kind in ("stage", "vertex_z"):
            with emit_counted_loop(b, z0, t_val, 1, f"{pf}s_{ch.orig_leaf_idx}") as tv:
                st_b = b.mul(tv, ir.Constant(i64, plan.stage_m))
                u_b = b.add(y_u_off, b.mul(tv, ir.Constant(i64, r_d)))
                for r in range(r_d):
                    si = b.add(st_b, ir.Constant(i64, st_col + r))
                    _xfer(si, b.add(u_b, ir.Constant(i64, r)))
            st_col += r_d
            if ch.kind == "vertex_z":
                u_e = b.add(y_u_off, b.mul(t_val, ir.Constant(i64, r_d)))
                for r in range(r_d):
                    si = b.add(m_st, ir.Constant(i64, tm_col + r))
                    _xfer(si, b.add(u_e, ir.Constant(i64, r)))
                tm_col += r_d
                y_u_off = b.add(y_u_off, b.mul(tp1_val, ir.Constant(i64, r_d)))
            else:
                y_u_off = b.add(y_u_off, b.mul(t_val, ir.Constant(i64, r_d)))
        elif ch.kind == "term_z":
            for r in range(r_d):
                si = b.add(m_st, ir.Constant(i64, tm_col + r))
                _xfer(si, b.add(y_u_off, ir.Constant(i64, r)))
            tm_col += r_d
            y_u_off = b.add(y_u_off, ir.Constant(i64, r_d))
        else:
            for r in range(r_d):
                si = b.add(m_st_tm, ir.Constant(i64, in_col + r))
                _xfer(si, b.add(y_u_off, ir.Constant(i64, r)))
            in_col += r_d
            y_u_off = b.add(y_u_off, ir.Constant(i64, r_d))


__all__ = ["emit_chain_kkt_residuals", "emit_chain_y_io"]
