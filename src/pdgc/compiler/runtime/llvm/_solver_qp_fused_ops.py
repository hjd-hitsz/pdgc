from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ...passes._qp_plan_types import QPLocalConTerm
from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_fill
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_load_idx64(b: Any, theta_ptrs: Any, theta_pos: int, idx_dtype: np.dtype, off: Any) -> Any:
    i64 = ir.IntType(64)
    raw_p = b.load(b.gep(theta_ptrs, [ir.Constant(i64, theta_pos)]))
    if idx_dtype == np.dtype(np.int32):
        p32 = b.bitcast(raw_p, ir.IntType(32).as_pointer())
        return b.sext(b.load(b.gep(p32, [off])), i64)
    p64 = b.bitcast(raw_p, i64.as_pointer())
    return b.load(b.gep(p64, [off]))


def emit_term_block_indices(
    b: Any,
    term: QPLocalConTerm,
    e_var: Any,
    v_val: Any,
    theta_ptrs: Any,
) -> list[Any]:
    i64 = ir.IntType(64)
    blks: list[Any] = []
    for acc, (tpos, idt) in zip(term.accesses, term.acc_theta_info):
        if acc.kind == "direct":
            blks.append(e_var)
        elif acc.kind == "gather" and acc.idx_kind == "const":
            blks.append(ir.Constant(i64, acc.const_index))
        elif acc.kind == "gather" and acc.idx_kind == "from_end":
            blks.append(b.add(v_val, ir.Constant(i64, acc.const_index)))
        elif acc.kind == "gather" and acc.idx_kind == "input":
            assert tpos is not None and idt is not None
            nb = acc.num_blocks
            base_off = (
                b.mul(e_var, ir.Constant(i64, nb))
                if term.batch_dim is not None
                else ir.Constant(i64, 0)
            )
            for p in range(nb):
                off_p = b.add(base_off, ir.Constant(i64, p))
                blks.append(emit_load_idx64(b, theta_ptrs, tpos, idt, off_p))
        else:
            assert tpos is not None and idt is not None
            b_off = e_var if term.batch_dim is not None else ir.Constant(i64, 0)
            base_v = emit_load_idx64(b, theta_ptrs, tpos, idt, b_off)
            for w in range(acc.width):
                blks.append(b.add(base_v, ir.Constant(i64, acc.offset + w)))
    return blks


def emit_local_ineqs_ax(
    b: Any,
    terms: Sequence[QPLocalConTerm],
    e_counts: Sequence[Any],
    a_ptrs: Sequence[Any],
    x_ptr: Any,
    ax_out: Any,
    d_x: int,
    v_val: Any,
    theta_ptrs: Any,
    dtype: np.dtype,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    c_dx = ir.Constant(i64, d_x)
    zf = llvm_const(dtype, 0.0)
    row_base: Any = z0
    for t, e_cnt, a_p in zip(terms, e_counts, a_ptrs):
        c_r = ir.Constant(i64, t.res_dim)
        c_rld = ir.Constant(i64, t.res_dim * t.local_dim)
        with emit_counted_loop(b, z0, e_cnt, 1, f"{tag}_t{t.term_index}") as ev:
            blks = emit_term_block_indices(b, t, ev, v_val, theta_ptrs)
            x_loc = [
                b.load(b.gep(x_ptr, [b.add(b.mul(blk, c_dx), ir.Constant(i64, c))]))
                for blk in blks
                for c in range(d_x)
            ]
            ae_base = b.mul(ev, c_rld)
            re_base = b.add(row_base, b.mul(ev, c_r))
            for r in range(t.res_dim):
                ar_off = b.add(ae_base, ir.Constant(i64, r * t.local_dim))
                acc: Any = zf
                for u in range(t.local_dim):
                    av = b.load(b.gep(a_p, [b.add(ar_off, ir.Constant(i64, u))]))
                    acc = b.fadd(acc, b.fmul(av, x_loc[u]))
                b.store(acc, b.gep(ax_out, [b.add(re_base, ir.Constant(i64, r))]))
        row_base = b.add(row_base, b.mul(e_cnt, c_r))


def emit_local_ineqs_active_grad(
    b: Any,
    terms: Sequence[QPLocalConTerm],
    e_counts: Sequence[Any],
    a_ptrs: Sequence[Any],
    ax_p: Any,
    ybar_p: Any,
    l_p: Any,
    u_p: Any,
    yhat_p: Any,
    act_p: Any,
    aty_p: Any,
    rho_v: Any,
    d_x: int,
    v_val: Any,
    theta_ptrs: Any,
    dtype: np.dtype,
    tag: str,
    *,
    zero_aty: bool = True,
) -> None:
    i8, i64 = ir.IntType(8), ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    c_dx = ir.Constant(i64, d_x)
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    inv_rho = b.fdiv(one_f, rho_v)
    fn = b.function
    if zero_aty:
        emit_vec_fill(b, aty_p, zf, b.mul(v_val, c_dx), f"{tag}_z")
    row_base: Any = z0
    for t, e_cnt, a_p in zip(terms, e_counts, a_ptrs):
        c_r = ir.Constant(i64, t.res_dim)
        c_rld = ir.Constant(i64, t.res_dim * t.local_dim)
        with emit_counted_loop(b, z0, e_cnt, 1, f"{tag}_t{t.term_index}") as ev:
            blks = emit_term_block_indices(b, t, ev, v_val, theta_ptrs)
            ae_base = b.mul(ev, c_rld)
            re_base = b.add(row_base, b.mul(ev, c_r))
            for r in range(t.res_dim):
                r_idx = b.add(re_base, ir.Constant(i64, r))
                w = b.fadd(
                    b.load(b.gep(ax_p, [r_idx])),
                    b.fmul(inv_rho, b.load(b.gep(ybar_p, [r_idx]))),
                )
                lv, uv = b.load(b.gep(l_p, [r_idx])), b.load(b.gep(u_p, [r_idx]))
                hi_bb = fn.append_basic_block(f"{tag}_h_{t.term_index}_{r}")
                ck_bb = fn.append_basic_block(f"{tag}_c_{t.term_index}_{r}")
                lo_bb = fn.append_basic_block(f"{tag}_l_{t.term_index}_{r}")
                in_bb = fn.append_basic_block(f"{tag}_i_{t.term_index}_{r}")
                ac_bb = fn.append_basic_block(f"{tag}_a_{t.term_index}_{r}")
                nx_bb = fn.append_basic_block(f"{tag}_n_{t.term_index}_{r}")
                b.cbranch(b.fcmp_ordered(">", w, uv), hi_bb, ck_bb)
                b.position_at_end(hi_bb)
                yh_h = b.fmul(rho_v, b.fsub(w, uv))
                b.store(ir.Constant(i8, 1), b.gep(act_p, [r_idx]))
                b.branch(ac_bb)
                b.position_at_end(ck_bb)
                b.cbranch(b.fcmp_ordered("<", w, lv), lo_bb, in_bb)
                b.position_at_end(lo_bb)
                yh_l = b.fmul(rho_v, b.fsub(w, lv))
                b.store(ir.Constant(i8, -1), b.gep(act_p, [r_idx]))
                b.branch(ac_bb)
                b.position_at_end(in_bb)
                b.store(ir.Constant(i8, 0), b.gep(act_p, [r_idx]))
                b.store(zf, b.gep(yhat_p, [r_idx]))
                b.branch(nx_bb)
                b.position_at_end(ac_bb)
                yh = b.phi(dtype_to_llvm(dtype))
                yh.add_incoming(yh_h, hi_bb)
                yh.add_incoming(yh_l, lo_bb)
                b.store(yh, b.gep(yhat_p, [r_idx]))
                ar_off = b.add(ae_base, ir.Constant(i64, r * t.local_dim))
                for p_b, blk in enumerate(blks):
                    b_base = b.mul(blk, c_dx)
                    for c in range(d_x):
                        u = p_b * d_x + c
                        av = b.load(b.gep(a_p, [b.add(ar_off, ir.Constant(i64, u))]))
                        gp = b.gep(aty_p, [b.add(b_base, ir.Constant(i64, c))])
                        b.store(b.fadd(b.load(gp), b.fmul(yh, av)), gp)
                b.branch(nx_bb)
                b.position_at_end(nx_bb)
        row_base = b.add(row_base, b.mul(e_cnt, c_r))


def emit_local_ineqs_at_vec(
    b: Any,
    terms: Sequence[QPLocalConTerm],
    e_counts: Sequence[Any],
    a_ptrs: Sequence[Any],
    y_p: Any,
    aty_p: Any,
    d_x: int,
    v_val: Any,
    theta_ptrs: Any,
    dtype: np.dtype,
    tag: str,
    *,
    zero_aty: bool = True,
) -> None:
    i64 = ir.IntType(64)
    z0, c_dx = ir.Constant(i64, 0), ir.Constant(i64, d_x)
    zf = llvm_const(dtype, 0.0)
    if zero_aty:
        emit_vec_fill(b, aty_p, zf, b.mul(v_val, c_dx), f"{tag}_z")
    row_base: Any = z0
    for t, e_cnt, a_p in zip(terms, e_counts, a_ptrs):
        c_r = ir.Constant(i64, t.res_dim)
        c_rld = ir.Constant(i64, t.res_dim * t.local_dim)
        with emit_counted_loop(b, z0, e_cnt, 1, f"{tag}_t{t.term_index}") as ev:
            blks = emit_term_block_indices(b, t, ev, v_val, theta_ptrs)
            ae_base = b.mul(ev, c_rld)
            re_base = b.add(row_base, b.mul(ev, c_r))
            for r in range(t.res_dim):
                yv = b.load(b.gep(y_p, [b.add(re_base, ir.Constant(i64, r))]))
                ar_off = b.add(ae_base, ir.Constant(i64, r * t.local_dim))
                for p_b, blk in enumerate(blks):
                    b_base = b.mul(blk, c_dx)
                    for c in range(d_x):
                        u = p_b * d_x + c
                        av = b.load(b.gep(a_p, [b.add(ar_off, ir.Constant(i64, u))]))
                        gp = b.gep(aty_p, [b.add(b_base, ir.Constant(i64, c))])
                        b.store(b.fadd(b.load(gp), b.fmul(yv, av)), gp)
        row_base = b.add(row_base, b.mul(e_cnt, c_r))


def emit_box_active_update(
    b: Any,
    n_v: Any,
    x_p: Any,
    zbar_p: Any,
    lx_p: Any,
    ux_p: Any,
    zhat_p: Any,
    act_bx_p: Any,
    rho_v: Any,
    dtype: np.dtype,
    tag: str,
) -> None:
    i8, i64 = ir.IntType(8), ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    inv_r = b.fdiv(one_f, rho_v)
    fn = b.function
    with emit_counted_loop(b, z0, n_v, 1, tag) as jv:
        wx = b.fadd(b.load(b.gep(x_p, [jv])), b.fmul(inv_r, b.load(b.gep(zbar_p, [jv]))))
        lxj, uxj = b.load(b.gep(lx_p, [jv])), b.load(b.gep(ux_p, [jv]))
        fx_b, c1_b, hi_b, c2_b, lo_b, zr_b, nx_b = (
            fn.append_basic_block(f"{tag}_{s}") for s in ("f", "1", "h", "2", "l", "z", "n")
        )
        b.cbranch(b.fcmp_ordered("==", lxj, uxj), fx_b, c1_b)
        b.position_at_end(fx_b)
        b.store(ir.Constant(i8, 2), b.gep(act_bx_p, [jv]))
        b.store(b.fmul(rho_v, b.fsub(wx, lxj)), b.gep(zhat_p, [jv]))
        b.branch(nx_b)
        b.position_at_end(c1_b)
        b.cbranch(b.fcmp_ordered(">", wx, uxj), hi_b, c2_b)
        b.position_at_end(hi_b)
        b.store(ir.Constant(i8, 1), b.gep(act_bx_p, [jv]))
        b.store(b.fmul(rho_v, b.fsub(wx, uxj)), b.gep(zhat_p, [jv]))
        b.branch(nx_b)
        b.position_at_end(c2_b)
        b.cbranch(b.fcmp_ordered("<", wx, lxj), lo_b, zr_b)
        b.position_at_end(lo_b)
        b.store(ir.Constant(i8, -1), b.gep(act_bx_p, [jv]))
        b.store(b.fmul(rho_v, b.fsub(wx, lxj)), b.gep(zhat_p, [jv]))
        b.branch(nx_b)
        b.position_at_end(zr_b)
        b.store(ir.Constant(i8, 0), b.gep(act_bx_p, [jv]))
        b.store(zf, b.gep(zhat_p, [jv]))
        b.branch(nx_b)
        b.position_at_end(nx_b)


def emit_validate_bounds_loop(
    b: Any,
    module: ir.Module,
    n_v: Any,
    m_v: Any,
    l_p: Any,
    u_p: Any,
    lx_p: Any,
    ux_p: Any,
    dtype: np.dtype,
    bad_bb: ir.Block,
    tag: str,
) -> None:
    i64 = ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    fn = b.function
    for cnt, lp, up, sub in ((m_v, l_p, u_p, "m"), (n_v, lx_p, ux_p, "n")):
        with emit_counted_loop(b, z0, cnt, 1, f"{tag}_{sub}") as iv:
            lv, uv = b.load(b.gep(lp, [iv])), b.load(b.gep(up, [iv]))
            inf_eq = b.and_(
                b.fcmp_ordered("==", lv, uv), b.not_(emit_is_finite(b, module, lv, dtype))
            )
            bad = b.or_(
                b.or_(b.fcmp_unordered("uno", lv, uv), b.fcmp_ordered(">", lv, uv)), inf_eq
            )
            ok_b = fn.append_basic_block(f"{tag}_{sub}_ok")
            b.cbranch(bad, bad_bb, ok_b)
            b.position_at_end(ok_b)


def emit_fused_residuals_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_fused_residuals",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i64 = dtype_to_llvm(dtype), ir.IntType(64)
    tp = ty.as_pointer()
    fnty = ir.FunctionType(
        ir.VoidType(),
        [i64, i64, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, ty, tp],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    fn.linkage = "internal"
    (
        n_v, m_v, xs, ys, zs, px_s, ax_s, aty_s, qs, ls, us, lxs, uxs, ey_sc, c_sc, res_out
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    inv_c = b.fdiv(one_f, c_sc)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))
    min_fn = module.declare_intrinsic("llvm.minnum", [ty], ir.FunctionType(ty, [ty, ty]))
    pr_a, cp_a, dr_a, ps_a, ds_a = (b.alloca(ty) for _ in range(5))
    for slot in (pr_a, cp_a, dr_a, ps_a, ds_a):
        b.store(z_f, slot)

    with emit_counted_loop(b, 0, m_v, 1, "fr_m") as iv:
        ei = b.load(b.gep(ey_sc, [iv]))
        inv_e = b.fdiv(one_f, ei)
        ax_u = b.fmul(b.load(b.gep(ax_s, [iv])), inv_e)
        ls_v, us_v = b.load(b.gep(ls, [iv])), b.load(b.gep(us, [iv]))
        l_u = b.select(emit_is_finite(b, module, ls_v, dtype), b.fmul(ls_v, inv_e), ls_v)
        u_u = b.select(emit_is_finite(b, module, us_v, dtype), b.fmul(us_v, inv_e), us_v)
        p_ax = b.call(min_fn, [b.call(max_fn, [ax_u, l_u]), u_u])
        b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [b.fsub(ax_u, p_ax)])]), pr_a)
        sc_m = b.call(max_fn, [b.call(fabs_fn, [ax_u]), b.call(fabs_fn, [p_ax])])
        b.store(b.call(max_fn, [b.load(ps_a), sc_m]), ps_a)
        y_u = b.fmul(b.load(b.gep(ys, [iv])), b.fmul(ei, inv_c))
        p_ay = b.call(min_fn, [b.call(max_fn, [b.fadd(ax_u, y_u), l_u]), u_u])
        b.store(b.call(max_fn, [b.load(cp_a), b.call(fabs_fn, [b.fsub(ax_u, p_ay)])]), cp_a)

    with emit_counted_loop(b, 0, n_v, 1, "fr_n") as jv:
        x_u = b.load(b.gep(xs, [jv]))
        lx_u, ux_u = b.load(b.gep(lxs, [jv])), b.load(b.gep(uxs, [jv]))
        p_x = b.call(min_fn, [b.call(max_fn, [x_u, lx_u]), ux_u])
        b.store(b.call(max_fn, [b.load(pr_a), b.call(fabs_fn, [b.fsub(x_u, p_x)])]), pr_a)
        sc_n = b.call(max_fn, [b.call(fabs_fn, [x_u]), b.call(fabs_fn, [p_x])])
        b.store(b.call(max_fn, [b.load(ps_a), sc_n]), ps_a)
        z_u = b.fmul(b.load(b.gep(zs, [jv])), inv_c)
        p_xz = b.call(min_fn, [b.call(max_fn, [b.fadd(x_u, z_u), lx_u]), ux_u])
        b.store(b.call(max_fn, [b.load(cp_a), b.call(fabs_fn, [b.fsub(x_u, p_xz)])]), cp_a)
        px_u = b.fmul(b.load(b.gep(px_s, [jv])), inv_c)
        q_u = b.fmul(b.load(b.gep(qs, [jv])), inv_c)
        aty_u = b.fmul(b.load(b.gep(aty_s, [jv])), inv_c)
        rd = b.fadd(b.fadd(px_u, q_u), b.fadd(aty_u, z_u))
        b.store(b.call(max_fn, [b.load(dr_a), b.call(fabs_fn, [rd])]), dr_a)
        m1 = b.call(max_fn, [b.call(fabs_fn, [px_u]), b.call(fabs_fn, [q_u])])
        m2 = b.call(max_fn, [b.call(fabs_fn, [aty_u]), b.call(fabs_fn, [z_u])])
        b.store(b.call(max_fn, [b.load(ds_a), b.call(max_fn, [m1, m2])]), ds_a)

    for idx, slot in enumerate((pr_a, cp_a, dr_a, ps_a, ds_a)):
        b.store(b.load(slot), b.gep(res_out, [ir.Constant(i64, idx)]))
    b.ret_void()
    return fn


__all__ = [
    "emit_load_idx64",
    "emit_term_block_indices",
    "emit_local_ineqs_ax",
    "emit_local_ineqs_active_grad",
    "emit_local_ineqs_at_vec",
    "emit_box_active_update",
    "emit_validate_bounds_loop",
    "emit_fused_residuals_fn",
]
