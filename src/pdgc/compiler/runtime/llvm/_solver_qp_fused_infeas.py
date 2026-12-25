from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ._ir_kit import emit_counted_loop
from ._solver_common import emit_is_finite, emit_vec_dot
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_fused_infeas_check_fn(
    module: ir.Module,
    dtype: np.dtype,
    fn_name: str = "__qp_fused_infeas_check",
) -> ir.Function:
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing
    ty, i32, i64 = dtype_to_llvm(dtype), ir.IntType(32), ir.IntType(64)
    tp = ty.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, tp, ty],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    fn.linkage = "internal"
    (
        n_v, m_v, qs, ls, us, lxs, uxs, dx_v, dy_v, dz_v, pdx_v, adx_v, aty_dy, ey_sc, c_sc
    ) = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    f32 = dtype == np.dtype(np.float32)
    z_f, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    eps_inf = llvm_const(dtype, 1e-4 if f32 else 1e-7)
    tiny = llvm_const(dtype, 1e-7 if f32 else 1e-12)
    nz_rel = llvm_const(dtype, 1e-6 if f32 else 1e-11)
    inv_c = b.fdiv(one_f, c_sc)
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    dyn_a, atn_a, sup_a, dxn_a, pdn_a = (b.alloca(ty) for _ in range(5))
    bad_a = b.alloca(ir.IntType(1))
    b.store(z_f, dyn_a)
    with emit_counted_loop(b, 0, m_v, 1, "fi_dym") as iv:
        vy = b.fmul(b.load(b.gep(dy_v, [iv])), b.fmul(b.load(b.gep(ey_sc, [iv])), inv_c))
        b.store(b.call(max_fn, [b.load(dyn_a), b.call(fabs_fn, [vy])]), dyn_a)
    with emit_counted_loop(b, 0, n_v, 1, "fi_dzn") as jv:
        vz = b.fmul(b.load(b.gep(dz_v, [jv])), inv_c)
        b.store(b.call(max_fn, [b.load(dyn_a), b.call(fabs_fn, [vz])]), dyn_a)
    dyn = b.load(dyn_a)
    p_chk, p_sup, d_start, ret_p, ret_d, ret_0 = (
        fn.append_basic_block(s) for s in ("fi_pc", "fi_ps", "fi_ds", "fi_rp", "fi_rd", "fi_r0")
    )
    b.cbranch(b.fcmp_ordered(">", dyn, tiny), p_chk, d_start)

    b.position_at_end(p_chk)
    b.store(z_f, atn_a)
    with emit_counted_loop(b, 0, n_v, 1, "fi_atn") as jv:
        v = b.fmul(b.fadd(b.load(b.gep(aty_dy, [jv])), b.load(b.gep(dz_v, [jv]))), inv_c)
        b.store(b.call(max_fn, [b.load(atn_a), b.call(fabs_fn, [v])]), atn_a)
    b.cbranch(b.fcmp_ordered("<=", b.load(atn_a), b.fmul(eps_inf, dyn)), p_sup, d_start)

    b.position_at_end(p_sup)
    b.store(z_f, sup_a)
    b.store(ir.Constant(ir.IntType(1), 0), bad_a)
    noise = b.fmul(nz_rel, dyn)
    neg_noise = b.fneg(noise)
    with emit_counted_loop(b, 0, m_v, 1, "fi_sy") as iv:
        ei = b.load(b.gep(ey_sc, [iv]))
        inv_e = b.fdiv(one_f, ei)
        v = b.fmul(b.load(b.gep(dy_v, [iv])), b.fmul(ei, inv_c))
        gt_b, lt_c, lt_b, nx_b = (fn.append_basic_block(f"fiy_{s}") for s in ("g", "lc", "l", "n"))
        b.cbranch(b.fcmp_ordered(">", v, noise), gt_b, lt_c)
        b.position_at_end(gt_b)
        uv_s = b.load(b.gep(us, [iv]))
        fin_u = emit_is_finite(b, module, uv_s, dtype)
        uv = b.fmul(uv_s, inv_e)
        b.store(b.select(fin_u, b.fadd(b.load(sup_a), b.fmul(uv, v)), b.load(sup_a)), sup_a)
        b.store(b.select(fin_u, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
        b.branch(nx_b)
        b.position_at_end(lt_c)
        b.cbranch(b.fcmp_ordered("<", v, neg_noise), lt_b, nx_b)
        b.position_at_end(lt_b)
        lv_s = b.load(b.gep(ls, [iv]))
        fin_l = emit_is_finite(b, module, lv_s, dtype)
        lv = b.fmul(lv_s, inv_e)
        b.store(b.select(fin_l, b.fadd(b.load(sup_a), b.fmul(lv, v)), b.load(sup_a)), sup_a)
        b.store(b.select(fin_l, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
        b.branch(nx_b)
        b.position_at_end(nx_b)

    with emit_counted_loop(b, 0, n_v, 1, "fi_sz") as jv:
        v = b.fmul(b.load(b.gep(dz_v, [jv])), inv_c)
        gt_b, lt_c, lt_b, nx_b = (fn.append_basic_block(f"fiz_{s}") for s in ("g", "lc", "l", "n"))
        b.cbranch(b.fcmp_ordered(">", v, noise), gt_b, lt_c)
        b.position_at_end(gt_b)
        uv = b.load(b.gep(uxs, [jv]))
        fin_u = emit_is_finite(b, module, uv, dtype)
        b.store(b.select(fin_u, b.fadd(b.load(sup_a), b.fmul(uv, v)), b.load(sup_a)), sup_a)
        b.store(b.select(fin_u, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
        b.branch(nx_b)
        b.position_at_end(lt_c)
        b.cbranch(b.fcmp_ordered("<", v, neg_noise), lt_b, nx_b)
        b.position_at_end(lt_b)
        lv = b.load(b.gep(lxs, [jv]))
        fin_l = emit_is_finite(b, module, lv, dtype)
        b.store(b.select(fin_l, b.fadd(b.load(sup_a), b.fmul(lv, v)), b.load(sup_a)), sup_a)
        b.store(b.select(fin_l, b.load(bad_a), ir.Constant(ir.IntType(1), 1)), bad_a)
        b.branch(nx_b)
        b.position_at_end(nx_b)

    p_ok = b.and_(
        b.not_(b.load(bad_a)), b.fcmp_ordered("<", b.load(sup_a), b.fneg(b.fmul(eps_inf, dyn)))
    )
    b.cbranch(p_ok, ret_p, d_start)

    b.position_at_end(d_start)
    b.store(z_f, dxn_a)
    with emit_counted_loop(b, 0, n_v, 1, "fi_dxn") as jv:
        vx = b.load(b.gep(dx_v, [jv]))
        b.store(b.call(max_fn, [b.load(dxn_a), b.call(fabs_fn, [vx])]), dxn_a)
    dxn = b.load(dxn_a)
    d_chk, d_rec = fn.append_basic_block("fi_dc"), fn.append_basic_block("fi_dr")
    b.cbranch(b.fcmp_ordered(">", dxn, tiny), d_chk, ret_0)

    b.position_at_end(d_chk)
    b.store(z_f, pdn_a)
    with emit_counted_loop(b, 0, n_v, 1, "fi_pdn") as jv:
        vp = b.fmul(b.load(b.gep(pdx_v, [jv])), inv_c)
        b.store(b.call(max_fn, [b.load(pdn_a), b.call(fabs_fn, [vp])]), pdn_a)
    qdx = b.fmul(emit_vec_dot(b, qs, dx_v, n_v, dtype, "fi_qdx"), inv_c)
    d_tol = b.fmul(eps_inf, dxn)
    d_ok1 = b.and_(
        b.fcmp_ordered("<=", b.load(pdn_a), d_tol), b.fcmp_ordered("<", qdx, b.fneg(d_tol))
    )
    b.cbranch(d_ok1, d_rec, ret_0)

    b.position_at_end(d_rec)
    b.store(ir.Constant(ir.IntType(1), 0), bad_a)
    neg_dtol = b.fneg(d_tol)
    with emit_counted_loop(b, 0, m_v, 1, "fi_rm") as iv:
        ad = b.fdiv(b.load(b.gep(adx_v, [iv])), b.load(b.gep(ey_sc, [iv])))
        bad_u = b.and_(
            emit_is_finite(b, module, b.load(b.gep(us, [iv])), dtype),
            b.fcmp_ordered(">", ad, d_tol),
        )
        bad_l = b.and_(
            emit_is_finite(b, module, b.load(b.gep(ls, [iv])), dtype),
            b.fcmp_ordered("<", ad, neg_dtol),
        )
        b.store(b.or_(b.load(bad_a), b.or_(bad_u, bad_l)), bad_a)
    with emit_counted_loop(b, 0, n_v, 1, "fi_rn") as jv:
        xd = b.load(b.gep(dx_v, [jv]))
        bad_u = b.and_(
            emit_is_finite(b, module, b.load(b.gep(uxs, [jv])), dtype),
            b.fcmp_ordered(">", xd, d_tol),
        )
        bad_l = b.and_(
            emit_is_finite(b, module, b.load(b.gep(lxs, [jv])), dtype),
            b.fcmp_ordered("<", xd, neg_dtol),
        )
        b.store(b.or_(b.load(bad_a), b.or_(bad_u, bad_l)), bad_a)
    b.cbranch(b.not_(b.load(bad_a)), ret_d, ret_0)

    for bb, code in ((ret_p, 2), (ret_d, 3), (ret_0, 0)):
        b.position_at_end(bb)
        b.ret(ir.Constant(i32, code))
    return fn


__all__ = ["emit_fused_infeas_check_fn"]
