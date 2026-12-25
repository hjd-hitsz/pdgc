from __future__ import annotations

from collections.abc import Callable
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.pytree import FlatLayout, PyTreeDef
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from . import _solver_common as _sc
from ._solver_line_search import emit_strong_wolfe_or_armijo
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def bfgs_workspace_bytes(
    fg_ir: KernelIR, flat_layout: FlatLayout, dim_values: dict[SymDim, int]
) -> int:
    n, esz = flat_layout.total_elems(dim_values), flat_layout.dtype.itemsize
    cur = 0
    for cnt in (n, n, n, n, n, n, n, n * n):
        cur = _sc.align64_int(cur) + cnt * esz
    _, ows = WorkspacePlan(fg_ir.workspaces).resolve(dim_values)
    return _sc.align64_int(_sc.align64_int(cur) + ows)


def batched_bfgs_workspace_bytes(
    fg_ir: KernelIR, batch_dim: SymDim, local_dim: int,
    dtype: np.dtype, dim_values: dict[SymDim, int],
) -> int:
    m, esz = int(dim_values[batch_dim]), dtype.itemsize
    single = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((int(local_dim),))], [dtype])
    return _sc.align64_int(
        _sc.align64_int(m * esz) + bfgs_workspace_bytes(fg_ir, single, {**dim_values, batch_dim: 1})
    )


def _loop(b: Any, n_val: Any, tag: str, body: Callable[[Any], Any]) -> None:
    i64, fn, pre = ir.IntType(64), b.function, b.block
    c_bb, b_bb, d_bb = (fn.append_basic_block(f"{tag}_{s}") for s in ("c", "b", "d"))
    b.branch(c_bb)
    b.position_at_end(c_bb)
    iv = b.phi(i64)
    iv.add_incoming(ir.Constant(i64, 0), pre)
    b.cbranch(b.icmp_signed("<", iv, n_val), b_bb, d_bb)
    b.position_at_end(b_bb)
    body(iv)
    iv.add_incoming(b.add(iv, ir.Constant(i64, 1)), b.block)
    b.branch(c_bb)
    b.position_at_end(d_bb)


def _if(b: Any, cond: Any, tag: str, then_fn: Callable[[], Any]) -> None:
    fn = b.function
    t_bb, d_bb = fn.append_basic_block(f"{tag}_t"), fn.append_basic_block(f"{tag}_d")
    b.cbranch(cond, t_bb, d_bb)
    b.position_at_end(t_bb)
    then_fn()
    if not b.block.is_terminated:
        b.branch(d_bb)
    b.position_at_end(d_bb)


def _emit_bfgs_ops(
    module: ir.Module, dtype: np.dtype
) -> tuple[ir.Function, ir.Function, ir.Function]:
    ty, i8, i64 = dtype_to_llvm(dtype), ir.IntType(8), ir.IntType(64)
    tp, i8p = ty.as_pointer(), i8.as_pointer()
    zf, one_f = llvm_const(dtype, 0.0), llvm_const(dtype, 1.0)
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    fn_eye = ir.Function(module, ir.FunctionType(ir.VoidType(), [i64, tp, ty]), "__bfgs_eye")
    fn_mv = ir.Function(module, ir.FunctionType(ir.VoidType(), [i64, tp, tp, tp, ty]), "__bfgs_mv")
    fn_upd = ir.Function(module, ir.FunctionType(ty, [i64, tp, tp, tp, tp, i8p]), "__bfgs_upd")
    for fn_i in (fn_eye, fn_mv, fn_upd):
        fn_i.linkage = "internal"
    n_e, h_e, sc_e = fn_eye.args
    b: Any = ir.IRBuilder(fn_eye.append_basic_block("entry"))
    _loop(b, n_e, "ei", lambda iv: _loop(b, n_e, "ej", lambda jv: b.store(
        b.select(b.icmp_signed("==", iv, jv), sc_e, zf), b.gep(h_e, [b.add(b.mul(iv, n_e), jv)]),
    )))
    b.ret_void()
    n_m, h_m, x_m, out_m, al_m = fn_mv.args
    bm: Any = ir.IRBuilder(fn_mv.append_basic_block("entry"))
    _loop(bm, n_m, "mi", lambda iv: bm.store(
        bm.fmul(al_m, _sc.emit_vec_dot(bm, bm.gep(h_m, [bm.mul(iv, n_m)]), x_m, n_m, dtype, "mv")),
        bm.gep(out_m, [iv]),
    ))
    bm.ret_void()
    n_u, h_u, s_u, y_u, v_u, sc_p = fn_upd.args
    bu: Any = ir.IRBuilder(fn_upd.append_basic_block("entry"))
    sy = _sc.emit_vec_dot(bu, s_u, y_u, n_u, dtype, "usy")
    ss = _sc.emit_vec_dot(bu, s_u, s_u, n_u, dtype, "uss")
    yy = _sc.emit_vec_dot(bu, y_u, y_u, n_u, dtype, "uyy")
    th = bu.fmul(llvm_const(dtype, 1e-12), bu.call(sqrt_fn, [bu.fmul(ss, yy)]))

    def do_upd() -> None:
        need = bu.and_(
            bu.icmp_signed("==", bu.load(sc_p), ir.Constant(i8, 0)),
            bu.fcmp_ordered(">", yy, llvm_const(dtype, 1e-30)),
        )
        _if(bu, need, "usc", lambda: bu.call(fn_eye, [n_u, h_u, bu.fdiv(sy, yy)]))
        bu.store(ir.Constant(i8, 1), sc_p)
        bu.call(fn_mv, [n_u, h_u, y_u, v_u, one_f])
        rho = bu.fdiv(one_f, sy)
        yv = _sc.emit_vec_dot(bu, y_u, v_u, n_u, dtype, "yv")
        c_ss = bu.fmul(rho, bu.fadd(one_f, bu.fmul(rho, yv)))
        def row_u(iv: Any) -> None:
            row, si, vi = bu.mul(iv, n_u), bu.load(bu.gep(s_u, [iv])), bu.load(bu.gep(v_u, [iv]))
            _loop(bu, n_u, "uj", lambda jv: bu.store(bu.fsub(
                bu.fadd(
                    bu.load(bu.gep(h_u, [bu.add(row, jv)])),
                    bu.fmul(c_ss, bu.fmul(si, bu.load(bu.gep(s_u, [jv])))),
                ),
                bu.fmul(rho, bu.fadd(
                    bu.fmul(si, bu.load(bu.gep(v_u, [jv]))),
                    bu.fmul(vi, bu.load(bu.gep(s_u, [jv]))),
                )),
            ), bu.gep(h_u, [bu.add(row, jv)])))
        _loop(bu, n_u, "ui", row_u)
    _if(bu, bu.fcmp_ordered(">", sy, th), "uc", do_upd)
    bu.ret(ss)
    return fn_eye, fn_mv, fn_upd


def emit_bfgs_fn(
    module: ir.Module, fg_fn: ir.Function, fg_ir: KernelIR, flat_layout: FlatLayout,
    *, entry_name: str = "vectro_bfgs_solve", has_bounds: bool = False,
    use_strong_wolfe: bool = True, internal: bool = False,
) -> ir.Function:
    dtype = flat_layout.dtype
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    n_blk, n_ex = len(flat_layout.blocks), len(fg_ir.inputs) - len(flat_layout.blocks)
    fn_eye, fn_mv, fn_upd = _emit_bfgs_ops(module, dtype)

    fnty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, tp, tp, i8p, i64,
         i32, f64, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    if internal:
        fn.linkage = "internal"
    sym_a, ex_a, x_p, lb_p, ub_p, ws_a, ws_b, max_it, gtol_a, ftol_a, xtol_a, stats_p = fn.args
    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    f_sl, fc_a, gn_a, fn_a, dg_a = (b.alloca(ty) for _ in range(5))
    in_p, out_p = b.alloca(i8p, size=max(n_blk + n_ex, 1)), b.alloca(i8p, size=max(1 + n_blk, 1))
    it_a, fev_a, uc_a, sc_a, rc_a, err_a = (
        b.alloca(i64), b.alloca(i64), b.alloca(i64), b.alloca(i8), b.alloca(i32), b.alloca(i32)
    )
    ls_a = (
        b.alloca(ty), b.alloca(ty), b.alloca(ty), b.alloca(ty),
        b.alloca(ty), b.alloca(ty), b.alloca(ty),
    )
    svals = {s: b.load(b.gep(sym_a, [ir.Constant(i64, i)])) for i, s in enumerate(fg_ir.sym_dims)}
    n_v = _sc.emit_dim_expr(b, flat_layout.total_size, svals)
    boffs = [_sc.emit_dim_expr(b, blk.offset_expr, svals) for blk in flat_layout.blocks]
    cur, ptrs = z0, []
    for cnt in (n_v, n_v, n_v, n_v, n_v, n_v, n_v, b.mul(n_v, n_v)):
        sp, cur = _sc.emit_ws_slice(b, ws_a, cur, cnt, dtype)
        ptrs.append(sp)
    g_p, xn_p, gn_p, d_p, s_p, y_p, v_p, h_p = ptrs
    cur = _sc.emit_align64(b, cur)
    ows, ows_b = b.gep(ws_a, [cur]), b.sub(ws_b, cur)
    f32 = dtype == np.dtype(np.float32)
    gtol, ftol, xtol = (b.fptrunc(v, ty) if f32 else v for v in (gtol_a, ftol_a, xtol_a))
    zf, one_f, m1_f = (llvm_const(dtype, v) for v in (0.0, 1.0, -1.0))
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    bnd_st = ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    fabs_fn = module.declare_intrinsic("llvm.fabs", [ty])
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    def mask_dir(vec_p: Any, tag: str, gsign: bool) -> None:
        if has_bounds:
            lo_c, hi_c = (">", "<") if gsign else ("<", ">")
            def ms(iv: Any) -> None:
                xv, vv = b.load(b.gep(x_p, [iv])), b.load(b.gep(vec_p, [iv]))
                lv, uv = b.load(b.gep(lb_p, [iv])), b.load(b.gep(ub_p, [iv]))
                blk = b.or_(
                    b.and_(b.fcmp_ordered("<=", xv, lv), b.fcmp_ordered(lo_c, vv, zf)),
                    b.and_(b.fcmp_ordered(">=", xv, uv), b.fcmp_ordered(hi_c, vv, zf)),
                )
                b.store(b.select(blk, zf, vv), b.gep(vec_p, [iv]))
            _loop(b, n_v, tag, ms)
    for sl, val in ((it_a, z0), (fev_a, z0), (uc_a, z0), (sc_a, ir.Constant(i8, 0)),
                    (fc_a, zf), (gn_a, zf), (rc_a, ir.Constant(i32, 3))):
        b.store(val, sl)
    fin_bb, err_bb, ws_ok = (fn.append_basic_block(s) for s in ("fin", "err", "wsok"))
    b.cbranch(b.icmp_signed("<", ows_b, z0), fin_bb, ws_ok)
    b.position_at_end(err_bb)
    is_b = b.icmp_signed("==", b.load(err_a), bnd_st)
    b.store(b.select(is_b, ir.Constant(i32, 4), ir.Constant(i32, 3)), rc_a)
    b.branch(fin_bb)
    b.position_at_end(ws_ok)
    if has_bounds:
        _sc.emit_vec_clamp(b, module, x_p, lb_p, ub_p, n_v, dtype, "bcl")
    st0, f0 = _sc.emit_call_fg(
        b, fg_fn, flat_layout, boffs, sym_a, ex_a, n_ex, x_p, f_sl, g_p, in_p, out_p, ows, ows_b
    )
    for sl, val in ((fev_a, z1), (err_a, st0), (fc_a, f0)):
        b.store(val, sl)
    b.call(fn_eye, [n_v, h_p, one_f])
    iok, lc, cv, cm, mx, lb_bb = (
        fn.append_basic_block(s) for s in ("iok", "lc", "cv", "cm", "mx", "lb")
    )
    ok0 = b.and_(b.icmp_signed("==", st0, ok_st), _sc.emit_is_finite(b, module, f0, dtype))
    b.cbranch(ok0, iok, err_bb)
    b.position_at_end(iok)
    gn0 = _sc.emit_proj_grad_norm(b, module, x_p, g_p, lb_p, ub_p, n_v, dtype, has_bounds, "g0")
    b.store(gn0, gn_a)
    b.branch(lc)
    b.position_at_end(lc)
    cit, cgn = b.load(it_a), b.load(gn_a)
    b.cbranch(b.fcmp_ordered("<=", cgn, gtol), cv, cm)
    b.position_at_end(cm)
    b.cbranch(b.icmp_signed("<", cit, b.sext(max_it, i64)), lb_bb, mx)
    b.position_at_end(lb_bb)
    if has_bounds:
        _sc.emit_vec_copy(b, g_p, s_p, n_v, "cgm")
        mask_dir(s_p, "mg", True)
    b.call(fn_mv, [n_v, h_p, s_p if has_bounds else g_p, d_p, m1_f])
    mask_dir(d_p, "md1", False)
    dg_v = _sc.emit_vec_dot(b, d_p, g_p, n_v, dtype, "dg0")
    b.store(dg_v, dg_a)
    _if(b, b.fcmp_ordered(">=", dg_v, zf), "dr", lambda: (
        b.call(fn_eye, [n_v, h_p, one_f]), b.store(z0, uc_a), b.store(ir.Constant(i8, 0), sc_a),
        _sc.emit_vec_scale(b, d_p, g_p, m1_f, n_v, "sd"), mask_dir(d_p, "md2", False),
        b.store(_sc.emit_vec_dot(b, d_p, g_p, n_v, dtype, "dg1"), dg_a),
    ))
    f_cur, dg_cur = b.load(fc_a), b.load(dg_a)
    lsa, lsf = fn.append_basic_block("lsa"), fn.append_basic_block("lsf")
    emit_strong_wolfe_or_armijo(
        b, module, fg_fn, flat_layout, boffs, sym_a, ex_a, n_ex, n_v, dtype, has_bounds,
        use_strong_wolfe, x_p, g_p, d_p, s_p, xn_p, gn_p, lb_p, ub_p, f_sl, in_p, out_p,
        ows, ows_b, f_cur, dg_cur, uc_a, fev_a, fn_a, err_a, lsa, lsf, err_bb, ls_a,
    )
    b.position_at_end(lsa)
    f_new = b.load(fn_a)
    _sc.emit_vec_sub(b, s_p, xn_p, x_p, n_v, "sv")
    _sc.emit_vec_sub(b, y_p, gn_p, g_p, n_v, "yv")
    if has_bounds:
        _loop(b, n_v, "my", lambda iv: b.store(b.select(
            b.fcmp_ordered("==", b.load(b.gep(s_p, [iv])), zf), zf, b.load(b.gep(y_p, [iv])),
        ), b.gep(y_p, [iv])))
    ss = b.call(fn_upd, [n_v, h_p, s_p, y_p, v_p, sc_a])
    _sc.emit_vec_copy(b, xn_p, x_p, n_v, "cpx")
    _sc.emit_vec_copy(b, gn_p, g_p, n_v, "cpg")
    gn_n = _sc.emit_proj_grad_norm(b, module, x_p, g_p, lb_p, ub_p, n_v, dtype, has_bounds, "gn")
    for sl, val in ((uc_a, z1), (fc_a, f_new), (it_a, b.add(cit, z1)), (gn_a, gn_n)):
        b.store(val, sl)
    dx_n = b.call(sqrt_fn, [ss])
    x_n = b.call(sqrt_fn, [_sc.emit_vec_dot(b, x_p, x_p, n_v, dtype, "xn")])
    df_v = b.call(fabs_fn, [b.fsub(f_cur, f_new)])
    sx = b.and_(
        b.fcmp_ordered(">", xtol, zf), b.fcmp_ordered("<=", dx_n, b.fmul(xtol, b.fadd(one_f, x_n)))
    )
    sf = b.and_(
        b.fcmp_ordered(">", ftol, zf),
        b.fcmp_ordered("<=", df_v, b.fmul(ftol, b.fadd(one_f, b.call(fabs_fn, [f_new])))),
    )
    b.cbranch(b.or_(sx, sf), cv, lc)
    for bb_t, c_t in ((cv, 0), (mx, 1), (lsf, 2)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, c_t), rc_a)
        b.branch(fin_bb)
    b.position_at_end(fin_bb)
    f_o, g_o = b.load(fc_a), b.load(gn_a)
    s_vals = (
        b.fpext(f_o, f64) if f32 else f_o, b.fpext(g_o, f64) if f32 else g_o,
        b.sitofp(b.load(it_a), f64), b.sitofp(b.load(fev_a), f64),
    )
    for i_s, v_s in enumerate(s_vals):
        b.store(v_s, b.gep(stats_p, [ir.Constant(i64, i_s)]))
    b.ret(b.load(rc_a))
    return fn


def emit_bfgs_module(
    fg_ir: KernelIR, flat_layout: FlatLayout, *, entry_name: str = "vectro_bfgs_solve",
    has_bounds: bool = False, use_strong_wolfe: bool = True,
) -> ir.Module:
    mod = ir.Module(name=f"vectro_{entry_name}")
    fg_fn = emit_kernel_into_module(mod, fg_ir, fn_name="__oracle_fg", internal=True)
    emit_bfgs_fn(mod, fg_fn, fg_ir, flat_layout, entry_name=entry_name,
                 has_bounds=has_bounds, use_strong_wolfe=use_strong_wolfe, internal=False)
    return mod


def emit_batched_bfgs_module(
    fg_ir: KernelIR, batch_dim: SymDim, local_dim: int,
    *, entry_name: str = "vectro_batched_bfgs_solve", range_entry_name: str | None = None,
) -> ir.Module:
    dtype, n, n_ex = fg_ir.inputs[0].dtype, int(local_dim), len(fg_ir.inputs) - 1
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    single = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((n,))], [dtype])
    module = ir.Module(name=f"vectro_{entry_name}")
    fg_fn = emit_kernel_into_module(module, fg_ir, fn_name="__oracle_bfg", internal=True)
    one_fn = emit_bfgs_fn(module, fg_fn, fg_ir, single, entry_name="__bfgs_one",
                          has_bounds=False, use_strong_wolfe=False, internal=True)
    rng_ty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64, i32, f64, f64.as_pointer(), i64, i64],
    )
    rfn = ir.Function(module, rng_ty, name=range_entry_name or f"{entry_name}_range")
    sym_a, ex_a, x_p, ws_a, ws_b, max_it, tol_a, stats_p, b_start, b_end = rfn.args
    b: Any = ir.IRBuilder(rfn.append_basic_block("entry"))
    z0, z1, c_n = ir.Constant(i64, 0), ir.Constant(i64, 1), ir.Constant(i64, n)
    zf64 = ir.Constant(f64, 0.0)
    lsym = b.alloca(i64, size=max(len(fg_ir.sym_dims), 1))
    ex_i, dummy, s_st, rc_a = (
        b.alloca(i8p, size=max(n_ex, 1)), b.alloca(ty), b.alloca(f64, size=4), b.alloca(i32)
    )
    sf_a, mgn_a, mit_a, fev_a = (b.alloca(f64) for _ in range(4))
    svals = {s: b.load(b.gep(sym_a, [ir.Constant(i64, i)])) for i, s in enumerate(fg_ir.sym_dims)}
    for i, sym in enumerate(fg_ir.sym_dims):
        b.store(z1 if sym == batch_dim else svals[sym], b.gep(lsym, [ir.Constant(i64, i)]))
    b_idx = fg_ir.sym_dims.index(batch_dim)
    chunk = b.sub(b_end, b_start)
    f_p, cur = _sc.emit_ws_slice(b, ws_a, z0, chunk, dtype)
    cur = _sc.emit_align64(b, cur)
    in_ws, in_ws_b = b.gep(ws_a, [cur]), b.sub(ws_b, cur)
    strides: list[Any | None] = []
    for sp in fg_ir.inputs[1:]:
        st: Any | None = None
        if sp.shape.batch_dims and sp.shape.batch_dims[0] == batch_dim:
            st = ir.Constant(i64, sp.shape.inner_size * sp.dtype.itemsize)
            for bd in sp.shape.batch_dims[1:]:
                st = b.mul(st, svals[bd] if isinstance(bd, SymDim) else ir.Constant(i64, int(bd)))
        strides.append(st)
    for sl, val in ((sf_a, zf64), (mgn_a, zf64), (mit_a, zf64), (fev_a, zf64),
                    (rc_a, ir.Constant(i32, 0))):
        b.store(val, sl)
    max64 = module.declare_intrinsic("llvm.maxnum", [f64], ir.FunctionType(f64, [f64, f64]))
    f32 = dtype == np.dtype(np.float32)
    def run_sample(iv: Any) -> None:
        idx = b.add(b_start, iv)
        for p, st_p in enumerate(strides):
            ep = b.load(b.gep(ex_a, [ir.Constant(i64, p)]))
            off_ep = b.gep(ep, [b.mul(idx, st_p)]) if st_p is not None else ep
            b.store(off_ep, b.gep(ex_i, [ir.Constant(i64, p)]))
        rc_i = b.call(one_fn, [
            lsym, ex_i, b.gep(x_p, [b.mul(idx, c_n)]), dummy, dummy,
            in_ws, in_ws_b, max_it, tol_a, zf64, zf64, s_st,
        ])
        fi = b.load(b.gep(s_st, [z0]))
        b.store(b.fptrunc(fi, ty) if f32 else fi, b.gep(f_p, [iv]))
        b.store(b.fadd(b.load(sf_a), fi), sf_a)
        b.store(b.call(max64, [b.load(mgn_a), b.load(b.gep(s_st, [z1]))]), mgn_a)
        b.store(b.call(max64, [b.load(mit_a), b.load(b.gep(s_st, [ir.Constant(i64, 2)]))]), mit_a)
        b.store(b.fadd(b.load(fev_a), b.load(b.gep(s_st, [ir.Constant(i64, 3)]))), fev_a)
        b.store(b.select(b.icmp_signed(">", rc_i, b.load(rc_a)), rc_i, b.load(rc_a)), rc_a)
    _if(b, b.icmp_signed(">", chunk, z0), "nz", lambda: _loop(b, chunk, "bi", run_sample))
    for i_s, sl in enumerate((sf_a, mgn_a, mit_a, fev_a)):
        b.store(b.load(sl), b.gep(stats_p, [ir.Constant(i64, i_s)]))
    b.ret(b.load(rc_a))
    full_ty = ir.FunctionType(
        i32, [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64, i32, f64, f64.as_pointer()]
    )
    ffn = ir.Function(module, full_ty, name=entry_name)
    fb: Any = ir.IRBuilder(ffn.append_basic_block("entry"))
    fb.ret(fb.call(rfn, [*ffn.args, z0, fb.load(fb.gep(ffn.args[0], [ir.Constant(i64, b_idx)]))]))
    return module


__all__ = [
    "bfgs_workspace_bytes", "batched_bfgs_workspace_bytes",
    "emit_bfgs_fn", "emit_bfgs_module", "emit_batched_bfgs_module",
]
