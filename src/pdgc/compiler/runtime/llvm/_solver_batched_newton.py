from __future__ import annotations

from collections.abc import Callable
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from ....typing.shapes import SymDim
from ...ir.kernel_ir import KernelIR
from ..abi import KernelStatus, WorkspacePlan
from . import _solver_common as _sc
from ._linalg_emit import emit_cholesky_inline, emit_lu_solve_inline, emit_trsm_inline
from .kernel_emit import emit_kernel_into_module
from .scalar_emit import dtype_to_llvm, llvm_const


def batched_newton_workspace_bytes(
    oracle_ir: KernelIR, batch_dim: SymDim, local_dim: int,
    dtype: np.dtype, dim_values: dict[SymDim, int],
) -> int:
    b_len, n, esz = int(dim_values[batch_dim]), int(local_dim), dtype.itemsize
    has_obj = len(oracle_ir.outputs) == 3
    counts = (
        (b_len, b_len * n, b_len * n * n, b_len * n, b_len * n, b_len, b_len, b_len)
        if has_obj else (b_len * n, b_len * n * n)
    )
    cursor = 0
    for cnt in counts:
        cursor = _sc.align64_int(cursor) + cnt * esz
    if has_obj:
        cursor = _sc.align64_int(cursor) + b_len
    _, oracle_ws = WorkspacePlan(oracle_ir.workspaces).resolve(dim_values)
    return _sc.align64_int(_sc.align64_int(cursor) + oracle_ws)


def batched_newton_single_workspace_bytes(
    oracle_ir: KernelIR,
    batch_dim: SymDim,
    local_dim: int,
    dtype: np.dtype,
    dim_values: dict[SymDim, int],
) -> int:
    n, esz = int(local_dim), np.dtype(dtype).itemsize
    has_obj = len(oracle_ir.outputs) == 3
    counts = (
        (1, n, n * n, n, n, n * n, n * n, n, n)
        if has_obj
        else (n, n * n, n * n, n, n)
    )
    cursor = 0
    for cnt in counts:
        cursor = _sc.align64_int(cursor) + cnt * esz
    _, oracle_ws = WorkspacePlan(oracle_ir.workspaces).resolve({**dim_values, batch_dim: 1})
    return _sc.align64_int(_sc.align64_int(cursor) + oracle_ws)


def _loop(b: Any, n_val: Any, tag: str, body: Callable[[Any], None]) -> None:
    i64 = ir.IntType(64)
    fn, pre = b.function, b.block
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


def _emit_damped_spd_step(
    b: Any, module: ir.Module, hb_ptr: Any, gb_ptr: Any, db_ptr: Any,
    scratch: tuple[Any, Any, Any, Any], slots: tuple[Any, Any, Any],
    n: int, dtype: np.dtype, init_damp: Any, tag: str,
) -> Any:
    h_reg, l_work, y_work, neg_g = scratch
    reg_a, att_a, dg_a = slots
    i32, i64, ty = ir.IntType(32), ir.IntType(64), dtype_to_llvm(dtype)
    fn, c_n, c_nn = b.function, ir.Constant(i64, n), ir.Constant(i64, n * n)
    zero_f, min_reg, ten_f = (llvm_const(dtype, v) for v in (0.0, 1e-6, 10.0))
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    _sc.emit_vec_scale(b, neg_g, gb_ptr, llvm_const(dtype, -1.0), c_n, f"{tag}_ng")
    b.store(init_damp, reg_a)
    b.store(ir.Constant(i32, 0), att_a)
    att_c, att_b, ok_bb, chol_fail, fallback, done = (
        fn.append_basic_block(f"{tag}_{s}") for s in ("ac", "ab", "ok", "cf", "fb", "dn")
    )
    b.branch(att_c)
    b.position_at_end(att_c)
    att_v = b.load(att_a)
    b.cbranch(b.icmp_signed("<", att_v, ir.Constant(i32, 12)), att_b, fallback)

    b.position_at_end(att_b)
    _sc.emit_vec_copy(b, hb_ptr, h_reg, c_nn, f"{tag}_cp")
    reg_v = b.load(reg_a)
    for d_i in range(n):
        dp = b.gep(h_reg, [ir.Constant(i64, d_i * n + d_i)])
        b.store(b.fadd(b.load(dp), reg_v), dp)
    emit_cholesky_inline(b, module, h_reg, l_work, n, dtype, chol_fail, f"{tag}_ch")
    emit_trsm_inline(b, l_work, neg_g, y_work, n, 1, dtype, True, False, f"{tag}_tf")
    emit_trsm_inline(b, l_work, y_work, db_ptr, n, 1, dtype, True, True, f"{tag}_tb")
    dg_v = _sc.emit_vec_dot(b, gb_ptr, db_ptr, c_n, dtype, f"{tag}_dg")
    ok_d = b.and_(_sc.emit_is_finite(b, module, dg_v, dtype), b.fcmp_ordered("<", dg_v, zero_f))
    b.cbranch(ok_d, ok_bb, chol_fail)

    b.position_at_end(ok_bb)
    b.store(dg_v, dg_a)
    b.branch(done)
    b.position_at_end(chol_fail)
    b.store(b.call(max_fn, [b.fmul(b.load(reg_a), ten_f), min_reg]), reg_a)
    b.store(b.add(att_v, ir.Constant(i32, 1)), att_a)
    b.branch(att_c)
    b.position_at_end(fallback)
    _sc.emit_vec_copy(b, neg_g, db_ptr, c_n, f"{tag}_sd")
    b.store(_sc.emit_vec_dot(b, gb_ptr, db_ptr, c_n, dtype, f"{tag}_dgf"), dg_a)
    b.branch(done)
    b.position_at_end(done)
    return b.load(dg_a)


def emit_batched_newton_module(
    oracle_ir: KernelIR, batch_dim: SymDim, local_dim: int,
    *, entry_name: str = "pdgc_batched_newton_solve", range_entry_name: str | None = None,
) -> ir.Module:
    if len(oracle_ir.outputs) not in (2, 3):
        raise PDGCCompileError(
            f"Batched Newton oracle must have 2 or 3 outputs, got {len(oracle_ir.outputs)}"
        )
    has_obj = len(oracle_ir.outputs) == 3
    dtype = oracle_ir.inputs[0].dtype
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    n, n_ex = int(local_dim), len(oracle_ir.inputs) - 1
    rng_name = range_entry_name if range_entry_name is not None else f"{entry_name}_range"
    module = ir.Module(name=f"pdgc_{entry_name}")
    oracle_fn = emit_kernel_into_module(module, oracle_ir, fn_name="__oracle_bn", internal=True)

    rng_ty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64,
         i32, f64, f64, f64.as_pointer(), i64, i64],
    )
    rfn = ir.Function(module, rng_ty, name=rng_name)
    (
        sym_arg, extra_arg, x_ptr, ws_arg, ws_bytes,
        max_iter_arg, tol_arg, damping_arg, stats_ptr, b_start, b_end,
    ) = rfn.args

    b: Any = ir.IRBuilder(rfn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_n, c_nn = ir.Constant(i64, n), ir.Constant(i64, n * n)

    loc_sym = b.alloca(i64, size=max(len(oracle_ir.sym_dims), 1))
    in_ptrs = b.alloca(i8p, size=max(1 + n_ex, 1))
    out_ptrs = b.alloca(i8p, size=len(oracle_ir.outputs))
    h_reg, l_work = b.alloca(ty, size=max(n * n, 1)), b.alloca(ty, size=max(n * n, 1))
    y_work, neg_g, dx_buf = (b.alloca(ty, size=max(n, 1)) for _ in range(3))
    iters_a, fev_a, max_gn_a = b.alloca(i64), b.alloca(i64), b.alloca(ty)
    reg_a, dg_a = b.alloca(ty), b.alloca(ty)
    ret_code_a, st_err_a, att_a, ls_a, any_a = (
        b.alloca(i32), b.alloca(i32), b.alloca(i32), b.alloca(i32), b.alloca(i8)
    )

    sym_vals, b_idx = {}, 0
    for i, sym in enumerate(oracle_ir.sym_dims):
        sv = b.load(b.gep(sym_arg, [ir.Constant(i64, i)]))
        sym_vals[sym] = sv
        b.store(sv, b.gep(loc_sym, [ir.Constant(i64, i)]))
        if sym == batch_dim:
            b_idx = i
    chunk = b.sub(b_end, b_start)
    b.store(chunk, b.gep(loc_sym, [ir.Constant(i64, b_idx)]))
    bn_val, bnn_val = b.mul(chunk, c_n), b.mul(chunk, c_nn)

    cur: Any = z0
    f_ptr: Any = None
    if has_obj:
        f_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, chunk, dtype)
    g_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, bn_val, dtype)
    h_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, bnn_val, dtype)
    x_base_ptr = d_ptr = f_base_ptr = dg_ptr = alpha_ptr = active_ptr = None
    if has_obj:
        x_base_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, bn_val, dtype)
        d_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, bn_val, dtype)
        f_base_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, chunk, dtype)
        dg_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, chunk, dtype)
        alpha_ptr, cur = _sc.emit_ws_slice(b, ws_arg, cur, chunk, dtype)
        cur = _sc.emit_align64(b, cur)
        active_ptr = b.gep(ws_arg, [cur])
        cur = b.add(cur, chunk)
    cur = _sc.emit_align64(b, cur)
    oracle_ws, oracle_ws_bytes = b.gep(ws_arg, [cur]), b.sub(ws_bytes, cur)

    x_c = b.gep(x_ptr, [b.mul(b_start, c_n)])
    b.store(b.bitcast(x_c, i8p), b.gep(in_ptrs, [z0]))
    for p, spec in enumerate(oracle_ir.inputs[1:]):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        if spec.shape.batch_dims and spec.shape.batch_dims[0] == batch_dim:
            st: Any = ir.Constant(i64, spec.shape.inner_size * spec.dtype.itemsize)
            for bd in spec.shape.batch_dims[1:]:
                bv = sym_vals[bd] if isinstance(bd, SymDim) else ir.Constant(i64, int(bd))
                st = b.mul(st, bv)
            ep = b.gep(ep, [b.mul(b_start, st)])
        b.store(ep, b.gep(in_ptrs, [ir.Constant(i64, 1 + p)]))
    out_list = (f_ptr, g_ptr, h_ptr) if has_obj else (g_ptr, h_ptr)
    for k, op in enumerate(out_list):
        b.store(b.bitcast(op, i8p), b.gep(out_ptrs, [ir.Constant(i64, k)]))

    f32 = dtype == np.dtype(np.float32)
    tol = b.fptrunc(tol_arg, ty) if f32 else tol_arg
    damp = b.fptrunc(damping_arg, ty) if f32 else damping_arg
    zero_f, one_f, half_f, c1_f = (llvm_const(dtype, v) for v in (0.0, 1.0, 0.5, 1e-4))
    ok_st, bnd_st = (
        ir.Constant(i32, int(KernelStatus.OK)), ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    )
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])
    max_fn = module.declare_intrinsic("llvm.maxnum", [ty], ir.FunctionType(ty, [ty, ty]))

    b.store(z0, iters_a)
    b.store(z0, fev_a)
    b.store(zero_f, max_gn_a)
    b.store(ir.Constant(i32, 0), ret_code_a)
    done_bb, err_bb, nz_bb = (rfn.append_basic_block(s) for s in ("bn_dn", "bn_er", "bn_nz"))
    b.cbranch(b.icmp_signed("<=", chunk, z0), done_bb, nz_bb)

    b.position_at_end(nz_bb)
    st_init = b.call(oracle_fn, [loc_sym, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes])
    b.store(z1, fev_a)
    b.store(st_init, st_err_a)
    it_cond = rfn.append_basic_block("bn_it_c")
    b.cbranch(b.icmp_signed("==", st_init, ok_st), it_cond, err_bb)
    b.position_at_end(err_bb)
    erc = b.select(
        b.icmp_signed("==", b.load(st_err_a), bnd_st), ir.Constant(i32, 4), ir.Constant(i32, 3)
    )
    b.store(erc, ret_code_a)
    b.branch(done_bb)

    b.position_at_end(it_cond)
    b.store(zero_f, max_gn_a)
    def _gn(gi: Any) -> None:
        gp0 = b.gep(g_ptr, [b.mul(gi, c_n)])
        gni = b.call(sqrt_fn, [_sc.emit_vec_dot(b, gp0, gp0, c_n, dtype, "bgn")])
        b.store(b.call(max_fn, [b.load(max_gn_a), gni]), max_gn_a)

    _loop(b, chunk, "gn", _gn)
    conv_bb, chk_max, it_body, it_maxed = (
        rfn.append_basic_block(s) for s in ("bn_cv", "bn_cm", "bn_ib", "bn_mx")
    )
    b.cbranch(b.fcmp_ordered("<=", b.load(max_gn_a), tol), conv_bb, chk_max)
    b.position_at_end(chk_max)
    it_v = b.load(iters_a)
    b.cbranch(b.icmp_signed("<", it_v, b.sext(max_iter_arg, i64)), it_body, it_maxed)

    b.position_at_end(it_body)
    if has_obj:
        _sc.emit_vec_copy(b, x_c, x_base_ptr, bn_val, "bxb")
        _sc.emit_vec_copy(b, f_ptr, f_base_ptr, chunk, "bfb")

    def sample_step(bi: Any) -> None:
        off_i = b.mul(bi, c_n)
        gb_p, xb_p = b.gep(g_ptr, [off_i]), b.gep(x_c, [off_i])
        hb_p = b.gep(h_ptr, [b.mul(bi, c_nn)])
        gn_b = b.call(sqrt_fn, [_sc.emit_vec_dot(b, gb_p, gb_p, c_n, dtype, "bg2")])
        st_bb, sk_bb, nx_bb = (rfn.append_basic_block(s) for s in ("bst", "bsk", "bnx"))
        b.cbranch(b.fcmp_ordered(">", gn_b, tol), st_bb, sk_bb)
        b.position_at_end(st_bb)
        if has_obj:
            dg_val = _emit_damped_spd_step(
                b, module, hb_p, gb_p, b.gep(d_ptr, [off_i]),
                (h_reg, l_work, y_work, neg_g), (reg_a, att_a, dg_a), n, dtype, damp, "bsd",
            )
            b.store(dg_val, b.gep(dg_ptr, [bi]))
            b.store(one_f, b.gep(alpha_ptr, [bi]))
            b.store(ir.Constant(i8, 1), b.gep(active_ptr, [bi]))
            b.branch(nx_bb)
        else:
            _sc.emit_vec_scale(b, neg_g, gb_p, llvm_const(dtype, -1.0), c_n, "bng")
            for d_i in range(n):
                dp = b.gep(hb_p, [ir.Constant(i64, d_i * n + d_i)])
                b.store(b.fadd(b.load(dp), damp), dp)
            lu_sing = rfn.append_basic_block("bn_sg")
            emit_lu_solve_inline(b, module, h_reg, hb_p, neg_g, dx_buf, n, 1, dtype, lu_sing, "blu")
            _sc.emit_vec_axpy(b, xb_p, one_f, dx_buf, c_n, "bupd")
            b.branch(nx_bb)
            b.position_at_end(lu_sing)
            b.store(ir.Constant(i32, 3), ret_code_a)
            b.branch(done_bb)
        b.position_at_end(sk_bb)
        if has_obj:
            _sc.emit_vec_fill(b, b.gep(d_ptr, [off_i]), zero_f, c_n, "bdz")
            b.store(zero_f, b.gep(dg_ptr, [bi]))
            b.store(zero_f, b.gep(alpha_ptr, [bi]))
            b.store(ir.Constant(i8, 0), b.gep(active_ptr, [bi]))
        b.branch(nx_bb)
        b.position_at_end(nx_bb)

    _loop(b, chunk, "bi", sample_step)
    if has_obj:
        b.store(ir.Constant(i32, 0), ls_a)
        ls_c, ls_b, ls_ok, ls_more, ls_d = (
            rfn.append_basic_block(s) for s in ("lsc", "lsb", "lso", "lsm", "lsd")
        )
        b.branch(ls_c)
        b.position_at_end(ls_c)
        ls_v = b.load(ls_a)
        b.cbranch(b.icmp_signed("<", ls_v, ir.Constant(i32, 20)), ls_b, ls_d)
        b.position_at_end(ls_b)

        def ls_up(ui: Any) -> None:
            do_b, nx_b = rfn.append_basic_block("udo"), rfn.append_basic_block("unx")
            is_act = b.icmp_signed("!=", b.load(b.gep(active_ptr, [ui])), ir.Constant(i8, 0))
            b.cbranch(is_act, do_b, nx_b)
            b.position_at_end(do_b)
            ou = b.mul(ui, c_n)
            _sc.emit_vec_waxpy(
                b, b.gep(x_c, [ou]), b.gep(x_base_ptr, [ou]), b.load(b.gep(alpha_ptr, [ui])),
                b.gep(d_ptr, [ou]), c_n, "bls",
            )
            b.branch(nx_b)
            b.position_at_end(nx_b)

        _loop(b, chunk, "up", ls_up)
        st_ls = b.call(oracle_fn, [loc_sym, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes])
        b.store(b.add(b.load(fev_a), z1), fev_a)
        b.store(st_ls, st_err_a)
        b.cbranch(b.icmp_signed("==", st_ls, ok_st), ls_ok, err_bb)
        b.position_at_end(ls_ok)
        b.store(ir.Constant(i8, 0), any_a)

        def ls_ck(ci: Any) -> None:
            ev_b, ac_b, rj_b, nx_b = (rfn.append_basic_block(s) for s in ("ev", "ac", "rj", "nx"))
            is_act = b.icmp_signed("!=", b.load(b.gep(active_ptr, [ci])), ir.Constant(i8, 0))
            b.cbranch(is_act, ev_b, nx_b)
            b.position_at_end(ev_b)
            fnw, fod = b.load(b.gep(f_ptr, [ci])), b.load(b.gep(f_base_ptr, [ci]))
            alc, dgc = b.load(b.gep(alpha_ptr, [ci])), b.load(b.gep(dg_ptr, [ci]))
            rhs = b.fadd(fod, b.fmul(c1_f, b.fmul(alc, dgc)))
            arm = b.and_(_sc.emit_is_finite(b, module, fnw, dtype), b.fcmp_ordered("<=", fnw, rhs))
            b.cbranch(arm, ac_b, rj_b)
            b.position_at_end(ac_b)
            b.store(ir.Constant(i8, 0), b.gep(active_ptr, [ci]))
            b.branch(nx_b)
            b.position_at_end(rj_b)
            b.store(b.fmul(alc, half_f), b.gep(alpha_ptr, [ci]))
            b.store(ir.Constant(i8, 1), any_a)
            b.branch(nx_b)
            b.position_at_end(nx_b)

        _loop(b, chunk, "ck", ls_ck)
        b.cbranch(b.icmp_signed("!=", b.load(any_a), ir.Constant(i8, 0)), ls_more, ls_d)
        b.position_at_end(ls_more)
        b.store(b.add(ls_v, ir.Constant(i32, 1)), ls_a)
        b.branch(ls_c)
        b.position_at_end(ls_d)
    else:
        st_no = b.call(oracle_fn, [loc_sym, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes])
        b.store(b.add(b.load(fev_a), z1), fev_a)
        b.store(st_no, st_err_a)
        no_ok = rfn.append_basic_block("bn_no")
        b.cbranch(b.icmp_signed("==", st_no, ok_st), no_ok, err_bb)
        b.position_at_end(no_ok)

    b.store(b.add(it_v, z1), iters_a)
    b.branch(it_cond)

    for bb_t, code_t in ((conv_bb, 0), (it_maxed, 1)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, code_t), ret_code_a)
        b.branch(done_bb)
    b.position_at_end(done_bb)
    mg = b.load(max_gn_a)
    b.store(b.fpext(mg, f64) if f32 else mg, b.gep(stats_ptr, [z0]))
    b.store(b.sitofp(b.load(iters_a), f64), b.gep(stats_ptr, [z1]))
    b.store(b.sitofp(b.load(fev_a), f64), b.gep(stats_ptr, [ir.Constant(i64, 2)]))
    b.ret(b.load(ret_code_a))

    full_ty = ir.FunctionType(
        i32, [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64, i32, f64, f64, f64.as_pointer()]
    )
    ffn = ir.Function(module, full_ty, name=entry_name)
    fb: Any = ir.IRBuilder(ffn.append_basic_block("entry"))
    blen = fb.load(fb.gep(ffn.args[0], [ir.Constant(i64, b_idx)]))
    fb.ret(fb.call(rfn, [*ffn.args, z0, blen]))
    return module


def emit_batched_newton_one_fn(
    module: ir.Module,
    oracle_fn: ir.Function,
    oracle_ir: KernelIR,
    batch_dim: SymDim,
    local_dim: int,
    *,
    fn_name: str = "__batched_newton_one",
    internal: bool = True,
) -> ir.Function:
    if len(oracle_ir.outputs) not in (2, 3):
        raise PDGCCompileError(
            f"Batched Newton oracle must have 2 or 3 outputs, got {len(oracle_ir.outputs)}"
        )
    if batch_dim not in oracle_ir.sym_dims:
        raise PDGCCompileError(f"Batched Newton batch_dim {batch_dim!r} not in oracle sym_dims")
    existing = module.globals.get(fn_name)
    if isinstance(existing, ir.Function):
        return existing

    has_obj = len(oracle_ir.outputs) == 3
    dtype = oracle_ir.inputs[0].dtype
    ty, f64, i8, i32, i64 = (
        dtype_to_llvm(dtype), ir.DoubleType(), ir.IntType(8), ir.IntType(32), ir.IntType(64)
    )
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    n, n_ex = int(local_dim), len(oracle_ir.inputs) - 1
    fn_ty = ir.FunctionType(
        i32,
        [i64.as_pointer(), i8p.as_pointer(), tp, i8p, i64, i32, f64, f64, f64.as_pointer()],
    )
    fn = ir.Function(module, fn_ty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    sym_arg, extra_arg, x_b, ws_b, ws_bytes, max_iter_arg, tol_arg, damping_arg, stats_b = fn.args

    b: Any = ir.IRBuilder(fn.append_basic_block("entry"))
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_n, c_nn = ir.Constant(i64, n), ir.Constant(i64, n * n)
    f32 = dtype == np.dtype(np.float32)
    tol = b.fptrunc(tol_arg, ty) if f32 else tol_arg
    damp = b.fptrunc(damping_arg, ty) if f32 else damping_arg
    zero_f, one_f, half_f, c1_f = (llvm_const(dtype, v) for v in (0.0, 1.0, 0.5, 1e-4))
    ok_st = ir.Constant(i32, int(KernelStatus.OK))
    bnd_st = ir.Constant(i32, int(KernelStatus.ERR_BOUNDS))
    ws_st = ir.Constant(i32, int(KernelStatus.ERR_WORKSPACE))
    sqrt_fn = module.declare_intrinsic("llvm.sqrt", [ty])

    in_ptrs = b.alloca(i8p, size=max(1 + n_ex, 1))
    out_ptrs = b.alloca(i8p, size=len(oracle_ir.outputs))
    iters_a, fev_a = b.alloca(i64), b.alloca(i64)
    f_val_a, f_base_a, gn_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    reg_a, dg_a, alpha_a = b.alloca(ty), b.alloca(ty), b.alloca(ty)
    ret_code_a, st_err_a, att_a, ls_a = (b.alloca(i32) for _ in range(4))

    cur: Any = z0
    f_ptr: Any = None
    x_base_ptr: Any = None
    d_ptr: Any = None
    l_work: Any = None
    y_work: Any = None
    dx_buf: Any = None
    if has_obj:
        f_ptr, cur = _sc.emit_ws_slice(b, ws_b, cur, z1, dtype)
        g_ptr, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
        h_ptr, cur = _sc.emit_ws_slice(b, ws_b, cur, c_nn, dtype)
        x_base_ptr, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
        d_ptr, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
        h_reg, cur = _sc.emit_ws_slice(b, ws_b, cur, c_nn, dtype)
        l_work, cur = _sc.emit_ws_slice(b, ws_b, cur, c_nn, dtype)
        y_work, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
        neg_g, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
    else:
        g_ptr, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
        h_ptr, cur = _sc.emit_ws_slice(b, ws_b, cur, c_nn, dtype)
        h_reg, cur = _sc.emit_ws_slice(b, ws_b, cur, c_nn, dtype)
        neg_g, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
        dx_buf, cur = _sc.emit_ws_slice(b, ws_b, cur, c_n, dtype)
    cur = _sc.emit_align64(b, cur)
    oracle_ws, oracle_ws_bytes = b.gep(ws_b, [cur]), b.sub(ws_bytes, cur)

    b.store(z0, iters_a)
    b.store(z0, fev_a)
    b.store(zero_f, f_val_a)
    b.store(zero_f, gn_a)
    b.store(ir.Constant(i32, 4), ret_code_a)

    done_bb, err_bb, num_bb, ws_ok = (
        fn.append_basic_block(s) for s in ("bno_dn", "bno_er", "bno_nm", "bno_ws")
    )
    b.cbranch(b.icmp_signed("<", oracle_ws_bytes, z0), done_bb, ws_ok)

    b.position_at_end(ws_ok)
    b.store(b.bitcast(x_b, i8p), b.gep(in_ptrs, [z0]))
    for p in range(n_ex):
        ep = b.load(b.gep(extra_arg, [ir.Constant(i64, p)]))
        b.store(ep, b.gep(in_ptrs, [ir.Constant(i64, 1 + p)]))
    out_list = (f_ptr, g_ptr, h_ptr) if has_obj else (g_ptr, h_ptr)
    for k, op in enumerate(out_list):
        b.store(b.bitcast(op, i8p), b.gep(out_ptrs, [ir.Constant(i64, k)]))

    st_init = b.call(oracle_fn, [sym_arg, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes])
    b.store(z1, fev_a)
    b.store(st_init, st_err_a)
    init_ok, it_cond = fn.append_basic_block("bno_iok"), fn.append_basic_block("bno_ic")
    b.cbranch(b.icmp_signed("==", st_init, ok_st), init_ok, err_bb)

    b.position_at_end(init_ok)
    if has_obj:
        f0 = b.load(f_ptr)
        b.store(f0, f_val_a)
        b.cbranch(_sc.emit_is_finite(b, module, f0, dtype), it_cond, num_bb)
    else:
        b.branch(it_cond)

    b.position_at_end(err_bb)
    st_v = b.load(st_err_a)
    is_ws = b.or_(b.icmp_signed("==", st_v, ws_st), b.icmp_signed("==", st_v, bnd_st))
    b.store(b.select(is_ws, ir.Constant(i32, 4), ir.Constant(i32, 3)), ret_code_a)
    b.branch(done_bb)

    b.position_at_end(num_bb)
    b.store(ir.Constant(i32, 3), ret_code_a)
    b.branch(done_bb)

    b.position_at_end(it_cond)
    gn_v = b.call(sqrt_fn, [_sc.emit_vec_dot(b, g_ptr, g_ptr, c_n, dtype, "bno_gn")])
    b.store(gn_v, gn_a)
    gn_ok, conv_bb, chk_max, it_body, it_maxed = (
        fn.append_basic_block(s) for s in ("bno_gf", "bno_cv", "bno_cm", "bno_ib", "bno_mx")
    )
    b.cbranch(_sc.emit_is_finite(b, module, gn_v, dtype), gn_ok, num_bb)

    b.position_at_end(gn_ok)
    b.cbranch(b.fcmp_ordered("<=", gn_v, tol), conv_bb, chk_max)

    b.position_at_end(chk_max)
    it_v = b.load(iters_a)
    b.cbranch(b.icmp_signed("<", it_v, b.sext(max_iter_arg, i64)), it_body, it_maxed)

    b.position_at_end(it_body)
    if has_obj:
        _sc.emit_vec_copy(b, x_b, x_base_ptr, c_n, "bno_xb")
        b.store(b.load(f_ptr), f_base_a)
        dg_val = _emit_damped_spd_step(
            b, module, h_ptr, g_ptr, d_ptr,
            (h_reg, l_work, y_work, neg_g), (reg_a, att_a, dg_a), n, dtype, damp, "bno_sd",
        )
        b.store(one_f, alpha_a)
        b.store(ir.Constant(i32, 0), ls_a)
        ls_c, ls_b, ls_ok, ls_acc, ls_rej, ls_fail = (
            fn.append_basic_block(s)
            for s in ("bno_lsc", "bno_lsb", "bno_lso", "bno_lsa", "bno_lsr", "bno_lsf")
        )
        b.branch(ls_c)
        b.position_at_end(ls_c)
        ls_v = b.load(ls_a)
        b.cbranch(b.icmp_signed("<", ls_v, ir.Constant(i32, 20)), ls_b, ls_fail)

        b.position_at_end(ls_b)
        al_v = b.load(alpha_a)
        _sc.emit_vec_waxpy(b, x_b, x_base_ptr, al_v, d_ptr, c_n, "bno_ls")
        st_ls = b.call(oracle_fn, [sym_arg, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes])
        b.store(b.add(b.load(fev_a), z1), fev_a)
        b.store(st_ls, st_err_a)
        b.cbranch(b.icmp_signed("==", st_ls, ok_st), ls_ok, err_bb)

        b.position_at_end(ls_ok)
        fnw = b.load(f_ptr)
        rhs = b.fadd(b.load(f_base_a), b.fmul(c1_f, b.fmul(al_v, dg_val)))
        arm = b.and_(_sc.emit_is_finite(b, module, fnw, dtype), b.fcmp_ordered("<=", fnw, rhs))
        b.cbranch(arm, ls_acc, ls_rej)

        b.position_at_end(ls_rej)
        b.store(b.fmul(al_v, half_f), alpha_a)
        b.store(b.add(ls_v, ir.Constant(i32, 1)), ls_a)
        b.branch(ls_c)

        b.position_at_end(ls_fail)
        _sc.emit_vec_copy(b, x_base_ptr, x_b, c_n, "bno_xr")
        b.store(ir.Constant(i32, 2), ret_code_a)
        b.branch(done_bb)

        b.position_at_end(ls_acc)
        b.store(fnw, f_val_a)
        b.store(b.add(it_v, z1), iters_a)
        b.branch(it_cond)
    else:
        _sc.emit_vec_scale(b, neg_g, g_ptr, llvm_const(dtype, -1.0), c_n, "bno_ng")
        for d_i in range(n):
            dp = b.gep(h_ptr, [ir.Constant(i64, d_i * n + d_i)])
            b.store(b.fadd(b.load(dp), damp), dp)
        emit_lu_solve_inline(b, module, h_reg, h_ptr, neg_g, dx_buf, n, 1, dtype, num_bb, "bno_lu")
        _sc.emit_vec_axpy(b, x_b, one_f, dx_buf, c_n, "bno_upd")
        st_no = b.call(oracle_fn, [sym_arg, in_ptrs, out_ptrs, oracle_ws, oracle_ws_bytes])
        b.store(b.add(b.load(fev_a), z1), fev_a)
        b.store(st_no, st_err_a)
        no_ok = fn.append_basic_block("bno_no")
        b.cbranch(b.icmp_signed("==", st_no, ok_st), no_ok, err_bb)
        b.position_at_end(no_ok)
        b.store(b.add(it_v, z1), iters_a)
        b.branch(it_cond)

    for bb_t, code_t in ((conv_bb, 0), (it_maxed, 1)):
        b.position_at_end(bb_t)
        b.store(ir.Constant(i32, code_t), ret_code_a)
        b.branch(done_bb)

    b.position_at_end(done_bb)
    f_fin, gn_fin = b.load(f_val_a), b.load(gn_a)
    s_vals = (
        b.fpext(f_fin, f64) if f32 else f_fin,
        b.fpext(gn_fin, f64) if f32 else gn_fin,
        b.sitofp(b.load(iters_a), f64),
        b.sitofp(b.load(fev_a), f64),
    )
    for i_s, v_s in enumerate(s_vals):
        b.store(v_s, b.gep(stats_b, [ir.Constant(i64, i_s)]))
    b.ret(b.load(ret_code_a))
    return fn


__all__ = [
    "batched_newton_workspace_bytes",
    "batched_newton_single_workspace_bytes",
    "emit_batched_newton_module",
    "emit_batched_newton_one_fn",
]
