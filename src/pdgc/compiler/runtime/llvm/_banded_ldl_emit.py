from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.dtypes import is_float_dtype
from ..abi import KernelStatus
from ._dense_ldlt_emit import emit_dense_signed_ldlt_factor, emit_dense_signed_ldlt_solve_vec
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._solver_common import align64_int, emit_align64, emit_ws_slice
from .scalar_emit import dtype_to_llvm, llvm_const


def banded_block_ldl_workspace_bytes(
    num_blocks: int,
    block_size: int,
    half_bw: int,
    dtype: np.dtype,
) -> int:
    dt = np.dtype(dtype)
    if not is_float_dtype(dt):
        raise ValueError(f"Expected float dtype, got {dt}")
    v_n, d, b = int(num_blocks), int(block_size), int(half_bw)
    if v_n < 0 or d <= 0 or b < 0:
        raise ValueError(f"Invalid banded parameters: V={v_n}, d={d}, b={b}")
    v_c = max(v_n, 1)
    dd = d * d
    esz = dt.itemsize
    cur = 0
    for cnt in (v_c * (b + 1) * dd, v_c * d, max(b, 1) * dd):
        cur = align64_int(cur) + cnt * esz
    return align64_int(cur)


def emit_banded_block_ldl_factor_fn(
    module: ir.Module,
    block_size: int,
    half_bw: int,
    dtype: np.dtype,
    *,
    fn_name: str = "__banded_block_ldl_factor",
    internal: bool = True,
) -> ir.Function:
    dt = np.dtype(dtype)
    d, b = int(block_size), int(half_bw)
    if not is_float_dtype(dt) or d <= 0 or b < 0:
        raise ValueError(f"Invalid banded factor emit config: d={d}, b={b}, dtype={dt}")
    ty = dtype_to_llvm(dt)
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(i32, [i64, tp, tp, i8p, ty, ty, i8p, i64])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    v_val, band_p, shift_p, sign_p, reg_eps, reg_delta, ws_p, ws_bytes = fn.args

    bb_entry = fn.append_basic_block("entry")
    bb_ok = fn.append_basic_block("ok")
    bb_ws_err = fn.append_basic_block("ws_err")
    bb_num_err = fn.append_basic_block("num_err")
    bb_run = fn.append_basic_block("run")
    bb_body = fn.append_basic_block("body")

    b_ir: Any = ir.IRBuilder(bb_entry)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_d, c_dd = ir.Constant(i64, d), ir.Constant(i64, d * d)
    c_b = ir.Constant(i64, b)
    c_col_stride = ir.Constant(i64, (b + 1) * d * d)
    zero_f = llvm_const(dt, 0.0)

    b_ir.cbranch(b_ir.icmp_signed("<=", v_val, z0), bb_ok, bb_run)
    b_ir.position_at_end(bb_run)
    cur: Any = z0
    fband_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_val, c_col_stride), dt)
    bdinv_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_val, c_d), dt)
    ybuf_p, cur = emit_ws_slice(b_ir, ws_p, cur, ir.Constant(i64, max(b, 1) * d * d), dt)
    req_bytes = emit_align64(b_ir, cur)
    b_ir.cbranch(b_ir.icmp_signed("<", ws_bytes, req_bytes), bb_ws_err, bb_body)

    b_ir.position_at_end(bb_body)
    vm1 = b_ir.sub(v_val, z1)
    with emit_counted_loop(b_ir, 0, v_val, 1, "cpk") as kv:
        rem = b_ir.sub(vm1, kv)
        mk = b_ir.select(b_ir.icmp_signed("<", rem, c_b), rem, c_b)
        mk_p1 = b_ir.add(mk, z1)
        col_base = b_ir.mul(kv, c_col_stride)
        with emit_counted_loop(b_ir, 0, mk_p1, 1, "cps") as sv:
            blk_off = b_ir.add(col_base, b_ir.mul(sv, c_dd))
            with emit_counted_loop(b_ir, 0, d * d, 1, "cpe") as ev:
                idx = b_ir.add(blk_off, ev)
                b_ir.store(b_ir.load(b_ir.gep(band_p, [idx])), b_ir.gep(fband_p, [idx]))
        sh_base = b_ir.mul(kv, c_d)
        with emit_counted_loop(b_ir, 0, d, 1, "cpsh") as rv:
            diag_off = b_ir.add(col_base, b_ir.add(b_ir.mul(rv, c_d), rv))
            dp = b_ir.gep(fband_p, [diag_off])
            sh = b_ir.load(b_ir.gep(shift_p, [b_ir.add(sh_base, rv)]))
            b_ir.store(b_ir.fadd(b_ir.load(dp), sh), dp)

    with emit_counted_loop(b_ir, 0, v_val, 1, "fk") as kv:
        col_base = b_ir.mul(kv, c_col_stride)
        dk_p = b_ir.gep(fband_p, [col_base])
        dinv_k = b_ir.gep(bdinv_p, [b_ir.mul(kv, c_d)])
        sgn_k = b_ir.load(b_ir.gep(sign_p, [kv]))
        emit_dense_signed_ldlt_factor(
            b_ir, module, dk_p, dinv_k, d, dt, sgn_k, reg_eps, reg_delta, bb_num_err, "bdiag"
        )
        if b > 0:
            rem = b_ir.sub(vm1, kv)
            mk = b_ir.select(b_ir.icmp_signed("<", rem, c_b), rem, c_b)
            mk_p1 = b_ir.add(mk, z1)
            with emit_counted_loop(b_ir, 1, mk_p1, 1, "fsub") as sv:
                lks_p = b_ir.gep(fband_p, [b_ir.add(col_base, b_ir.mul(sv, c_dd))])
                ys_p = b_ir.gep(ybuf_p, [b_ir.mul(b_ir.sub(sv, z1), c_dd)])
                with emit_counted_loop(b_ir, 0, d * d, 1, "fycp") as ev:
                    b_ir.store(b_ir.load(b_ir.gep(lks_p, [ev])), b_ir.gep(ys_p, [ev]))
                with emit_counted_loop(b_ir, 0, d, 1, "fslv") as rv:
                    row_p = b_ir.gep(lks_p, [b_ir.mul(rv, c_d)])
                    emit_dense_signed_ldlt_solve_vec(b_ir, dk_p, dinv_k, row_p, d, dt, "bslv")

            with emit_counted_loop(b_ir, 1, mk_p1, 1, "fsc_t") as tv:
                lkt_p = b_ir.gep(fband_p, [b_ir.add(col_base, b_ir.mul(tv, c_dd))])
                yt_p = b_ir.gep(ybuf_p, [b_ir.mul(b_ir.sub(tv, z1), c_dd)])
                dst_col = b_ir.mul(b_ir.add(kv, tv), c_col_stride)
                dst_diag = b_ir.gep(fband_p, [dst_col])
                with emit_counted_loop(b_ir, 0, d, 1, "fsd_r") as rv:
                    r_off = b_ir.mul(rv, c_d)
                    rp1 = b_ir.add(rv, z1)
                    with emit_counted_loop(b_ir, 0, rp1, 1, "fsd_c") as cv:
                        c_off = b_ir.mul(cv, c_d)

                        def _dg_dot(qv: Any, acc: Any) -> Any:
                            yv = b_ir.load(b_ir.gep(yt_p, [b_ir.add(r_off, qv)]))
                            lv = b_ir.load(b_ir.gep(lkt_p, [b_ir.add(c_off, qv)]))
                            return b_ir.fadd(acc, b_ir.fmul(yv, lv))

                        dot_v = emit_reduction_loop(b_ir, 0, d, 1, zero_f, "fsd_q", _dg_dot)
                        dp = b_ir.gep(dst_diag, [b_ir.add(r_off, cv)])
                        b_ir.store(b_ir.fsub(b_ir.load(dp), dot_v), dp)

                tp1 = b_ir.add(tv, z1)
                with emit_counted_loop(b_ir, tp1, mk_p1, 1, "fsc_s") as sv:
                    ys_p = b_ir.gep(ybuf_p, [b_ir.mul(b_ir.sub(sv, z1), c_dd)])
                    dst_blk = b_ir.gep(
                        fband_p, [b_ir.add(dst_col, b_ir.mul(b_ir.sub(sv, tv), c_dd))]
                    )
                    with emit_counted_loop(b_ir, 0, d, 1, "fso_r") as rv:
                        r_off = b_ir.mul(rv, c_d)
                        with emit_counted_loop(b_ir, 0, d, 1, "fso_c") as cv:
                            c_off = b_ir.mul(cv, c_d)

                            def _of_dot(qv: Any, acc: Any) -> Any:
                                yv = b_ir.load(b_ir.gep(ys_p, [b_ir.add(r_off, qv)]))
                                lv = b_ir.load(b_ir.gep(lkt_p, [b_ir.add(c_off, qv)]))
                                return b_ir.fadd(acc, b_ir.fmul(yv, lv))

                            dot_v = emit_reduction_loop(b_ir, 0, d, 1, zero_f, "fso_q", _of_dot)
                            op = b_ir.gep(dst_blk, [b_ir.add(r_off, cv)])
                            b_ir.store(b_ir.fsub(b_ir.load(op), dot_v), op)

    b_ir.branch(bb_ok)
    b_ir.position_at_end(bb_ok)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.OK)))
    b_ir.position_at_end(bb_ws_err)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.ERR_WORKSPACE)))
    b_ir.position_at_end(bb_num_err)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.ERR_NUMERIC)))
    return fn


def emit_banded_block_ldl_solve_fn(
    module: ir.Module,
    block_size: int,
    half_bw: int,
    dtype: np.dtype,
    *,
    fn_name: str = "__banded_block_ldl_solve",
    internal: bool = True,
) -> ir.Function:
    dt = np.dtype(dtype)
    d, b = int(block_size), int(half_bw)
    if not is_float_dtype(dt) or d <= 0 or b < 0:
        raise ValueError(f"Invalid banded solve emit config: d={d}, b={b}, dtype={dt}")
    ty = dtype_to_llvm(dt)
    i8, i64 = ir.IntType(8), ir.IntType(64)
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(ir.VoidType(), [i64, tp, i8p])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    v_val, x_p, ws_p = fn.args

    bb_entry = fn.append_basic_block("entry")
    bb_run = fn.append_basic_block("run")
    bb_done = fn.append_basic_block("done")
    b_ir: Any = ir.IRBuilder(bb_entry)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_d, c_dd, c_b = ir.Constant(i64, d), ir.Constant(i64, d * d), ir.Constant(i64, b)
    c_col_stride = ir.Constant(i64, (b + 1) * d * d)
    zero_f = llvm_const(dt, 0.0)

    b_ir.cbranch(b_ir.icmp_signed("<=", v_val, z0), bb_done, bb_run)
    b_ir.position_at_end(bb_run)
    cur: Any = z0
    fband_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_val, c_col_stride), dt)
    bdinv_p, _ = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_val, c_d), dt)
    vm1 = b_ir.sub(v_val, z1)

    if b > 0:
        with emit_counted_loop(b_ir, 0, v_val, 1, "sfk") as kv:
            col_base = b_ir.mul(kv, c_col_stride)
            xk_p = b_ir.gep(x_p, [b_ir.mul(kv, c_d)])
            rem = b_ir.sub(vm1, kv)
            mk_p1 = b_ir.add(b_ir.select(b_ir.icmp_signed("<", rem, c_b), rem, c_b), z1)
            with emit_counted_loop(b_ir, 1, mk_p1, 1, "sfs") as sv:
                lks_p = b_ir.gep(fband_p, [b_ir.add(col_base, b_ir.mul(sv, c_dd))])
                xr_p = b_ir.gep(x_p, [b_ir.mul(b_ir.add(kv, sv), c_d)])
                with emit_counted_loop(b_ir, 0, d, 1, "sfa") as av:
                    a_off = b_ir.mul(av, c_d)

                    def _fdot(bv: Any, acc: Any) -> Any:
                        lv = b_ir.load(b_ir.gep(lks_p, [b_ir.add(a_off, bv)]))
                        xv = b_ir.load(b_ir.gep(xk_p, [bv]))
                        return b_ir.fadd(acc, b_ir.fmul(lv, xv))

                    dot_v = emit_reduction_loop(b_ir, 0, d, 1, zero_f, "sfb", _fdot)
                    xrp = b_ir.gep(xr_p, [av])
                    b_ir.store(b_ir.fsub(b_ir.load(xrp), dot_v), xrp)

    with emit_counted_loop(b_ir, 0, v_val, 1, "sdk") as kv:
        dk_p = b_ir.gep(fband_p, [b_ir.mul(kv, c_col_stride)])
        dinv_k = b_ir.gep(bdinv_p, [b_ir.mul(kv, c_d)])
        xk_p = b_ir.gep(x_p, [b_ir.mul(kv, c_d)])
        emit_dense_signed_ldlt_solve_vec(b_ir, dk_p, dinv_k, xk_p, d, dt, "sd")

    if b > 0:
        with emit_counted_loop(b_ir, vm1, -1, -1, "sbk") as kv:
            col_base = b_ir.mul(kv, c_col_stride)
            xk_p = b_ir.gep(x_p, [b_ir.mul(kv, c_d)])
            rem = b_ir.sub(vm1, kv)
            mk_p1 = b_ir.add(b_ir.select(b_ir.icmp_signed("<", rem, c_b), rem, c_b), z1)
            with emit_counted_loop(b_ir, 1, mk_p1, 1, "sbs") as sv:
                lks_p = b_ir.gep(fband_p, [b_ir.add(col_base, b_ir.mul(sv, c_dd))])
                xr_p = b_ir.gep(x_p, [b_ir.mul(b_ir.add(kv, sv), c_d)])
                with emit_counted_loop(b_ir, 0, d, 1, "sba") as av:
                    xra = b_ir.load(b_ir.gep(xr_p, [av]))
                    a_off = b_ir.mul(av, c_d)
                    with emit_counted_loop(b_ir, 0, d, 1, "sbb") as bv:
                        lv = b_ir.load(b_ir.gep(lks_p, [b_ir.add(a_off, bv)]))
                        xkp = b_ir.gep(xk_p, [bv])
                        b_ir.store(b_ir.fsub(b_ir.load(xkp), b_ir.fmul(lv, xra)), xkp)

    b_ir.branch(bb_done)
    b_ir.position_at_end(bb_done)
    b_ir.ret_void()
    return fn


def emit_banded_block_ldl_module(
    block_size: int,
    half_bw: int,
    dtype: np.dtype,
    *,
    entry_name: str = "pdgc_banded_block_ldl",
) -> ir.Module:
    dt = np.dtype(dtype)
    d, b = int(block_size), int(half_bw)
    module = ir.Module(name=f"pdgc_{entry_name}")
    fac_fn = emit_banded_block_ldl_factor_fn(
        module, d, b, dt, fn_name=f"{entry_name}_factor", internal=False
    )
    sol_fn = emit_banded_block_ldl_solve_fn(
        module, d, b, dt, fn_name=f"{entry_name}_solve", internal=False
    )
    ty = dtype_to_llvm(dt)
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, tp = i8.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(i32, [i64, tp, tp, i8p, tp, tp, ty, ty, i8p, i64])
    fn = ir.Function(module, fnty, name=entry_name)
    v_val, band_p, shift_p, sign_p, rhs_p, x_out, reg_eps, reg_delta, ws_p, ws_bytes = fn.args

    bb_entry = fn.append_basic_block("entry")
    bb_sol = fn.append_basic_block("solve")
    bb_ret = fn.append_basic_block("ret")
    b_ir: Any = ir.IRBuilder(bb_entry)
    rc = b_ir.call(fac_fn, [v_val, band_p, shift_p, sign_p, reg_eps, reg_delta, ws_p, ws_bytes])
    b_ir.cbranch(b_ir.icmp_signed("==", rc, ir.Constant(i32, 0)), bb_sol, bb_ret)

    b_ir.position_at_end(bb_sol)
    n_tot = b_ir.mul(v_val, ir.Constant(i64, d))
    with emit_counted_loop(b_ir, 0, n_tot, 1, "cprhs") as iv:
        b_ir.store(b_ir.load(b_ir.gep(rhs_p, [iv])), b_ir.gep(x_out, [iv]))
    b_ir.call(sol_fn, [v_val, x_out, ws_p])
    b_ir.ret(ir.Constant(i32, 0))

    b_ir.position_at_end(bb_ret)
    b_ir.ret(rc)
    return module


__all__ = [
    "banded_block_ldl_workspace_bytes",
    "emit_banded_block_ldl_factor_fn",
    "emit_banded_block_ldl_solve_fn",
    "emit_banded_block_ldl_module",
]
