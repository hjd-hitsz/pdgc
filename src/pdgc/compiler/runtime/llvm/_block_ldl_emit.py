from __future__ import annotations

from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.dtypes import is_float_dtype
from ._banded_ldl_emit import (
    banded_block_ldl_workspace_bytes,
    emit_banded_block_ldl_factor_fn,
    emit_banded_block_ldl_module,
    emit_banded_block_ldl_solve_fn,
)
from ._block_sqd_factor_emit import (
    block_sqd_ldl_workspace_bytes,
    emit_block_sqd_ldl_factor_fn,
    slice_block_sqd_ws,
)
from ._dense_ldlt_emit import emit_dense_signed_ldlt_solve_vec
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from .scalar_emit import dtype_to_llvm, llvm_const


def emit_block_sqd_ldl_solve_fn(
    module: ir.Module,
    block_size: int,
    dtype: np.dtype,
    *,
    fn_name: str = "__block_sqd_ldl_solve",
    internal: bool = True,
) -> ir.Function:
    dt = np.dtype(dtype)
    d = int(block_size)
    if not is_float_dtype(dt) or d <= 0:
        raise ValueError(f"Invalid block SQD-LDL solve emit config: d={d}, dtype={dt}")
    ty = dtype_to_llvm(dt)
    i8, i64 = ir.IntType(8), ir.IntType(64)
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(ir.VoidType(), [i64, i64, i64p, tp, i8p])
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    v_val, blnnz_val, blp_p, x_p, ws_p = fn.args

    bb_entry = fn.append_basic_block("entry")
    bb_run = fn.append_basic_block("run")
    bb_done = fn.append_basic_block("done")
    b_ir: Any = ir.IRBuilder(bb_entry)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_d, c_dd = ir.Constant(i64, d), ir.Constant(i64, d * d)
    zero_f = llvm_const(dt, 0.0)

    b_ir.cbranch(b_ir.icmp_signed("<=", v_val, z0), bb_done, bb_run)
    b_ir.position_at_end(bb_run)
    bl_c = b_ir.select(b_ir.icmp_signed(">", blnnz_val, z0), blnnz_val, z1)
    ws, _ = slice_block_sqd_ws(b_ir, ws_p, v_val, bl_c, d, dt)
    bli_p, blx_p, bd_p, bdinv_p = ws["BLi"], ws["BLx"], ws["BD"], ws["BDinv"]

    with emit_counted_loop(b_ir, 0, v_val, 1, "sfj") as jv:
        xj_p = b_ir.gep(x_p, [b_ir.mul(jv, c_d)])
        ps = b_ir.load(b_ir.gep(blp_p, [jv]))
        pe = b_ir.load(b_ir.gep(blp_p, [b_ir.add(jv, z1)]))
        with emit_counted_loop(b_ir, ps, pe, 1, "sfp") as pv:
            row_r = b_ir.load(b_ir.gep(bli_p, [pv]))
            lrj_p = b_ir.gep(blx_p, [b_ir.mul(pv, c_dd)])
            xr_p = b_ir.gep(x_p, [b_ir.mul(row_r, c_d)])
            with emit_counted_loop(b_ir, 0, d, 1, "sfa") as av:
                a_off = b_ir.mul(av, c_d)

                def _fdot(bv: Any, acc: Any) -> Any:
                    lv = b_ir.load(b_ir.gep(lrj_p, [b_ir.add(a_off, bv)]))
                    xv = b_ir.load(b_ir.gep(xj_p, [bv]))
                    return b_ir.fadd(acc, b_ir.fmul(lv, xv))

                dot_v = emit_reduction_loop(b_ir, 0, d, 1, zero_f, "sfb", _fdot)
                xrp = b_ir.gep(xr_p, [av])
                b_ir.store(b_ir.fsub(b_ir.load(xrp), dot_v), xrp)

    with emit_counted_loop(b_ir, 0, v_val, 1, "sdj") as jv:
        dj_p = b_ir.gep(bd_p, [b_ir.mul(jv, c_dd)])
        dinv_j = b_ir.gep(bdinv_p, [b_ir.mul(jv, c_d)])
        xj_p = b_ir.gep(x_p, [b_ir.mul(jv, c_d)])
        emit_dense_signed_ldlt_solve_vec(b_ir, dj_p, dinv_j, xj_p, d, dt, "sd")

    vm1 = b_ir.sub(v_val, z1)
    with emit_counted_loop(b_ir, vm1, -1, -1, "sbj") as jv:
        xj_p = b_ir.gep(x_p, [b_ir.mul(jv, c_d)])
        ps = b_ir.load(b_ir.gep(blp_p, [jv]))
        pe = b_ir.load(b_ir.gep(blp_p, [b_ir.add(jv, z1)]))
        with emit_counted_loop(b_ir, ps, pe, 1, "sbp") as pv:
            row_r = b_ir.load(b_ir.gep(bli_p, [pv]))
            lrj_p = b_ir.gep(blx_p, [b_ir.mul(pv, c_dd)])
            xr_p = b_ir.gep(x_p, [b_ir.mul(row_r, c_d)])
            with emit_counted_loop(b_ir, 0, d, 1, "sba") as av:
                xra = b_ir.load(b_ir.gep(xr_p, [av]))
                a_off = b_ir.mul(av, c_d)
                with emit_counted_loop(b_ir, 0, d, 1, "sbb") as bv:
                    lv = b_ir.load(b_ir.gep(lrj_p, [b_ir.add(a_off, bv)]))
                    xjp = b_ir.gep(xj_p, [bv])
                    b_ir.store(b_ir.fsub(b_ir.load(xjp), b_ir.fmul(lv, xra)), xjp)

    b_ir.branch(bb_done)
    b_ir.position_at_end(bb_done)
    b_ir.ret_void()
    return fn


def emit_block_sqd_ldl_module(
    block_size: int,
    dtype: np.dtype,
    *,
    entry_name: str = "pdgc_block_sqd_ldl",
) -> ir.Module:
    dt = np.dtype(dtype)
    d = int(block_size)
    module = ir.Module(name=f"pdgc_{entry_name}")
    fac_fn = emit_block_sqd_ldl_factor_fn(
        module, d, dt, fn_name=f"{entry_name}_factor", internal=False
    )
    sol_fn = emit_block_sqd_ldl_solve_fn(
        module, d, dt, fn_name=f"{entry_name}_solve", internal=False
    )
    ty = dtype_to_llvm(dt)
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64, i64p, i64p, i64p, tp, tp, i8p, i64p, i64p, tp, tp, ty, ty, i8p, i64],
    )
    fn = ir.Function(module, fnty, name=entry_name)
    (
        v_val, blnnz_val, bperm_p, bap_p, bai_p, bax_p, shift_p, sign_p, betree_p, blp_p,
        rhs_p, x_out, reg_eps, reg_delta, ws_p, ws_bytes,
    ) = fn.args

    bb_entry = fn.append_basic_block("entry")
    bb_ok = fn.append_basic_block("ok")
    bb_run = fn.append_basic_block("run")
    bb_sol = fn.append_basic_block("solve")
    bb_ret = fn.append_basic_block("ret")

    b_ir: Any = ir.IRBuilder(bb_entry)
    z0, z1, c_d = ir.Constant(i64, 0), ir.Constant(i64, 1), ir.Constant(i64, d)
    b_ir.cbranch(b_ir.icmp_signed("<=", v_val, z0), bb_ok, bb_run)

    b_ir.position_at_end(bb_run)
    rc = b_ir.call(
        fac_fn,
        [
            v_val, blnnz_val, bap_p, bai_p, bax_p, shift_p, sign_p, betree_p, blp_p,
            reg_eps, reg_delta, ws_p, ws_bytes,
        ],
    )
    b_ir.cbranch(b_ir.icmp_signed("==", rc, ir.Constant(i32, 0)), bb_sol, bb_ret)

    b_ir.position_at_end(bb_sol)
    bl_c = b_ir.select(b_ir.icmp_signed(">", blnnz_val, z0), blnnz_val, z1)
    ws, _ = slice_block_sqd_ws(b_ir, ws_p, v_val, bl_c, d, dt)
    rhs_perm_p = ws["rhs_perm"]
    with emit_counted_loop(b_ir, 0, v_val, 1, "prk") as kv:
        src_blk = b_ir.mul(b_ir.load(b_ir.gep(bperm_p, [kv])), c_d)
        dst_blk = b_ir.mul(kv, c_d)
        with emit_counted_loop(b_ir, 0, d, 1, "prr") as rv:
            val = b_ir.load(b_ir.gep(rhs_p, [b_ir.add(src_blk, rv)]))
            b_ir.store(val, b_ir.gep(rhs_perm_p, [b_ir.add(dst_blk, rv)]))
    b_ir.call(sol_fn, [v_val, blnnz_val, blp_p, rhs_perm_p, ws_p])
    with emit_counted_loop(b_ir, 0, v_val, 1, "upk") as kv:
        dst_blk = b_ir.mul(b_ir.load(b_ir.gep(bperm_p, [kv])), c_d)
        src_blk = b_ir.mul(kv, c_d)
        with emit_counted_loop(b_ir, 0, d, 1, "upr") as rv:
            val = b_ir.load(b_ir.gep(rhs_perm_p, [b_ir.add(src_blk, rv)]))
            b_ir.store(val, b_ir.gep(x_out, [b_ir.add(dst_blk, rv)]))
    b_ir.branch(bb_ok)

    b_ir.position_at_end(bb_ok)
    b_ir.ret(ir.Constant(i32, 0))
    b_ir.position_at_end(bb_ret)
    b_ir.ret(rc)
    return module


__all__ = [
    "block_sqd_ldl_workspace_bytes",
    "emit_block_sqd_ldl_factor_fn",
    "emit_block_sqd_ldl_solve_fn",
    "emit_block_sqd_ldl_module",
    "banded_block_ldl_workspace_bytes",
    "emit_banded_block_ldl_factor_fn",
    "emit_banded_block_ldl_solve_fn",
    "emit_banded_block_ldl_module",
]
