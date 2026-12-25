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


def block_sqd_ldl_workspace_bytes(
    num_blocks: int,
    block_size: int,
    blnnz: int,
    dtype: np.dtype,
) -> int:
    dt = np.dtype(dtype)
    if not is_float_dtype(dt):
        raise ValueError(f"Expected float dtype, got {dt}")
    v_n, d, bl_n = int(num_blocks), int(block_size), int(blnnz)
    if v_n < 0 or d <= 0 or bl_n < 0:
        raise ValueError(f"Invalid block SQD-LDL parameters: V={v_n}, d={d}, blnnz={bl_n}")
    v_c = max(v_n, 1)
    bl_c = max(bl_n, 1)
    dd = d * d
    esz = dt.itemsize
    cur = 0
    cur = align64_int(cur) + bl_c * 8
    cur = align64_int(cur) + bl_c * dd * esz
    cur = align64_int(cur) + v_c * dd * esz
    cur = align64_int(cur) + v_c * d * esz
    cur = align64_int(cur) + v_c * dd * esz
    cur = align64_int(cur) + dd * esz
    cur = align64_int(cur) + v_c * 8
    cur = align64_int(cur) + v_c * 8
    cur = align64_int(cur) + v_c
    cur = align64_int(cur) + v_c * d * esz
    return align64_int(cur)


def slice_block_sqd_ws(
    b_ir: Any,
    ws_p: Any,
    v_c: Any,
    bl_c: Any,
    d: int,
    dt: np.dtype,
) -> tuple[dict[str, Any], Any]:
    i64 = ir.IntType(64)
    i64_dt = np.dtype(np.int64)
    c_d, c_dd = ir.Constant(i64, d), ir.Constant(i64, d * d)
    cur: Any = ir.Constant(i64, 0)
    bli_p, cur = emit_ws_slice(b_ir, ws_p, cur, bl_c, i64_dt)
    blx_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(bl_c, c_dd), dt)
    bd_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_c, c_dd), dt)
    bdinv_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_c, c_d), dt)
    ywork_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_c, c_dd), dt)
    yt_p, cur = emit_ws_slice(b_ir, ws_p, cur, c_dd, dt)
    iwork_p, cur = emit_ws_slice(b_ir, ws_p, cur, v_c, i64_dt)
    lnext_p, cur = emit_ws_slice(b_ir, ws_p, cur, v_c, i64_dt)
    cur = emit_align64(b_ir, cur)
    bwork_p = b_ir.gep(ws_p, [cur])
    cur = b_ir.add(cur, v_c)
    rhs_perm_p, cur = emit_ws_slice(b_ir, ws_p, cur, b_ir.mul(v_c, c_d), dt)
    req_bytes = emit_align64(b_ir, cur)
    return {
        "BLi": bli_p,
        "BLx": blx_p,
        "BD": bd_p,
        "BDinv": bdinv_p,
        "ywork": ywork_p,
        "yt": yt_p,
        "iwork": iwork_p,
        "lnext": lnext_p,
        "bwork": bwork_p,
        "rhs_perm": rhs_perm_p,
    }, req_bytes


def emit_block_sqd_ldl_factor_fn(
    module: ir.Module,
    block_size: int,
    dtype: np.dtype,
    *,
    fn_name: str = "__block_sqd_ldl_factor",
    internal: bool = True,
) -> ir.Function:
    dt = np.dtype(dtype)
    d = int(block_size)
    if not is_float_dtype(dt) or d <= 0:
        raise ValueError(f"Invalid block SQD-LDL factor emit config: d={d}, dtype={dt}")
    ty = dtype_to_llvm(dt)
    i8, i32, i64 = ir.IntType(8), ir.IntType(32), ir.IntType(64)
    i8p, i64p, tp = i8.as_pointer(), i64.as_pointer(), ty.as_pointer()
    fnty = ir.FunctionType(
        i32,
        [i64, i64, i64p, i64p, tp, tp, i8p, i64p, i64p, ty, ty, i8p, i64],
    )
    fn = ir.Function(module, fnty, name=fn_name)
    if internal:
        fn.linkage = "internal"
    (
        v_val, blnnz_val, bap_p, bai_p, bax_p, shift_p, sign_p, betree_p, blp_p,
        reg_eps, reg_delta, ws_p, ws_bytes,
    ) = fn.args

    bb_entry = fn.append_basic_block("entry")
    bb_ok = fn.append_basic_block("ok")
    bb_ws_err = fn.append_basic_block("ws_err")
    bb_num_err = fn.append_basic_block("num_err")
    bb_run = fn.append_basic_block("run")
    bb_body = fn.append_basic_block("body")

    b_ir: Any = ir.IRBuilder(bb_entry)
    top_a, el_a = b_ir.alloca(i64), b_ir.alloca(i64)
    z0, z1 = ir.Constant(i64, 0), ir.Constant(i64, 1)
    c_d, c_dd = ir.Constant(i64, d), ir.Constant(i64, d * d)
    zero_f = llvm_const(dt, 0.0)

    b_ir.cbranch(b_ir.icmp_signed("<=", v_val, z0), bb_ok, bb_run)
    b_ir.position_at_end(bb_run)
    bl_c = b_ir.select(b_ir.icmp_signed(">", blnnz_val, z0), blnnz_val, z1)
    ws, req_bytes = slice_block_sqd_ws(b_ir, ws_p, v_val, bl_c, d, dt)
    b_ir.cbranch(b_ir.icmp_signed("<", ws_bytes, req_bytes), bb_ws_err, bb_body)

    b_ir.position_at_end(bb_body)
    bli_p, blx_p = ws["BLi"], ws["BLx"]
    bd_p, bdinv_p = ws["BD"], ws["BDinv"]
    ywork_p, yt_p = ws["ywork"], ws["yt"]
    iwork_p, lnext_p, bwork_p = ws["iwork"], ws["lnext"], ws["bwork"]

    with emit_counted_loop(b_ir, 0, v_val, 1, "init") as ii:
        b_ir.store(ir.Constant(i8, 0), b_ir.gep(bwork_p, [ii]))
        b_ir.store(b_ir.load(b_ir.gep(blp_p, [ii])), b_ir.gep(lnext_p, [ii]))
        y_off = b_ir.mul(ii, c_dd)
        with emit_counted_loop(b_ir, 0, d * d, 1, "inity") as ev:
            b_ir.store(zero_f, b_ir.gep(ywork_p, [b_ir.add(y_off, ev)]))

    with emit_counted_loop(b_ir, 0, v_val, 1, "fk") as kv:
        dk_p = b_ir.gep(bd_p, [b_ir.mul(kv, c_dd)])
        dinv_k = b_ir.gep(bdinv_p, [b_ir.mul(kv, c_d)])
        sh_base = b_ir.mul(kv, c_d)
        with emit_counted_loop(b_ir, 0, d, 1, "dkz_r") as rv:
            r_off = b_ir.mul(rv, c_d)
            with emit_counted_loop(b_ir, 0, rv, 1, "dkz_c") as cv:
                b_ir.store(zero_f, b_ir.gep(dk_p, [b_ir.add(r_off, cv)]))
            sh_v = b_ir.load(b_ir.gep(shift_p, [b_ir.add(sh_base, rv)]))
            b_ir.store(sh_v, b_ir.gep(dk_p, [b_ir.add(r_off, rv)]))

        b_ir.store(ir.Constant(i8, 1), b_ir.gep(bwork_p, [kv]))
        b_ir.store(v_val, top_a)
        p_s = b_ir.load(b_ir.gep(bap_p, [kv]))
        p_e = b_ir.load(b_ir.gep(bap_p, [b_ir.add(kv, z1)]))

        with emit_counted_loop(b_ir, p_s, p_e, 1, "ap") as pv:
            row_i = b_ir.load(b_ir.gep(bai_p, [pv]))
            blk_p = b_ir.gep(bax_p, [b_ir.mul(pv, c_dd)])
            p_dg = fn.append_basic_block("p_dg")
            p_of = fn.append_basic_block("p_of")
            p_lt = fn.append_basic_block("p_lt")
            p_nx = fn.append_basic_block("p_nx")
            b_ir.cbranch(b_ir.icmp_signed("==", row_i, kv), p_dg, p_of)

            b_ir.position_at_end(p_dg)
            with emit_counted_loop(b_ir, 0, d, 1, "ad_r") as rv:
                r_off = b_ir.mul(rv, c_d)
                rp1 = b_ir.add(rv, z1)
                with emit_counted_loop(b_ir, 0, rp1, 1, "ad_c") as cv:
                    dst = b_ir.gep(dk_p, [b_ir.add(r_off, cv)])
                    av = b_ir.load(b_ir.gep(blk_p, [b_ir.add(b_ir.mul(cv, c_d), rv)]))
                    b_ir.store(b_ir.fadd(b_ir.load(dst), av), dst)
            b_ir.branch(p_nx)

            b_ir.position_at_end(p_of)
            b_ir.cbranch(b_ir.icmp_signed("<", row_i, kv), p_lt, p_nx)

            b_ir.position_at_end(p_lt)
            yi_p = b_ir.gep(ywork_p, [b_ir.mul(row_i, c_dd)])
            with emit_counted_loop(b_ir, 0, d * d, 1, "cpy") as ev:
                b_ir.store(b_ir.load(b_ir.gep(blk_p, [ev])), b_ir.gep(yi_p, [ev]))
            b_ir.store(z0, el_a)
            w_c = fn.append_basic_block("wc")
            w_ck = fn.append_basic_block("wck")
            w_b = fn.append_basic_block("wb")
            ps_in = fn.append_basic_block("psi")
            w_pre = b_ir.block
            b_ir.branch(w_c)
            b_ir.position_at_end(w_c)
            cv_et = b_ir.phi(i64)
            cv_et.add_incoming(row_i, w_pre)
            b_ir.cbranch(b_ir.icmp_signed(">=", cv_et, z0), w_ck, ps_in)
            b_ir.position_at_end(w_ck)
            is_unmarked = b_ir.icmp_signed(
                "==", b_ir.load(b_ir.gep(bwork_p, [cv_et])), ir.Constant(i8, 0)
            )
            b_ir.cbranch(is_unmarked, w_b, ps_in)
            b_ir.position_at_end(w_b)
            el_v = b_ir.load(el_a)
            b_ir.store(cv_et, b_ir.gep(iwork_p, [el_v]))
            b_ir.store(b_ir.add(el_v, z1), el_a)
            b_ir.store(ir.Constant(i8, 1), b_ir.gep(bwork_p, [cv_et]))
            cv_et.add_incoming(b_ir.load(b_ir.gep(betree_p, [cv_et])), w_b)
            b_ir.branch(w_c)

            b_ir.position_at_end(ps_in)
            q0 = b_ir.sub(b_ir.load(el_a), z1)
            with emit_counted_loop(b_ir, q0, -1, -1, "push") as qv:
                t_new = b_ir.sub(b_ir.load(top_a), z1)
                b_ir.store(t_new, top_a)
                b_ir.store(b_ir.load(b_ir.gep(iwork_p, [qv])), b_ir.gep(iwork_p, [t_new]))
            b_ir.branch(p_nx)

            b_ir.position_at_end(p_nx)

        top0 = b_ir.load(top_a)
        with emit_counted_loop(b_ir, top0, v_val, 1, "sw") as idx:
            col_c = b_ir.load(b_ir.gep(iwork_p, [idx]))
            b_ir.store(ir.Constant(i8, 0), b_ir.gep(bwork_p, [col_c]))
            yc_p = b_ir.gep(ywork_p, [b_ir.mul(col_c, c_dd)])
            lp_s = b_ir.load(b_ir.gep(blp_p, [col_c]))
            lp_e = b_ir.load(b_ir.gep(lnext_p, [col_c]))

            with emit_counted_loop(b_ir, lp_s, lp_e, 1, "sub") as lpv:
                row_r = b_ir.load(b_ir.gep(bli_p, [lpv]))
                lrc_p = b_ir.gep(blx_p, [b_ir.mul(lpv, c_dd)])
                yr_p = b_ir.gep(ywork_p, [b_ir.mul(row_r, c_dd)])
                with emit_counted_loop(b_ir, 0, d, 1, "gm_a") as av:
                    a_off = b_ir.mul(av, c_d)
                    with emit_counted_loop(b_ir, 0, d, 1, "gm_b") as bv:
                        def _gdot(qv: Any, acc: Any) -> Any:
                            lv = b_ir.load(b_ir.gep(lrc_p, [b_ir.add(a_off, qv)]))
                            yv = b_ir.load(b_ir.gep(yc_p, [b_ir.add(b_ir.mul(qv, c_d), bv)]))
                            return b_ir.fadd(acc, b_ir.fmul(lv, yv))

                        dot_v = emit_reduction_loop(b_ir, 0, d, 1, zero_f, "gm_q", _gdot)
                        yp = b_ir.gep(yr_p, [b_ir.add(a_off, bv)])
                        b_ir.store(b_ir.fsub(b_ir.load(yp), dot_v), yp)

            lkc_p = b_ir.gep(blx_p, [b_ir.mul(lp_e, c_dd)])
            with emit_counted_loop(b_ir, 0, d, 1, "tr_r") as rv:
                r_off = b_ir.mul(rv, c_d)
                with emit_counted_loop(b_ir, 0, d, 1, "tr_s") as sv:
                    src = b_ir.gep(yc_p, [b_ir.add(b_ir.mul(sv, c_d), rv)])
                    val = b_ir.load(src)
                    b_ir.store(zero_f, src)
                    dst_off = b_ir.add(r_off, sv)
                    b_ir.store(val, b_ir.gep(yt_p, [dst_off]))
                    b_ir.store(val, b_ir.gep(lkc_p, [dst_off]))

            dc_p = b_ir.gep(bd_p, [b_ir.mul(col_c, c_dd)])
            dinv_c = b_ir.gep(bdinv_p, [b_ir.mul(col_c, c_d)])
            with emit_counted_loop(b_ir, 0, d, 1, "slv_r") as rv:
                row_p = b_ir.gep(lkc_p, [b_ir.mul(rv, c_d)])
                emit_dense_signed_ldlt_solve_vec(b_ir, dc_p, dinv_c, row_p, d, dt, "ss")

            with emit_counted_loop(b_ir, 0, d, 1, "sc_r") as rv:
                r_off = b_ir.mul(rv, c_d)
                rp1 = b_ir.add(rv, z1)
                with emit_counted_loop(b_ir, 0, rp1, 1, "sc_s") as sv:
                    s_off = b_ir.mul(sv, c_d)

                    def _sdot(qv: Any, acc: Any) -> Any:
                        lv = b_ir.load(b_ir.gep(lkc_p, [b_ir.add(r_off, qv)]))
                        yv = b_ir.load(b_ir.gep(yt_p, [b_ir.add(s_off, qv)]))
                        return b_ir.fadd(acc, b_ir.fmul(lv, yv))

                    dot_v = emit_reduction_loop(b_ir, 0, d, 1, zero_f, "sc_q", _sdot)
                    dp = b_ir.gep(dk_p, [b_ir.add(r_off, sv)])
                    b_ir.store(b_ir.fsub(b_ir.load(dp), dot_v), dp)

            b_ir.store(kv, b_ir.gep(bli_p, [lp_e]))
            b_ir.store(b_ir.add(lp_e, z1), b_ir.gep(lnext_p, [col_c]))

        b_ir.store(ir.Constant(i8, 0), b_ir.gep(bwork_p, [kv]))
        sgn_k = b_ir.load(b_ir.gep(sign_p, [kv]))
        emit_dense_signed_ldlt_factor(
            b_ir, module, dk_p, dinv_k, d, dt, sgn_k, reg_eps, reg_delta, bb_num_err, "sdiag"
        )

    b_ir.branch(bb_ok)
    b_ir.position_at_end(bb_ok)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.OK)))
    b_ir.position_at_end(bb_ws_err)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.ERR_WORKSPACE)))
    b_ir.position_at_end(bb_num_err)
    b_ir.ret(ir.Constant(i32, int(KernelStatus.ERR_NUMERIC)))
    return fn


__all__ = [
    "block_sqd_ldl_workspace_bytes",
    "slice_block_sqd_ws",
    "emit_block_sqd_ldl_factor_fn",
]
