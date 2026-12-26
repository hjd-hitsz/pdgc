from __future__ import annotations

from math import prod
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....exceptions import PDGCCompileError
from ....typing.shapes import SymDim
from ...ir.kernel_ir import BatchPermuteStage, SmallLinalgKind, SmallLinalgStage
from ._blas_symbols import declare_gemm
from ._ir_kit import emit_counted_loop, emit_reduction_loop
from ._linalg_factor_emit import (
    emit_cholesky_inline,
    emit_cholesky_lapack,
    emit_lu_solve_inline,
    emit_lu_solve_lapack,
    emit_trsm_blas,
    emit_trsm_inline,
)
from ._simd_emit import (
    declare_vec_fmuladd,
    declare_vec_reduce_fadd,
    detect_simd_width,
    emit_splat,
    emit_vec_load,
    emit_vec_store,
    is_nvptx_module,
    vec_const,
)
from .scalar_emit import dtype_to_llvm, llvm_const


def _emit_matmul_blas(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    a_ptr: Any,
    b_ptr: Any,
    c_ptr: Any,
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    dtype: np.dtype,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
) -> None:
    i8, i32 = ir.IntType(8), ir.IntType(32)
    ty = dtype_to_llvm(dtype)
    if len(a_shape) == 2:
        m, k_dim = (a_shape[1], a_shape[0]) if trans_a else (a_shape[0], a_shape[1])
    else:
        m, k_dim = 1, a_shape[0]
    n = (b_shape[0] if trans_b else b_shape[1]) if len(b_shape) == 2 else 1
    lda_a = m if trans_a else k_dim
    ldb_b = k_dim if trans_b else n

    tb_p = entry_builder.alloca(i8)
    ta_p = entry_builder.alloca(i8)
    n_p = entry_builder.alloca(i32)
    m_p = entry_builder.alloca(i32)
    k_p = entry_builder.alloca(i32)
    ldb_p = entry_builder.alloca(i32)
    lda_p = entry_builder.alloca(i32)
    one_p = entry_builder.alloca(ty)
    zero_p = entry_builder.alloca(ty)
    entry_builder.store(ir.Constant(i8, ord("T" if trans_b else "N")), tb_p)
    entry_builder.store(ir.Constant(i8, ord("T" if trans_a else "N")), ta_p)
    entry_builder.store(ir.Constant(i32, n), n_p)
    entry_builder.store(ir.Constant(i32, m), m_p)
    entry_builder.store(ir.Constant(i32, k_dim), k_p)
    entry_builder.store(ir.Constant(i32, ldb_b), ldb_p)
    entry_builder.store(ir.Constant(i32, lda_a), lda_p)
    entry_builder.store(llvm_const(dtype, 1.0), one_p)
    entry_builder.store(llvm_const(dtype, 0.0), zero_p)

    gemm = declare_gemm(module, dtype)
    builder.call(
        gemm,
        [tb_p, ta_p, n_p, m_p, k_p, one_p, b_ptr, ldb_p, a_ptr, lda_p, zero_p, c_ptr, n_p],
    )


def _emit_multi_acc_loop(
    builder: Any,
    start: int,
    end: int,
    step: int,
    inits: list[Any],
    tag: str,
    step_fn: Any,
) -> list[Any]:
    i64 = ir.IntType(64)
    fn = builder.function
    pre_bb = builder.block
    cond_bb = fn.append_basic_block(f"{tag}_c")
    body_bb = fn.append_basic_block(f"{tag}_b")
    done_bb = fn.append_basic_block(f"{tag}_d")
    builder.branch(cond_bb)
    builder.position_at_end(cond_bb)
    kv = builder.phi(i64)
    kv.add_incoming(ir.Constant(i64, start), pre_bb)
    phis = [builder.phi(init.type) for init in inits]
    for phi, init in zip(phis, inits):
        phi.add_incoming(init, pre_bb)
    builder.cbranch(builder.icmp_signed("<", kv, ir.Constant(i64, end)), body_bb, done_bb)
    builder.position_at_end(body_bb)
    nexts = step_fn(kv, phis)
    latch_bb = builder.block
    kv.add_incoming(builder.add(kv, ir.Constant(i64, step)), latch_bb)
    for phi, nxt in zip(phis, nexts):
        phi.add_incoming(nxt, latch_bb)
    builder.branch(cond_bb)
    builder.position_at_end(done_bb)
    return phis


def _emit_matmul(
    builder: Any,
    module: ir.Module,
    a_ptr: Any,
    b_ptr: Any,
    c_ptr: Any,
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    dtype: np.dtype,
    tag: str,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
) -> None:
    i32, i64 = ir.IntType(32), ir.IntType(64)
    if len(a_shape) == 2:
        m, k_dim = (a_shape[1], a_shape[0]) if trans_a else (a_shape[0], a_shape[1])
    else:
        m, k_dim = 1, a_shape[0]
    n = (b_shape[0] if trans_b else b_shape[1]) if len(b_shape) == 2 else 1
    if m == 0 or n == 0:
        return
    zero = llvm_const(dtype, 0.0)
    c_m, c_k, c_n = ir.Constant(i64, m), ir.Constant(i64, k_dim), ir.Constant(i64, n)

    w = detect_simd_width(dtype, module=module)
    vw = w
    while vw > 1 and n < vw:
        vw //= 2
    kv_w = w
    while kv_w > 1 and k_dim < kv_w:
        kv_w //= 2
    mv_w = w
    while mv_w > 1 and m < mv_w:
        mv_w //= 2

    mr = min(m, 4)
    m_blk = (m // mr) * mr
    i_ranges: list[tuple[int, int, int, str]] = [(0, m_blk, mr, "im")]
    if m > m_blk:
        i_ranges.append((m_blk, m, m - m_blk, "ir"))

    if not trans_b:
        if vw > 1 and n >= vw:
            n_vec = n & -vw
            n_vec2 = (n & -(2 * vw)) if n >= 2 * vw else 0
            fma_fn = declare_vec_fmuladd(module, dtype, vw)
            vzero = vec_const(dtype, vw, 0.0)
            j_strips: list[tuple[int, int, int, str]] = []
            if n_vec2 > 0:
                j_strips.append((0, n_vec2, 2, f"{tag}_j2"))
            if n_vec > n_vec2:
                j_strips.append((n_vec2, n_vec, 1, f"{tag}_j1"))
            for j_lo, j_hi, nr_vecs, j_tag in j_strips:
                with emit_counted_loop(builder, j_lo, j_hi, nr_vecs * vw, j_tag) as jv:
                    j_cols = [builder.add(jv, ir.Constant(i64, c * vw)) for c in range(nr_vecs)]
                    for i_lo, i_hi, rows, i_sfx in i_ranges:
                        it = f"{j_tag}_{i_sfx}"
                        with emit_counted_loop(builder, i_lo, i_hi, rows, it) as iv:
                            row_ids = [builder.add(iv, ir.Constant(i64, r)) for r in range(rows)]
                            a_rows = [builder.mul(ri, c_k) for ri in row_ids]
                            c_rows = [builder.mul(ri, c_n) for ri in row_ids]

                            def _k_tile(
                                kv: Any,
                                phis: list[Any],
                                _row_ids: list[Any] = row_ids,
                                _a_rows: list[Any] = a_rows,
                                _j_cols: list[Any] = j_cols,
                                _rows: int = rows,
                                _nr_vecs: int = nr_vecs,
                            ) -> list[Any]:
                                b_row = builder.mul(kv, c_n)
                                b_vs = [
                                    emit_vec_load(builder, b_ptr, builder.add(b_row, jc), dtype, vw)
                                    for jc in _j_cols
                                ]
                                km = builder.mul(kv, c_m) if trans_a else None
                                out_v: list[Any] = []
                                for r in range(_rows):
                                    a_off = (
                                        builder.add(km, _row_ids[r])
                                        if trans_a
                                        else builder.add(_a_rows[r], kv)
                                    )
                                    a_v = emit_splat(
                                        builder, builder.load(builder.gep(a_ptr, [a_off])), vw
                                    )
                                    base = r * _nr_vecs
                                    for c in range(_nr_vecs):
                                        out_v.append(
                                            builder.call(fma_fn, [a_v, b_vs[c], phis[base + c]])
                                        )
                                return out_v

                            accs = _emit_multi_acc_loop(
                                builder, 0, k_dim, 1, [vzero] * (rows * nr_vecs), f"{it}_k", _k_tile
                            )
                            for r in range(rows):
                                base = r * nr_vecs
                                for c in range(nr_vecs):
                                    emit_vec_store(
                                        builder,
                                        accs[base + c],
                                        c_ptr,
                                        builder.add(c_rows[r], j_cols[c]),
                                        dtype,
                                        vw,
                                    )
        else:
            n_vec = 0

        if n == 1 and not trans_a and kv_w > 1 and k_dim >= kv_w:
            k_vec = k_dim & -kv_w
            fma_k = declare_vec_fmuladd(module, dtype, kv_w)
            red_k = declare_vec_reduce_fadd(module, dtype, kv_w)
            vzero_k = vec_const(dtype, kv_w, 0.0)
            for i_lo, i_hi, rows, i_sfx in i_ranges:
                it = f"{tag}_mv_{i_sfx}"
                with emit_counted_loop(builder, i_lo, i_hi, rows, it) as iv:
                    row_ids = [builder.add(iv, ir.Constant(i64, r)) for r in range(rows)]
                    a_rows = [builder.mul(ri, c_k) for ri in row_ids]

                    def _mv_vstep(
                        kv: Any, phis: list[Any], _a_rows: list[Any] = a_rows, _rows: int = rows
                    ) -> list[Any]:
                        bv = emit_vec_load(builder, b_ptr, kv, dtype, kv_w)
                        return [
                            builder.call(
                                fma_k,
                                [
                                    emit_vec_load(
                                        builder, a_ptr, builder.add(_a_rows[r], kv), dtype, kv_w
                                    ),
                                    bv,
                                    phis[r],
                                ],
                            )
                            for r in range(_rows)
                        ]

                    vaccs = _emit_multi_acc_loop(
                        builder, 0, k_vec, kv_w, [vzero_k] * rows, f"{it}_kv", _mv_vstep
                    )
                    accs = [builder.call(red_k, [zero, v]) for v in vaccs]
                    if k_vec < k_dim:
                        def _mv_tstep(
                            kt: Any,
                            phis: list[Any],
                            _a_rows: list[Any] = a_rows,
                            _rows: int = rows,
                        ) -> list[Any]:
                            bs = builder.load(builder.gep(b_ptr, [kt]))
                            return [
                                builder.fadd(
                                    phis[r],
                                    builder.fmul(
                                        builder.load(
                                            builder.gep(a_ptr, [builder.add(_a_rows[r], kt)])
                                        ),
                                        bs,
                                    ),
                                )
                                for r in range(_rows)
                            ]

                        accs = _emit_multi_acc_loop(
                            builder, k_vec, k_dim, 1, accs, f"{it}_kt", _mv_tstep
                        )
                    for r in range(rows):
                        builder.store(accs[r], builder.gep(c_ptr, [row_ids[r]]))
        elif n == 1 and trans_a and mv_w > 1 and m >= mv_w:
            m_vec = m & -mv_w
            fma_m = declare_vec_fmuladd(module, dtype, mv_w)
            vzero_m = vec_const(dtype, mv_w, 0.0)
            with emit_counted_loop(builder, 0, m_vec, mv_w, f"{tag}_mtv") as iv:
                def _mtv_step(kv: Any, vacc: Any) -> Any:
                    b_v = emit_splat(builder, builder.load(builder.gep(b_ptr, [kv])), mv_w)
                    a_v = emit_vec_load(
                        builder, a_ptr, builder.add(builder.mul(kv, c_m), iv), dtype, mv_w
                    )
                    return builder.call(fma_m, [a_v, b_v, vacc])

                vacc_out = emit_reduction_loop(
                    builder, 0, k_dim, 1, vzero_m, f"{tag}_mtvk", _mtv_step
                )
                emit_vec_store(builder, vacc_out, c_ptr, iv, dtype, mv_w)
            if m_vec < m:
                rem_rows = m - m_vec
                row_ids = [ir.Constant(i64, m_vec + r) for r in range(rem_rows)]

                def _mtr_step(kv: Any, phis: list[Any]) -> list[Any]:
                    bs = builder.load(builder.gep(b_ptr, [kv]))
                    km = builder.mul(kv, c_m)
                    return [
                        builder.fadd(
                            phis[r],
                            builder.fmul(
                                builder.load(builder.gep(a_ptr, [builder.add(km, row_ids[r])])), bs
                            ),
                        )
                        for r in range(rem_rows)
                    ]

                accs = _emit_multi_acc_loop(
                    builder, 0, k_dim, 1, [zero] * rem_rows, f"{tag}_mtrk", _mtr_step
                )
                for r in range(rem_rows):
                    builder.store(accs[r], builder.gep(c_ptr, [row_ids[r]]))
        elif n_vec < n:
            with emit_counted_loop(builder, n_vec, n, 1, f"{tag}_js") as jv:
                for i_lo, i_hi, rows, i_sfx in i_ranges:
                    it = f"{tag}_js_{i_sfx}"
                    with emit_counted_loop(builder, i_lo, i_hi, rows, it) as iv:
                        row_ids = [builder.add(iv, ir.Constant(i64, r)) for r in range(rows)]
                        a_rows = [builder.mul(ri, c_k) for ri in row_ids]
                        c_rows = [builder.mul(ri, c_n) for ri in row_ids]

                        def _sk_tile(
                            kv: Any,
                            phis: list[Any],
                            _row_ids: list[Any] = row_ids,
                            _a_rows: list[Any] = a_rows,
                            _rows: int = rows,
                        ) -> list[Any]:
                            bs = builder.load(
                                builder.gep(b_ptr, [builder.add(builder.mul(kv, c_n), jv)])
                            )
                            km = builder.mul(kv, c_m) if trans_a else None
                            return [
                                builder.fadd(
                                    phis[r],
                                    builder.fmul(
                                        builder.load(
                                            builder.gep(
                                                a_ptr,
                                                [
                                                    builder.add(km, _row_ids[r])
                                                    if trans_a
                                                    else builder.add(_a_rows[r], kv)
                                                ],
                                            )
                                        ),
                                        bs,
                                    ),
                                )
                                for r in range(_rows)
                            ]

                        accs = _emit_multi_acc_loop(
                            builder, 0, k_dim, 1, [zero] * rows, f"{it}_k", _sk_tile
                        )
                        for r in range(rows):
                            builder.store(accs[r], builder.gep(c_ptr, [builder.add(c_rows[r], jv)]))
    elif not trans_a:
        with emit_counted_loop(builder, 0, n, 1, f"{tag}_tbj") as jv:
            b_row = builder.mul(jv, c_k)
            for i_lo, i_hi, rows, i_sfx in i_ranges:
                it = f"{tag}_tb_{i_sfx}"
                with emit_counted_loop(builder, i_lo, i_hi, rows, it) as iv:
                    row_ids = [builder.add(iv, ir.Constant(i64, r)) for r in range(rows)]
                    a_rows = [builder.mul(ri, c_k) for ri in row_ids]
                    c_rows = [builder.mul(ri, c_n) for ri in row_ids]
                    if kv_w > 1 and k_dim >= kv_w:
                        k_vec = k_dim & -kv_w
                        fma_k = declare_vec_fmuladd(module, dtype, kv_w)
                        red_k = declare_vec_reduce_fadd(module, dtype, kv_w)
                        vzero_k = vec_const(dtype, kv_w, 0.0)

                        def _tb_vstep(
                            kv: Any, phis: list[Any], _a_rows: list[Any] = a_rows, _rows: int = rows
                        ) -> list[Any]:
                            bv = emit_vec_load(builder, b_ptr, builder.add(b_row, kv), dtype, kv_w)
                            return [
                                builder.call(
                                    fma_k,
                                    [
                                        emit_vec_load(
                                            builder, a_ptr, builder.add(_a_rows[r], kv), dtype, kv_w
                                        ),
                                        bv,
                                        phis[r],
                                    ],
                                )
                                for r in range(_rows)
                            ]

                        vaccs = _emit_multi_acc_loop(
                            builder, 0, k_vec, kv_w, [vzero_k] * rows, f"{it}_kv", _tb_vstep
                        )
                        accs = [builder.call(red_k, [zero, v]) for v in vaccs]
                        k_tail = k_vec
                    else:
                        accs = [zero] * rows
                        k_tail = 0

                    if k_tail < k_dim:
                        def _tb_tstep(
                            kt: Any, phis: list[Any], _a_rows: list[Any] = a_rows, _rows: int = rows
                        ) -> list[Any]:
                            bs = builder.load(builder.gep(b_ptr, [builder.add(b_row, kt)]))
                            return [
                                builder.fadd(
                                    phis[r],
                                    builder.fmul(
                                        builder.load(
                                            builder.gep(a_ptr, [builder.add(_a_rows[r], kt)])
                                        ),
                                        bs,
                                    ),
                                )
                                for r in range(_rows)
                            ]

                        accs = _emit_multi_acc_loop(
                            builder, k_tail, k_dim, 1, accs, f"{it}_kt", _tb_tstep
                        )
                    for r in range(rows):
                        builder.store(accs[r], builder.gep(c_ptr, [builder.add(c_rows[r], jv)]))
    else:
        nr = min(n, 4)
        n_blk = (n // nr) * nr
        j_ranges: list[tuple[int, int, int, str]] = [(0, n_blk, nr, "jm")]
        if n > n_blk:
            j_ranges.append((n_blk, n, n - n_blk, "jr"))
        if mv_w > 1 and m >= mv_w:
            m_vec = m & -mv_w
            fma_m = declare_vec_fmuladd(module, dtype, mv_w)
            vzero_m = vec_const(dtype, mv_w, 0.0)
            with emit_counted_loop(builder, 0, m_vec, mv_w, f"{tag}_tti") as iv:
                c_lane_rows = [
                    builder.mul(builder.add(iv, ir.Constant(i64, ln)), c_n) for ln in range(mv_w)
                ]
                for j_lo, j_hi, cols, j_sfx in j_ranges:
                    jt = f"{tag}_tt_{j_sfx}"
                    with emit_counted_loop(builder, j_lo, j_hi, cols, jt) as jv:
                        col_ids = [builder.add(jv, ir.Constant(i64, c)) for c in range(cols)]
                        b_rows = [builder.mul(ci, c_k) for ci in col_ids]

                        def _tt_vstep(
                            kv: Any, phis: list[Any], _b_rows: list[Any] = b_rows, _cols: int = cols
                        ) -> list[Any]:
                            a_v = emit_vec_load(
                                builder, a_ptr, builder.add(builder.mul(kv, c_m), iv), dtype, mv_w
                            )
                            return [
                                builder.call(
                                    fma_m,
                                    [
                                        a_v,
                                        emit_splat(
                                            builder,
                                            builder.load(
                                                builder.gep(b_ptr, [builder.add(_b_rows[c], kv)])
                                            ),
                                            mv_w,
                                        ),
                                        phis[c],
                                    ],
                                )
                                for c in range(_cols)
                            ]

                        vaccs = _emit_multi_acc_loop(
                            builder, 0, k_dim, 1, [vzero_m] * cols, f"{jt}_k", _tt_vstep
                        )
                        for ln in range(mv_w):
                            ln_c = ir.Constant(i32, ln)
                            for c in range(cols):
                                val = builder.extract_element(vaccs[c], ln_c)
                                c_off = builder.add(c_lane_rows[ln], col_ids[c])
                                builder.store(val, builder.gep(c_ptr, [c_off]))
        else:
            m_vec = 0

        if m_vec < m:
            with emit_counted_loop(builder, m_vec, m, 1, f"{tag}_tts") as iv:
                c_row = builder.mul(iv, c_n)
                for j_lo, j_hi, cols, j_sfx in j_ranges:
                    jt = f"{tag}_tts_{j_sfx}"
                    with emit_counted_loop(builder, j_lo, j_hi, cols, jt) as jv:
                        col_ids = [builder.add(jv, ir.Constant(i64, c)) for c in range(cols)]
                        b_rows = [builder.mul(ci, c_k) for ci in col_ids]

                        def _tt_sstep(
                            kv: Any, phis: list[Any], _b_rows: list[Any] = b_rows, _cols: int = cols
                        ) -> list[Any]:
                            a_s = builder.load(
                                builder.gep(a_ptr, [builder.add(builder.mul(kv, c_m), iv)])
                            )
                            return [
                                builder.fadd(
                                    phis[c],
                                    builder.fmul(
                                        a_s,
                                        builder.load(
                                            builder.gep(b_ptr, [builder.add(_b_rows[c], kv)])
                                        ),
                                    ),
                                )
                                for c in range(_cols)
                            ]

                        accs = _emit_multi_acc_loop(
                            builder, 0, k_dim, 1, [zero] * cols, f"{jt}_k", _tt_sstep
                        )
                        for c in range(cols):
                            c_off = builder.add(c_row, col_ids[c])
                            builder.store(accs[c], builder.gep(c_ptr, [c_off]))


def emit_small_linalg_body(
    builder: Any,
    entry_builder: Any,
    module: ir.Module,
    stage: SmallLinalgStage,
    in_ptrs: list[Any],
    out_ptr: Any,
    err_bb: ir.Block,
    *,
    work_ptr: Any = None,
    ipiv_ptr: Any = None,
    rhs_work_ptr: Any = None,
) -> None:
    tag = f"la{stage.id}"
    use_blas = stage.use_blas and not is_nvptx_module(module)
    if stage.kind == SmallLinalgKind.MATMUL:
        if use_blas:
            _emit_matmul_blas(
                builder,
                entry_builder,
                module,
                in_ptrs[0],
                in_ptrs[1],
                out_ptr,
                stage.input_inner_shapes[0],
                stage.input_inner_shapes[1],
                stage.dtype,
                trans_a=stage.trans_a,
                trans_b=stage.trans_b,
            )
        else:
            _emit_matmul(
                builder,
                module,
                in_ptrs[0],
                in_ptrs[1],
                out_ptr,
                stage.input_inner_shapes[0],
                stage.input_inner_shapes[1],
                stage.dtype,
                tag,
                trans_a=stage.trans_a,
                trans_b=stage.trans_b,
            )
    elif stage.kind == SmallLinalgKind.CHOLESKY:
        n = stage.input_inner_shapes[0][0]
        if use_blas:
            emit_cholesky_lapack(
                builder, entry_builder, module, in_ptrs[0], out_ptr, n, stage.dtype, err_bb, tag
            )
        else:
            emit_cholesky_inline(builder, module, in_ptrs[0], out_ptr, n, stage.dtype, err_bb, tag)
    elif stage.kind == SmallLinalgKind.TRSM:
        n = stage.input_inner_shapes[0][0]
        b_sh = stage.input_inner_shapes[1]
        k_cols = b_sh[1] if len(b_sh) == 2 else 1
        if use_blas:
            emit_trsm_blas(
                builder,
                entry_builder,
                module,
                in_ptrs[0],
                in_ptrs[1],
                out_ptr,
                n,
                k_cols,
                stage.dtype,
                stage.lower,
                stage.trans,
            )
        else:
            emit_trsm_inline(
                builder,
                in_ptrs[0],
                in_ptrs[1],
                out_ptr,
                n,
                k_cols,
                stage.dtype,
                stage.lower,
                stage.trans,
                tag,
            )
    elif stage.kind == SmallLinalgKind.LU_SOLVE:
        if work_ptr is None:
            raise PDGCCompileError("LU_SOLVE stage requires work_buf")
        n = stage.input_inner_shapes[0][0]
        b_sh = stage.input_inner_shapes[1]
        k_cols = b_sh[1] if len(b_sh) == 2 else 1
        if use_blas:
            if ipiv_ptr is None:
                raise PDGCCompileError("LU_SOLVE LAPACK stage requires ipiv_buf")
            emit_lu_solve_lapack(
                builder,
                entry_builder,
                module,
                work_ptr,
                ipiv_ptr,
                rhs_work_ptr,
                in_ptrs[0],
                in_ptrs[1],
                out_ptr,
                n,
                k_cols,
                stage.dtype,
                err_bb,
                tag,
            )
        else:
            emit_lu_solve_inline(
                builder,
                module,
                work_ptr,
                in_ptrs[0],
                in_ptrs[1],
                out_ptr,
                n,
                k_cols,
                stage.dtype,
                err_bb,
                tag,
            )
    else:
        raise PDGCCompileError(f"Unsupported SmallLinalgKind: {stage.kind}")


def emit_batch_permute(
    builder: Any,
    stage: BatchPermuteStage,
    src_ptr: Any,
    dst_ptr: Any,
    sym_vals: dict[SymDim, Any],
) -> None:
    i64 = ir.IntType(64)
    z0 = ir.Constant(i64, 0)
    src_lens = [
        sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        for d in stage.src_batch_dims
    ]
    dst_lens = [src_lens[p] for p in stage.perm]
    inner_sz = prod(stage.inner_shape)
    if inner_sz == 0:
        return

    fn = builder.function
    skip_bb = fn.append_basic_block(f"perm{stage.id}_skip")
    run_bb = fn.append_basic_block(f"perm{stage.id}_run")
    has_zero: Any = ir.Constant(ir.IntType(1), 0)
    for ln in dst_lens:
        has_zero = builder.or_(has_zero, builder.icmp_signed("<=", ln, z0))
    builder.cbranch(has_zero, skip_bb, run_bb)
    builder.position_at_end(run_bb)

    ivs: list[Any] = []
    inc_bbs: list[ir.Block] = []
    done_bbs: list[ir.Block] = []
    for axis, ln in enumerate(dst_lens):
        pre = builder.block
        cond_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_c")
        body_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_b")
        inc_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_i")
        done_bb = fn.append_basic_block(f"perm{stage.id}_d{axis}_d")
        builder.branch(cond_bb)
        builder.position_at_end(cond_bb)
        iv = builder.phi(i64)
        iv.add_incoming(z0, pre)
        builder.cbranch(builder.icmp_signed("<", iv, ln), body_bb, done_bb)
        builder.position_at_end(inc_bb)
        iv.add_incoming(builder.add(iv, ir.Constant(i64, 1)), inc_bb)
        builder.branch(cond_bb)
        builder.position_at_end(body_bb)
        ivs.append(iv)
        inc_bbs.append(inc_bb)
        done_bbs.append(done_bb)

    dst_off: Any = z0
    for iv, ln in zip(ivs, dst_lens):
        dst_off = builder.add(builder.mul(dst_off, ln), iv)
    dst_off = builder.mul(dst_off, ir.Constant(i64, inner_sz))

    src_coords: list[Any] = [z0] * len(stage.perm)
    for dst_ax, src_ax in enumerate(stage.perm):
        src_coords[src_ax] = ivs[dst_ax]
    src_off: Any = z0
    for sc, ln in zip(src_coords, src_lens):
        src_off = builder.add(builder.mul(src_off, ln), sc)
    src_off = builder.mul(src_off, ir.Constant(i64, inner_sz))

    with emit_counted_loop(builder, 0, inner_sz, 1, f"perm{stage.id}_in") as kv:
        val = builder.load(builder.gep(src_ptr, [builder.add(src_off, kv)]))
        builder.store(val, builder.gep(dst_ptr, [builder.add(dst_off, kv)]))

    for inc_bb, done_bb in zip(reversed(inc_bbs), reversed(done_bbs)):
        builder.branch(inc_bb)
        builder.position_at_end(done_bb)
    builder.branch(skip_bb)
    builder.position_at_end(skip_bb)


__all__ = [
    "emit_cholesky_inline",
    "emit_trsm_inline",
    "emit_lu_solve_inline",
    "emit_small_linalg_body",
    "emit_batch_permute",
]
