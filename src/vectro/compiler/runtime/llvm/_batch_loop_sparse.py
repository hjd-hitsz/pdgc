from __future__ import annotations

from math import prod
from typing import Any

import llvmlite.ir as ir
import numpy as np

from ....typing.dtypes import is_bool_dtype, is_float_dtype
from ....typing.shapes import HybridShape, SymDim
from ...ir.kernel_ir import (
    BatchLoop,
    BufferSpec,
    GatherBound,
    GatherLoad,
    GatherWindowLoad,
    ScatterAdd,
    WorkspaceBuf,
)
from ._ir_kit import emit_counted_loop


def _shape_count(builder: Any, shape: HybridShape, sym_vals: dict[SymDim, Any]) -> Any:
    i64 = ir.IntType(64)
    total: Any = ir.Constant(i64, shape.inner_size)
    for d in shape.batch_dims:
        dlen = sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        total = builder.mul(total, dlen)
    return total


def _horner_offset(
    builder: Any,
    shape: HybridShape,
    dim_map: tuple[int | None, ...],
    loop_vars: list[Any],
    sym_vals: dict[SymDim, Any],
) -> Any:
    i64 = ir.IntType(64)
    off: Any = ir.Constant(i64, 0)
    for d, mapped in zip(shape.batch_dims, dim_map):
        dim_len = sym_vals[d] if isinstance(d, SymDim) else ir.Constant(i64, int(d))
        idx_v = loop_vars[mapped] if mapped is not None else ir.Constant(i64, 0)
        off = builder.add(builder.mul(off, dim_len), idx_v)
    return builder.mul(off, ir.Constant(i64, shape.inner_size))


def _load_elem(builder: Any, ptr: Any, idx: Any, dtype: np.dtype) -> Any:
    v = builder.load(builder.gep(ptr, [idx]))
    if is_bool_dtype(dtype):
        return builder.icmp_unsigned("!=", v, ir.Constant(ir.IntType(8), 0))
    return v


def _store_elem(builder: Any, val: Any, ptr: Any, idx: Any, dtype: np.dtype) -> None:
    out_v = builder.zext(val, ir.IntType(8)) if is_bool_dtype(dtype) else val
    builder.store(out_v, builder.gep(ptr, [idx]))


def _accum_sum(builder: Any, ptr: Any, pos: Any, val: Any, dtype: np.dtype) -> None:
    old = _load_elem(builder, ptr, pos, dtype)
    comb = builder.fadd(old, val) if is_float_dtype(dtype) else builder.add(old, val)
    _store_elem(builder, comb, ptr, pos, dtype)


def emit_bounds_check(
    builder: Any,
    bnd: GatherBound,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_ptrs: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    err_bounds_bb: ir.Block,
    tag: str,
    *,
    elem_range: tuple[Any, Any] | None = None,
) -> None:
    i64 = ir.IntType(64)
    tgt_spec = specs[bnd.target_buf]
    limit = (
        sym_vals[bnd.target_dim]
        if bnd.target_dim is not None
        else ir.Constant(i64, int(tgt_spec.shape.inner_shape[0]))
    )
    idx_spec = specs[bnd.index_name]
    idx_ptr = buf_ptrs[bnd.index_name]
    if elem_range is None:
        start_v: Any = ir.Constant(i64, 0)
        end_v: Any = _shape_count(builder, bnd.index_shape, sym_vals)
    else:
        start_v, end_v = elem_range

    fn = builder.function
    with emit_counted_loop(builder, start_v, end_v, 1, f"{tag}_b") as iv:
        raw = builder.load(builder.gep(idx_ptr, [iv]))
        idx64 = builder.sext(raw, i64) if idx_spec.dtype == np.dtype(np.int32) else raw
        lo = builder.add(idx64, ir.Constant(i64, bnd.min_offset))
        hi = builder.add(idx64, ir.Constant(i64, bnd.max_offset_exclusive))
        bad = builder.or_(
            builder.icmp_signed("<", lo, ir.Constant(i64, 0)),
            builder.icmp_signed(">", hi, limit),
        )
        ok_bb = fn.append_basic_block(f"{tag}_bok")
        builder.cbranch(bad, err_bounds_bb, ok_bb)
        builder.position_at_end(ok_bb)


def emit_gather_load(
    builder: Any,
    ld: GatherLoad | GatherWindowLoad,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_ptrs: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    loop_vars: list[Any],
    load_vals: dict[int, Any],
) -> None:
    i64 = ir.IntType(64)
    tbl_ptr = buf_ptrs[ld.table_name]
    t_in_sz = prod(ld.table_inner_shape)
    cur = 0
    if isinstance(ld, GatherLoad):
        idx_ptr, idx_spec = buf_ptrs[ld.idx_buf_name], specs[ld.idx_buf_name]
        idx_base = _horner_offset(builder, idx_spec.shape, ld.idx_dim_map, loop_vars, sym_vals)
        for p in range(prod(ld.idx_inner_shape)):
            pos_p = builder.add(idx_base, ir.Constant(i64, p))
            raw_k = builder.load(builder.gep(idx_ptr, [pos_p]))
            k64 = builder.sext(raw_k, i64) if idx_spec.dtype == np.dtype(np.int32) else raw_k
            row = builder.mul(k64, ir.Constant(i64, t_in_sz))
            for j in range(t_in_sz):
                load_vals[ld.node_ids[cur]] = _load_elem(
                    builder, tbl_ptr, builder.add(row, ir.Constant(i64, j)), ld.dtype
                )
                cur += 1
    else:
        base_ptr, base_spec = buf_ptrs[ld.base_buf_name], specs[ld.base_buf_name]
        b_off = _horner_offset(builder, base_spec.shape, ld.base_dim_map, loop_vars, sym_vals)
        raw_b = builder.load(builder.gep(base_ptr, [b_off]))
        b64 = builder.sext(raw_b, i64) if base_spec.dtype == np.dtype(np.int32) else raw_b
        for w in range(ld.width):
            row = builder.mul(
                builder.add(b64, ir.Constant(i64, ld.offset + w)), ir.Constant(i64, t_in_sz)
            )
            for j in range(t_in_sz):
                load_vals[ld.node_ids[cur]] = _load_elem(
                    builder, tbl_ptr, builder.add(row, ir.Constant(i64, j)), ld.dtype
                )
                cur += 1


def emit_sparse_accumulations(
    builder: Any,
    stage: BatchLoop,
    specs: dict[str, BufferSpec | WorkspaceBuf],
    buf_ptrs: dict[str, Any],
    sym_vals: dict[SymDim, Any],
    loop_vars: list[Any],
    vals: dict[int, Any],
) -> None:
    i64 = ir.IntType(64)
    for sc in stage.scatters:
        dst_ptr = buf_ptrs[sc.buf_name]
        t_in_sz = prod(sc.table_inner_shape)
        cur = 0
        if isinstance(sc, ScatterAdd):
            idx_ptr, idx_spec = buf_ptrs[sc.idx_buf_name], specs[sc.idx_buf_name]
            idx_base = _horner_offset(builder, idx_spec.shape, sc.idx_dim_map, loop_vars, sym_vals)
            for p in range(prod(sc.idx_inner_shape)):
                pos_p = builder.add(idx_base, ir.Constant(i64, p))
                raw_k = builder.load(builder.gep(idx_ptr, [pos_p]))
                k64 = builder.sext(raw_k, i64) if idx_spec.dtype == np.dtype(np.int32) else raw_k
                row = builder.mul(k64, ir.Constant(i64, t_in_sz))
                for j in range(t_in_sz):
                    nid = sc.node_ids[cur]
                    if nid is not None:
                        pos = builder.add(row, ir.Constant(i64, j))
                        _accum_sum(builder, dst_ptr, pos, vals[nid], sc.dtype)
                    cur += 1
        else:
            base_ptr, base_spec = buf_ptrs[sc.base_buf_name], specs[sc.base_buf_name]
            b_off = _horner_offset(builder, base_spec.shape, sc.base_dim_map, loop_vars, sym_vals)
            raw_b = builder.load(builder.gep(base_ptr, [b_off]))
            b64 = builder.sext(raw_b, i64) if base_spec.dtype == np.dtype(np.int32) else raw_b
            for w in range(sc.width):
                row = builder.mul(
                    builder.add(b64, ir.Constant(i64, sc.offset + w)), ir.Constant(i64, t_in_sz)
                )
                for j in range(t_in_sz):
                    nid = sc.node_ids[cur]
                    if nid is not None:
                        pos = builder.add(row, ir.Constant(i64, j))
                        _accum_sum(builder, dst_ptr, pos, vals[nid], sc.dtype)
                    cur += 1

    for sp in stage.sparse_accums:
        dst_ptr, dst_spec = buf_ptrs[sp.buf_name], specs[sp.buf_name]
        r_spec, c_spec = specs[sp.row_idx_buf], specs[sp.col_idx_buf]
        r_off = _horner_offset(builder, r_spec.shape, sp.idx_dim_map, loop_vars, sym_vals)
        c_off = _horner_offset(builder, c_spec.shape, sp.idx_dim_map, loop_vars, sym_vals)
        raw_r = builder.load(builder.gep(buf_ptrs[sp.row_idx_buf], [r_off]))
        raw_c = builder.load(builder.gep(buf_ptrs[sp.col_idx_buf], [c_off]))
        r64 = builder.sext(raw_r, i64) if r_spec.dtype == np.dtype(np.int32) else raw_r
        c64 = builder.sext(raw_c, i64) if c_spec.dtype == np.dtype(np.int32) else raw_c
        col_dim = dst_spec.shape.dims[1]
        n_cols = (
            sym_vals[col_dim] if isinstance(col_dim, SymDim) else ir.Constant(i64, int(col_dim))
        )
        blk_sz = sp.block_shape[0] * sp.block_shape[1]
        blk_base = builder.mul(builder.add(builder.mul(r64, n_cols), c64), ir.Constant(i64, blk_sz))
        for j, nid in enumerate(sp.node_ids):
            if nid is not None:
                pos = builder.add(blk_base, ir.Constant(i64, j))
                _accum_sum(builder, dst_ptr, pos, vals[nid], sp.dtype)

    for csc in stage.csc_accums:
        dst_ptr, m_spec = buf_ptrs[csc.buf_name], specs[csc.scatter_map_buf]
        map_ptr = buf_ptrs[csc.scatter_map_buf]
        m_base = _horner_offset(builder, m_spec.shape, csc.map_dim_map, loop_vars, sym_vals)
        for j, nid in enumerate(csc.node_ids):
            if nid is None:
                continue
            pos_m = builder.add(m_base, ir.Constant(i64, j))
            raw_pos = builder.load(builder.gep(map_ptr, [pos_m]))
            pos = builder.sext(raw_pos, i64) if m_spec.dtype == np.dtype(np.int32) else raw_pos
            _accum_sum(builder, dst_ptr, pos, vals[nid], csc.dtype)


__all__ = ["emit_bounds_check", "emit_gather_load", "emit_sparse_accumulations"]
