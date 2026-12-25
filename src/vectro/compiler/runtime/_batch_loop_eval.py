from __future__ import annotations

from math import prod

import numpy as np

from ...exceptions import VectroBoundsError, VectroShapeError, VectroTypeError
from ...typing.dtypes import is_int_dtype
from ...typing.shapes import SymDim
from ..ir.kernel_ir import (
    BatchLoop,
    DirectLoad,
    GatherLoad,
    GatherWindowLoad,
    ReduceOpKind,
    ScalarLoad,
    ScatterAdd,
    ScatterAddWindow,
)
from ..ir.tensor_ir import CustomOp
from ._scalar_eval import eval_scalar_graph, reduce_identity


def validate_dim_map(
    buf_name: str,
    buf: np.ndarray,
    dim_map: tuple[int | None, ...],
    inner_shape: tuple[int, ...],
    loop_dims: tuple[SymDim, ...],
    dim_values: dict[SymDim, int],
) -> np.ndarray:
    batch_shape: list[int] = []
    for mapped in dim_map:
        if mapped is None:
            batch_shape.append(1)
        else:
            if mapped < 0 or mapped >= len(loop_dims):
                raise VectroShapeError(
                    f"dim_map entry {mapped} out of range for {len(loop_dims)} loop_dims"
                )
            batch_shape.append(dim_values[loop_dims[mapped]])
    expected_batch = tuple(batch_shape)
    expected_shape = expected_batch + inner_shape
    if buf.shape == expected_shape:
        return buf
    if buf.shape == expected_batch and prod(inner_shape) == 1:
        return buf.reshape(expected_shape)
    expected_ndim = len(dim_map) + len(inner_shape)
    if buf.ndim != expected_ndim:
        raise VectroShapeError(f"Buffer {buf_name!r} ndim mismatch: {buf.ndim} vs {expected_ndim}")
    if buf.shape[len(dim_map) :] != inner_shape:
        raise VectroShapeError(
            f"Buffer {buf_name!r} inner mismatch: {buf.shape[len(dim_map) :]} vs {inner_shape}"
        )
    for ax, mapped in enumerate(dim_map):
        if mapped is None:
            if buf.shape[ax] != 1:
                raise VectroShapeError(
                    f"Buffer {buf_name!r} axis {ax} must have length 1, got {buf.shape[ax]}"
                )
        else:
            exp = dim_values[loop_dims[mapped]]
            if buf.shape[ax] != exp:
                raise VectroShapeError(
                    f"Buffer {buf_name!r} axis {ax} length mismatch: {buf.shape[ax]} vs {exp}"
                )
    return buf


def exec_batch_loop(
    stage: BatchLoop,
    buffers: dict[str, np.ndarray],
    dim_values: dict[SymDim, int],
    custom_ops: dict[str, CustomOp],
) -> None:
    ldims = stage.loop_dims
    loop_shape = tuple(dim_values[d] for d in ldims)
    load_views: list[np.ndarray] = []
    store_views: list[np.ndarray] = []
    red_views: list[np.ndarray] = []
    scatter_idx_views: list[np.ndarray] = []
    sp_idx_views: list[tuple[np.ndarray, np.ndarray]] = []
    csc_map_views: list[np.ndarray] = []

    for ld in stage.loads:
        if isinstance(ld, DirectLoad):
            buf = buffers[ld.buf_name]
            if buf.dtype != ld.dtype:
                raise VectroTypeError(f"DirectLoad {ld.buf_name!r} dtype mismatch")
            view = validate_dim_map(
                ld.buf_name, buf, ld.dim_map, ld.inner_shape, ldims, dim_values
            )
            if len(ld.node_ids) != prod(ld.inner_shape):
                raise VectroShapeError(f"DirectLoad {ld.buf_name!r} node_ids length mismatch")
            load_views.append(view)
        elif isinstance(ld, ScalarLoad):
            buf = buffers[ld.buf_name]
            if buf.dtype != ld.dtype:
                raise VectroTypeError(f"ScalarLoad {ld.buf_name!r} dtype mismatch")
            if buf.shape == ld.inner_shape:
                view = buf
            elif buf.size == 1 and prod(ld.inner_shape) == 1:
                view = buf.reshape(ld.inner_shape)
            else:
                raise VectroShapeError(f"ScalarLoad {ld.buf_name!r} shape mismatch")
            if len(ld.node_ids) != prod(ld.inner_shape):
                raise VectroShapeError(f"ScalarLoad {ld.buf_name!r} shape mismatch")
            load_views.append(view)
        elif isinstance(ld, GatherLoad):
            tbl, idx_buf = buffers[ld.table_name], buffers[ld.idx_buf_name]
            if tbl.dtype != ld.dtype or not is_int_dtype(idx_buf.dtype):
                raise VectroTypeError(f"GatherLoad dtype mismatch on {ld.table_name!r}")
            if tbl.ndim < 1 or tbl.shape[1:] != ld.table_inner_shape:
                raise VectroShapeError(f"GatherLoad table shape mismatch on {ld.table_name!r}")
            view = validate_dim_map(
                ld.idx_buf_name, idx_buf, ld.idx_dim_map, ld.idx_inner_shape, ldims, dim_values
            )
            if len(ld.node_ids) != prod(ld.idx_inner_shape) * prod(ld.table_inner_shape):
                raise VectroShapeError(f"GatherLoad {ld.table_name!r} node_ids length mismatch")
            load_views.append(view)
        elif isinstance(ld, GatherWindowLoad):
            tbl, base_buf = buffers[ld.table_name], buffers[ld.base_buf_name]
            if tbl.dtype != ld.dtype or not is_int_dtype(base_buf.dtype):
                raise VectroTypeError(f"GatherWindowLoad dtype mismatch on {ld.table_name!r}")
            if tbl.ndim < 1 or tbl.shape[1:] != ld.table_inner_shape or ld.width < 0:
                raise VectroShapeError(f"GatherWindowLoad table mismatch on {ld.table_name!r}")
            view = validate_dim_map(
                ld.base_buf_name, base_buf, ld.base_dim_map, (), ldims, dim_values
            )
            if len(ld.node_ids) != ld.width * prod(ld.table_inner_shape):
                raise VectroShapeError(f"GatherWindowLoad {ld.table_name!r} node_ids mismatch")
            load_views.append(view)

    for st in stage.stores:
        buf = buffers[st.buf_name]
        if buf.dtype != st.dtype:
            raise VectroTypeError(f"DirectStore {st.buf_name!r} dtype mismatch")
        view = validate_dim_map(st.buf_name, buf, st.dim_map, st.inner_shape, ldims, dim_values)
        if len(st.node_ids) != prod(st.inner_shape):
            raise VectroShapeError(f"DirectStore {st.buf_name!r} node_ids length mismatch")
        store_views.append(view)

    for red in stage.reductions:
        buf = buffers[red.buf_name]
        if buf.dtype != red.dtype:
            raise VectroTypeError(f"ReduceStore {red.buf_name!r} dtype mismatch")
        view = validate_dim_map(
            red.buf_name, buf, red.out_dim_map, red.inner_shape, ldims, dim_values
        )
        if len(red.node_ids) != prod(red.inner_shape):
            raise VectroShapeError(f"ReduceStore {red.buf_name!r} node_ids length mismatch")
        buf.fill(reduce_identity(red.kind, red.dtype).item())
        red_views.append(view)

    for sc in stage.scatters:
        buf = buffers[sc.buf_name]
        if buf.dtype != sc.dtype:
            raise VectroTypeError(f"Scatter {sc.buf_name!r} dtype mismatch")
        if buf.ndim < 1 or buf.shape[1:] != sc.table_inner_shape:
            raise VectroShapeError(f"Scatter {sc.buf_name!r} inner shape mismatch")
        if isinstance(sc, ScatterAdd):
            idx_buf = buffers[sc.idx_buf_name]
            if not is_int_dtype(idx_buf.dtype):
                raise VectroTypeError(f"ScatterAdd idx must be int, got {idx_buf.dtype}")
            view = validate_dim_map(
                sc.idx_buf_name, idx_buf, sc.idx_dim_map, sc.idx_inner_shape, ldims, dim_values
            )
            if len(sc.node_ids) != prod(sc.idx_inner_shape) * prod(sc.table_inner_shape):
                raise VectroShapeError(f"ScatterAdd {sc.buf_name!r} node_ids length mismatch")
            scatter_idx_views.append(view)
        elif isinstance(sc, ScatterAddWindow):
            base_buf = buffers[sc.base_buf_name]
            if not is_int_dtype(base_buf.dtype):
                raise VectroTypeError(f"ScatterAddWindow base must be int, got {base_buf.dtype}")
            if sc.width < 0:
                raise VectroShapeError("ScatterAddWindow width must be non-negative")
            view = validate_dim_map(
                sc.base_buf_name, base_buf, sc.base_dim_map, (), ldims, dim_values
            )
            if len(sc.node_ids) != sc.width * prod(sc.table_inner_shape):
                raise VectroShapeError(f"ScatterAddWindow {sc.buf_name!r} node_ids length mismatch")
            scatter_idx_views.append(view)

    for sp in stage.sparse_accums:
        buf, r_buf, c_buf = buffers[sp.buf_name], buffers[sp.row_idx_buf], buffers[sp.col_idx_buf]
        if buf.dtype != sp.dtype or not is_int_dtype(r_buf.dtype) or not is_int_dtype(c_buf.dtype):
            raise VectroTypeError(f"SparseBlockAccum dtype mismatch on {sp.buf_name!r}")
        if buf.ndim != 4 or buf.shape[2:] != sp.block_shape:
            raise VectroShapeError(f"SparseBlockAccum {sp.buf_name!r} shape mismatch: {buf.shape}")
        rv = validate_dim_map(sp.row_idx_buf, r_buf, sp.idx_dim_map, (), ldims, dim_values)
        cv = validate_dim_map(sp.col_idx_buf, c_buf, sp.idx_dim_map, (), ldims, dim_values)
        if len(sp.node_ids) != prod(sp.block_shape):
            raise VectroShapeError(f"SparseBlockAccum {sp.buf_name!r} node_ids length mismatch")
        sp_idx_views.append((rv, cv))

    for csc in stage.csc_accums:
        buf, m_buf = buffers[csc.buf_name], buffers[csc.scatter_map_buf]
        if buf.dtype != csc.dtype or not is_int_dtype(m_buf.dtype):
            raise VectroTypeError(f"CSCSparseAccum dtype mismatch on {csc.buf_name!r}")
        if buf.ndim != 1:
            raise VectroShapeError(f"CSCSparseAccum {csc.buf_name!r} must be 1D, got {buf.shape}")
        mv = validate_dim_map(
            csc.scatter_map_buf, m_buf, csc.map_dim_map, (csc.block_nnz,), ldims, dim_values
        )
        if len(csc.node_ids) != csc.block_nnz:
            raise VectroShapeError(f"CSCSparseAccum {csc.buf_name!r} node_ids length mismatch")
        csc_map_views.append(mv)

    for loop_idx in np.ndindex(loop_shape):
        init_vals: dict[int, np.ndarray] = {}
        for ld, view in zip(stage.loads, load_views):
            if isinstance(ld, DirectLoad):
                coord = tuple(0 if m is None else loop_idx[m] for m in ld.dim_map)
                for nid, inner_idx in zip(ld.node_ids, np.ndindex(ld.inner_shape)):
                    init_vals[nid] = np.array(view[coord + inner_idx], dtype=ld.dtype)
            elif isinstance(ld, ScalarLoad):
                for nid, inner_idx in zip(ld.node_ids, np.ndindex(ld.inner_shape)):
                    init_vals[nid] = np.array(view[inner_idx], dtype=ld.dtype)
            elif isinstance(ld, GatherLoad):
                tbl = buffers[ld.table_name]
                coord = tuple(0 if m is None else loop_idx[m] for m in ld.idx_dim_map)
                cursor = 0
                for idx_inner in np.ndindex(ld.idx_inner_shape):
                    row = int(view[coord + idx_inner])
                    if row < 0 or row >= tbl.shape[0]:
                        raise VectroBoundsError(
                            f"GatherLoad index {row} out of bounds for dim {tbl.shape[0]}"
                        )
                    for tbl_inner in np.ndindex(ld.table_inner_shape):
                        init_vals[ld.node_ids[cursor]] = np.array(
                            tbl[(row,) + tbl_inner], dtype=ld.dtype
                        )
                        cursor += 1
            elif isinstance(ld, GatherWindowLoad):
                tbl = buffers[ld.table_name]
                coord = tuple(0 if m is None else loop_idx[m] for m in ld.base_dim_map)
                base_row, cursor = int(view[coord]), 0
                for w in range(ld.width):
                    row = base_row + ld.offset + w
                    if row < 0 or row >= tbl.shape[0]:
                        raise VectroBoundsError(
                            f"GatherWindowLoad index {row} out of bounds for dim {tbl.shape[0]}"
                        )
                    for tbl_inner in np.ndindex(ld.table_inner_shape):
                        init_vals[ld.node_ids[cursor]] = np.array(
                            tbl[(row,) + tbl_inner], dtype=ld.dtype
                        )
                        cursor += 1

        scalar_vals = eval_scalar_graph(stage.body, init_vals, None, dim_values, custom_ops)

        for st, buf in zip(stage.stores, store_views):
            coord = tuple(0 if m is None else loop_idx[m] for m in st.dim_map)
            for nid, inner_idx in zip(st.node_ids, np.ndindex(st.inner_shape)):
                full_idx = coord + inner_idx
                if nid is None:
                    if not st.accumulate:
                        buf[full_idx] = np.array(0, dtype=st.dtype).item()
                else:
                    val = scalar_vals[nid]
                    if val.dtype != st.dtype:
                        raise VectroTypeError(
                            f"DirectStore dtype mismatch: {val.dtype} vs {st.dtype}"
                        )
                    if st.accumulate:
                        buf[full_idx] = np.add(np.array(buf[full_idx], dtype=st.dtype), val).item()
                    else:
                        buf[full_idx] = val.item()

        for red, buf in zip(stage.reductions, red_views):
            coord = tuple(0 if m is None else loop_idx[m] for m in red.out_dim_map)
            for nid, inner_idx in zip(red.node_ids, np.ndindex(red.inner_shape)):
                full_idx = coord + inner_idx
                val = np.array(0, dtype=red.dtype) if nid is None else scalar_vals[nid]
                if val.dtype != red.dtype:
                    raise VectroTypeError(
                        f"ReduceStore dtype mismatch: {val.dtype} vs {red.dtype}"
                    )
                cur = np.array(buf[full_idx], dtype=red.dtype)
                if red.kind is ReduceOpKind.SUM:
                    buf[full_idx] = np.add(cur, val).item()
                elif red.kind is ReduceOpKind.MAX:
                    buf[full_idx] = np.maximum(cur, val).item()
                else:
                    buf[full_idx] = np.minimum(cur, val).item()

        for sc, idx_view in zip(stage.scatters, scatter_idx_views):
            buf = buffers[sc.buf_name]
            if isinstance(sc, ScatterAdd):
                coord = tuple(0 if m is None else loop_idx[m] for m in sc.idx_dim_map)
                cursor = 0
                for idx_inner in np.ndindex(sc.idx_inner_shape):
                    row = int(idx_view[coord + idx_inner])
                    if row < 0 or row >= buf.shape[0]:
                        raise VectroBoundsError(
                            f"ScatterAdd index {row} out of bounds for dim {buf.shape[0]}"
                        )
                    for tbl_inner in np.ndindex(sc.table_inner_shape):
                        nid = sc.node_ids[cursor]
                        cursor += 1
                        if nid is not None:
                            val = scalar_vals[nid]
                            if val.dtype != sc.dtype:
                                raise VectroTypeError(
                                    f"ScatterAdd dtype mismatch: {val.dtype} vs {sc.dtype}"
                                )
                            fi = (row,) + tbl_inner
                            buf[fi] = np.add(np.array(buf[fi], dtype=sc.dtype), val).item()
            elif isinstance(sc, ScatterAddWindow):
                coord = tuple(0 if m is None else loop_idx[m] for m in sc.base_dim_map)
                base_row, cursor = int(idx_view[coord]), 0
                for w in range(sc.width):
                    row = base_row + sc.offset + w
                    if row < 0 or row >= buf.shape[0]:
                        raise VectroBoundsError(
                            f"ScatterAddWindow index {row} out of bounds for dim {buf.shape[0]}"
                        )
                    for tbl_inner in np.ndindex(sc.table_inner_shape):
                        nid = sc.node_ids[cursor]
                        cursor += 1
                        if nid is not None:
                            val = scalar_vals[nid]
                            if val.dtype != sc.dtype:
                                raise VectroTypeError(
                                    f"ScatterAddWindow dtype mismatch: {val.dtype} vs {sc.dtype}"
                                )
                            fi = (row,) + tbl_inner
                            buf[fi] = np.add(np.array(buf[fi], dtype=sc.dtype), val).item()

        for sp, (r_buf, c_buf) in zip(stage.sparse_accums, sp_idx_views):
            buf = buffers[sp.buf_name]
            coord = tuple(0 if m is None else loop_idx[m] for m in sp.idx_dim_map)
            row, col = int(r_buf[coord]), int(c_buf[coord])
            if row < 0 or row >= buf.shape[0]:
                raise VectroBoundsError(
                    f"SparseBlockAccum row index {row} out of bounds for dim {buf.shape[0]}"
                )
            if col < 0 or col >= buf.shape[1]:
                raise VectroBoundsError(
                    f"SparseBlockAccum col index {col} out of bounds for dim {buf.shape[1]}"
                )
            for nid, blk_idx in zip(sp.node_ids, np.ndindex(sp.block_shape)):
                if nid is not None:
                    val = scalar_vals[nid]
                    if val.dtype != sp.dtype:
                        raise VectroTypeError(
                            f"SparseBlockAccum dtype mismatch: {val.dtype} vs {sp.dtype}"
                        )
                    fi = (row, col) + blk_idx
                    buf[fi] = np.add(np.array(buf[fi], dtype=sp.dtype), val).item()

        for csc, m_buf in zip(stage.csc_accums, csc_map_views):
            buf = buffers[csc.buf_name]
            coord = tuple(0 if m is None else loop_idx[m] for m in csc.map_dim_map)
            for j, nid in enumerate(csc.node_ids):
                if nid is None:
                    continue
                pos = int(m_buf[coord + (j,)])
                if pos < 0 or pos >= buf.shape[0]:
                    raise VectroBoundsError(
                        f"CSCSparseAccum index {pos} out of bounds for nnz {buf.shape[0]}"
                    )
                val = scalar_vals[nid]
                if val.dtype != csc.dtype:
                    raise VectroTypeError(
                        f"CSCSparseAccum dtype mismatch: {val.dtype} vs {csc.dtype}"
                    )
                buf[pos] = np.add(np.array(buf[pos], dtype=csc.dtype), val).item()


__all__ = ["validate_dim_map", "exec_batch_loop"]
