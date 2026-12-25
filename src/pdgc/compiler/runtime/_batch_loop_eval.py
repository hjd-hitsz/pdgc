from __future__ import annotations

from math import prod

import numpy as np

from ...exceptions import PDGCBoundsError, PDGCShapeError, PDGCTypeError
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
    StridedLoad,
)
from ..ir.tensor_ir import CustomOp
from ._scalar_eval import eval_scalar_graph, reduce_identity


def validate_dim_map(
    buf_name: str,
    buf: np.ndarray,
    dim_map: tuple[int | None, ...],
    inner_shape: tuple[int, ...],
    loop_dims: tuple[SymDim | int, ...],
    dim_values: dict[SymDim, int],
) -> np.ndarray:
    batch_shape: list[int] = []
    last_sym_ax = -1
    for ax, mapped in enumerate(dim_map):
        if mapped is None:
            batch_shape.append(1)
        else:
            if mapped < 0 or mapped >= len(loop_dims):
                raise PDGCShapeError(
                    f"dim_map entry {mapped} out of range for {len(loop_dims)} loop_dims"
                )
            d = loop_dims[mapped]
            if isinstance(d, SymDim):
                batch_shape.append(dim_values[d])
                last_sym_ax = ax
            else:
                batch_shape.append(int(d))
    expected_batch = tuple(batch_shape)
    expected_shape = expected_batch + inner_shape
    if buf.shape == expected_shape:
        return buf
    sym_prefix = last_sym_ax + 1
    if buf.ndim < sym_prefix:
        raise PDGCShapeError(
            f"Buffer {buf_name!r} ndim mismatch: {buf.ndim} < {sym_prefix}"
        )
    for ax in range(sym_prefix):
        mapped = dim_map[ax]
        if mapped is None:
            if buf.shape[ax] != 1:
                raise PDGCShapeError(
                    f"Buffer {buf_name!r} axis {ax} must have length 1, got {buf.shape[ax]}"
                )
        else:
            exp = expected_batch[ax]
            if buf.shape[ax] != exp:
                raise PDGCShapeError(
                    f"Buffer {buf_name!r} axis {ax} length mismatch: {buf.shape[ax]} vs {exp}"
                )
    if prod(buf.shape[sym_prefix:]) != prod(expected_shape[sym_prefix:]):
        raise PDGCShapeError(
            f"Buffer {buf_name!r} inner mismatch: {buf.shape[sym_prefix:]} vs "
            f"{expected_shape[sym_prefix:]}"
        )
    return buf.reshape(expected_shape)


def exec_batch_loop(
    stage: BatchLoop,
    buffers: dict[str, np.ndarray],
    dim_values: dict[SymDim, int],
    custom_ops: dict[str, CustomOp],
) -> None:
    ldims = stage.loop_dims
    loop_shape = tuple(dim_values[d] if isinstance(d, SymDim) else int(d) for d in ldims)
    load_views: list[np.ndarray] = []
    store_views: list[np.ndarray] = []
    red_views: list[np.ndarray] = []
    scatter_idx_views: list[np.ndarray] = []
    sp_idx_views: list[tuple[np.ndarray, np.ndarray]] = []
    csc_map_views: list[np.ndarray] = []
    strided_store_views: list[np.ndarray] = []

    for ld in stage.loads:
        if isinstance(ld, DirectLoad):
            buf = buffers[ld.buf_name]
            if buf.dtype != ld.dtype:
                raise PDGCTypeError(f"DirectLoad {ld.buf_name!r} dtype mismatch")
            view = validate_dim_map(
                ld.buf_name, buf, ld.dim_map, ld.inner_shape, ldims, dim_values
            )
            if len(ld.node_ids) != prod(ld.inner_shape):
                raise PDGCShapeError(f"DirectLoad {ld.buf_name!r} node_ids length mismatch")
            load_views.append(view)
        elif isinstance(ld, ScalarLoad):
            buf = buffers[ld.buf_name]
            if buf.dtype != ld.dtype:
                raise PDGCTypeError(f"ScalarLoad {ld.buf_name!r} dtype mismatch")
            if buf.shape == ld.inner_shape:
                view = buf
            elif buf.size == prod(ld.inner_shape):
                view = buf.reshape(ld.inner_shape)
            else:
                raise PDGCShapeError(f"ScalarLoad {ld.buf_name!r} shape mismatch")
            if len(ld.node_ids) != prod(ld.inner_shape):
                raise PDGCShapeError(f"ScalarLoad {ld.buf_name!r} shape mismatch")
            load_views.append(view)
        elif isinstance(ld, GatherLoad):
            tbl, idx_buf = buffers[ld.table_name], buffers[ld.idx_buf_name]
            if tbl.dtype != ld.dtype or not is_int_dtype(idx_buf.dtype):
                raise PDGCTypeError(f"GatherLoad dtype mismatch on {ld.table_name!r}")
            if tbl.ndim < 1 or (
                tbl.shape[1:] != ld.table_inner_shape
                and prod(tbl.shape[1:]) != prod(ld.table_inner_shape)
            ):
                raise PDGCShapeError(f"GatherLoad table shape mismatch on {ld.table_name!r}")
            view = validate_dim_map(
                ld.idx_buf_name, idx_buf, ld.idx_dim_map, ld.idx_inner_shape, ldims, dim_values
            )
            if len(ld.node_ids) != prod(ld.idx_inner_shape) * prod(ld.table_inner_shape):
                raise PDGCShapeError(f"GatherLoad {ld.table_name!r} node_ids length mismatch")
            load_views.append(view)
        elif isinstance(ld, GatherWindowLoad):
            tbl, base_buf = buffers[ld.table_name], buffers[ld.base_buf_name]
            if tbl.dtype != ld.dtype or not is_int_dtype(base_buf.dtype):
                raise PDGCTypeError(f"GatherWindowLoad dtype mismatch on {ld.table_name!r}")
            if (
                tbl.ndim < 1
                or (
                    tbl.shape[1:] != ld.table_inner_shape
                    and prod(tbl.shape[1:]) != prod(ld.table_inner_shape)
                )
                or ld.width < 0
            ):
                raise PDGCShapeError(f"GatherWindowLoad table mismatch on {ld.table_name!r}")
            view = validate_dim_map(
                ld.base_buf_name, base_buf, ld.base_dim_map, (), ldims, dim_values
            )
            if len(ld.node_ids) != ld.width * prod(ld.table_inner_shape):
                raise PDGCShapeError(f"GatherWindowLoad {ld.table_name!r} node_ids mismatch")
            load_views.append(view)
        elif isinstance(ld, StridedLoad):
            buf = buffers[ld.buf_name]
            if buf.dtype != ld.dtype:
                raise PDGCTypeError(f"StridedLoad {ld.buf_name!r} dtype mismatch")
            if len(ld.node_ids) != prod(ld.inner_shape):
                raise PDGCShapeError(f"StridedLoad {ld.buf_name!r} node_ids length mismatch")
            load_views.append(buf.reshape(-1))

    for st in stage.stores:
        buf = buffers[st.buf_name]
        if buf.dtype != st.dtype:
            raise PDGCTypeError(f"DirectStore {st.buf_name!r} dtype mismatch")
        view = validate_dim_map(st.buf_name, buf, st.dim_map, st.inner_shape, ldims, dim_values)
        if len(st.node_ids) != prod(st.inner_shape):
            raise PDGCShapeError(f"DirectStore {st.buf_name!r} node_ids length mismatch")
        store_views.append(view)

    for red in stage.reductions:
        buf = buffers[red.buf_name]
        if buf.dtype != red.dtype:
            raise PDGCTypeError(f"ReduceStore {red.buf_name!r} dtype mismatch")
        view = validate_dim_map(
            red.buf_name, buf, red.out_dim_map, red.inner_shape, ldims, dim_values
        )
        if len(red.node_ids) != prod(red.inner_shape):
            raise PDGCShapeError(f"ReduceStore {red.buf_name!r} node_ids length mismatch")
        buf.fill(reduce_identity(red.kind, red.dtype).item())
        red_views.append(view)

    for sc in stage.scatters:
        buf = buffers[sc.buf_name]
        if buf.dtype != sc.dtype:
            raise PDGCTypeError(f"Scatter {sc.buf_name!r} dtype mismatch")
        if buf.ndim < 1 or (
            buf.shape[1:] != sc.table_inner_shape
            and prod(buf.shape[1:]) != prod(sc.table_inner_shape)
        ):
            raise PDGCShapeError(f"Scatter {sc.buf_name!r} inner shape mismatch")
        if isinstance(sc, ScatterAdd):
            idx_buf = buffers[sc.idx_buf_name]
            if not is_int_dtype(idx_buf.dtype):
                raise PDGCTypeError(f"ScatterAdd idx must be int, got {idx_buf.dtype}")
            view = validate_dim_map(
                sc.idx_buf_name, idx_buf, sc.idx_dim_map, sc.idx_inner_shape, ldims, dim_values
            )
            if len(sc.node_ids) != prod(sc.idx_inner_shape) * prod(sc.table_inner_shape):
                raise PDGCShapeError(f"ScatterAdd {sc.buf_name!r} node_ids length mismatch")
            scatter_idx_views.append(view)
        elif isinstance(sc, ScatterAddWindow):
            base_buf = buffers[sc.base_buf_name]
            if not is_int_dtype(base_buf.dtype):
                raise PDGCTypeError(f"ScatterAddWindow base must be int, got {base_buf.dtype}")
            if sc.width < 0:
                raise PDGCShapeError("ScatterAddWindow width must be non-negative")
            view = validate_dim_map(
                sc.base_buf_name, base_buf, sc.base_dim_map, (), ldims, dim_values
            )
            if len(sc.node_ids) != sc.width * prod(sc.table_inner_shape):
                raise PDGCShapeError(f"ScatterAddWindow {sc.buf_name!r} node_ids length mismatch")
            scatter_idx_views.append(view)

    for sp in stage.sparse_accums:
        buf, r_buf, c_buf = buffers[sp.buf_name], buffers[sp.row_idx_buf], buffers[sp.col_idx_buf]
        if buf.dtype != sp.dtype or not is_int_dtype(r_buf.dtype) or not is_int_dtype(c_buf.dtype):
            raise PDGCTypeError(f"SparseBlockAccum dtype mismatch on {sp.buf_name!r}")
        if buf.ndim != 4 or buf.shape[2:] != sp.block_shape:
            raise PDGCShapeError(f"SparseBlockAccum {sp.buf_name!r} shape mismatch: {buf.shape}")
        rv = validate_dim_map(sp.row_idx_buf, r_buf, sp.idx_dim_map, (), ldims, dim_values)
        cv = validate_dim_map(sp.col_idx_buf, c_buf, sp.idx_dim_map, (), ldims, dim_values)
        if len(sp.node_ids) != prod(sp.block_shape):
            raise PDGCShapeError(f"SparseBlockAccum {sp.buf_name!r} node_ids length mismatch")
        sp_idx_views.append((rv, cv))

    for csc in stage.csc_accums:
        buf, m_buf = buffers[csc.buf_name], buffers[csc.scatter_map_buf]
        if buf.dtype != csc.dtype or not is_int_dtype(m_buf.dtype):
            raise PDGCTypeError(f"CSCSparseAccum dtype mismatch on {csc.buf_name!r}")
        if buf.ndim != 1:
            raise PDGCShapeError(f"CSCSparseAccum {csc.buf_name!r} must be 1D, got {buf.shape}")
        mv = validate_dim_map(
            csc.scatter_map_buf, m_buf, csc.map_dim_map, (csc.block_nnz,), ldims, dim_values
        )
        if len(csc.node_ids) != csc.block_nnz:
            raise PDGCShapeError(f"CSCSparseAccum {csc.buf_name!r} node_ids length mismatch")
        csc_map_views.append(mv)

    for ss in stage.strided_stores:
        buf = buffers[ss.buf_name]
        if buf.dtype != ss.dtype:
            raise PDGCTypeError(f"StridedStore {ss.buf_name!r} dtype mismatch")
        if len(ss.node_ids) != prod(ss.inner_shape):
            raise PDGCShapeError(f"StridedStore {ss.buf_name!r} node_ids length mismatch")
        strided_store_views.append(buf.reshape(-1))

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
                tbl: np.ndarray = buffers[ld.table_name]
                tbl_rows = int(tbl.shape[0])
                if tbl.shape[1:] != ld.table_inner_shape:
                    tbl = tbl.reshape((tbl_rows, *ld.table_inner_shape))
                coord = tuple(0 if m is None else loop_idx[m] for m in ld.idx_dim_map)
                cursor = 0
                for idx_inner in np.ndindex(ld.idx_inner_shape):
                    row = int(view[coord + idx_inner])
                    if row < 0 or row >= tbl_rows:
                        raise PDGCBoundsError(
                            f"GatherLoad index {row} out of bounds for dim {tbl_rows}"
                        )
                    for tbl_inner in np.ndindex(ld.table_inner_shape):
                        init_vals[ld.node_ids[cursor]] = np.array(
                            tbl[(row,) + tbl_inner], dtype=ld.dtype
                        )
                        cursor += 1
            elif isinstance(ld, GatherWindowLoad):
                tbl = buffers[ld.table_name]
                tbl_rows = int(tbl.shape[0])
                if tbl.shape[1:] != ld.table_inner_shape:
                    tbl = tbl.reshape((tbl_rows, *ld.table_inner_shape))
                coord = tuple(0 if m is None else loop_idx[m] for m in ld.base_dim_map)
                base_row, cursor = int(view[coord]), 0
                for w in range(ld.width):
                    row = base_row + ld.offset + w
                    if row < 0 or row >= tbl_rows:
                        raise PDGCBoundsError(
                            f"GatherWindowLoad index {row} out of bounds for dim {tbl_rows}"
                        )
                    for tbl_inner in np.ndindex(ld.table_inner_shape):
                        init_vals[ld.node_ids[cursor]] = np.array(
                            tbl[(row,) + tbl_inner], dtype=ld.dtype
                        )
                        cursor += 1
            elif isinstance(ld, StridedLoad):
                b_off = 0
                for mapped in ld.dim_map:
                    if mapped is None:
                        continue
                    b_off = b_off * loop_shape[mapped] + loop_idx[mapped]
                base = b_off * ld.batch_inner_stride + ld.base_offset
                for ax, st in ld.axis_strides:
                    base += loop_idx[ax] * st
                for nid, coord in zip(ld.node_ids, np.ndindex(ld.inner_shape)):
                    pos = base + sum(c * s for c, s in zip(coord, ld.inner_strides))
                    if pos < 0 or pos >= view.size:
                        raise PDGCBoundsError(
                            f"StridedLoad index {pos} out of bounds for buffer "
                            f"{ld.buf_name!r} of size {view.size}"
                        )
                    init_vals[nid] = np.array(view[pos], dtype=ld.dtype)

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
                        raise PDGCTypeError(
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
                    raise PDGCTypeError(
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
            raw_buf = buffers[sc.buf_name]
            buf_rows = int(raw_buf.shape[0])
            buf: np.ndarray = (
                raw_buf.reshape((buf_rows, *sc.table_inner_shape))
                if raw_buf.shape[1:] != sc.table_inner_shape
                else raw_buf
            )
            if isinstance(sc, ScatterAdd):
                coord = tuple(0 if m is None else loop_idx[m] for m in sc.idx_dim_map)
                cursor = 0
                for idx_inner in np.ndindex(sc.idx_inner_shape):
                    row = int(idx_view[coord + idx_inner])
                    if row < 0 or row >= buf_rows:
                        raise PDGCBoundsError(
                            f"ScatterAdd index {row} out of bounds for dim {buf_rows}"
                        )
                    for tbl_inner in np.ndindex(sc.table_inner_shape):
                        nid = sc.node_ids[cursor]
                        cursor += 1
                        if nid is not None:
                            val = scalar_vals[nid]
                            if val.dtype != sc.dtype:
                                raise PDGCTypeError(
                                    f"ScatterAdd dtype mismatch: {val.dtype} vs {sc.dtype}"
                                )
                            fi = (row,) + tbl_inner
                            buf[fi] = np.add(np.array(buf[fi], dtype=sc.dtype), val).item()
            elif isinstance(sc, ScatterAddWindow):
                coord = tuple(0 if m is None else loop_idx[m] for m in sc.base_dim_map)
                base_row, cursor = int(idx_view[coord]), 0
                for w in range(sc.width):
                    row = base_row + sc.offset + w
                    if row < 0 or row >= buf_rows:
                        raise PDGCBoundsError(
                            f"ScatterAddWindow index {row} out of bounds for dim {buf_rows}"
                        )
                    for tbl_inner in np.ndindex(sc.table_inner_shape):
                        nid = sc.node_ids[cursor]
                        cursor += 1
                        if nid is not None:
                            val = scalar_vals[nid]
                            if val.dtype != sc.dtype:
                                raise PDGCTypeError(
                                    f"ScatterAddWindow dtype mismatch: {val.dtype} vs {sc.dtype}"
                                )
                            fi = (row,) + tbl_inner
                            buf[fi] = np.add(np.array(buf[fi], dtype=sc.dtype), val).item()
            if buf is not raw_buf and not np.shares_memory(buf, raw_buf):
                raw_buf[...] = buf.reshape(raw_buf.shape)

        for sp, (r_buf, c_buf) in zip(stage.sparse_accums, sp_idx_views):
            buf = buffers[sp.buf_name]
            coord = tuple(0 if m is None else loop_idx[m] for m in sp.idx_dim_map)
            row, col = int(r_buf[coord]), int(c_buf[coord])
            if row < 0 or row >= buf.shape[0]:
                raise PDGCBoundsError(
                    f"SparseBlockAccum row index {row} out of bounds for dim {buf.shape[0]}"
                )
            if col < 0 or col >= buf.shape[1]:
                raise PDGCBoundsError(
                    f"SparseBlockAccum col index {col} out of bounds for dim {buf.shape[1]}"
                )
            for nid, blk_idx in zip(sp.node_ids, np.ndindex(sp.block_shape)):
                if nid is not None:
                    val = scalar_vals[nid]
                    if val.dtype != sp.dtype:
                        raise PDGCTypeError(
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
                    raise PDGCBoundsError(
                        f"CSCSparseAccum index {pos} out of bounds for nnz {buf.shape[0]}"
                    )
                val = scalar_vals[nid]
                if val.dtype != csc.dtype:
                    raise PDGCTypeError(
                        f"CSCSparseAccum dtype mismatch: {val.dtype} vs {csc.dtype}"
                    )
                buf[pos] = np.add(np.array(buf[pos], dtype=csc.dtype), val).item()

        for ss, s_flat in zip(stage.strided_stores, strided_store_views):
            b_off = 0
            for mapped in ss.dim_map:
                if mapped is None:
                    continue
                b_off = b_off * loop_shape[mapped] + loop_idx[mapped]
            base = b_off * ss.batch_inner_stride + ss.base_offset
            for ax, st in ss.axis_strides:
                base += loop_idx[ax] * st
            for nid, coord in zip(ss.node_ids, np.ndindex(ss.inner_shape)):
                if nid is None:
                    continue
                pos = base + sum(c * s for c, s in zip(coord, ss.inner_strides))
                if pos < 0 or pos >= s_flat.size:
                    raise PDGCBoundsError(
                        f"StridedStore index {pos} out of bounds for buffer "
                        f"{ss.buf_name!r} of size {s_flat.size}"
                    )
                val = scalar_vals[nid]
                if val.dtype != ss.dtype:
                    raise PDGCTypeError(
                        f"StridedStore dtype mismatch: {val.dtype} vs {ss.dtype}"
                    )
                if ss.accumulate:
                    s_flat[pos] = np.add(np.array(s_flat[pos], dtype=ss.dtype), val).item()
                else:
                    s_flat[pos] = val.item()

    for st, view in zip(stage.stores, store_views):
        raw_buf = buffers[st.buf_name]
        if view is not raw_buf and not np.shares_memory(view, raw_buf):
            raw_buf[...] = view.reshape(raw_buf.shape)

    for red, view in zip(stage.reductions, red_views):
        raw_buf = buffers[red.buf_name]
        if view is not raw_buf and not np.shares_memory(view, raw_buf):
            raw_buf[...] = view.reshape(raw_buf.shape)

    for ss, s_flat in zip(stage.strided_stores, strided_store_views):
        raw_buf = buffers[ss.buf_name]
        if s_flat is not raw_buf and not np.shares_memory(s_flat, raw_buf):
            raw_buf[...] = s_flat.reshape(raw_buf.shape)


__all__ = ["validate_dim_map", "exec_batch_loop"]
