from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import (
    ConstPayload,
    ElementwisePayload,
    GatherPayload,
    GatherWindowPayload,
    ReshapeInnerPayload,
    ScalarOp,
    ScatterAdd2DPayload,
    ScatterAddPayload,
    ScatterAddWindowPayload,
    TensorOp,
)
from ...exceptions import (
    VectroScopeError,
    VectroShapeError,
    VectroTypeError,
    VectroUnsupportedOpError,
)
from ...typing.dtypes import is_bool_dtype, is_int_dtype
from ...typing.shapes import HybridShape, SymDim

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _find_traced_builder(*values: Any) -> GraphBuilder | None:
    traced_cls = vectro.frontend.graph_builder.TracedArray
    found: GraphBuilder | None = None
    for val in values:
        if isinstance(val, traced_cls):
            if found is None:
                found = val.builder
            elif val.builder is not found:
                raise VectroScopeError("Arguments belong to different GraphBuilders")
    return found


def _peel_broadcast(builder: GraphBuilder, node_id: int) -> int:
    cur = node_id
    while builder.node(cur).op == TensorOp.BROADCAST:
        cur = builder.node(cur).args[0]
    return cur


def _extract_scalar_int_const(builder: GraphBuilder, node_id: int) -> int | None:
    raw = builder.node(_peel_broadcast(builder, node_id))
    if raw.op != TensorOp.CONST or not is_int_dtype(raw.dtype) or raw.shape.ndim != 0:
        return None
    payload = raw.payload
    if not isinstance(payload, ConstPayload):
        return None
    if payload.fill is not None:
        return int(payload.fill)
    if payload.value is not None:
        return int(np.asarray(payload.value).item())
    return None


def _extract_ramp_offset(
    builder: GraphBuilder, node_id: int, width: int, sign: int
) -> int | None:
    raw = builder.node(_peel_broadcast(builder, node_id))
    if raw.op != TensorOp.CONST or not is_int_dtype(raw.dtype):
        return None
    payload = raw.payload
    if not isinstance(payload, ConstPayload) or payload.value is None:
        return None
    arr = np.asarray(payload.value)
    if arr.ndim < 1 or arr.shape[-1] != width or any(d != 1 for d in arr.shape[:-1]):
        return None
    vals = [int(v) * sign for v in arr.reshape(width)]
    start = vals[0]
    if all(vals[k] == start + k for k in range(width)):
        return start
    return None


def _peel_base_scalar_offset(
    builder: GraphBuilder, base_id: int, expected_dims: tuple[int | SymDim, ...]
) -> tuple[int, int]:
    cur_id = base_id
    total_offset = 0
    while True:
        node = builder.node(cur_id)
        if node.op != TensorOp.ELEMENTWISE or not isinstance(node.payload, ElementwisePayload):
            break
        sop = node.payload.scalar_op
        if sop not in (ScalarOp.ADD, ScalarOp.SUB) or len(node.args) != 2:
            break
        lhs_id, rhs_id = node.args
        rhs_const = _extract_scalar_int_const(builder, rhs_id)
        if rhs_const is not None:
            cand = _peel_broadcast(builder, lhs_id)
            if builder.node(cand).shape.dims == expected_dims:
                total_offset += rhs_const if sop == ScalarOp.ADD else -rhs_const
                cur_id = cand
                continue
        if sop == ScalarOp.ADD:
            lhs_const = _extract_scalar_int_const(builder, lhs_id)
            if lhs_const is not None:
                cand = _peel_broadcast(builder, rhs_id)
                if builder.node(cand).shape.dims == expected_dims:
                    total_offset += lhs_const
                    cur_id = cand
                    continue
        break
    return cur_id, total_offset


def _match_window(builder: GraphBuilder, idx_node_id: int) -> tuple[int, int, int] | None:
    root = builder.node(idx_node_id)
    if root.shape.ndim < 1 or not is_int_dtype(root.dtype):
        return None
    last_dim = root.shape.dims[-1]
    if not isinstance(last_dim, int) or last_dim < 1:
        return None
    width = last_dim
    expected_base_dims = root.shape.dims[:-1]
    cur_id = idx_node_id
    extra_offset = 0
    while True:
        cur = builder.node(cur_id)
        if cur.op != TensorOp.ELEMENTWISE or not isinstance(cur.payload, ElementwisePayload):
            return None
        sop = cur.payload.scalar_op
        if sop not in (ScalarOp.ADD, ScalarOp.SUB) or len(cur.args) != 2:
            return None
        lhs_id, rhs_id = cur.args
        sign_main = 1 if sop == ScalarOp.ADD else -1
        candidates: list[tuple[int, int, int]] = [(lhs_id, rhs_id, sign_main)]
        if sop == ScalarOp.ADD:
            candidates.append((rhs_id, lhs_id, 1))
        for b_id, c_id, sign in candidates:
            ramp_start = _extract_ramp_offset(builder, c_id, width, sign)
            if ramp_start is None:
                continue
            b_unb_id = _peel_broadcast(builder, b_id)
            b_unb = builder.node(b_unb_id)
            base_id: int | None = None
            pre_off = 0
            if b_unb.shape.dims == expected_base_dims + (1,):
                b_unb_id, pre_off = _peel_base_scalar_offset(
                    builder, b_unb_id, expected_base_dims + (1,)
                )
                b_unb = builder.node(b_unb_id)
                if (
                    b_unb.op == TensorOp.RESHAPE_INNER
                    and len(b_unb.args) == 1
                    and builder.node(b_unb.args[0]).shape.dims == expected_base_dims
                ):
                    base_id = b_unb.args[0]
                else:
                    base_id = builder.emit(
                        TensorOp.RESHAPE_INNER,
                        (b_unb_id,),
                        HybridShape(expected_base_dims),
                        b_unb.dtype,
                        ReshapeInnerPayload(),
                    )
            elif expected_base_dims == () and b_unb.shape.dims == ():
                base_id = b_unb_id
            if base_id is not None:
                base_id, inner_off = _peel_base_scalar_offset(
                    builder, base_id, expected_base_dims
                )
                if builder.node(base_id).shape.dims + (width,) == root.shape.dims:
                    return base_id, width, ramp_start + extra_offset + pre_off + inner_off
        rhs_scalar = _extract_scalar_int_const(builder, rhs_id)
        if rhs_scalar is not None and builder.node(lhs_id).shape == root.shape:
            extra_offset += rhs_scalar if sop == ScalarOp.ADD else -rhs_scalar
            cur_id = lhs_id
            continue
        if sop == ScalarOp.ADD:
            lhs_scalar = _extract_scalar_int_const(builder, lhs_id)
            if lhs_scalar is not None and builder.node(rhs_id).shape == root.shape:
                extra_offset += lhs_scalar
                cur_id = rhs_id
                continue
        return None


def emit_gather(builder: GraphBuilder, table: TracedArray, idx: Any) -> TracedArray:
    if not builder.allow_level1_ops:
        raise VectroUnsupportedOpError("Gather indexing is not allowed inside cond")
    idx_arr = builder.lift(idx)
    if not is_int_dtype(idx_arr.dtype):
        if is_bool_dtype(idx_arr.dtype):
            raise VectroUnsupportedOpError("Boolean mask indexing is not supported; use np.where")
        raise VectroTypeError(f"Gather index must have integer dtype, got {idx_arr.dtype}")
    t_shape = builder.dims.resolve_shape(table.hybrid_shape)
    if t_shape.ndim < 1:
        raise VectroShapeError("Cannot gather from 0-d array")
    if isinstance(t_shape.dims[0], SymDim):
        builder.dims.lock_dynamic(t_shape.dims[0])
    i_shape = builder.dims.resolve_shape(idx_arr.hybrid_shape)
    out_shape = builder.dims.make_hybrid_shape(i_shape.dims + t_shape.dims[1:])
    win = _match_window(builder, idx_arr.node_id)
    if win is not None:
        base_id, width, offset = win
        nid = builder.emit(
            TensorOp.GATHER_WINDOW,
            (table.node_id, base_id),
            out_shape,
            table.dtype,
            GatherWindowPayload(width=width, offset=offset),
        )
        return builder.wrap(nid)
    nid = builder.emit(
        TensorOp.GATHER,
        (table.node_id, idx_arr.node_id),
        out_shape,
        table.dtype,
        GatherPayload(),
    )
    return builder.wrap(nid)


def _align_scatter_values(
    builder: GraphBuilder, values: TracedArray, expected_shape: HybridShape
) -> TracedArray:
    v_shape = builder.dims.resolve_shape(values.hybrid_shape)
    exp = builder.dims.resolve_shape(expected_shape)
    if v_shape.ndim > exp.ndim:
        raise VectroShapeError(
            f"Scatter values shape {v_shape.dims} exceeds target slice shape {exp.dims}"
        )
    pad = exp.ndim - v_shape.ndim
    aligned_dims: list[int | SymDim] = []
    for k in range(exp.ndim):
        ed = exp.dims[k]
        if k < pad:
            aligned_dims.append(ed)
            continue
        vd = v_shape.dims[k - pad]
        if vd == 1:
            aligned_dims.append(ed)
        elif (
            isinstance(vd, SymDim)
            and builder.dims.is_provisional(vd)
            and builder.dims.concrete_length(vd) == 1
            and builder.dims.concrete_length(ed) != 1
        ):
            builder.dims.demote(vd, "broadcast length-1 scatter value dim")
            aligned_dims.append(ed)
        else:
            aligned_dims.append(builder.dims.unify(ed, vd))
    final_shape = builder.dims.make_hybrid_shape(aligned_dims)
    return builder.broadcast_to(values, final_shape)


def _emit_scatter(
    builder: GraphBuilder, target: Any, indices: Any, values: Any
) -> TracedArray:
    if not builder.allow_level1_ops:
        raise VectroUnsupportedOpError("scatter_add is not allowed inside cond")
    tgt, vals = builder.lift2(target, values)
    idx_arr = builder.lift(indices)
    if not is_int_dtype(idx_arr.dtype):
        raise VectroTypeError(f"scatter_add indices must have integer dtype, got {idx_arr.dtype}")
    t_shape = builder.dims.resolve_shape(tgt.hybrid_shape)
    if t_shape.ndim < 1:
        raise VectroShapeError("scatter_add target must be at least 1D")
    if isinstance(t_shape.dims[0], SymDim):
        builder.dims.lock_dynamic(t_shape.dims[0])
    i_shape = builder.dims.resolve_shape(idx_arr.hybrid_shape)
    exp_val_shape = builder.dims.make_hybrid_shape(i_shape.dims + t_shape.dims[1:])
    vals = _align_scatter_values(builder, vals, exp_val_shape)
    t_shape = builder.dims.resolve_shape(tgt.hybrid_shape)
    win = _match_window(builder, idx_arr.node_id)
    if win is not None:
        base_id, width, offset = win
        nid = builder.emit(
            TensorOp.SCATTER_ADD_WINDOW,
            (tgt.node_id, base_id, vals.node_id),
            t_shape,
            tgt.dtype,
            ScatterAddWindowPayload(width=width, offset=offset),
        )
        return builder.wrap(nid)
    nid = builder.emit(
        TensorOp.SCATTER_ADD,
        (tgt.node_id, idx_arr.node_id, vals.node_id),
        t_shape,
        tgt.dtype,
        ScatterAddPayload(),
    )
    return builder.wrap(nid)


def _emit_scatter_2d(
    builder: GraphBuilder, target: Any, row_idx: Any, col_idx: Any, values: Any
) -> TracedArray:
    if not builder.allow_level1_ops:
        raise VectroUnsupportedOpError("scatter_add_2d is not allowed inside cond")
    tgt, vals = builder.lift2(target, values)
    r_arr = builder.lift(row_idx)
    c_arr = builder.lift(col_idx)
    if not is_int_dtype(r_arr.dtype) or not is_int_dtype(c_arr.dtype):
        raise VectroTypeError(
            f"scatter_add_2d indices must have integer dtype, got {r_arr.dtype} and {c_arr.dtype}"
        )
    t_shape = builder.dims.resolve_shape(tgt.hybrid_shape)
    if t_shape.ndim < 2:
        raise VectroShapeError("scatter_add_2d target must be at least 2D")
    if isinstance(t_shape.dims[0], SymDim):
        builder.dims.lock_dynamic(t_shape.dims[0])
    if isinstance(t_shape.dims[1], SymDim):
        builder.dims.lock_dynamic(t_shape.dims[1])
    idx_shape = builder.dims.broadcast_shapes(r_arr.hybrid_shape, c_arr.hybrid_shape)
    r_arr = builder.broadcast_to(r_arr, idx_shape)
    c_arr = builder.broadcast_to(c_arr, idx_shape)
    exp_val_shape = builder.dims.make_hybrid_shape(idx_shape.dims + t_shape.dims[2:])
    vals = _align_scatter_values(builder, vals, exp_val_shape)
    t_shape = builder.dims.resolve_shape(tgt.hybrid_shape)
    nid = builder.emit(
        TensorOp.SCATTER_ADD_2D,
        (tgt.node_id, r_arr.node_id, c_arr.node_id, vals.node_id),
        t_shape,
        tgt.dtype,
        ScatterAdd2DPayload(),
    )
    return builder.wrap(nid)


def emit_add_at(builder: GraphBuilder, target: Any, indices: Any, values: Any) -> None:
    if not builder.is_traced(target):
        raise VectroTypeError("np.add.at target must be a TracedArray during tracing")
    builder.assert_owned(target)
    if isinstance(indices, tuple):
        if len(indices) == 1:
            indices = indices[0]
        elif len(indices) == 2:
            res = _emit_scatter_2d(builder, target, indices[0], indices[1], values)
            target.node_id = res.node_id
            target.hybrid_shape = res.hybrid_shape
            target.weak = False
            return None
        else:
            raise VectroUnsupportedOpError("np.add.at supports 1D or 2D index tuples only")
    res = _emit_scatter(builder, target, indices, values)
    target.node_id = res.node_id
    target.hybrid_shape = res.hybrid_shape
    target.weak = False
    return None


def scatter_add(target: Any, indices: Any, values: Any) -> Any:
    builder = _find_traced_builder(target, indices, values)
    if builder is not None:
        return _emit_scatter(builder, target, indices, values)
    out = np.array(target, copy=True)
    np.add.at(out, indices, values)
    return out


def scatter_add_2d(target: Any, row_idx: Any, col_idx: Any, values: Any) -> Any:
    builder = _find_traced_builder(target, row_idx, col_idx, values)
    if builder is not None:
        return _emit_scatter_2d(builder, target, row_idx, col_idx, values)
    out = np.array(target, copy=True)
    np.add.at(out, (row_idx, col_idx), values)
    return out


__all__ = [
    "_match_window",
    "emit_gather",
    "_emit_scatter",
    "emit_add_at",
    "scatter_add",
    "scatter_add_2d",
]
