from __future__ import annotations

import numpy as np
import scipy.linalg

from ...exceptions import PDGCBoundsError, PDGCShapeError, PDGCTypeError
from ...typing.dtypes import is_float_dtype, is_int_dtype
from ...typing.shapes import HybridShape, SymDim, broadcast_hybrid_shapes
from ..ir.tensor_ir import (
    CholeskyPayload,
    GatherPayload,
    GatherWindowPayload,
    LuSolvePayload,
    MatmulPayload,
    OpaqueCallPayload,
    ScatterAdd2DPayload,
    ScatterAddPayload,
    ScatterAddWindowPayload,
    TensorNode,
    TensorOp,
    TrsmPayload,
)
from ._scalar_eval import validate_opaque_outputs


def _resolve_rhs_inner_ndim(
    a_shape: HybridShape,
    b_shape: HybridShape,
    out_shape: HybridShape,
) -> int:
    if a_shape.ndim < 2 or a_shape.dims[-2] != a_shape.dims[-1]:
        raise PDGCShapeError(f"Matrix operand must be square (..., N, N), got {a_shape.dims}")
    n_dim = a_shape.dims[-1]
    a_batch = HybridShape(a_shape.dims[:-2])
    if (
        b_shape.ndim >= 2
        and out_shape.ndim >= 2
        and b_shape.dims[-2] == n_dim
        and out_shape.dims[-2:] == b_shape.dims[-2:]
    ):
        try:
            bc2 = broadcast_hybrid_shapes(a_batch, HybridShape(b_shape.dims[:-2]))
            if bc2.dims == out_shape.dims[:-2]:
                return 2
        except PDGCShapeError:
            pass
    if (
        b_shape.ndim >= 1
        and out_shape.ndim >= 1
        and b_shape.dims[-1] == n_dim
        and out_shape.dims[-1:] == b_shape.dims[-1:]
    ):
        try:
            bc1 = broadcast_hybrid_shapes(a_batch, HybridShape(b_shape.dims[:-1]))
            if bc1.dims == out_shape.dims[:-1]:
                return 1
        except PDGCShapeError:
            pass
    raise PDGCShapeError(
        f"Incompatible solve shapes: A={a_shape.dims}, B={b_shape.dims}, out={out_shape.dims}"
    )


def eval_linalg_node(
    node: TensorNode,
    nodes_by_id: dict[int, TensorNode],
    values: dict[int, np.ndarray],
    dim_values: dict[SymDim, int],
) -> np.ndarray:
    op = node.op
    payload = node.payload
    if op is TensorOp.MATMUL:
        assert isinstance(payload, MatmulPayload)
        a, b = values[node.args[0]], values[node.args[1]]
        if a.dtype != node.dtype or b.dtype != node.dtype:
            raise PDGCTypeError(f"MATMUL dtype mismatch: {a.dtype}, {b.dtype} vs {node.dtype}")
        if payload.trans_a:
            a = np.swapaxes(a, -1, -2)
        if payload.trans_b:
            b = np.swapaxes(b, -1, -2)
        res = np.asarray(np.matmul(a, b))
        exp_shape = node.shape.concrete(dim_values)
        if res.shape != exp_shape:
            raise PDGCShapeError(f"MATMUL shape mismatch: {res.shape} vs {exp_shape}")
        return res
    if op is TensorOp.CHOLESKY:
        assert isinstance(payload, CholeskyPayload)
        a = values[node.args[0]]
        if a.dtype != node.dtype or not is_float_dtype(node.dtype):
            raise PDGCTypeError(
                f"CHOLESKY requires float dtype, got {a.dtype} -> {node.dtype}"
            )
        if a.ndim < 2 or a.shape[-2] != a.shape[-1]:
            raise PDGCShapeError(f"CHOLESKY requires square (..., N, N), got {a.shape}")
        res = np.asarray(np.linalg.cholesky(a))
        exp_shape = node.shape.concrete(dim_values)
        if res.shape != exp_shape:
            raise PDGCShapeError(f"CHOLESKY shape mismatch: {res.shape} vs {exp_shape}")
        return res
    a_node, b_node = nodes_by_id[node.args[0]], nodes_by_id[node.args[1]]
    a, b = values[node.args[0]], values[node.args[1]]
    if a.dtype != node.dtype or b.dtype != node.dtype or not is_float_dtype(node.dtype):
        raise PDGCTypeError(
            f"{op.value} dtype mismatch: {a.dtype}, {b.dtype} vs {node.dtype}"
        )
    rhs_inner_ndim = _resolve_rhs_inner_ndim(a_node.shape, b_node.shape, node.shape)
    out_shape = node.shape.concrete(dim_values)
    out = np.empty(out_shape, dtype=node.dtype)
    if out.size > 0:
        batch_shape = out_shape[:-rhs_inner_ndim]
        a_bc = np.broadcast_to(a, (*batch_shape, *a.shape[-2:]))
        b_bc = np.broadcast_to(b, (*batch_shape, *b.shape[-rhs_inner_ndim:]))
        for bi in np.ndindex(batch_shape):
            if op is TensorOp.TRSM:
                assert isinstance(payload, TrsmPayload)
                out[bi] = scipy.linalg.solve_triangular(
                    a_bc[bi], b_bc[bi], lower=payload.lower, trans=1 if payload.trans else 0
                )
            else:
                assert isinstance(payload, LuSolvePayload)
                out[bi] = np.linalg.solve(a_bc[bi], b_bc[bi])
    return out


def eval_index_scatter_node(
    node: TensorNode,
    values: dict[int, np.ndarray],
    dim_values: dict[SymDim, int],
) -> np.ndarray:
    op = node.op
    payload = node.payload
    if op is TensorOp.GATHER:
        assert isinstance(payload, GatherPayload)
        table, idx = values[node.args[0]], values[node.args[1]]
        if table.ndim < 1:
            raise PDGCShapeError("GATHER table must have ndim >= 1")
        if table.dtype != node.dtype:
            raise PDGCTypeError(f"GATHER table dtype mismatch: {table.dtype} vs {node.dtype}")
        if not is_int_dtype(idx.dtype):
            raise PDGCTypeError(f"GATHER idx must be int, got {idx.dtype}")
        if idx.size > 0 and (bool(np.any(idx < 0)) or bool(np.any(idx >= table.shape[0]))):
            raise PDGCBoundsError(f"GATHER index out of bounds for table dim {table.shape[0]}")
        res = np.asarray(table[idx])
        exp_shape = node.shape.concrete(dim_values)
        if res.shape != exp_shape:
            raise PDGCShapeError(f"GATHER shape mismatch: {res.shape} vs {exp_shape}")
        return res
    if op is TensorOp.GATHER_WINDOW:
        assert isinstance(payload, GatherWindowPayload)
        table, base = values[node.args[0]], values[node.args[1]]
        if table.ndim < 1 or payload.width < 0:
            raise PDGCShapeError("GATHER_WINDOW invalid table ndim or negative width")
        if table.dtype != node.dtype:
            raise PDGCTypeError(
                f"GATHER_WINDOW table dtype mismatch: {table.dtype} vs {node.dtype}"
            )
        if not is_int_dtype(base.dtype):
            raise PDGCTypeError(f"GATHER_WINDOW base must be int, got {base.dtype}")
        offsets = np.arange(payload.offset, payload.offset + payload.width, dtype=np.int64)
        indices = base.astype(np.int64)[..., None] + offsets
        if indices.size > 0 and (
            bool(np.any(indices < 0)) or bool(np.any(indices >= table.shape[0]))
        ):
            raise PDGCBoundsError(
                f"GATHER_WINDOW index out of bounds for table dim {table.shape[0]}"
            )
        res = np.asarray(table[indices])
        exp_shape = node.shape.concrete(dim_values)
        if res.shape != exp_shape:
            raise PDGCShapeError(f"GATHER_WINDOW shape mismatch: {res.shape} vs {exp_shape}")
        return res
    if op is TensorOp.SCATTER_ADD:
        assert isinstance(payload, ScatterAddPayload)
        target, idx, vals = values[node.args[0]], values[node.args[1]], values[node.args[2]]
        if target.ndim < 1:
            raise PDGCShapeError("SCATTER_ADD target must have ndim >= 1")
        if target.dtype != node.dtype or vals.dtype != node.dtype:
            raise PDGCTypeError(
                f"SCATTER_ADD dtype mismatch: {target.dtype}, {vals.dtype} vs {node.dtype}"
            )
        if not is_int_dtype(idx.dtype):
            raise PDGCTypeError(f"SCATTER_ADD idx must be int, got {idx.dtype}")
        exp_shape = node.shape.concrete(dim_values)
        if target.shape != exp_shape or vals.shape != (*idx.shape, *target.shape[1:]):
            raise PDGCShapeError(
                f"SCATTER_ADD shape mismatch: target={target.shape}, vals={vals.shape}"
            )
        if idx.size > 0 and (bool(np.any(idx < 0)) or bool(np.any(idx >= target.shape[0]))):
            raise PDGCBoundsError(
                f"SCATTER_ADD index out of bounds for table dim {target.shape[0]}"
            )
        out = target.copy()
        if idx.size > 0:
            np.add.at(out, idx, vals)
        return out
    if op is TensorOp.SCATTER_ADD_WINDOW:
        assert isinstance(payload, ScatterAddWindowPayload)
        target, base, vals = values[node.args[0]], values[node.args[1]], values[node.args[2]]
        if target.ndim < 1 or payload.width < 0:
            raise PDGCShapeError("SCATTER_ADD_WINDOW invalid target ndim or negative width")
        if target.dtype != node.dtype or vals.dtype != node.dtype:
            raise PDGCTypeError(
                f"SCATTER_ADD_WINDOW dtype mismatch: {target.dtype}, {vals.dtype} vs {node.dtype}"
            )
        if not is_int_dtype(base.dtype):
            raise PDGCTypeError(f"SCATTER_ADD_WINDOW base must be int, got {base.dtype}")
        exp_shape = node.shape.concrete(dim_values)
        if target.shape != exp_shape or vals.shape != (
            *base.shape,
            payload.width,
            *target.shape[1:],
        ):
            raise PDGCShapeError(
                f"SCATTER_ADD_WINDOW shape mismatch: target={target.shape}, vals={vals.shape}"
            )
        offsets = np.arange(payload.offset, payload.offset + payload.width, dtype=np.int64)
        indices = base.astype(np.int64)[..., None] + offsets
        if indices.size > 0 and (
            bool(np.any(indices < 0)) or bool(np.any(indices >= target.shape[0]))
        ):
            raise PDGCBoundsError(
                f"SCATTER_ADD_WINDOW index out of bounds for table dim {target.shape[0]}"
            )
        out = target.copy()
        if indices.size > 0:
            np.add.at(out, indices, vals)
        return out
    assert isinstance(payload, ScatterAdd2DPayload)
    target = values[node.args[0]]
    row_idx = values[node.args[1]]
    col_idx = values[node.args[2]]
    vals = values[node.args[3]]
    if target.ndim < 2:
        raise PDGCShapeError("SCATTER_ADD_2D target must have ndim >= 2")
    if target.dtype != node.dtype or vals.dtype != node.dtype:
        raise PDGCTypeError(
            f"SCATTER_ADD_2D dtype mismatch: {target.dtype}, {vals.dtype} vs {node.dtype}"
        )
    if not is_int_dtype(row_idx.dtype) or not is_int_dtype(col_idx.dtype):
        raise PDGCTypeError(
            f"SCATTER_ADD_2D indices must be int, got {row_idx.dtype}, {col_idx.dtype}"
        )
    row_b, col_b = np.broadcast_arrays(row_idx, col_idx)
    exp_shape = node.shape.concrete(dim_values)
    if target.shape != exp_shape or vals.shape != (*row_b.shape, *target.shape[2:]):
        raise PDGCShapeError(
            f"SCATTER_ADD_2D shape mismatch: target={target.shape}, vals={vals.shape}"
        )
    if row_b.size > 0:
        if bool(np.any(row_b < 0)) or bool(np.any(row_b >= target.shape[0])):
            raise PDGCBoundsError(
                f"SCATTER_ADD_2D row index out of bounds for dim {target.shape[0]}"
            )
        if bool(np.any(col_b < 0)) or bool(np.any(col_b >= target.shape[1])):
            raise PDGCBoundsError(
                f"SCATTER_ADD_2D col index out of bounds for dim {target.shape[1]}"
            )
    out = target.copy()
    if row_b.size > 0:
        np.add.at(out, (row_b, col_b), vals)
    return out


def eval_opaque_node(
    node: TensorNode,
    values: dict[int, np.ndarray],
    dim_values: dict[SymDim, int],
    opaque_cache: dict[int, tuple[np.ndarray, ...]],
) -> np.ndarray:
    payload = node.payload
    assert isinstance(payload, OpaqueCallPayload)
    cid = payload.call_id
    custom = payload.custom_op
    if cid not in opaque_cache:
        if len(node.args) != len(custom.in_shapes):
            raise PDGCShapeError(
                f"CustomOp {custom.name!r} expects {len(custom.in_shapes)} inputs, "
                f"got {len(node.args)}"
            )
        in_arrays: list[np.ndarray] = []
        for k, (aid, in_shape, in_dt) in enumerate(
            zip(node.args, custom.in_shapes, custom.in_dtypes)
        ):
            arr = values[aid]
            if arr.dtype != in_dt:
                raise PDGCTypeError(
                    f"CustomOp {custom.name!r} input {k} dtype mismatch: {arr.dtype} vs {in_dt}"
                )
            exp_in = in_shape.concrete(dim_values)
            if arr.shape != exp_in:
                raise PDGCShapeError(
                    f"CustomOp {custom.name!r} input {k} shape mismatch: {arr.shape} vs {exp_in}"
                )
            in_arrays.append(arr)
        raw_out = custom.py_fwd(*in_arrays)
        opaque_cache[cid] = validate_opaque_outputs(
            custom, raw_out, [s.concrete(dim_values) for s in custom.out_shapes]
        )
    out_val = opaque_cache[cid][payload.out_slot]
    if out_val.dtype != node.dtype:
        raise PDGCTypeError(
            f"OPAQUE_CALL node dtype mismatch: {out_val.dtype} vs {node.dtype}"
        )
    exp_shape = node.shape.concrete(dim_values)
    if out_val.shape != exp_shape:
        raise PDGCShapeError(
            f"OPAQUE_CALL node shape mismatch: {out_val.shape} vs {exp_shape}"
        )
    return out_val


__all__ = [
    "eval_linalg_node",
    "eval_index_scatter_node",
    "eval_opaque_node",
]
