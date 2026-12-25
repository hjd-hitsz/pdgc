from __future__ import annotations

from math import prod
from typing import Any

import numpy as np

from ...exceptions import (
    VectroBoundsError,
    VectroCompileError,
    VectroScopeError,
    VectroShapeError,
    VectroTypeError,
)
from ...typing.dtypes import is_float_dtype
from ...typing.shapes import HybridShape, SymDim
from ..ir.kernel_ir import ReduceOpKind
from ..ir.tensor_ir import (
    BatchPermutePayload,
    BroadcastPayload,
    ConcatInnerPayload,
    CondOutPayload,
    ConstPayload,
    DimSizePayload,
    ElementwisePayload,
    EnvArgPayload,
    InputPayload,
    ReducePayload,
    ReshapeInnerPayload,
    SliceInnerPayload,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ._scalar_eval import apply_elementwise_op, bind_array_input, reduce_identity
from ._tensor_cond_eval import eval_cond_region
from ._tensor_ops_eval import (
    eval_index_scatter_node,
    eval_linalg_node,
    eval_opaque_node,
)


def eval_tensor_graph_inner(
    graph: TensorGraph,
    dim_values: dict[SymDim, int],
    inputs: Any,
    env_vals: list[np.ndarray] | None,
) -> dict[int, np.ndarray]:
    nodes_by_id: dict[int, TensorNode] = {n.id: n for n in graph.nodes}
    regions_by_id: dict[int, TensorCondRegion] = {r.id: r for r in graph.regions}
    cond_out_specs_by_region: dict[int, dict[int, tuple[HybridShape, np.dtype]]] = {}
    for n in graph.nodes:
        if n.op is TensorOp.COND_OUT and isinstance(n.payload, CondOutPayload):
            cond_out_specs_by_region.setdefault(n.payload.region_id, {})[n.payload.slot] = (
                n.shape,
                n.dtype,
            )

    values: dict[int, np.ndarray] = {}
    cond_cache: dict[int, tuple[np.ndarray, ...]] = {}
    opaque_cache: dict[int, tuple[np.ndarray, ...]] = {}

    for node in graph.nodes:
        op = node.op
        payload = node.payload
        if op is TensorOp.INPUT:
            assert isinstance(payload, InputPayload)
            if isinstance(inputs, dict):
                if payload.name not in inputs:
                    raise VectroShapeError(f"Missing input {payload.name!r}")
                raw = inputs[payload.name]
            elif isinstance(inputs, (list, tuple)):
                if payload.index < 0 or payload.index >= len(inputs):
                    raise VectroShapeError(
                        f"Input index {payload.index} out of range for {len(inputs)} inputs"
                    )
                raw = inputs[payload.index]
            else:
                raise VectroTypeError(
                    f"inputs must be dict or sequence, got {type(inputs).__qualname__}"
                )
            values[node.id] = bind_array_input(
                raw, node.shape, node.dtype, dim_values, repr(payload.name)
            )
        elif op is TensorOp.CONST:
            assert isinstance(payload, ConstPayload)
            c_shape = node.shape.concrete(dim_values)
            if payload.fill is not None:
                values[node.id] = np.full(c_shape, payload.fill, dtype=node.dtype)
            elif payload.value is not None:
                base = np.asarray(payload.value, dtype=node.dtype)
                values[node.id] = np.broadcast_to(base, c_shape).copy()
            else:
                raise VectroCompileError("ConstPayload requires value or fill")
        elif op is TensorOp.ENV_ARG:
            assert isinstance(payload, EnvArgPayload)
            if env_vals is None or payload.slot < 0 or payload.slot >= len(env_vals):
                raise VectroScopeError(f"ENV_ARG slot {payload.slot} out of scope")
            val = env_vals[payload.slot]
            if val.dtype != node.dtype:
                raise VectroTypeError(f"ENV_ARG dtype mismatch: {val.dtype} vs {node.dtype}")
            exp_shape = node.shape.concrete(dim_values)
            if val.shape != exp_shape:
                raise VectroShapeError(f"ENV_ARG shape mismatch: {val.shape} vs {exp_shape}")
            values[node.id] = val
        elif op is TensorOp.DIM_SIZE:
            assert isinstance(payload, DimSizePayload)
            if payload.sym not in dim_values:
                raise VectroShapeError(
                    f"Missing concrete length for dynamic dim {payload.sym.name}"
                )
            values[node.id] = np.full(
                node.shape.concrete(dim_values), dim_values[payload.sym], dtype=node.dtype
            )
        elif op is TensorOp.ELEMENTWISE:
            assert isinstance(payload, ElementwisePayload)
            res = apply_elementwise_op(
                payload.scalar_op, [values[aid] for aid in node.args], node.dtype
            )
            exp_shape = node.shape.concrete(dim_values)
            if res.shape != exp_shape:
                raise VectroShapeError(
                    f"ELEMENTWISE {payload.scalar_op.value} shape mismatch: "
                    f"{res.shape} vs {exp_shape}"
                )
            values[node.id] = res
        elif op is TensorOp.BROADCAST:
            assert isinstance(payload, BroadcastPayload)
            val = values[node.args[0]]
            if val.dtype != node.dtype:
                raise VectroTypeError(f"BROADCAST dtype mismatch: {val.dtype} vs {node.dtype}")
            values[node.id] = np.broadcast_to(val, node.shape.concrete(dim_values)).copy()
        elif op is TensorOp.SLICE_INNER:
            assert isinstance(payload, SliceInnerPayload)
            arg_node = nodes_by_id[node.args[0]]
            val = values[node.args[0]]
            if val.dtype != node.dtype:
                raise VectroTypeError(f"SLICE_INNER dtype mismatch: {val.dtype} vs {node.dtype}")
            batch_shape = tuple(
                dim_values[d] if isinstance(d, SymDim) else d for d in arg_node.shape.batch_dims
            )
            inner_size = arg_node.shape.inner_size
            for idx_item in payload.index_map:
                if idx_item < 0 or idx_item >= inner_size:
                    raise VectroBoundsError(
                        f"SLICE_INNER index {idx_item} out of bounds for inner_size {inner_size}"
                    )
            flat = val.reshape(*batch_shape, inner_size)
            idx_arr = np.asarray(payload.index_map, dtype=np.intp)
            res = flat[..., idx_arr].reshape(*batch_shape, *payload.out_inner)
            exp_shape = node.shape.concrete(dim_values)
            if res.shape != exp_shape:
                raise VectroShapeError(f"SLICE_INNER shape mismatch: {res.shape} vs {exp_shape}")
            values[node.id] = res
        elif op is TensorOp.CONCAT_INNER:
            assert isinstance(payload, ConcatInnerPayload)
            if payload.axis < node.shape.batch_ndim or payload.axis >= node.shape.ndim:
                raise VectroShapeError(
                    f"CONCAT_INNER axis {payload.axis} outside inner range "
                    f"[{node.shape.batch_ndim}, {node.shape.ndim})"
                )
            arg_vals = [values[aid] for aid in node.args]
            for av in arg_vals:
                if av.dtype != node.dtype:
                    raise VectroTypeError(
                        f"CONCAT_INNER dtype mismatch: {av.dtype} vs {node.dtype}"
                    )
            res = (
                np.stack(arg_vals, axis=payload.axis)
                if payload.stack
                else np.concatenate(arg_vals, axis=payload.axis)
            )
            exp_shape = node.shape.concrete(dim_values)
            if res.shape != exp_shape:
                raise VectroShapeError(f"CONCAT_INNER shape mismatch: {res.shape} vs {exp_shape}")
            values[node.id] = res
        elif op is TensorOp.RESHAPE_INNER:
            assert isinstance(payload, ReshapeInnerPayload)
            val = values[node.args[0]]
            if val.dtype != node.dtype:
                raise VectroTypeError(
                    f"RESHAPE_INNER dtype mismatch: {val.dtype} vs {node.dtype}"
                )
            values[node.id] = val.reshape(node.shape.concrete(dim_values))
        elif op is TensorOp.BATCH_PERMUTE:
            assert isinstance(payload, BatchPermutePayload)
            arg_node = nodes_by_id[node.args[0]]
            val = values[node.args[0]]
            if val.dtype != node.dtype:
                raise VectroTypeError(
                    f"BATCH_PERMUTE dtype mismatch: {val.dtype} vs {node.dtype}"
                )
            b_ndim = arg_node.shape.batch_ndim
            if sorted(payload.perm) != list(range(b_ndim)):
                raise VectroShapeError(
                    f"BATCH_PERMUTE perm {payload.perm} invalid for batch_ndim={b_ndim}"
                )
            axes = (*payload.perm, *range(b_ndim, val.ndim))
            res = np.transpose(val, axes).copy()
            exp_shape = node.shape.concrete(dim_values)
            if res.shape != exp_shape:
                raise VectroShapeError(f"BATCH_PERMUTE shape mismatch: {res.shape} vs {exp_shape}")
            values[node.id] = res
        elif op in (
            TensorOp.INNER_REDUCE_SUM,
            TensorOp.BATCH_REDUCE_SUM,
            TensorOp.INNER_REDUCE_MAX,
            TensorOp.BATCH_REDUCE_MAX,
            TensorOp.INNER_REDUCE_MIN,
            TensorOp.BATCH_REDUCE_MIN,
            TensorOp.INNER_LOGSUMEXP,
        ):
            assert isinstance(payload, ReducePayload)
            val = values[node.args[0]]
            if val.dtype != node.dtype:
                raise VectroTypeError(f"{op.value} dtype mismatch: {val.dtype} vs {node.dtype}")
            is_batch_red = op in (
                TensorOp.BATCH_REDUCE_SUM,
                TensorOp.BATCH_REDUCE_MAX,
                TensorOp.BATCH_REDUCE_MIN,
            )
            for ax in payload.axes:
                if is_batch_red:
                    if ax < 0 or ax >= payload.batch_ndim:
                        raise VectroShapeError(
                            f"{op.value} axis {ax} outside batch_ndim={payload.batch_ndim}"
                        )
                elif ax < payload.batch_ndim or ax >= val.ndim:
                    raise VectroShapeError(
                        f"{op.value} axis {ax} outside [{payload.batch_ndim}, {val.ndim})"
                    )
            out_shape = node.shape.concrete(dim_values)
            if op in (TensorOp.INNER_REDUCE_SUM, TensorOp.BATCH_REDUCE_SUM):
                res = np.asarray(
                    np.sum(val, axis=payload.axes, keepdims=payload.keepdims, dtype=node.dtype)
                )
            elif op is TensorOp.INNER_LOGSUMEXP:
                if not is_float_dtype(node.dtype):
                    raise VectroTypeError(
                        f"INNER_LOGSUMEXP requires float dtype, got {node.dtype}"
                    )
                if prod(out_shape) == 0:
                    res = np.empty(out_shape, dtype=node.dtype)
                elif val.size == 0:
                    res = np.full(out_shape, -np.inf, dtype=node.dtype)
                else:
                    m = np.max(val, axis=payload.axes, keepdims=True)
                    finite_m = np.isfinite(m)
                    safe_m = np.where(finite_m, m, np.zeros_like(m))
                    shifted = np.where(finite_m, val - safe_m, np.zeros_like(val))
                    summed = np.sum(
                        np.exp(shifted), axis=payload.axes, keepdims=True, dtype=node.dtype
                    )
                    res = np.asarray(m + np.log(summed), dtype=node.dtype)
                    if not payload.keepdims:
                        res = res.reshape(out_shape)
            else:
                is_max = op in (TensorOp.INNER_REDUCE_MAX, TensorOp.BATCH_REDUCE_MAX)
                kind = ReduceOpKind.MAX if is_max else ReduceOpKind.MIN
                if prod(out_shape) == 0:
                    res = np.empty(out_shape, dtype=node.dtype)
                elif val.size == 0:
                    res = np.full(out_shape, reduce_identity(kind, node.dtype), dtype=node.dtype)
                else:
                    fn = np.max if is_max else np.min
                    res = np.asarray(fn(val, axis=payload.axes, keepdims=payload.keepdims))
            if res.shape != out_shape:
                raise VectroShapeError(f"{op.value} shape mismatch: {res.shape} vs {out_shape}")
            values[node.id] = res
        elif op in (TensorOp.MATMUL, TensorOp.CHOLESKY, TensorOp.TRSM, TensorOp.LU_SOLVE):
            values[node.id] = eval_linalg_node(node, nodes_by_id, values, dim_values)
        elif op in (
            TensorOp.GATHER,
            TensorOp.GATHER_WINDOW,
            TensorOp.SCATTER_ADD,
            TensorOp.SCATTER_ADD_WINDOW,
            TensorOp.SCATTER_ADD_2D,
        ):
            values[node.id] = eval_index_scatter_node(node, values, dim_values)
        elif op is TensorOp.COND_OUT:
            assert isinstance(payload, CondOutPayload)
            rid = payload.region_id
            if rid not in cond_cache:
                region = regions_by_id[rid]
                cond_cache[rid] = eval_cond_region(
                    region,
                    nodes_by_id[region.pred_id],
                    values[region.pred_id],
                    [nodes_by_id[eid] for eid in region.env_ids],
                    [values[eid] for eid in region.env_ids],
                    cond_out_specs_by_region.get(rid, {}),
                    dim_values,
                    eval_tensor_graph_inner,
                )
            values[node.id] = cond_cache[rid][payload.slot]
        elif op is TensorOp.OPAQUE_CALL:
            values[node.id] = eval_opaque_node(node, values, dim_values, opaque_cache)
        else:
            raise VectroCompileError(f"Unsupported TensorOp: {op}")

    return values


def eval_tensor_graph(
    graph: TensorGraph,
    output_ids: tuple[int, ...],
    inputs: Any,
) -> tuple[np.ndarray, ...]:
    dim_values: dict[SymDim, int] = {}
    values = eval_tensor_graph_inner(graph, dim_values, inputs, None)
    outs: list[np.ndarray] = []
    for oid in output_ids:
        if oid not in values:
            raise VectroCompileError(f"Unknown output node id {oid}")
        outs.append(values[oid])
    return tuple(outs)


__all__ = ["eval_tensor_graph_inner", "eval_tensor_graph"]
