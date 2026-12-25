from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import (
    CondOutPayload,
    TensorCondRegion,
    TensorGraph,
    TensorOp,
)
from ...exceptions import VectroScopeError, VectroShapeError, VectroTypeError
from ...typing.dtypes import is_bool_dtype
from ...typing.pytree import tree_flatten, tree_unflatten
from ...typing.shapes import HybridShape

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _align_eager_pred(pred: np.ndarray, val: np.ndarray) -> np.ndarray:
    p_shape = pred.shape
    v_shape = val.shape
    if not v_shape:
        return pred
    if len(v_shape) >= len(p_shape) and all(
        a == b or a == 1 or b == 1 for a, b in zip(p_shape, v_shape[: len(p_shape)])
    ):
        return pred.reshape(p_shape + (1,) * (len(v_shape) - len(p_shape)))
    try:
        np.broadcast_shapes(p_shape, v_shape)
        return pred
    except ValueError:
        return pred.reshape(p_shape + (1,) * len(v_shape))


def _eager_cond(
    pred: Any,
    true_fn: Callable[..., Any],
    false_fn: Callable[..., Any],
    operands: tuple[Any, ...],
) -> Any:
    pred_arr = np.asarray(pred)
    if not is_bool_dtype(pred_arr.dtype):
        raise VectroTypeError(f"cond predicate must have bool dtype, got {pred_arr.dtype}")
    if pred_arr.ndim == 0:
        return true_fn(*operands) if bool(pred_arr.item()) else false_fn(*operands)
    if pred_arr.size > 0 and bool(np.all(pred_arr)):
        res = true_fn(*operands)
        leaves, td = tree_flatten(res)
        aligned = [
            np.broadcast_to(
                np.asarray(leaf),
                np.broadcast_shapes(
                    _align_eager_pred(pred_arr, np.asarray(leaf)).shape, np.asarray(leaf).shape
                ),
            ).copy()
            for leaf in leaves
        ]
        return tree_unflatten(td, aligned)
    if pred_arr.size > 0 and not bool(np.any(pred_arr)):
        res = false_fn(*operands)
        leaves, td = tree_flatten(res)
        aligned = [
            np.broadcast_to(
                np.asarray(leaf),
                np.broadcast_shapes(
                    _align_eager_pred(pred_arr, np.asarray(leaf)).shape, np.asarray(leaf).shape
                ),
            ).copy()
            for leaf in leaves
        ]
        return tree_unflatten(td, aligned)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        t_res = true_fn(*operands)
        f_res = false_fn(*operands)
    t_leaves, t_td = tree_flatten(t_res)
    f_leaves, f_td = tree_flatten(f_res)
    if t_td != f_td:
        raise VectroShapeError("cond branches returned different PyTree structures")
    merged: list[np.ndarray] = []
    for tl, fl in zip(t_leaves, f_leaves):
        ta = np.asarray(tl)
        fa = np.asarray(fl)
        common_shape = np.broadcast_shapes(ta.shape, fa.shape)
        p_exp = _align_eager_pred(pred_arr, np.empty(common_shape, dtype=np.bool_))
        merged.append(np.where(p_exp, ta, fa))
    return tree_unflatten(t_td, merged)


def _compute_traced_out_shape(
    outer_builder: GraphBuilder,
    pred_shape: HybridShape,
    branch_shape: HybridShape,
) -> HybridShape:
    p = outer_builder.dims.resolve_shape(pred_shape)
    s = outer_builder.dims.resolve_shape(branch_shape)
    if p.ndim == 0:
        return s
    if not p.inner_shape:
        out_batch = outer_builder.dims.broadcast_shapes(
            HybridShape(p.batch_dims), HybridShape(s.batch_dims)
        )
        return outer_builder.dims.make_hybrid_shape(out_batch.dims + s.inner_shape)
    if s.ndim == 0:
        return p
    if s.ndim >= p.ndim:
        try:
            prefix = outer_builder.dims.broadcast_shapes(p, HybridShape(s.dims[: p.ndim]))
            return outer_builder.dims.make_hybrid_shape(prefix.dims + s.dims[p.ndim :])
        except VectroShapeError:
            pass
    try:
        return outer_builder.dims.broadcast_shapes(p, s)
    except VectroShapeError:
        return outer_builder.dims.make_hybrid_shape(p.dims + s.dims)


def cond(
    pred: Any,
    true_fn: Callable[..., Any],
    false_fn: Callable[..., Any],
    *operands: Any,
) -> Any:
    traced_cls = vectro.frontend.graph_builder.TracedArray
    op_leaves, op_td = tree_flatten(operands)
    builders: list[GraphBuilder] = []
    if isinstance(pred, traced_cls):
        builders.append(pred.builder)
    for leaf in op_leaves:
        if isinstance(leaf, traced_cls) and leaf.builder not in builders:
            builders.append(leaf.builder)
    if len(builders) > 1:
        raise VectroScopeError("cond predicate and operands belong to different GraphBuilders")
    if not builders:
        return _eager_cond(pred, true_fn, false_fn, operands)
    outer = builders[0]
    pred_traced = outer.lift(pred)
    if not is_bool_dtype(pred_traced.dtype):
        raise VectroTypeError(f"cond predicate must have bool dtype, got {pred_traced.dtype}")
    lifted_ops = [outer.lift(leaf) for leaf in op_leaves]
    env_ids = tuple(op.node_id for op in lifted_ops)
    true_dims = outer.dims.clone()
    false_dims = outer.dims.clone()
    gb_cls = vectro.frontend.graph_builder.GraphBuilder
    true_builder = gb_cls(
        TensorGraph(),
        true_dims,
        allow_level1_ops=False,
        default_float_dtype=outer.default_float_dtype,
    )
    false_builder = gb_cls(
        TensorGraph(),
        false_dims,
        allow_level1_ops=False,
        default_float_dtype=outer.default_float_dtype,
    )
    true_env = [
        true_builder.env_arg(slot, op.hybrid_shape, op.dtype, weak=op.weak)
        for slot, op in enumerate(lifted_ops)
    ]
    false_env = [
        false_builder.env_arg(slot, op.hybrid_shape, op.dtype, weak=op.weak)
        for slot, op in enumerate(lifted_ops)
    ]
    true_operands = tree_unflatten(op_td, true_env)
    false_operands = tree_unflatten(op_td, false_env)
    outer_nodes_before = len(outer.graph.nodes)
    outer_regions_before = len(outer.graph.regions)
    t_res = true_fn(*true_operands)
    if (
        len(outer.graph.nodes) != outer_nodes_before
        or len(outer.graph.regions) != outer_regions_before
    ):
        del outer.graph.nodes[outer_nodes_before:]
        del outer.graph.regions[outer_regions_before:]
        raise VectroScopeError(
            "cond true_fn evaluated outer-scope TracedArray; pass external values via *operands"
        )
    f_res = false_fn(*false_operands)
    if (
        len(outer.graph.nodes) != outer_nodes_before
        or len(outer.graph.regions) != outer_regions_before
    ):
        del outer.graph.nodes[outer_nodes_before:]
        del outer.graph.regions[outer_regions_before:]
        raise VectroScopeError(
            "cond false_fn evaluated outer-scope TracedArray; pass external values via *operands"
        )
    t_leaves, t_td = tree_flatten(t_res)
    f_leaves, f_td = tree_flatten(f_res)
    if t_td != f_td:
        raise VectroShapeError("cond branches returned different PyTree structures")
    for tl in t_leaves:
        if isinstance(tl, traced_cls) and tl.builder is not true_builder:
            raise VectroScopeError(
                "cond true_fn captured TracedArray from outer scope; pass via *operands"
            )
    for fl in f_leaves:
        if isinstance(fl, traced_cls) and fl.builder is not false_builder:
            raise VectroScopeError(
                "cond false_fn captured TracedArray from outer scope; pass via *operands"
            )
    reconciled_dtypes: list[np.dtype] = []
    for tl, fl in zip(t_leaves, f_leaves):
        reconciled_dtypes.append(outer.resolve_common_dtype(tl, fl))
    t_lifted = [
        true_builder.lift(tl, hint_dtype=dt) for tl, dt in zip(t_leaves, reconciled_dtypes)
    ]
    f_lifted = [
        false_builder.lift(fl, hint_dtype=dt) for fl, dt in zip(f_leaves, reconciled_dtypes)
    ]
    merged_dims = outer.dims.clone()
    merged_dims.merge_branch_pair(true_dims, false_dims)
    probe = gb_cls(
        TensorGraph(),
        merged_dims,
        allow_level1_ops=outer.allow_level1_ops,
        default_float_dtype=outer.default_float_dtype,
    )
    out_shapes: list[HybridShape] = []
    for tl, fl in zip(t_lifted, f_lifted):
        ts = merged_dims.resolve_shape(tl.hybrid_shape)
        fs = merged_dims.resolve_shape(fl.hybrid_shape)
        branch_shape = merged_dims.broadcast_shapes(ts, fs)
        out_shapes.append(_compute_traced_out_shape(probe, pred_traced.hybrid_shape, branch_shape))
    outer.dims.copy_from(merged_dims)
    true_builder.dims = outer.dims
    false_builder.dims = outer.dims
    true_out_ids: list[int] = []
    false_out_ids: list[int] = []
    for tl, fl, oshape in zip(t_lifted, f_lifted, out_shapes):
        t_aligned = true_builder.broadcast_to(tl, oshape)
        f_aligned = false_builder.broadcast_to(fl, oshape)
        true_out_ids.append(t_aligned.node_id)
        false_out_ids.append(f_aligned.node_id)
    region_id = len(outer.graph.regions)
    outer.graph.regions.append(
        TensorCondRegion(
            id=region_id,
            pred_id=pred_traced.node_id,
            env_ids=env_ids,
            true_graph=true_builder.graph,
            false_graph=false_builder.graph,
            true_outs=tuple(true_out_ids),
            false_outs=tuple(false_out_ids),
        )
    )
    out_arrays: list[TracedArray] = []
    for slot, (oshape, odtype) in enumerate(zip(out_shapes, reconciled_dtypes)):
        nid = outer.emit(
            TensorOp.COND_OUT,
            (),
            oshape,
            odtype,
            CondOutPayload(region_id=region_id, slot=slot),
        )
        out_arrays.append(outer.wrap(nid))
    return tree_unflatten(t_td, out_arrays)


__all__ = ["cond"]
