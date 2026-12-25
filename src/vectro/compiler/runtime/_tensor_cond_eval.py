from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ...exceptions import VectroCompileError, VectroShapeError, VectroTypeError
from ...typing.dtypes import is_bool_dtype
from ...typing.shapes import HybridShape, SymDim, broadcast_hybrid_shapes
from ..ir.tensor_ir import TensorCondRegion, TensorGraph, TensorNode


def _align_axes_to_pred(
    dims: tuple[int | SymDim, ...],
    pred_dims: tuple[int | SymDim, ...],
    pred_syms: set[SymDim],
) -> dict[int, int]:
    if not any(isinstance(d, SymDim) and d in pred_syms for d in dims):
        return {}
    k = len(pred_dims)
    if len(dims) >= k and all(
        dims[j] == pred_dims[j] or dims[j] == 1 or pred_dims[j] == 1 for j in range(k)
    ):
        mapping = {j: j for j in range(k) if isinstance(dims[j], SymDim) and dims[j] in pred_syms}
        if mapping:
            return mapping
    last_pred_sym = max(
        (i for i, d in enumerate(dims) if isinstance(d, SymDim) and d in pred_syms), default=-1
    )
    prefix_len = last_pred_sym + 1
    if prefix_len <= k:
        offset = k - prefix_len
        if all(
            dims[j] == pred_dims[offset + j] or dims[j] == 1 or pred_dims[offset + j] == 1
            for j in range(prefix_len)
        ):
            return {
                j: offset + j
                for j in range(prefix_len)
                if isinstance(dims[j], SymDim) and dims[j] in pred_syms
            }
    else:
        offset = prefix_len - k
        if all(
            dims[offset + j] == pred_dims[j] or dims[offset + j] == 1 or pred_dims[j] == 1
            for j in range(k)
        ):
            return {
                offset + j: j
                for j in range(k)
                if isinstance(dims[offset + j], SymDim) and dims[offset + j] in pred_syms
            }
    raise VectroShapeError(
        f"Cannot align operand dims {dims} with cond predicate dims {pred_dims}"
    )


def eval_cond_region(
    region: TensorCondRegion,
    pred_node: TensorNode,
    pred: np.ndarray,
    env_nodes: list[TensorNode],
    env_vals: list[np.ndarray],
    cond_out_specs: dict[int, tuple[HybridShape, np.dtype]],
    dim_values: dict[SymDim, int],
    eval_graph_fn: Callable[
        [TensorGraph, dict[SymDim, int], Any, list[np.ndarray] | None], dict[int, np.ndarray]
    ],
) -> tuple[np.ndarray, ...]:
    if not is_bool_dtype(pred.dtype):
        raise VectroTypeError(f"TensorCondRegion pred must be bool, got {pred.dtype}")
    if len(region.true_outs) != len(region.false_outs):
        raise VectroCompileError("TensorCondRegion true_outs and false_outs length mismatch")

    true_nodes = {n.id: n for n in region.true_graph.nodes}
    false_nodes = {n.id: n for n in region.false_graph.nodes}
    out_specs: list[tuple[HybridShape, np.dtype]] = []
    for slot, (tid, fid) in enumerate(zip(region.true_outs, region.false_outs)):
        tnode, fnode = true_nodes[tid], false_nodes[fid]
        if tnode.dtype != fnode.dtype:
            raise VectroTypeError(
                f"TensorCondRegion output {slot} branch dtype mismatch: "
                f"{tnode.dtype} vs {fnode.dtype}"
            )
        if slot in cond_out_specs:
            out_shape, out_dtype = cond_out_specs[slot]
            if out_dtype != tnode.dtype:
                raise VectroTypeError(
                    f"TensorCondRegion output {slot} dtype mismatch: {out_dtype} vs {tnode.dtype}"
                )
        else:
            out_shape = broadcast_hybrid_shapes(tnode.shape, fnode.shape)
            out_dtype = tnode.dtype
        out_specs.append((out_shape, out_dtype))

    if pred.size == 0:
        return tuple(np.empty(shape.concrete(dim_values), dtype=dt) for shape, dt in out_specs)

    if pred.ndim == 0:
        branch_graph = region.true_graph if bool(pred.item()) else region.false_graph
        branch_outs = region.true_outs if bool(pred.item()) else region.false_outs
        sub = eval_graph_fn(branch_graph, dim_values, None, env_vals)
        return tuple(
            np.broadcast_to(sub[oid], shape.concrete(dim_values)).copy()
            for oid, (shape, _) in zip(branch_outs, out_specs)
        )

    if bool(np.all(pred)):
        sub = eval_graph_fn(region.true_graph, dim_values, None, env_vals)
        return tuple(
            np.broadcast_to(sub[oid], shape.concrete(dim_values)).copy()
            for oid, (shape, _) in zip(region.true_outs, out_specs)
        )
    if not bool(np.any(pred)):
        sub = eval_graph_fn(region.false_graph, dim_values, None, env_vals)
        return tuple(
            np.broadcast_to(sub[oid], shape.concrete(dim_values)).copy()
            for oid, (shape, _) in zip(region.false_outs, out_specs)
        )

    pred_dims = pred_node.shape.dims
    pred_syms = set(pred_node.shape.sym_dims)

    if not pred_syms:
        sub_t = eval_graph_fn(region.true_graph, dim_values, None, env_vals)
        sub_f = eval_graph_fn(region.false_graph, dim_values, None, env_vals)
        static_outs: list[np.ndarray] = []
        for tid, fid, (shape, _) in zip(region.true_outs, region.false_outs, out_specs):
            c_shape = shape.concrete(dim_values)
            t_arr = np.broadcast_to(sub_t[tid], c_shape)
            f_arr = np.broadcast_to(sub_f[fid], c_shape)
            pred_bc = pred.reshape(*pred.shape, *((1,) * (len(c_shape) - pred.ndim)))
            static_outs.append(np.where(pred_bc, t_arr, f_arr))
        return tuple(static_outs)

    if (
        len(pred_dims) == 1
        and isinstance(pred_dims[0], SymDim)
        and all(n.shape.batch_dims in ((), pred_dims) for n in env_nodes)
        and all(shape.batch_dims == pred_dims for shape, _ in out_specs)
    ):
        sym = pred_dims[0]
        outputs = [np.empty(shape.concrete(dim_values), dtype=dt) for shape, dt in out_specs]
        for branch_mask, branch_graph, branch_outs in (
            (pred, region.true_graph, region.true_outs),
            (~pred, region.false_graph, region.false_outs),
        ):
            idx = np.flatnonzero(branch_mask)
            if idx.size == 0:
                continue
            local_dims = dict(dim_values)
            local_dims[sym] = int(idx.size)
            local_env = [
                val[idx] if en.shape.batch_dims == pred_dims else val
                for en, val in zip(env_nodes, env_vals)
            ]
            sub = eval_graph_fn(branch_graph, local_dims, None, local_env)
            for out_arr, oid, (shape, _) in zip(outputs, branch_outs, out_specs):
                out_arr[idx] = np.broadcast_to(sub[oid], shape.concrete(local_dims))
        return tuple(outputs)

    env_maps = [_align_axes_to_pred(en.shape.dims, pred_dims, pred_syms) for en in env_nodes]
    out_maps = [_align_axes_to_pred(shape.dims, pred_dims, pred_syms) for shape, _ in out_specs]
    local_dims = dict(dim_values)
    for sym in pred_syms:
        local_dims[sym] = 1
    outputs = [np.empty(shape.concrete(dim_values), dtype=dt) for shape, dt in out_specs]

    for branch_mask, branch_graph, branch_outs in (
        (pred, region.true_graph, region.true_outs),
        (~pred, region.false_graph, region.false_outs),
    ):
        for coord_row in np.argwhere(branch_mask):
            coord = tuple(int(c) for c in coord_row)
            local_env = []
            for val, amap in zip(env_vals, env_maps):
                if not amap:
                    local_env.append(val)
                else:
                    sl = tuple(
                        slice(coord[amap[ax]], coord[amap[ax]] + 1)
                        if ax in amap
                        else slice(None)
                        for ax in range(val.ndim)
                    )
                    local_env.append(val[sl])
            sub = eval_graph_fn(branch_graph, local_dims, None, local_env)
            for out_arr, oid, omap in zip(outputs, branch_outs, out_maps):
                dst_sl = tuple(
                    slice(coord[omap[ax]], coord[omap[ax]] + 1)
                    if ax in omap
                    else slice(None)
                    for ax in range(out_arr.ndim)
                )
                out_arr[dst_sl] = np.broadcast_to(sub[oid], out_arr[dst_sl].shape)

    return tuple(outputs)


__all__ = ["eval_cond_region"]
