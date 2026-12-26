from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...typing.pytree import PyTreeDef, tree_unflatten
from ...typing.shapes import HybridShape, SymDim
from ..ir import tensor_ir as tir


@dataclass(frozen=True)
class RetractSpec:
    retract_fn: Callable[[Any, Any], Any]
    trace_fn: Callable[..., Any]
    sample_state_leaves: tuple[np.ndarray, ...]
    leaf_tangent_dims: tuple[int, ...]
    treedef: PyTreeDef


def _leaf_retract_callable(spec: RetractSpec, leaf_index: int) -> Callable[[Any, Any], Any]:
    n_leaves = len(spec.sample_state_leaves)
    if n_leaves == 1:
        return spec.retract_fn
    other_s = [
        np.zeros((1, *arr.shape[1:]), dtype=arr.dtype) for arr in spec.sample_state_leaves
    ]
    other_d = [
        np.zeros((1, int(td)), dtype=spec.sample_state_leaves[k].dtype)
        for k, td in enumerate(spec.leaf_tangent_dims)
    ]

    def _call(u: Any, d: Any) -> Any:
        s_list: list[Any] = list(other_s)
        d_list: list[Any] = list(other_d)
        s_list[leaf_index] = u
        d_list[leaf_index] = d
        res_tree = spec.retract_fn(
            tree_unflatten(spec.treedef, s_list), tree_unflatten(spec.treedef, d_list)
        )
        if isinstance(res_tree, (tuple, list)):
            return res_tree[leaf_index]
        if isinstance(res_tree, dict):
            return res_tree[sorted(res_tree.keys())[leaf_index]]
        return res_tree

    return _call


def trace_and_splice_retract(
    lg: tir.TensorGraph,
    target_node_id: int,
    state_in_id: int,
    delta_in_id: int,
    old_shape: HybridShape,
    dtype: np.dtype,
    spec: RetractSpec,
    leaf_index: int,
    num_blocks: int,
) -> int:
    s_in = spec.sample_state_leaves[leaf_index].shape[1:]
    d_tan = int(spec.leaf_tangent_dims[leaf_index])
    leaf_fn = _leaf_retract_callable(spec, leaf_index)

    if old_shape.batch_ndim == 0:
        u_sample = np.zeros(old_shape.inner_shape, dtype=dtype)
        d_shape = (*old_shape.inner_shape[: len(old_shape.inner_shape) - len(s_in)], d_tan)
        d_sample = np.zeros(d_shape, dtype=dtype)
        if num_blocks == 1:
            prog = spec.trace_fn(
                lambda u, d: leaf_fn(u[None, ...], d[None, ...])[0],
                (u_sample, d_sample),
                argnums=(0, 1),
            )
        else:
            prog = spec.trace_fn(
                lambda u, d: leaf_fn(
                    u.reshape((num_blocks, *s_in)), d.reshape((num_blocks, d_tan))
                ).reshape(old_shape.inner_shape),
                (u_sample, d_sample),
                argnums=(0, 1),
            )
    else:
        b_sym = old_shape.batch_dims[0]
        assert isinstance(b_sym, SymDim)
        u_sample = np.zeros((2, *old_shape.inner_shape), dtype=dtype)
        pre = old_shape.inner_shape[: len(old_shape.inner_shape) - len(s_in)]
        d_sample = np.zeros((2, *pre, d_tan), dtype=dtype)
        dyn = {0: {0: b_sym}, 1: {0: b_sym}}
        if num_blocks == 1:
            prog = spec.trace_fn(leaf_fn, (u_sample, d_sample), argnums=(0, 1), dynamic_axes=dyn)
        else:
            def _win_ret(u: Any, d: Any) -> Any:
                u_flat = u.reshape((-1, num_blocks, *s_in))
                d_flat = d.reshape((-1, num_blocks, d_tan))
                parts = [leaf_fn(u_flat[:, k], d_flat[:, k]) for k in range(num_blocks)]
                return np.stack(parts, axis=1).reshape((-1, *old_shape.inner_shape))

            prog = spec.trace_fn(_win_ret, (u_sample, d_sample), argnums=(0, 1), dynamic_axes=dyn)

    src = prog.graph
    remap: dict[int, int] = {
        prog.inputs[0].node_id: state_in_id,
        prog.inputs[1].node_id: delta_in_id,
    }
    old_len = len(lg.nodes)
    reg_off = len(lg.regions)
    for node in src.nodes:
        if node.id in remap:
            continue
        new_id = len(lg.nodes)
        new_args = tuple(remap[a] for a in node.args)
        payload = node.payload
        if node.op == tir.TensorOp.COND_OUT:
            assert isinstance(payload, tir.CondOutPayload)
            payload = tir.CondOutPayload(payload.region_id + reg_off, payload.slot)
        lg.nodes.append(tir.TensorNode(new_id, node.op, new_args, node.shape, node.dtype, payload))
        remap[node.id] = new_id
    for reg in src.regions:
        lg.regions.append(
            tir.TensorCondRegion(
                reg.id + reg_off,
                remap[reg.pred_id],
                tuple(remap[e] for e in reg.env_ids),
                reg.true_graph,
                reg.false_graph,
                reg.true_outs,
                reg.false_outs,
            )
        )
    out_id = remap[prog.output_ids[0]]
    for idx in range(old_len):
        node = lg.nodes[idx]
        if target_node_id in node.args:
            lg.nodes[idx] = tir.TensorNode(
                node.id,
                node.op,
                tuple(out_id if a == target_node_id else a for a in node.args),
                node.shape,
                node.dtype,
                node.payload,
            )
    for idx in range(reg_off):
        reg = lg.regions[idx]
        if reg.pred_id == target_node_id or target_node_id in reg.env_ids:
            lg.regions[idx] = tir.TensorCondRegion(
                reg.id,
                out_id if reg.pred_id == target_node_id else reg.pred_id,
                tuple(out_id if e == target_node_id else e for e in reg.env_ids),
                reg.true_graph,
                reg.false_graph,
                reg.true_outs,
                reg.false_outs,
            )
    return out_id


def substitute_inputs_with_zero(graph: tir.TensorGraph, input_ids: tuple[int, ...]) -> None:
    id_set = set(input_ids)
    for idx, node in enumerate(graph.nodes):
        if node.id in id_set:
            graph.nodes[idx] = tir.TensorNode(
                node.id,
                tir.TensorOp.CONST,
                (),
                node.shape,
                node.dtype,
                tir.ConstPayload(fill=0.0),
            )


def topo_sort_tensor_graph(
    graph: tir.TensorGraph, root_id: int
) -> tuple[tir.TensorGraph, int, dict[int, int]]:
    reg_by_id = {r.id: r for r in graph.regions}
    visited: set[int] = set()
    order: list[int] = []
    used_regs: list[int] = []
    seen_regs: set[int] = set()

    def _visit(nid: int) -> None:
        if nid in visited:
            return
        visited.add(nid)
        node = graph.nodes[nid]
        if node.op == tir.TensorOp.COND_OUT:
            assert isinstance(node.payload, tir.CondOutPayload)
            rid = node.payload.region_id
            reg = reg_by_id[rid]
            _visit(reg.pred_id)
            for eid in reg.env_ids:
                _visit(eid)
            if rid not in seen_regs:
                seen_regs.add(rid)
                used_regs.append(rid)
        else:
            for aid in node.args:
                _visit(aid)
        order.append(nid)

    for node in graph.nodes:
        if node.op == tir.TensorOp.INPUT:
            _visit(node.id)
    _visit(root_id)

    old_to_new = {old: new for new, old in enumerate(order)}
    reg_map = {old_r: new_r for new_r, old_r in enumerate(used_regs)}
    new_nodes: list[tir.TensorNode] = []
    for new_id, old_id in enumerate(order):
        node = graph.nodes[old_id]
        payload = node.payload
        if node.op == tir.TensorOp.COND_OUT:
            assert isinstance(payload, tir.CondOutPayload)
            payload = tir.CondOutPayload(reg_map[payload.region_id], payload.slot)
        new_nodes.append(
            tir.TensorNode(
                new_id,
                node.op,
                tuple(old_to_new[a] for a in node.args),
                node.shape,
                node.dtype,
                payload,
            )
        )
    new_regs = [
        tir.TensorCondRegion(
            reg_map[rid],
            old_to_new[reg_by_id[rid].pred_id],
            tuple(old_to_new[e] for e in reg_by_id[rid].env_ids),
            reg_by_id[rid].true_graph,
            reg_by_id[rid].false_graph,
            reg_by_id[rid].true_outs,
            reg_by_id[rid].false_outs,
        )
        for rid in used_regs
    ]
    return (
        tir.TensorGraph(
            nodes=new_nodes,
            regions=new_regs,
            custom_ad_regions=list(graph.custom_ad_regions),
            scan_regions=list(graph.scan_regions),
        ),
        old_to_new[root_id],
        old_to_new,
    )


__all__ = [
    "RetractSpec",
    "trace_and_splice_retract",
    "substitute_inputs_with_zero",
    "topo_sort_tensor_graph",
]
