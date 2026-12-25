from __future__ import annotations

import functools
import types
from collections.abc import Callable
from typing import Any

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import (
    CustomADOutPayload,
    TensorCustomADRegion,
    TensorGraph,
    TensorOp,
)
from ...exceptions import (
    VectroCompileError,
    VectroShapeError,
    VectroTypeError,
)
from ...typing.pytree import tree_unflatten
from ._custom_ad_common import (
    build_arg_templates,
    collect_dynamic_specs,
    instantiate_bwd_arg,
    instantiate_tangent_template,
    instantiate_template,
    make_tangent_envs,
    scan_env_nodes,
    trace_outputs,
    validate_and_map_grads,
)


def _new_builder(outer: Any) -> Any:
    gb_cls = vectro.frontend.graph_builder.GraphBuilder
    return gb_cls(
        TensorGraph(),
        outer.dims,
        allow_level1_ops=outer.allow_level1_ops,
        default_float_dtype=outer.default_float_dtype,
    )


def _validate_matching_output(
    base_builder: Any,
    base_ids: tuple[int, ...],
    other_builder: Any,
    other_ids: tuple[int, ...],
    label: str,
) -> None:
    for slot, (bid, oid) in enumerate(zip(base_ids, other_ids)):
        bnode = base_builder.graph.nodes[bid]
        onode = other_builder.graph.nodes[oid]
        if bnode.dtype != onode.dtype:
            raise VectroTypeError(
                f"{label} output {slot} dtype mismatch: {onode.dtype} vs {bnode.dtype}"
            )
        bshape = base_builder.dims.resolve_shape(bnode.shape)
        oshape = other_builder.dims.resolve_shape(onode.shape)
        if bshape != oshape:
            raise VectroShapeError(
                f"{label} output {slot} shape mismatch: {oshape.dims} vs {bshape.dims}"
            )


class CustomVJPHandle:
    __name__: str
    __qualname__: str
    __doc__: str | None
    __wrapped__: Callable[..., Any]

    def __init__(self, fun: Callable[..., Any], nondiff_argnums: tuple[int, ...]) -> None:
        self.fun = fun
        self.nondiff_argnums = nondiff_argnums
        self._fwd: Callable[..., Any] | None = None
        self._bwd: Callable[..., Any] | None = None
        self._depth = 0
        functools.update_wrapper(self, fun, updated=())

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        return types.MethodType(self, obj)

    def defvjp(self, fwd: Callable[..., Any], bwd: Callable[..., Any]) -> Any:
        if not callable(fwd) or not callable(bwd):
            raise VectroTypeError("custom_vjp defvjp expects two callables")
        self._fwd = fwd
        self._bwd = bwd
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            raise VectroTypeError("custom_vjp does not support keyword arguments")
        if self._depth > 0:
            return self.fun(*args)
        templates, dyn_leaves, outer = build_arg_templates(args)
        if outer is None:
            return self.fun(*args)
        if self._fwd is None or self._bwd is None:
            raise VectroCompileError(
                f"custom_vjp {getattr(self.fun, '__name__', 'fun')!r} has no defvjp registered"
            )
        for idx in self.nondiff_argnums:
            if idx >= len(args):
                raise VectroTypeError(
                    f"nondiff_argnums index {idx} out of range for {len(args)} arguments"
                )

        p_builder = _new_builder(outer)
        p_args = tuple(instantiate_template(t, p_builder) for t in templates)
        p_out_ids, p_out_td = trace_outputs(p_builder, self.fun(*p_args))
        if not p_out_ids:
            return tree_unflatten(p_out_td, [])

        f_builder = _new_builder(outer)
        f_args = tuple(instantiate_template(t, f_builder) for t in templates)
        self._depth += 1
        try:
            f_raw = self._fwd(*f_args)
        finally:
            self._depth -= 1
        if not isinstance(f_raw, (tuple, list)) or len(f_raw) != 2:
            raise VectroShapeError("custom_vjp fwd must return a pair (output, residuals)")
        f_out_raw, f_res_raw = f_raw
        f_out_ids, f_out_td = trace_outputs(f_builder, f_out_raw)
        if f_out_td != p_out_td:
            raise VectroShapeError("custom_vjp fwd output PyTree structure mismatch")
        if len(f_out_ids) != len(p_out_ids):
            raise VectroShapeError("custom_vjp fwd output leaf count mismatch")
        _validate_matching_output(
            p_builder, p_out_ids, f_builder, f_out_ids, "custom_vjp fwd"
        )
        actual_res_ids, res_td = trace_outputs(f_builder, f_res_raw)
        f_env_nodes = scan_env_nodes(f_builder.graph)
        nr = len(actual_res_ids)
        bwd_nondiff_slot_map: dict[int, int] = {}
        nondiff_specs: list[Any] = []
        for arg_idx in self.nondiff_argnums:
            for spec in collect_dynamic_specs(templates[arg_idx]):
                bwd_nondiff_slot_map[spec.slot] = nr + len(nondiff_specs)
                nondiff_specs.append(spec)
        fwd_res_outs = tuple(actual_res_ids) + tuple(
            f_env_nodes[spec.slot] for spec in nondiff_specs
        )

        b_builder = _new_builder(outer)
        res_env_nodes = [
            b_builder.env_arg(
                slot,
                f_builder.graph.nodes[rid].shape,
                f_builder.graph.nodes[rid].dtype,
            )
            for slot, rid in enumerate(actual_res_ids)
        ]
        res_tree = tree_unflatten(res_td, res_env_nodes)
        nondiff_trees = [
            instantiate_bwd_arg(templates[arg_idx], b_builder, bwd_nondiff_slot_map)
            for arg_idx in self.nondiff_argnums
        ]
        nn = len(nondiff_specs)
        cot_env_nodes = [
            b_builder.env_arg(
                nr + nn + slot,
                p_builder.graph.nodes[pid].shape,
                p_builder.graph.nodes[pid].dtype,
            )
            for slot, pid in enumerate(p_out_ids)
        ]
        cot_tree = tree_unflatten(p_out_td, cot_env_nodes)
        self._depth += 1
        try:
            if self.nondiff_argnums:
                raw_grads = self._bwd(*nondiff_trees, res_tree, cot_tree)
            else:
                raw_grads = self._bwd(res_tree, cot_tree)
        finally:
            self._depth -= 1
        nondiff_set = set(self.nondiff_argnums)
        diff_indices = [i for i in range(len(args)) if i not in nondiff_set]
        if not isinstance(raw_grads, (tuple, list)) or len(raw_grads) != len(diff_indices):
            raise VectroShapeError(
                f"custom_vjp bwd must return {len(diff_indices)} gradients, "
                f"got {raw_grads!r}"
            )
        slot_out: dict[int, int | None] = {}
        for arg_idx, grad_tree in zip(diff_indices, raw_grads):
            validate_and_map_grads(
                templates[arg_idx],
                grad_tree,
                b_builder,
                slot_out,
                f"custom_vjp {getattr(self.fun, '__name__', 'fun')} bwd",
            )
        bwd_outs = tuple(slot_out.get(slot) for slot in range(len(dyn_leaves)))
        region_id = len(outer.graph.custom_ad_regions)
        outer.graph.custom_ad_regions.append(
            TensorCustomADRegion(
                id=region_id,
                kind="custom_vjp",
                name=getattr(self.fun, "__name__", "custom_vjp"),
                input_ids=tuple(leaf.node_id for leaf in dyn_leaves),
                primal_graph=p_builder.graph,
                primal_outs=p_out_ids,
                fwd_graph=f_builder.graph,
                fwd_primal_outs=f_out_ids,
                fwd_res_outs=fwd_res_outs,
                bwd_graph=b_builder.graph,
                bwd_outs=bwd_outs,
            )
        )
        out_arrays = []
        for slot, pid in enumerate(p_out_ids):
            pnode = p_builder.graph.nodes[pid]
            nid = outer.emit(
                TensorOp.CUSTOM_AD_OUT,
                (),
                pnode.shape,
                pnode.dtype,
                CustomADOutPayload(region_id, slot),
            )
            out_arrays.append(outer.wrap(nid))
        return tree_unflatten(p_out_td, out_arrays)


class CustomJVPHandle:
    __name__: str
    __qualname__: str
    __doc__: str | None
    __wrapped__: Callable[..., Any]

    def __init__(self, fun: Callable[..., Any], nondiff_argnums: tuple[int, ...]) -> None:
        self.fun = fun
        self.nondiff_argnums = nondiff_argnums
        self._jvp_fn: Callable[..., Any] | None = None
        self._depth = 0
        functools.update_wrapper(self, fun, updated=())

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        return types.MethodType(self, obj)

    def defjvp(self, fn: Callable[..., Any]) -> Any:
        if not callable(fn):
            raise VectroTypeError("custom_jvp defjvp expects a callable")
        self._jvp_fn = fn
        return fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            raise VectroTypeError("custom_jvp does not support keyword arguments")
        if self._depth > 0:
            return self.fun(*args)
        templates, dyn_leaves, outer = build_arg_templates(args)
        if outer is None:
            return self.fun(*args)
        if self._jvp_fn is None:
            raise VectroCompileError(
                f"custom_jvp {getattr(self.fun, '__name__', 'fun')!r} has no defjvp registered"
            )
        for idx in self.nondiff_argnums:
            if idx >= len(args):
                raise VectroTypeError(
                    f"nondiff_argnums index {idx} out of range for {len(args)} arguments"
                )
        p_builder = _new_builder(outer)
        p_args = tuple(instantiate_template(t, p_builder) for t in templates)
        p_out_ids, p_out_td = trace_outputs(p_builder, self.fun(*p_args))
        if not p_out_ids:
            return tree_unflatten(p_out_td, [])

        j_builder = _new_builder(outer)
        j_args = tuple(instantiate_template(t, j_builder) for t in templates)
        tan_envs = make_tangent_envs(j_builder, dyn_leaves)
        nondiff_set = set(self.nondiff_argnums)
        diff_indices = [i for i in range(len(args)) if i not in nondiff_set]
        nondiff_values = [j_args[i] for i in self.nondiff_argnums]
        primals_tuple = tuple(j_args[i] for i in diff_indices)
        tangents_tuple = tuple(
            instantiate_tangent_template(templates[i], tan_envs) for i in diff_indices
        )
        self._depth += 1
        try:
            if self.nondiff_argnums:
                raw = self._jvp_fn(*nondiff_values, primals_tuple, tangents_tuple)
            else:
                raw = self._jvp_fn(primals_tuple, tangents_tuple)
        finally:
            self._depth -= 1
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise VectroShapeError("custom_jvp rule must return (primal_out, tangent_out)")
        raw_p, raw_t = raw
        j_p_ids, j_p_td = trace_outputs(j_builder, raw_p)
        if j_p_td != p_out_td:
            raise VectroShapeError("custom_jvp primal output PyTree structure mismatch")
        if len(j_p_ids) != len(p_out_ids):
            raise VectroShapeError("custom_jvp primal output leaf count mismatch")
        _validate_matching_output(
            p_builder, p_out_ids, j_builder, j_p_ids, "custom_jvp primal"
        )
        j_t_ids, j_t_td = trace_outputs(j_builder, raw_t)
        if j_t_td != p_out_td:
            raise VectroShapeError("custom_jvp tangent output PyTree structure mismatch")
        if len(j_t_ids) != len(p_out_ids):
            raise VectroShapeError("custom_jvp tangent output leaf count mismatch")
        _validate_matching_output(
            p_builder, p_out_ids, j_builder, j_t_ids, "custom_jvp tangent"
        )
        region_id = len(outer.graph.custom_ad_regions)
        outer.graph.custom_ad_regions.append(
            TensorCustomADRegion(
                id=region_id,
                kind="custom_jvp",
                name=getattr(self.fun, "__name__", "custom_jvp"),
                input_ids=tuple(leaf.node_id for leaf in dyn_leaves),
                primal_graph=p_builder.graph,
                primal_outs=p_out_ids,
                jvp_graph=j_builder.graph,
                jvp_primal_outs=j_p_ids,
                jvp_tan_outs=j_t_ids,
            )
        )
        out_arrays = []
        for slot, pid in enumerate(p_out_ids):
            pnode = p_builder.graph.nodes[pid]
            nid = outer.emit(
                TensorOp.CUSTOM_AD_OUT,
                (),
                pnode.shape,
                pnode.dtype,
                CustomADOutPayload(region_id, slot),
            )
            out_arrays.append(outer.wrap(nid))
        return tree_unflatten(p_out_td, out_arrays)


__all__ = ["CustomVJPHandle", "CustomJVPHandle"]
