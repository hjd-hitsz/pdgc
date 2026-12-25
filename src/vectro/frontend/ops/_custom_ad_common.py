from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import EnvArgPayload, TensorOp
from ...exceptions import VectroScopeError, VectroShapeError, VectroTypeError
from ...typing.dtypes import is_float_dtype
from ...typing.pytree import tree_flatten
from ...typing.shapes import HybridShape


@dataclass(frozen=True)
class LeafSpec:
    dynamic: bool
    slot: int
    raw: Any
    shape: HybridShape | None = None
    dtype: np.dtype | None = None
    weak: bool = False


def _traced_cls() -> Any:
    return vectro.frontend.graph_builder.TracedArray


def build_arg_templates(args: tuple[Any, ...]) -> tuple[tuple[Any, ...], tuple[Any, ...], Any]:
    traced_cls = _traced_cls()
    raw_traced: list[Any] = []
    flat_args, _ = tree_flatten(args)
    outer = None
    for leaf in flat_args:
        if isinstance(leaf, traced_cls):
            outer = leaf.builder if outer is None else outer.resolve_builder(leaf)
            raw_traced.append(leaf)
    if outer is None:
        return (), (), None
    dyn_leaves: list[Any] = []

    def walk(value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(walk(item) for item in value)
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, dict):
            return {key: walk(value[key]) for key in sorted(value.keys())}
        if isinstance(value, traced_cls):
            captured = outer.capture(value)
            slot = len(dyn_leaves)
            dyn_leaves.append(captured)
            return LeafSpec(
                dynamic=True,
                slot=slot,
                raw=captured,
                shape=captured.hybrid_shape,
                dtype=captured.dtype,
                weak=captured.weak,
            )
        return LeafSpec(dynamic=False, slot=-1, raw=value)

    templates = tuple(walk(arg) for arg in args)
    return templates, tuple(dyn_leaves), outer


def instantiate_template(template: Any, builder: Any) -> Any:
    if isinstance(template, LeafSpec):
        if template.dynamic:
            assert template.shape is not None and template.dtype is not None
            return builder.env_arg(
                template.slot, template.shape, template.dtype, weak=template.weak
            )
        return template.raw
    if isinstance(template, tuple):
        return tuple(instantiate_template(item, builder) for item in template)
    if isinstance(template, list):
        return [instantiate_template(item, builder) for item in template]
    return {key: instantiate_template(template[key], builder) for key in template}


def _zero_raw(raw: Any) -> Any:
    if isinstance(raw, np.ndarray):
        return np.zeros_like(raw)
    if isinstance(raw, (bool, np.bool_)):
        return False
    if isinstance(raw, (int, np.integer)):
        return 0
    if isinstance(raw, (float, np.floating)):
        return 0.0
    return raw


def instantiate_tangent_template(template: Any, env_by_slot: dict[int, Any]) -> Any:
    if isinstance(template, LeafSpec):
        if template.dynamic:
            return env_by_slot[template.slot]
        return _zero_raw(template.raw)
    if isinstance(template, tuple):
        return tuple(instantiate_tangent_template(item, env_by_slot) for item in template)
    if isinstance(template, list):
        return [instantiate_tangent_template(item, env_by_slot) for item in template]
    return {key: instantiate_tangent_template(template[key], env_by_slot) for key in template}


def make_tangent_envs(builder: Any, dyn_leaves: tuple[Any, ...]) -> dict[int, Any]:
    n = len(dyn_leaves)
    envs: dict[int, Any] = {}
    for slot, leaf in enumerate(dyn_leaves):
        envs[slot] = builder.env_arg(
            n + slot, leaf.hybrid_shape, leaf.dtype, weak=leaf.weak
        )
    return envs


def collect_dynamic_specs(template: Any) -> list[LeafSpec]:
    if isinstance(template, LeafSpec):
        return [template] if template.dynamic else []
    children = template.values() if isinstance(template, dict) else template
    out: list[LeafSpec] = []
    for child in children:
        out.extend(collect_dynamic_specs(child))
    return out


def instantiate_bwd_arg(
    template: Any,
    builder: Any,
    slot_map: dict[int, int],
) -> Any:
    if isinstance(template, LeafSpec):
        if template.dynamic:
            assert template.shape is not None and template.dtype is not None
            return builder.env_arg(
                slot_map[template.slot], template.shape, template.dtype, weak=template.weak
            )
        return template.raw
    if isinstance(template, tuple):
        return tuple(instantiate_bwd_arg(item, builder, slot_map) for item in template)
    if isinstance(template, list):
        return [instantiate_bwd_arg(item, builder, slot_map) for item in template]
    return {
        key: instantiate_bwd_arg(template[key], builder, slot_map) for key in template
    }


def trace_outputs(builder: Any, raw: Any) -> tuple[tuple[int, ...], Any]:
    leaves, treedef = tree_flatten(raw)
    ids: list[int] = []
    for leaf in leaves:
        arr = builder.lift(leaf)
        ids.append(arr.node_id)
    return tuple(ids), treedef


def scan_env_nodes(graph: Any) -> dict[int, int]:
    out: dict[int, int] = {}
    for node in graph.nodes:
        if node.op == TensorOp.ENV_ARG:
            payload = node.payload
            assert isinstance(payload, EnvArgPayload)
            out[payload.slot] = node.id
    return out


def validate_and_map_grads(
    template: Any,
    grad_tree: Any,
    builder: Any,
    slot_out: dict[int, int | None],
    label: str,
) -> None:
    if isinstance(template, LeafSpec):
        if not template.dynamic:
            return
        assert template.shape is not None and template.dtype is not None
        is_float = is_float_dtype(template.dtype)
        if grad_tree is None:
            if is_float:
                raise VectroShapeError(
                    f"{label} returned None for float input leaf with dtype {template.dtype}"
                )
            slot_out[template.slot] = None
            return
        if not is_float:
            raise VectroTypeError(
                f"{label} must return None for non-float input leaf dtype {template.dtype}"
            )
        traced_cls = _traced_cls()
        if isinstance(grad_tree, traced_cls):
            if grad_tree.builder is not builder:
                raise VectroScopeError(f"{label} returned a TracedArray from another builder")
            arr = grad_tree
        else:
            arr = builder.lift(grad_tree, hint_dtype=template.dtype)
        if arr.dtype != template.dtype:
            raise VectroTypeError(
                f"{label} grad dtype mismatch: {arr.dtype} vs {template.dtype}"
            )
        got_shape = builder.dims.resolve_shape(arr.hybrid_shape)
        want_shape = builder.dims.resolve_shape(template.shape)
        if got_shape != want_shape:
            raise VectroShapeError(
                f"{label} grad shape mismatch: {got_shape.dims} vs {want_shape.dims}"
            )
        slot_out[template.slot] = arr.node_id
        return
    if isinstance(template, tuple):
        if not isinstance(grad_tree, tuple) or len(grad_tree) != len(template):
            raise VectroShapeError(f"{label} grad PyTree tuple structure mismatch")
        for sub_t, sub_g in zip(template, grad_tree):
            validate_and_map_grads(sub_t, sub_g, builder, slot_out, label)
        return
    if isinstance(template, list):
        if not isinstance(grad_tree, list) or len(grad_tree) != len(template):
            raise VectroShapeError(f"{label} grad PyTree list structure mismatch")
        for sub_t, sub_g in zip(template, grad_tree):
            validate_and_map_grads(sub_t, sub_g, builder, slot_out, label)
        return
    if isinstance(template, dict):
        if not isinstance(grad_tree, dict) or set(grad_tree.keys()) != set(template.keys()):
            raise VectroShapeError(f"{label} grad PyTree dict structure mismatch")
        for key in sorted(template.keys()):
            validate_and_map_grads(template[key], grad_tree[key], builder, slot_out, label)
        return
    raise VectroTypeError(f"Unsupported PyTree template node in {label}")


__all__ = [
    "LeafSpec",
    "build_arg_templates",
    "instantiate_template",
    "instantiate_tangent_template",
    "make_tangent_envs",
    "collect_dynamic_specs",
    "instantiate_bwd_arg",
    "trace_outputs",
    "scan_env_nodes",
    "validate_and_map_grads",
]
