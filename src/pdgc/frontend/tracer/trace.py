from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import pdgc.frontend.graph_builder

from ...compiler.ir.tensor_ir import GraphInputSpec, TensorGraph, TracedProgram
from ...compiler.runtime.cache import freeze_static_value
from ...compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
)
from ...exceptions import PDGCShapeError, PDGCTypeError
from ...typing.dtypes import validate_dtype
from ...typing.pytree import tree_flatten, tree_unflatten
from ...typing.shapes import HybridShape, SymDim, normalize_axis_tuple
from .dim_inference import DimInference


@dataclass(frozen=True)
class _LeafMeta:
    name: str
    argpos: int
    concrete_shape: tuple[int, ...]
    dtype: np.dtype
    is_diff: bool
    explicit_axes: dict[int, SymDim] | None


def _normalize_int_indices(
    spec: int | Sequence[int], limit: int, label: str
) -> tuple[int, ...]:
    if isinstance(spec, (bool, np.bool_)):
        raise PDGCTypeError(f"{label} cannot be bool")
    if isinstance(spec, (int, np.integer)):
        raw = (int(spec),)
    else:
        raw = tuple(int(x) for x in spec)
        for x in spec:
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
                raise PDGCTypeError(f"Invalid {label} entry: {x!r}")
    out: list[int] = []
    for idx in raw:
        if idx < 0 or idx >= limit:
            raise IndexError(
                f"{label} index {idx} out of range for {limit} positional arguments"
            )
        if idx not in out:
            out.append(idx)
    return tuple(out)


def _normalize_name_set(spec: str | Sequence[str]) -> set[str]:
    if isinstance(spec, str):
        return {spec}
    out: set[str] = set()
    for item in spec:
        if not isinstance(item, str):
            raise PDGCTypeError(f"static_argnames entry must be str, got {item!r}")
        out.add(item)
    return out


def _parse_axis_map(spec: dict[Any, Any], ndim: int) -> dict[int, SymDim]:
    axis_map: dict[int, SymDim] = {}
    for raw_ax, raw_sym in spec.items():
        ax = normalize_axis_tuple(raw_ax, ndim)[0]
        if ax in axis_map:
            raise PDGCShapeError(f"Duplicate dynamic axis {ax}")
        if isinstance(raw_sym, SymDim):
            sym = raw_sym
        elif isinstance(raw_sym, str):
            sym = SymDim(raw_sym)
        else:
            raise PDGCTypeError(
                f"Dynamic axis label must be str or SymDim, got {raw_sym!r}"
            )
        axis_map[ax] = sym
    return axis_map


def _collect_leaf_meta(
    value: Any,
    spec: Any,
    argpos: int,
    prefix: str,
    is_diff: bool,
    out: list[_LeafMeta],
) -> None:
    if value is None:
        if spec is not None:
            raise PDGCShapeError(
                f"Cannot attach dynamic_axes to None argument {prefix!r}"
            )
        return
    if isinstance(value, tuple):
        if spec is not None:
            if not isinstance(spec, (tuple, list)) or len(spec) != len(value):
                raise PDGCShapeError(
                    f"dynamic_axes structure mismatch for tuple argument {prefix!r}"
                )
            sub_specs: Sequence[Any] = spec
        else:
            sub_specs = (None,) * len(value)
        for i, (item, sub_spec) in enumerate(zip(value, sub_specs)):
            _collect_leaf_meta(item, sub_spec, argpos, f"{prefix}_{i}", is_diff, out)
        return
    if isinstance(value, list):
        if spec is not None:
            if not isinstance(spec, (tuple, list)) or len(spec) != len(value):
                raise PDGCShapeError(
                    f"dynamic_axes structure mismatch for list argument {prefix!r}"
                )
            sub_specs = spec
        else:
            sub_specs = [None] * len(value)
        for i, (item, sub_spec) in enumerate(zip(value, sub_specs)):
            _collect_leaf_meta(item, sub_spec, argpos, f"{prefix}_{i}", is_diff, out)
        return
    if isinstance(value, dict):
        keys = sorted(value.keys())
        if spec is not None:
            if not isinstance(spec, dict):
                raise PDGCShapeError(
                    f"dynamic_axes structure mismatch for dict argument {prefix!r}"
                )
            unknown = set(spec.keys()) - set(value.keys())
            if unknown:
                raise PDGCShapeError(
                    f"Unknown keys in dynamic_axes for {prefix!r}: {sorted(unknown)}"
                )
        for k in keys:
            sub_spec = None if spec is None else spec.get(k)
            _collect_leaf_meta(
                value[k], sub_spec, argpos, f"{prefix}_{k}", is_diff, out
            )
        return
    if is_device_array(value):
        arr_dtype = value.dtype
        arr_ndim = value.ndim
        arr_shape = value.shape
    elif has_cuda_array_interface(value):
        dev_arr = DeviceArray.from_cuda_array_interface(value)
        arr_dtype = dev_arr.dtype
        arr_ndim = dev_arr.ndim
        arr_shape = dev_arr.shape
    else:
        arr = np.asarray(value)
        if arr.dtype == np.dtype(object):
            raise PDGCTypeError(f"Unsupported non-numeric input leaf {prefix!r}: {value!r}")
        arr_dtype = arr.dtype
        arr_ndim = arr.ndim
        arr_shape = arr.shape
    dt = validate_dtype(arr_dtype)
    if spec is None:
        explicit_axes: dict[int, SymDim] | None = None
    elif isinstance(spec, dict):
        explicit_axes = _parse_axis_map(spec, arr_ndim)
    else:
        raise PDGCTypeError(
            f"Leaf dynamic_axes spec for {prefix!r} must be dict or None, got {spec!r}"
        )
    out.append(
        _LeafMeta(
            name=prefix,
            argpos=argpos,
            concrete_shape=tuple(int(d) for d in arr_shape),
            dtype=dt,
            is_diff=is_diff,
            explicit_axes=explicit_axes,
        )
    )


def trace_function(
    fn: Callable[..., Any],
    example_args: tuple[Any, ...],
    *,
    argnums: int | Sequence[int] = (),
    dynamic_axes: dict[int | str, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    example_kwargs: dict[str, Any] | None = None,
) -> TracedProgram:
    if not isinstance(example_args, tuple):
        raise PDGCTypeError(
            f"example_args must be a tuple, got {type(example_args).__name__}"
        )
    kw_in: dict[str, Any] = {} if example_kwargs is None else dict(example_kwargs)
    sig = inspect.signature(fn)
    bound = sig.bind(*example_args, **kw_in)
    bound.apply_defaults()
    pos_param_names: list[str | None] = []
    has_var_kw = False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if len(pos_param_names) < len(example_args):
                pos_param_names.append(param.name)
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            while len(pos_param_names) < len(example_args):
                pos_param_names.append(None)
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
    static_pos = set(
        _normalize_int_indices(static_argnums, len(example_args), "static_argnums")
    )
    static_names = _normalize_name_set(static_argnames)
    if not has_var_kw:
        unknown_static = static_names - set(sig.parameters.keys())
        if unknown_static:
            raise PDGCTypeError(f"Unknown static_argnames: {sorted(unknown_static)}")
    for i, pname in enumerate(pos_param_names):
        if pname is not None and pname in static_names:
            static_pos.add(i)
    diff_pos = set(_normalize_int_indices(argnums, len(example_args), "argnums"))
    overlap = diff_pos & static_pos
    if overlap:
        raise PDGCTypeError(
            f"Arguments cannot be both differentiable (argnums) and static: {sorted(overlap)}"
        )
    static_values: dict[str, Any] = {}
    for i in sorted(static_pos):
        pname = pos_param_names[i]
        key = pname if pname is not None else f"arg_{i}"
        static_values[key] = example_args[i]
    for name in sorted(static_names):
        if name in bound.arguments and name not in static_values:
            static_values[name] = bound.arguments[name]
    traced_pos_indices = [i for i in range(len(example_args)) if i not in static_pos]
    traced_kw_keys = sorted(k for k in kw_in if k not in static_names)
    dyn_map: dict[int | str, Any] = {} if dynamic_axes is None else dict(dynamic_axes)
    valid_dyn_keys: set[int | str] = set(traced_pos_indices) | set(traced_kw_keys)
    for i in traced_pos_indices:
        pname = pos_param_names[i]
        if pname is not None:
            valid_dyn_keys.add(pname)
    bad_dyn_keys = [k for k in dyn_map if k not in valid_dyn_keys]
    if bad_dyn_keys:
        raise PDGCShapeError(f"Invalid dynamic_axes keys: {bad_dyn_keys}")
    leaf_metas: list[_LeafMeta] = []
    traced_pos_values: list[Any] = []
    for i in traced_pos_indices:
        pname = pos_param_names[i]
        has_int = i in dyn_map
        has_name = pname is not None and pname in dyn_map
        if has_int and has_name:
            raise PDGCShapeError(
                f"Duplicate dynamic_axes entry for arg {i} and name {pname!r}"
            )
        if has_int:
            spec = dyn_map[i]
        elif has_name and pname is not None:
            spec = dyn_map[pname]
        else:
            spec = None
        label = pname if pname is not None else f"arg_{i}"
        _collect_leaf_meta(example_args[i], spec, i, label, i in diff_pos, leaf_metas)
        traced_pos_values.append(example_args[i])
    traced_kw_values: dict[str, Any] = {}
    for k in traced_kw_keys:
        spec = dyn_map.get(k)
        _collect_leaf_meta(kw_in[k], spec, -1, k, False, leaf_metas)
        traced_kw_values[k] = kw_in[k]
    traced_input_tree: Any = (
        (tuple(traced_pos_values), traced_kw_values)
        if traced_kw_keys
        else tuple(traced_pos_values)
    )
    flat_examples, in_treedef = tree_flatten(traced_input_tree)
    if len(flat_examples) != len(leaf_metas):
        raise PDGCShapeError("Internal leaf count mismatch while flattening inputs")
    dims1 = DimInference()
    for meta in leaf_metas:
        if meta.explicit_axes is not None:
            for ax, sym in meta.explicit_axes.items():
                dims1.register(sym, meta.concrete_shape[ax], locked=True, explicit=True)
    pass1_shapes: list[HybridShape] = []
    for meta in leaf_metas:
        if meta.explicit_axes is not None:
            shape_dims: list[int | SymDim] = [
                meta.explicit_axes.get(ax, size)
                for ax, size in enumerate(meta.concrete_shape)
            ]
            pass1_shapes.append(HybridShape(tuple(shape_dims)))
        elif len(meta.concrete_shape) >= 1:
            prov = dims1.new_provisional(meta.concrete_shape[0])
            pass1_shapes.append(HybridShape((prov,) + meta.concrete_shape[1:]))
        else:
            pass1_shapes.append(HybridShape(()))
    gb_cls = pdgc.frontend.graph_builder.GraphBuilder
    builder1 = gb_cls(TensorGraph(), dims1)
    traced_in_1 = [
        builder1.input(meta.name, shape, meta.dtype, meta.argpos, is_diff=meta.is_diff)
        for meta, shape in zip(leaf_metas, pass1_shapes)
    ]
    unflat_1 = tree_unflatten(in_treedef, traced_in_1)
    pos_traced_1, kw_traced_1 = unflat_1 if traced_kw_keys else (unflat_1, {})
    call_pos_1 = list(example_args)
    for slot, idx in enumerate(traced_pos_indices):
        call_pos_1[idx] = pos_traced_1[slot]
    call_kw_1 = dict(kw_in)
    for k in traced_kw_keys:
        call_kw_1[k] = kw_traced_1[k]
    raw_out_1 = fn(*call_pos_1, **call_kw_1)
    out_leaves_1, _ = tree_flatten(raw_out_1)
    for leaf in out_leaves_1:
        builder1.lift(leaf)
    resolved_shapes = [dims1.resolve_shape(s) for s in pass1_shapes]
    surviving: list[SymDim] = []
    for shape in resolved_shapes:
        for d in shape.dims:
            if isinstance(d, SymDim) and d not in surviving:
                surviving.append(d)
    used_names: set[str] = set()
    rename: dict[SymDim, SymDim] = {}
    for sym in surviving:
        if dims1.is_explicit(sym):
            rename[sym] = sym
            used_names.add(sym.name)
    counter = 0
    for sym in surviving:
        if sym not in rename:
            while f"_v{counter}" in used_names:
                counter += 1
            new_name = f"_v{counter}"
            counter += 1
            used_names.add(new_name)
            rename[sym] = SymDim(new_name)
    sym_dims = tuple(rename[s] for s in surviving)
    norm_shapes = [
        HybridShape(
            tuple(rename[d] if isinstance(d, SymDim) else d for d in shape.dims)
        )
        for shape in resolved_shapes
    ]
    dims2 = DimInference()
    for old_sym in surviving:
        dims2.register(
            rename[old_sym],
            dims1.concrete_length(old_sym),
            locked=True,
            explicit=True,
        )
    builder2 = gb_cls(TensorGraph(), dims2)
    traced_in_2 = [
        builder2.input(meta.name, shape, meta.dtype, meta.argpos, is_diff=meta.is_diff)
        for meta, shape in zip(leaf_metas, norm_shapes)
    ]
    unflat_2 = tree_unflatten(in_treedef, traced_in_2)
    pos_traced_2, kw_traced_2 = unflat_2 if traced_kw_keys else (unflat_2, {})
    call_pos_2 = list(example_args)
    for slot, idx in enumerate(traced_pos_indices):
        call_pos_2[idx] = pos_traced_2[slot]
    call_kw_2 = dict(kw_in)
    for k in traced_kw_keys:
        call_kw_2[k] = kw_traced_2[k]
    raw_out_2 = fn(*call_pos_2, **call_kw_2)
    out_leaves_2, out_treedef = tree_flatten(raw_out_2)
    output_ids = tuple(builder2.lift(leaf).node_id for leaf in out_leaves_2)
    input_specs = tuple(
        GraphInputSpec(
            name=meta.name,
            node_id=traced.node_id,
            shape=shape,
            dtype=meta.dtype,
            argpos=meta.argpos,
            is_diff=meta.is_diff,
        )
        for meta, traced, shape in zip(leaf_metas, traced_in_2, norm_shapes)
    )
    shape_sig = tuple(
        (
            tuple(d.name if isinstance(d, SymDim) else d for d in spec.shape.dims),
            spec.dtype.str,
            spec.argpos,
            spec.is_diff,
        )
        for spec in input_specs
    )
    static_sig = tuple(
        sorted((k, freeze_static_value(v)) for k, v in static_values.items())
    )
    signature_key: tuple[Any, ...] = (in_treedef, shape_sig, static_sig)
    return TracedProgram(
        graph=builder2.graph,
        inputs=input_specs,
        output_ids=output_ids,
        in_treedef=in_treedef,
        out_treedef=out_treedef,
        sym_dims=sym_dims,
        static_values=static_values,
        signature_key=signature_key,
    )


__all__ = ["trace_function"]
