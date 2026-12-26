from __future__ import annotations

import functools
import types
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

import pdgc.frontend.graph_builder

from ...compiler.autodiff._custom_ad import splice_subgraph
from ...compiler.autodiff._graph_ops import GraphEmitter
from ...compiler.ir.tensor_ir import EnvArgPayload, TensorGraph, TensorOp
from ...compiler.passes.vmap_lift import lift_graph_vmap
from ...compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
)
from ...exceptions import PDGCShapeError, PDGCTypeError
from ...typing.pytree import PyTreeDef, tree_flatten, tree_unflatten
from ...typing.shapes import HybridShape, SymDim, normalize_axis_tuple
from .._api_compiled import CompiledFunction
from .views import view_moveaxis


def _resolve_axes_for_tree(spec: Any, tree: Any, label: str) -> list[int | None]:
    if spec is None:
        leaves, _ = tree_flatten(tree)
        return [None] * len(leaves)
    if isinstance(spec, (bool, np.bool_)):
        raise PDGCTypeError(f"{label} cannot contain bool")
    if isinstance(spec, (int, np.integer)):
        leaves, _ = tree_flatten(tree)
        return [int(spec)] * len(leaves)
    if isinstance(tree, tuple):
        if not isinstance(spec, (tuple, list)) or len(spec) != len(tree):
            raise PDGCShapeError(f"{label} tuple structure mismatch")
        out: list[int | None] = []
        for s_item, t_item in zip(spec, tree):
            out.extend(_resolve_axes_for_tree(s_item, t_item, label))
        return out
    if isinstance(tree, list):
        if not isinstance(spec, (tuple, list)) or len(spec) != len(tree):
            raise PDGCShapeError(f"{label} list structure mismatch")
        out = []
        for s_item, t_item in zip(spec, tree):
            out.extend(_resolve_axes_for_tree(s_item, t_item, label))
        return out
    if isinstance(tree, dict):
        if not isinstance(spec, dict) or set(spec.keys()) != set(tree.keys()):
            raise PDGCShapeError(f"{label} dict structure mismatch")
        out = []
        for k in sorted(tree.keys()):
            out.extend(_resolve_axes_for_tree(spec[k], tree[k], label))
        return out
    raise PDGCTypeError(f"Invalid {label} specification: {spec!r}")


def _resolve_in_axes(in_axes: Any, args: tuple[Any, ...]) -> list[list[int | None]]:
    if in_axes is None or isinstance(in_axes, (int, np.integer)):
        if isinstance(in_axes, (bool, np.bool_)):
            raise PDGCTypeError("in_axes cannot be bool")
        per_arg = [in_axes] * len(args)
    elif isinstance(in_axes, (tuple, list)):
        if len(in_axes) != len(args):
            raise PDGCShapeError(
                f"vmap in_axes length {len(in_axes)} != number of arguments {len(args)}"
            )
        per_arg = list(in_axes)
    else:
        raise PDGCTypeError(f"Unsupported in_axes type: {type(in_axes).__name__}")
    return [
        _resolve_axes_for_tree(spec, arg, "in_axes") for spec, arg in zip(per_arg, args)
    ]


def _normalize_axis(axis: int, ndim: int, label: str) -> int:
    if ndim == 0:
        raise PDGCShapeError(f"Cannot map over axis {axis} of 0-d scalar in {label}")
    return normalize_axis_tuple(axis, ndim)[0]


def _check_all_traced_owner(args: tuple[Any, ...]) -> Any:
    traced_cls = pdgc.frontend.graph_builder.TracedArray
    leaves, _ = tree_flatten(args)
    owner = None
    for leaf in leaves:
        if isinstance(leaf, traced_cls):
            owner = leaf.builder if owner is None else owner.resolve_builder(leaf)
    return owner


class VMapFunction:
    __name__: str
    __qualname__: str
    __doc__: str | None
    __wrapped__: Callable[..., Any]

    def __init__(
        self,
        fun: Callable[..., Any],
        in_axes: Any = 0,
        out_axes: Any = 0,
        *,
        backend: str = "llvm",
    ) -> None:
        if not callable(fun):
            raise PDGCTypeError(f"vmap expects a callable, got {type(fun).__name__}")
        if backend not in ("llvm", "interpreter", "cuda"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        self.fun = fun
        self.in_axes = in_axes
        self.out_axes = out_axes
        self.backend = backend
        self._compiled: dict[Any, CompiledFunction] = {}
        functools.update_wrapper(self, fun, updated=())

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        return types.MethodType(self, obj)

    @property
    def compile_count(self) -> int:
        return sum(cfn.compile_count for cfn in self._compiled.values())

    def _trace_vmap(self, args: tuple[Any, ...], outer: Any) -> Any:
        arg_axes = _resolve_in_axes(self.in_axes, args)
        arg_leaves_list: list[list[Any]] = []
        arg_tds: list[PyTreeDef] = []
        for arg in args:
            leaves, td = tree_flatten(arg)
            arg_leaves_list.append(leaves)
            arg_tds.append(td)

        batch_dim: int | SymDim | None = None
        outer_env_ids: list[int] = []
        mapped_slots: set[int] = set()
        step_arg_trees: list[Any] = []
        gb_cls = pdgc.frontend.graph_builder.GraphBuilder
        captured_cache: dict[int, Any] = {}

        def _capture_outer(outer_arr: Any) -> Any:
            cached = captured_cache.get(outer_arr.node_id)
            if cached is not None:
                return cached
            slot = len(outer_env_ids)
            outer_env_ids.append(outer_arr.node_id)
            res_sh = outer.dims.resolve_shape(outer_arr.hybrid_shape)
            local = sub_builder.env_arg(
                slot, res_sh, outer_arr.dtype, weak=outer_arr.weak
            )
            captured_cache[outer_arr.node_id] = local
            return local

        sub_builder = gb_cls(
            TensorGraph(),
            outer.dims,
            allow_level1_ops=outer.allow_level1_ops,
            default_float_dtype=outer.default_float_dtype,
            parent_builder=outer,
            capture_fn=_capture_outer,
        )

        for leaves, axes, td in zip(arg_leaves_list, arg_axes, arg_tds):
            step_leaves: list[Any] = []
            for leaf, raw_ax in zip(leaves, axes):
                lifted = outer.lift(leaf)
                resolved = outer.dims.resolve_shape(lifted.hybrid_shape)
                slot = len(outer_env_ids)
                if raw_ax is not None:
                    ax = _normalize_axis(raw_ax, resolved.ndim, "in_axes")
                    if ax != 0:
                        lifted = view_moveaxis(outer, lifted, ax, 0)
                        resolved = outer.dims.resolve_shape(lifted.hybrid_shape)
                    d0 = resolved.dims[0]
                    if batch_dim is None:
                        batch_dim = d0
                    else:
                        batch_dim = outer.dims.unify(batch_dim, d0)
                    mapped_slots.add(slot)
                    outer_env_ids.append(lifted.node_id)
                    step_shape = HybridShape(resolved.dims[1:])
                    step_leaves.append(
                        sub_builder.env_arg(
                            slot, step_shape, lifted.dtype, weak=lifted.weak
                        )
                    )
                else:
                    outer_env_ids.append(lifted.node_id)
                    step_leaves.append(
                        sub_builder.env_arg(
                            slot, resolved, lifted.dtype, weak=lifted.weak
                        )
                    )
            step_arg_trees.append(tree_unflatten(td, step_leaves))

        if batch_dim is None:
            raise PDGCShapeError(
                "vmap requires at least one mapped input axis (not all None)"
            )

        raw_out = self.fun(*step_arg_trees)
        out_leaves_raw, out_td = tree_flatten(raw_out)
        if not out_leaves_raw:
            return tree_unflatten(out_td, [])
        sub_out_ids = tuple(sub_builder.lift(leaf).node_id for leaf in out_leaves_raw)
        out_axes_list = _resolve_axes_for_tree(self.out_axes, raw_out, "out_axes")

        resolved_batch = outer.dims.resolve_dim(batch_dim)
        lifted_graph, lifted_outs, out_mapped = lift_graph_vmap(
            sub_builder.graph, sub_out_ids, resolved_batch, mapped_slots
        )
        for idx, lnode in enumerate(lifted_graph.nodes):
            if lnode.op != TensorOp.ENV_ARG:
                continue
            assert isinstance(lnode.payload, EnvArgPayload)
            outer_node = outer.graph.nodes[outer_env_ids[lnode.payload.slot]]
            if outer_node.shape == lnode.shape:
                continue
            if outer.dims.resolve_shape(outer_node.shape) != outer.dims.resolve_shape(lnode.shape):
                raise PDGCShapeError(
                    f"Subgraph ENV_ARG slot {lnode.payload.slot} shape mismatch: "
                    f"{lnode.shape.dims} vs {outer_node.shape.dims}"
                )
            lifted_graph.nodes[idx] = replace(lnode, shape=outer_node.shape)
        outer_em = GraphEmitter(outer.graph)
        id_map = splice_subgraph(outer_em, lifted_graph, tuple(outer_env_ids))

        final_arrays: list[Any] = []
        for l_oid, is_m, raw_oax in zip(lifted_outs, out_mapped, out_axes_list):
            arr = outer.wrap(id_map[l_oid])
            if raw_oax is None:
                if is_m:
                    raise PDGCShapeError(
                        "vmap out_axes=None is invalid for output depending on mapped inputs"
                    )
                final_arrays.append(arr)
                continue
            if not is_m:
                cur_sh = outer.dims.resolve_shape(arr.hybrid_shape)
                arr = outer.broadcast_to(
                    arr, HybridShape((resolved_batch, *cur_sh.dims))
                )
            oax = _normalize_axis(raw_oax, arr.ndim, "out_axes")
            if oax != 0:
                arr = view_moveaxis(outer, arr, 0, oax)
            final_arrays.append(arr)
        return tree_unflatten(out_td, final_arrays)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            raise PDGCTypeError("vmap does not support keyword arguments")
        outer = _check_all_traced_owner(args)
        if outer is not None:
            return self._trace_vmap(args, outer)

        arg_axes = _resolve_in_axes(self.in_axes, args)
        pre_args: list[Any] = []
        dyn_axes: dict[int, Any] = {}
        arg_sig: list[tuple[PyTreeDef, tuple[int | None, ...]]] = []
        has_mapped = False
        batch_len: int | None = None

        for idx, (arg, axes) in enumerate(zip(args, arg_axes)):
            leaves, td = tree_flatten(arg)
            arg_sig.append((td, tuple(axes)))
            moved_leaves: list[Any] = []
            leaf_dyn: list[dict[int, SymDim] | None] = []
            any_arg_dyn = False
            for leaf, raw_ax in zip(leaves, axes):
                if is_device_array(leaf):
                    arr: Any = leaf
                elif has_cuda_array_interface(leaf):
                    arr = DeviceArray.from_cuda_array_interface(leaf)
                else:
                    arr = np.asarray(leaf)
                if raw_ax is not None:
                    ax = _normalize_axis(raw_ax, arr.ndim, "in_axes")
                    if ax != 0:
                        if is_device_array(arr):
                            arr = DeviceArray.from_numpy(
                                np.ascontiguousarray(np.moveaxis(arr.to_numpy(), ax, 0)),
                                device_id=arr.device_id,
                            )
                        else:
                            arr = np.ascontiguousarray(np.moveaxis(arr, ax, 0))
                    if batch_len is None:
                        batch_len = int(arr.shape[0])
                    elif int(arr.shape[0]) != batch_len:
                        raise PDGCShapeError(
                            f"vmap inconsistent batch size: {arr.shape[0]} vs {batch_len}"
                        )
                    has_mapped = True
                    any_arg_dyn = True
                    leaf_dyn.append({0: SymDim("__vmap_B")})
                else:
                    leaf_dyn.append(None)
                moved_leaves.append(arr)
            pre_args.append(tree_unflatten(td, moved_leaves))
            if any_arg_dyn:
                dyn_axes[idx] = tree_unflatten(td, leaf_dyn)

        if not has_mapped:
            raise PDGCShapeError(
                "vmap requires at least one mapped input axis (not all None)"
            )

        norm_in_axes = tuple(
            tree_unflatten(td, [0 if a is not None else None for a in axes])
            for (_, axes), (td, _) in zip(enumerate(arg_axes), arg_sig)
        )
        norm_out_axes = tree_unflatten(
            tree_flatten(self.out_axes)[1],
            [None if a is None else 0 for a in tree_flatten(self.out_axes)[0]],
        )
        key = tuple(arg_sig)
        cfn = self._compiled.get(key)
        if cfn is None:
            inner_vmap = VMapFunction(
                self.fun,
                in_axes=norm_in_axes,
                out_axes=norm_out_axes,
                backend=self.backend,
            )

            def _entry(*traced_args: Any) -> Any:
                return inner_vmap(*traced_args)

            _entry.__name__ = f"vmap_{getattr(self.fun, '__name__', 'fn')}"
            cfn = CompiledFunction(
                _entry,
                mode="jit",
                dynamic_axes=dyn_axes,
                backend=self.backend,
            )
            self._compiled[key] = cfn

        raw_res = cfn(*pre_args)
        if self.out_axes == 0:
            return raw_res
        res_leaves, res_td = tree_flatten(raw_res)
        out_axes_list = _resolve_axes_for_tree(self.out_axes, raw_res, "out_axes")
        final_leaves: list[np.ndarray] = []
        for leaf, raw_oax in zip(res_leaves, out_axes_list):
            arr = np.asarray(leaf)
            if raw_oax is None:
                final_leaves.append(arr)
            else:
                oax = _normalize_axis(raw_oax, arr.ndim, "out_axes")
                final_leaves.append(
                    arr if oax == 0 else np.ascontiguousarray(np.moveaxis(arr, 0, oax))
                )
        return tree_unflatten(res_td, final_leaves)


def vmap(
    fun: Callable[..., Any],
    in_axes: Any = 0,
    out_axes: Any = 0,
    *,
    backend: str = "llvm",
) -> VMapFunction:
    return VMapFunction(fun, in_axes=in_axes, out_axes=out_axes, backend=backend)


__all__ = ["VMapFunction", "vmap"]
