from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import (
    ScanOutPayload,
    TensorGraph,
    TensorOp,
    TensorScanRegion,
)
from ...exceptions import VectroShapeError, VectroTypeError
from ...typing.pytree import PyTreeDef, tree_flatten, tree_unflatten
from ...typing.shapes import HybridShape, SymDim

if TYPE_CHECKING:
    from ..graph_builder import GraphBuilder, TracedArray


def _eager_scan(
    f: Callable[[Any, Any], tuple[Any, Any]],
    init: Any,
    init_leaves: list[Any],
    init_td: PyTreeDef,
    xs: Any,
    xs_leaves: list[Any],
    xs_td: PyTreeDef,
    length: int | None,
    reverse: bool,
) -> tuple[Any, Any]:
    xs_arrs: list[np.ndarray] = []
    t_len: int | None = None
    for leaf in xs_leaves:
        arr = np.asarray(leaf)
        if arr.ndim == 0:
            raise VectroShapeError("scan xs leaves must have ndim >= 1")
        if t_len is None:
            t_len = int(arr.shape[0])
        elif int(arr.shape[0]) != t_len:
            raise VectroShapeError(
                f"scan xs leading length mismatch: {arr.shape[0]} vs {t_len}"
            )
        xs_arrs.append(arr)
    if t_len is None:
        if length is None:
            raise VectroShapeError("scan requires xs or an explicit length")
        t_len = length
    elif length is not None and length != t_len:
        raise VectroShapeError(f"scan length {length} != xs leading length {t_len}")

    init_arrs = [np.asarray(leaf) for leaf in init_leaves]
    carry = init
    if t_len == 0:
        step_xs = (
            tree_unflatten(xs_td, [np.ones(a.shape[1:], dtype=a.dtype) for a in xs_arrs])
            if xs_arrs
            else xs
        )
        with np.errstate(all="ignore"):
            probe = f(carry, step_xs)
        if not isinstance(probe, tuple) or len(probe) != 2:
            raise VectroTypeError("scan body function must return a (carry, y) 2-tuple")
        _, probe_y = probe
        py_leaves, py_td = tree_flatten(probe_y)
        empty_ys = [
            np.empty((0, *np.asarray(leaf).shape), dtype=np.asarray(leaf).dtype)
            for leaf in py_leaves
        ]
        return carry, tree_unflatten(py_td, empty_ys)

    ys_by_idx: list[list[Any] | None] = [None] * t_len
    y_td: PyTreeDef | None = None
    for step in range(t_len):
        idx = (t_len - 1 - step) if reverse else step
        step_xs = tree_unflatten(xs_td, [a[idx] for a in xs_arrs]) if xs_arrs else xs
        res = f(carry, step_xs)
        if not isinstance(res, tuple) or len(res) != 2:
            raise VectroTypeError("scan body function must return a (carry, y) 2-tuple")
        next_carry, step_y = res
        nc_leaves, nc_td = tree_flatten(next_carry)
        if nc_td != init_td:
            raise VectroShapeError("scan body carry output PyTree structure must match init")
        for init_a, nc_leaf in zip(init_arrs, nc_leaves):
            nc_a = np.asarray(nc_leaf)
            if nc_a.shape != init_a.shape:
                raise VectroShapeError(
                    f"scan carry shape mismatch: init {init_a.shape} vs body {nc_a.shape}"
                )
            if nc_a.dtype != init_a.dtype:
                raise VectroTypeError(
                    f"scan carry dtype mismatch: init {init_a.dtype} vs body {nc_a.dtype}"
                )
        carry = next_carry
        sy_leaves, sy_td = tree_flatten(step_y)
        if y_td is None:
            y_td = sy_td
        elif sy_td != y_td:
            raise VectroShapeError("scan body y output PyTree structure changed across steps")
        ys_by_idx[idx] = sy_leaves

    assert y_td is not None
    n_y = len(ys_by_idx[0] or [])
    if n_y == 0:
        return carry, tree_unflatten(y_td, [])
    stacked = [
        np.stack([np.asarray((ys_by_idx[t] or [])[j]) for t in range(t_len)], axis=0)
        for j in range(n_y)
    ]
    return carry, tree_unflatten(y_td, stacked)


def _traced_scan(
    outer: GraphBuilder,
    f: Callable[[Any, Any], tuple[Any, Any]],
    init_leaves: list[Any],
    init_td: PyTreeDef,
    xs: Any,
    xs_leaves: list[Any],
    xs_td: PyTreeDef,
    length: int | None,
    reverse: bool,
) -> tuple[Any, Any]:
    lifted_inits = [outer.lift(leaf) for leaf in init_leaves]
    lifted_xs = [outer.lift(leaf) for leaf in xs_leaves]

    length_dim: int | SymDim | None = None
    for lx in lifted_xs:
        sh = outer.dims.resolve_shape(lx.hybrid_shape)
        if sh.ndim == 0:
            raise VectroShapeError("scan xs leaves must have ndim >= 1")
        d0 = sh.dims[0]
        length_dim = d0 if length_dim is None else outer.dims.unify(length_dim, d0)
    if length_dim is None:
        if length is None:
            raise VectroShapeError("scan requires xs or an explicit length")
        length_dim = length
    elif length is not None:
        length_dim = outer.dims.unify(length_dim, length)
    length_dim = outer.dims.resolve_dim(length_dim)

    n_c = len(lifted_inits)
    n_x = len(lifted_xs)
    env_ids: list[int] = []
    env_cache: dict[int, TracedArray] = {}

    def _capture_outer(outer_arr: TracedArray) -> TracedArray:
        cached = env_cache.get(outer_arr.node_id)
        if cached is not None:
            return cached
        slot = n_c + n_x + len(env_ids)
        env_ids.append(outer_arr.node_id)
        res_sh = outer.dims.resolve_shape(outer_arr.hybrid_shape)
        local = body_builder.env_arg(slot, res_sh, outer_arr.dtype, weak=outer_arr.weak)
        env_cache[outer_arr.node_id] = local
        return local

    gb_cls = vectro.frontend.graph_builder.GraphBuilder
    body_builder = gb_cls(
        TensorGraph(),
        outer.dims,
        allow_level1_ops=outer.allow_level1_ops,
        default_float_dtype=outer.default_float_dtype,
        parent_builder=outer,
        capture_fn=_capture_outer,
    )

    carry_env = [
        body_builder.env_arg(
            k, outer.dims.resolve_shape(a.hybrid_shape), a.dtype, weak=a.weak
        )
        for k, a in enumerate(lifted_inits)
    ]
    xs_env = [
        body_builder.env_arg(
            n_c + i,
            HybridShape(outer.dims.resolve_shape(a.hybrid_shape).dims[1:]),
            a.dtype,
            weak=a.weak,
        )
        for i, a in enumerate(lifted_xs)
    ]
    step_carry_tree = tree_unflatten(init_td, carry_env)
    step_xs_tree = tree_unflatten(xs_td, xs_env) if lifted_xs else xs

    res = f(step_carry_tree, step_xs_tree)
    if not isinstance(res, tuple) or len(res) != 2:
        raise VectroTypeError("scan body function must return a (carry, y) 2-tuple")
    next_carry, step_y = res
    nc_leaves_raw, nc_td = tree_flatten(next_carry)
    if nc_td != init_td:
        raise VectroShapeError("scan body carry output PyTree structure must match init")

    nc_leaves: list[TracedArray] = []
    for in_arr, raw_nc in zip(lifted_inits, nc_leaves_raw):
        out_arr = body_builder.lift(raw_nc, hint_dtype=in_arr.dtype)
        in_sh = outer.dims.resolve_shape(in_arr.hybrid_shape)
        out_sh = outer.dims.resolve_shape(out_arr.hybrid_shape)
        if in_sh.ndim != out_sh.ndim:
            raise VectroShapeError(
                f"scan carry shape mismatch: init {in_sh.dims} vs body {out_sh.dims}"
            )
        for d1, d2 in zip(in_sh.dims, out_sh.dims):
            outer.dims.unify(d1, d2)
        in_sh = outer.dims.resolve_shape(in_arr.hybrid_shape)
        out_sh = outer.dims.resolve_shape(out_arr.hybrid_shape)
        if out_sh != in_sh:
            raise VectroShapeError(
                f"scan carry shape mismatch: init {in_sh.dims} vs body {out_sh.dims}"
            )
        nc_leaves.append(out_arr)

    y_leaves_raw, y_td = tree_flatten(step_y)
    y_leaves = [body_builder.lift(leaf) for leaf in y_leaves_raw]
    length_dim = outer.dims.resolve_dim(length_dim)

    if not lifted_inits and not y_leaves:
        return tree_unflatten(init_td, []), tree_unflatten(y_td, [])

    region_id = len(outer.graph.scan_regions)
    outer.graph.scan_regions.append(
        TensorScanRegion(
            id=region_id,
            length_dim=length_dim,
            reverse=reverse,
            init_ids=tuple(a.node_id for a in lifted_inits),
            xs_ids=tuple(a.node_id for a in lifted_xs),
            env_ids=tuple(env_ids),
            body_graph=body_builder.graph,
            body_carry_outs=tuple(a.node_id for a in nc_leaves),
            body_y_outs=tuple(a.node_id for a in y_leaves),
        )
    )

    out_carries = [
        outer.wrap(
            outer.emit(
                TensorOp.SCAN_OUT,
                (),
                outer.dims.resolve_shape(a.hybrid_shape),
                a.dtype,
                ScanOutPayload(region_id=region_id, is_carry=True, slot=k),
            )
        )
        for k, a in enumerate(lifted_inits)
    ]
    out_ys = [
        outer.wrap(
            outer.emit(
                TensorOp.SCAN_OUT,
                (),
                HybridShape((length_dim, *outer.dims.resolve_shape(a.hybrid_shape).dims)),
                a.dtype,
                ScanOutPayload(region_id=region_id, is_carry=False, slot=j),
            )
        )
        for j, a in enumerate(y_leaves)
    ]
    return tree_unflatten(init_td, out_carries), tree_unflatten(y_td, out_ys)


def scan(
    f: Callable[[Any, Any], tuple[Any, Any]],
    init: Any,
    xs: Any,
    length: int | None = None,
    reverse: bool = False,
) -> tuple[Any, Any]:
    if not callable(f):
        raise VectroTypeError(f"scan expects a callable body, got {type(f).__name__}")
    if not isinstance(reverse, bool):
        raise VectroTypeError(f"scan reverse must be bool, got {type(reverse).__name__}")
    parsed_len: int | None = None
    if length is not None:
        if isinstance(length, (bool, np.bool_)) or not isinstance(length, (int, np.integer)):
            raise VectroTypeError(f"scan length must be int or None, got {type(length).__name__}")
        parsed_len = int(length)
        if parsed_len < 0:
            raise VectroShapeError(f"scan length must be non-negative, got {parsed_len}")

    init_leaves, init_td = tree_flatten(init)
    xs_leaves, xs_td = tree_flatten(xs)

    traced_cls = vectro.frontend.graph_builder.TracedArray
    outer: GraphBuilder | None = None
    for leaf in (*init_leaves, *xs_leaves):
        if isinstance(leaf, traced_cls):
            outer = leaf.builder if outer is None else outer.resolve_builder(leaf)

    if outer is None:
        return _eager_scan(f, init, init_leaves, init_td, xs, xs_leaves, xs_td, parsed_len, reverse)
    return _traced_scan(outer, f, init_leaves, init_td, xs, xs_leaves, xs_td, parsed_len, reverse)


__all__ = ["scan"]
