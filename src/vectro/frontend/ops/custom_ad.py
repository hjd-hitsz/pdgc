from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, overload

import numpy as np

import vectro.frontend.graph_builder

from ...compiler.ir.tensor_ir import StopGradientPayload, TensorOp
from ...exceptions import VectroScopeError, VectroTypeError
from ...typing.pytree import tree_flatten, tree_unflatten
from ._custom_ad_handles import CustomJVPHandle, CustomVJPHandle


def _normalize_nondiff(spec: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(spec, (bool, np.bool_)):
        raise VectroTypeError("nondiff_argnums cannot be bool")
    if isinstance(spec, (int, np.integer)):
        raw = (int(spec),)
    else:
        raw = tuple(spec)
        for item in raw:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise VectroTypeError(f"Invalid nondiff_argnums entry: {item!r}")
    out: list[int] = []
    for item in raw:
        idx = int(item)
        if idx < 0:
            raise VectroTypeError(f"nondiff_argnums entries must be non-negative, got {idx}")
        if idx not in out:
            out.append(idx)
    return tuple(sorted(out))


def stop_gradient(x: Any) -> Any:
    traced_cls = vectro.frontend.graph_builder.TracedArray
    leaves, td = tree_flatten(x)
    traced = [leaf for leaf in leaves if isinstance(leaf, traced_cls)]
    if not traced:
        return x
    builder = traced[0].builder
    for leaf in traced[1:]:
        if leaf.builder is not builder:
            raise VectroScopeError("stop_gradient arguments belong to different GraphBuilders")
    out: list[Any] = []
    for leaf in leaves:
        if isinstance(leaf, traced_cls):
            nid = builder.emit(
                TensorOp.STOP_GRADIENT,
                (leaf.node_id,),
                leaf.hybrid_shape,
                leaf.dtype,
                StopGradientPayload(),
            )
            out.append(builder.wrap(nid, weak=leaf.weak))
        else:
            out.append(builder.lift(leaf))
    return tree_unflatten(td, out)


@overload
def custom_vjp(
    fun: Callable[..., Any],
    *,
    nondiff_argnums: int | Sequence[int] = (),
) -> CustomVJPHandle: ...


@overload
def custom_vjp(
    fun: None = None,
    *,
    nondiff_argnums: int | Sequence[int] = (),
) -> Callable[[Callable[..., Any]], CustomVJPHandle]: ...


def custom_vjp(
    fun: Callable[..., Any] | None = None,
    *,
    nondiff_argnums: int | Sequence[int] = (),
) -> CustomVJPHandle | Callable[[Callable[..., Any]], CustomVJPHandle]:
    norm = _normalize_nondiff(nondiff_argnums)

    def wrap(fn: Callable[..., Any]) -> CustomVJPHandle:
        if not callable(fn):
            raise VectroTypeError(f"custom_vjp expects a callable, got {type(fn).__name__}")
        return CustomVJPHandle(fn, norm)

    if fun is None:
        return wrap
    return wrap(fun)


@overload
def custom_jvp(
    fun: Callable[..., Any],
    *,
    nondiff_argnums: int | Sequence[int] = (),
) -> CustomJVPHandle: ...


@overload
def custom_jvp(
    fun: None = None,
    *,
    nondiff_argnums: int | Sequence[int] = (),
) -> Callable[[Callable[..., Any]], CustomJVPHandle]: ...


def custom_jvp(
    fun: Callable[..., Any] | None = None,
    *,
    nondiff_argnums: int | Sequence[int] = (),
) -> CustomJVPHandle | Callable[[Callable[..., Any]], CustomJVPHandle]:
    norm = _normalize_nondiff(nondiff_argnums)

    def wrap(fn: Callable[..., Any]) -> CustomJVPHandle:
        if not callable(fn):
            raise VectroTypeError(f"custom_jvp expects a callable, got {type(fn).__name__}")
        return CustomJVPHandle(fn, norm)

    if fun is None:
        return wrap
    return wrap(fun)


__all__ = ["CustomVJPHandle", "CustomJVPHandle", "custom_vjp", "custom_jvp", "stop_gradient"]
