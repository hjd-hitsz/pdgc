from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, overload

import numpy as np

from ..compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
)
from ..exceptions import PDGCCompileError, PDGCShapeError, PDGCTypeError
from ..typing.pytree import tree_flatten, tree_unflatten
from ._api_compile import (
    normalize_argnums_spec,
    normalize_static_args,
    split_call_inputs,
    unflatten_wrt_outputs,
    validate_tangent_trees,
)
from ._api_compiled import CompiledFunction, TransformCache


def _unwrap_for_transform(
    fn: Callable[..., Any],
    dynamic_axes: Mapping[Any, Any] | None,
    static_argnums: int | Sequence[int],
    static_argnames: str | Sequence[str],
) -> tuple[Callable[..., Any], Mapping[Any, Any] | None, tuple[int, ...], tuple[str, ...]]:
    if not callable(fn):
        raise PDGCTypeError(f"Expected a callable, got {type(fn).__name__}")
    s_nums, s_names = normalize_static_args(static_argnums, static_argnames)
    if isinstance(fn, CompiledFunction):
        if fn.mode != "jit":
            raise PDGCCompileError(
                f"Cannot wrap already-differentiated {fn.mode} function with another AD transform"
            )
        return (
            fn.fn,
            dynamic_axes if dynamic_axes is not None else fn.dynamic_axes,
            s_nums if s_nums else fn.static_argnums,
            s_names if s_names else fn.static_argnames,
        )
    return fn, dynamic_axes, s_nums, s_names


@overload
def jit(
    fn: Callable[..., Any],
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> CompiledFunction: ...


@overload
def jit(
    fn: None = None,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> Callable[[Callable[..., Any]], CompiledFunction]: ...


def jit(
    fn: Callable[..., Any] | None = None,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> CompiledFunction | Callable[[Callable[..., Any]], CompiledFunction]:
    if backend not in ("llvm", "interpreter", "cuda"):
        raise ValueError(f"Unsupported backend: {backend!r}")
    s_nums, s_names = normalize_static_args(static_argnums, static_argnames)
    dyn_copy = None if dynamic_axes is None else dict(dynamic_axes)

    def _wrap(target: Callable[..., Any]) -> CompiledFunction:
        if not callable(target):
            raise PDGCTypeError(f"jit expects a callable, got {type(target).__name__}")
        if isinstance(target, CompiledFunction):
            return CompiledFunction(
                target.fn,
                mode=target.mode,
                argnums=target.argnums,
                argnums_is_int=target.argnums_is_int,
                dynamic_axes=dyn_copy if dyn_copy is not None else target.dynamic_axes,
                static_argnums=s_nums if s_nums else target.static_argnums,
                static_argnames=s_names if s_names else target.static_argnames,
                backend=backend,
                has_aux=target.has_aux,
            )
        return CompiledFunction(
            target,
            mode="jit",
            dynamic_axes=dyn_copy,
            static_argnums=s_nums,
            static_argnames=s_names,
            backend=backend,
        )

    if fn is None:
        return _wrap
    return _wrap(fn)


def grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
    has_aux: bool = False,
) -> CompiledFunction:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    norm_argnums, is_int = normalize_argnums_spec(argnums)
    return CompiledFunction(
        base_fn,
        mode="grad",
        argnums=norm_argnums,
        argnums_is_int=is_int,
        dynamic_axes=None if dyn is None else dict(dyn),
        static_argnums=s_nums,
        static_argnames=s_names,
        backend=backend,
        has_aux=bool(has_aux),
    )


def value_and_grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
    has_aux: bool = False,
) -> CompiledFunction:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    norm_argnums, is_int = normalize_argnums_spec(argnums)
    return CompiledFunction(
        base_fn,
        mode="value_and_grad",
        argnums=norm_argnums,
        argnums_is_int=is_int,
        dynamic_axes=None if dyn is None else dict(dyn),
        static_argnums=s_nums,
        static_argnames=s_names,
        backend=backend,
        has_aux=bool(has_aux),
    )


def hvp(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> CompiledFunction:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    norm_argnums, is_int = normalize_argnums_spec(argnums)
    return CompiledFunction(
        base_fn,
        mode="hvp",
        argnums=norm_argnums,
        argnums_is_int=is_int,
        dynamic_axes=None if dyn is None else dict(dyn),
        static_argnums=s_nums,
        static_argnames=s_names,
        backend=backend,
    )


def jacrev(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> CompiledFunction:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    norm_argnums, is_int = normalize_argnums_spec(argnums)
    return CompiledFunction(
        base_fn,
        mode="jacrev",
        argnums=norm_argnums,
        argnums_is_int=is_int,
        dynamic_axes=None if dyn is None else dict(dyn),
        static_argnums=s_nums,
        static_argnames=s_names,
        backend=backend,
    )


def jacfwd(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> CompiledFunction:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    norm_argnums, is_int = normalize_argnums_spec(argnums)
    return CompiledFunction(
        base_fn,
        mode="jacfwd",
        argnums=norm_argnums,
        argnums_is_int=is_int,
        dynamic_axes=None if dyn is None else dict(dyn),
        static_argnums=s_nums,
        static_argnames=s_names,
        backend=backend,
    )


def hessian(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> CompiledFunction:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    norm_argnums, is_int = normalize_argnums_spec(argnums)
    return CompiledFunction(
        base_fn,
        mode="hessian",
        argnums=norm_argnums,
        argnums_is_int=is_int,
        dynamic_axes=None if dyn is None else dict(dyn),
        static_argnums=s_nums,
        static_argnames=s_names,
        backend=backend,
    )


def vjp(
    fn: Callable[..., Any],
    *primals: Any,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> tuple[Any, Callable[[Any], tuple[Any, ...]]]:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    if backend not in ("llvm", "interpreter", "cuda"):
        raise ValueError(f"Unsupported backend: {backend!r}")
    sig = inspect.signature(base_fn)
    flat_inputs, _, static_pos, call_coarse_key = split_call_inputs(
        sig, primals, {}, s_nums, s_names
    )
    diff_pos = tuple(i for i in range(len(primals)) if i not in static_pos)
    entry, dims = TransformCache.resolve(
        "vjp",
        base_fn,
        dyn,
        s_nums,
        s_names,
        backend,
        diff_pos,
        primals,
        flat_inputs,
        call_coarse_key,
    )
    fwd_kernel, bwd_kernel = entry.kernels
    primal_outs = fwd_kernel.call(flat_inputs, dims)
    primals_out = tree_unflatten(entry.program.out_treedef, primal_outs)
    out_treedef = entry.program.out_treedef
    wrt_arg_trees = entry.wrt_arg_trees
    out_shapes = tuple(arr.shape for arr in primal_outs)
    out_dtypes = tuple(arr.dtype for arr in primal_outs)

    def vjp_pullback(cotangent: Any) -> tuple[Any, ...]:
        cot_leaves, cot_def = tree_flatten(cotangent)
        if cot_def != out_treedef:
            raise PDGCShapeError("vjp cotangent PyTree structure mismatch with primal output")
        cot_arrays: list[Any] = []
        for idx, (leaf, exp_sh, exp_dt) in enumerate(zip(cot_leaves, out_shapes, out_dtypes)):
            if is_device_array(leaf):
                arr: Any = leaf
            elif has_cuda_array_interface(leaf):
                arr = DeviceArray.from_cuda_array_interface(leaf)
            else:
                arr = np.asarray(leaf)
            if arr.dtype != exp_dt:
                raise PDGCTypeError(
                    f"vjp cotangent leaf {idx} dtype mismatch: {arr.dtype} vs {exp_dt}"
                )
            if arr.shape != exp_sh:
                raise PDGCShapeError(
                    f"vjp cotangent leaf {idx} shape mismatch: {arr.shape} vs {exp_sh}"
                )
            cot_arrays.append(arr)
        grads = bwd_kernel.call(flat_inputs + cot_arrays, dims)
        res = unflatten_wrt_outputs(grads, wrt_arg_trees, argnums_is_int=False)
        return tuple(res)

    return primals_out, vjp_pullback


def jvp(
    fn: Callable[..., Any],
    primals: Sequence[Any],
    tangents: Sequence[Any],
    *,
    dynamic_axes: Mapping[Any, Any] | None = None,
    static_argnums: int | Sequence[int] = (),
    static_argnames: str | Sequence[str] = (),
    backend: str = "llvm",
) -> tuple[Any, Any]:
    base_fn, dyn, s_nums, s_names = _unwrap_for_transform(
        fn, dynamic_axes, static_argnums, static_argnames
    )
    if backend not in ("llvm", "interpreter", "cuda"):
        raise ValueError(f"Unsupported backend: {backend!r}")
    primal_tuple = tuple(primals)
    tangent_tuple = tuple(tangents)
    if len(primal_tuple) != len(tangent_tuple):
        raise PDGCShapeError(
            f"jvp primals ({len(primal_tuple)}) and tangents ({len(tangent_tuple)}) length mismatch"
        )
    sig = inspect.signature(base_fn)
    flat_inputs, _, static_pos, call_coarse_key = split_call_inputs(
        sig, primal_tuple, {}, s_nums, s_names
    )
    diff_pos = tuple(i for i in range(len(primal_tuple)) if i not in static_pos)
    tan_arrays, _ = validate_tangent_trees(
        primal_tuple, diff_pos, tuple(tangent_tuple[ap] for ap in diff_pos), "jvp"
    )
    all_inputs = flat_inputs + tan_arrays
    entry, dims = TransformCache.resolve(
        "jvp",
        base_fn,
        dyn,
        s_nums,
        s_names,
        backend,
        diff_pos,
        primal_tuple,
        all_inputs,
        call_coarse_key,
    )
    outs = entry.kernels[0].call(all_inputs, dims)
    n_out = len(entry.program.output_ids)
    primals_out = tree_unflatten(entry.program.out_treedef, outs[:n_out])
    tangents_out = tree_unflatten(entry.program.out_treedef, outs[n_out:])
    return primals_out, tangents_out


__all__ = [
    "CompiledFunction",
    "TransformCache",
    "jit",
    "grad",
    "value_and_grad",
    "vjp",
    "jvp",
    "hvp",
    "jacrev",
    "jacfwd",
    "hessian",
]
