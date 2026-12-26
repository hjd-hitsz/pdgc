from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..compiler.ir.kernel_ir import KernelIR
from ..compiler.ir.tensor_ir import GraphInputSpec, TracedProgram
from ..compiler.runtime.abi import CompiledKernel
from ..compiler.runtime.cache import freeze_static_value
from ..compiler.runtime.cuda.device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
)
from ..compiler.runtime.cuda.kernel import compile_kernel_cuda
from ..compiler.runtime.interpreter import InterpreterKernel
from ..compiler.runtime.llvm import compile_kernel_llvm
from ..exceptions import PDGCCompileError, PDGCShapeError, PDGCTypeError
from ..typing.dtypes import validate_dtype
from ..typing.pytree import PyTreeDef, tree_flatten, tree_unflatten
from ..typing.shapes import SymDim


@dataclass(frozen=True)
class CompiledEntry:
    cache_key: tuple[Any, ...]
    program: TracedProgram
    kernels: tuple[CompiledKernel, ...]
    wrt_arg_trees: tuple[tuple[PyTreeDef, int], ...]
    tangent_specs: tuple[GraphInputSpec, ...]
    argnums_is_int: bool
    mode: str
    has_aux: bool = False
    aux_treedef: PyTreeDef | None = None


def normalize_argnums_spec(argnums: int | Sequence[int]) -> tuple[tuple[int, ...], bool]:
    if isinstance(argnums, (bool, np.bool_)):
        raise PDGCTypeError("argnums cannot be bool")
    if isinstance(argnums, (int, np.integer)):
        return (int(argnums),), True
    out: list[int] = []
    for item in argnums:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise PDGCTypeError(f"Invalid argnums entry: {item!r}")
        idx = int(item)
        if idx not in out:
            out.append(idx)
    if not out:
        raise PDGCShapeError("argnums sequence cannot be empty")
    return tuple(out), False


def normalize_static_args(
    static_argnums: int | Sequence[int],
    static_argnames: str | Sequence[str],
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    if isinstance(static_argnums, (bool, np.bool_)):
        raise PDGCTypeError("static_argnums cannot be bool")
    if isinstance(static_argnums, (int, np.integer)):
        s_nums = (int(static_argnums),)
    else:
        s_nums = tuple(int(x) for x in static_argnums)
    if isinstance(static_argnames, str):
        s_names = (static_argnames,)
    else:
        s_names = tuple(str(x) for x in static_argnames)
    return s_nums, s_names


def compile_kernel_for_backend(kir: KernelIR, backend: str) -> CompiledKernel:
    if backend == "interpreter":
        return InterpreterKernel(kir)
    if backend == "llvm":
        if any(op.c_fwd_addr == 0 for op in kir.custom_ops.values()):
            return InterpreterKernel(kir)
        return compile_kernel_llvm(kir)
    if backend == "cuda":
        if any(op.c_fwd_addr == 0 for op in kir.custom_ops.values()):
            raise PDGCCompileError("Python custom_op is not supported on CUDA backend")
        return compile_kernel_cuda(kir)
    raise ValueError(f"Unsupported backend: {backend!r}")


def split_call_inputs(
    sig: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    static_argnums: tuple[int, ...],
    static_argnames: tuple[str, ...],
) -> tuple[list[Any], PyTreeDef, set[int], tuple[Any, ...]]:
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    pos_param_names: list[str | None] = []
    has_var_kw = False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if len(pos_param_names) < len(args):
                pos_param_names.append(param.name)
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            while len(pos_param_names) < len(args):
                pos_param_names.append(None)
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
    static_pos: set[int] = set()
    for idx in static_argnums:
        if idx < 0 or idx >= len(args):
            raise IndexError(
                f"static_argnums index {idx} out of range for {len(args)} positional arguments"
            )
        static_pos.add(idx)
    static_names = set(static_argnames)
    if not has_var_kw:
        unknown = static_names - set(sig.parameters.keys())
        if unknown:
            raise PDGCTypeError(f"Unknown static_argnames: {sorted(unknown)}")
    for i, pname in enumerate(pos_param_names):
        if pname is not None and pname in static_names:
            static_pos.add(i)
    static_values: dict[str, Any] = {}
    for i in sorted(static_pos):
        pname = pos_param_names[i]
        key = pname if pname is not None else f"arg_{i}"
        static_values[key] = args[i]
    for name in sorted(static_names):
        if name in bound.arguments and name not in static_values:
            static_values[name] = bound.arguments[name]
    traced_pos_values = [args[i] for i in range(len(args)) if i not in static_pos]
    traced_kw_keys = sorted(k for k in kwargs if k not in static_names)
    traced_kw_values = {k: kwargs[k] for k in traced_kw_keys}
    traced_input_tree: Any = (
        (tuple(traced_pos_values), traced_kw_values)
        if traced_kw_keys
        else tuple(traced_pos_values)
    )
    flat_raw, in_treedef = tree_flatten(traced_input_tree)
    flat_arrays: list[Any] = []
    for raw in flat_raw:
        if is_device_array(raw):
            validate_dtype(raw.dtype)
            flat_arrays.append(raw)
        elif has_cuda_array_interface(raw):
            dev_arr = DeviceArray.from_cuda_array_interface(raw)
            validate_dtype(dev_arr.dtype)
            flat_arrays.append(dev_arr)
        else:
            arr = np.asarray(raw)
            if arr.dtype == np.dtype(object):
                raise PDGCTypeError(f"Unsupported non-numeric input leaf: {raw!r}")
            validate_dtype(arr.dtype)
            flat_arrays.append(arr)
    static_sig = tuple(sorted((k, freeze_static_value(v)) for k, v in static_values.items()))
    coarse_key: tuple[Any, ...] = (
        in_treedef,
        tuple(a.dtype.str for a in flat_arrays),
        tuple(a.ndim for a in flat_arrays),
        static_sig,
    )
    return flat_arrays, in_treedef, static_pos, coarse_key


def validate_tangent_trees(
    primal_args: tuple[Any, ...],
    argnums: tuple[int, ...],
    tangent_trees: tuple[Any, ...],
    label: str,
) -> tuple[list[Any], tuple[PyTreeDef, ...]]:
    tan_arrays: list[Any] = []
    tan_defs: list[PyTreeDef] = []
    for ap, t_tree in zip(argnums, tangent_trees):
        if ap < 0 or ap >= len(primal_args):
            raise IndexError(
                f"argnums index {ap} out of range for {len(primal_args)} positional arguments"
            )
        p_leaves, p_def = tree_flatten(primal_args[ap])
        t_leaves, t_def = tree_flatten(t_tree)
        if t_def != p_def:
            raise PDGCShapeError(f"{label} tangent PyTree structure mismatch with primal")
        tan_defs.append(t_def)
        for p_leaf, t_leaf in zip(p_leaves, t_leaves):
            if is_device_array(p_leaf):
                p_arr: Any = p_leaf
            elif has_cuda_array_interface(p_leaf):
                p_arr = DeviceArray.from_cuda_array_interface(p_leaf)
            else:
                p_arr = np.asarray(p_leaf)
            if is_device_array(t_leaf):
                t_arr: Any = t_leaf
            elif has_cuda_array_interface(t_leaf):
                t_arr = DeviceArray.from_cuda_array_interface(t_leaf)
            else:
                t_arr = np.asarray(t_leaf)
            validate_dtype(t_arr.dtype)
            if t_arr.dtype != p_arr.dtype:
                raise PDGCTypeError(
                    f"{label} tangent dtype mismatch: {t_arr.dtype} vs {p_arr.dtype}"
                )
            if t_arr.shape != p_arr.shape:
                raise PDGCShapeError(
                    f"{label} tangent shape mismatch: {t_arr.shape} vs {p_arr.shape}"
                )
            tan_arrays.append(t_arr)
    return tan_arrays, tuple(tan_defs)


def match_specs_and_dims(
    arrays: Sequence[Any],
    specs: Sequence[GraphInputSpec],
) -> dict[SymDim, int] | None:
    if len(arrays) != len(specs):
        return None
    dim_values: dict[SymDim, int] = {}
    for arr, spec in zip(arrays, specs):
        if arr.dtype != spec.dtype or arr.ndim != spec.shape.ndim:
            return None
        for length, dim in zip(arr.shape, spec.shape.dims):
            if isinstance(dim, SymDim):
                prev = dim_values.get(dim)
                if prev is not None and prev != length:
                    return None
                dim_values[dim] = int(length)
            elif length != dim:
                return None
    return dim_values


def unflatten_wrt_outputs(
    flat_outs: Sequence[Any],
    wrt_arg_trees: tuple[tuple[PyTreeDef, int], ...],
    argnums_is_int: bool,
) -> Any:
    trees: list[Any] = []
    cursor = 0
    for treedef, count in wrt_arg_trees:
        trees.append(tree_unflatten(treedef, flat_outs[cursor : cursor + count]))
        cursor += count
    if argnums_is_int:
        return trees[0]
    return tuple(trees)


__all__ = [
    "CompiledEntry",
    "normalize_argnums_spec",
    "normalize_static_args",
    "compile_kernel_for_backend",
    "split_call_inputs",
    "validate_tangent_trees",
    "match_specs_and_dims",
    "unflatten_wrt_outputs",
]
