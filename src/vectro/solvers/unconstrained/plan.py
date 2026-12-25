from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from typing import Any

import numpy as np

from ...compiler.ir.kernel_ir import BufferSpec
from ...compiler.runtime.abi import OracleBundle
from ...compiler.runtime.cache import ShapePolyCache, freeze_static_value
from ...exceptions import VectroShapeError, VectroTypeError
from ...typing.dtypes import validate_dtype
from ...typing.pytree import FlatLayout, tree_flatten
from ...typing.shapes import HybridShape, SymDim
from .._compiler_bridge import DefaultOracleCompiler
from ..base import SolverOptions
from ..protocol import (
    CompiledOracle,
    NativeSolveOutput,
    NativeSolverRunner,
    OracleCompiler,
    OracleCompileRequest,
    SolverPlan,
    extract_dims,
    pack_bounds,
    plan_matches_runtime,
    run_native_if_available,
)


def _leaf_paths(tree: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if tree is None:
        return []
    if isinstance(tree, (tuple, list)):
        out: list[tuple[str, Any]] = []
        for idx, item in enumerate(tree):
            sub = f"{prefix}.{idx}" if prefix else str(idx)
            out.extend(_leaf_paths(item, sub))
        return out
    if isinstance(tree, dict):
        out = []
        for key in sorted(tree.keys()):
            sub = f"{prefix}.{key}" if prefix else str(key)
            out.extend(_leaf_paths(tree[key], sub))
        return out
    return [(prefix, tree)]


def _make_hybrid_shape(
    concrete_shape: tuple[int, ...],
    axis_map: Mapping[int, str | SymDim] | None,
    sym_table: dict[str, SymDim],
    *,
    force_batch_axis0: bool = False,
) -> HybridShape:
    ndim = len(concrete_shape)
    dims: list[int | SymDim] = list(concrete_shape)
    if axis_map:
        for raw_axis, sym_spec in axis_map.items():
            ax = raw_axis + ndim if raw_axis < 0 else raw_axis
            if ax < 0 or ax >= ndim:
                raise VectroShapeError(
                    f"Dynamic axis {raw_axis} out of range for shape {concrete_shape}"
                )
            sym = (
                sym_spec
                if isinstance(sym_spec, SymDim)
                else sym_table.setdefault(sym_spec, SymDim(sym_spec))
            )
            sym_table.setdefault(sym.name, sym)
            dims[ax] = sym
    if force_batch_axis0:
        if ndim == 0:
            raise VectroShapeError("Batched solver requires decision arrays with ndim >= 1")
        if not isinstance(dims[0], SymDim):
            dims[0] = sym_table.setdefault("B", SymDim("B"))
    return HybridShape(tuple(dims))


def _resolve_axis_map(
    dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None,
    argpos: int,
    arg_name: str | None,
    leaf_path: str,
) -> Mapping[int, str | SymDim] | None:
    if not dynamic_axes:
        return None
    if leaf_path and leaf_path in dynamic_axes:
        return dynamic_axes[leaf_path]
    if leaf_path:
        tail = leaf_path.rsplit(".", 1)[-1]
        if tail in dynamic_axes:
            return dynamic_axes[tail]
    if arg_name is not None and arg_name in dynamic_axes:
        return dynamic_axes[arg_name]
    if argpos in dynamic_axes:
        return dynamic_axes[argpos]
    return None


def normalize_dynamic_axes(
    dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None,
) -> dict[str | int, dict[int, str | SymDim]] | None:
    if dynamic_axes is None:
        return None
    return {k: dict(v) for k, v in dynamic_axes.items()}


def build_solver_plan(
    *,
    solver_name: str,
    fun: Callable[..., Any],
    init_params: Any,
    args: tuple[Any, ...],
    options: SolverOptions,
    cache: ShapePolyCache[Any],
    dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None,
    static_argnums: tuple[int, ...],
    static_argnames: tuple[str, ...],
    required_oracles: tuple[str, ...],
    oracle_compiler: OracleCompiler | None,
    has_bounds: bool = False,
    batch_axis_zero: bool = False,
    eq_fun: Callable[..., Any] | None = None,
    ineq_fun: Callable[..., Any] | None = None,
    extra_key: tuple[Any, ...] = (),
    use_default_compiler: bool = False,
    solver_config: dict[str, Any] | None = None,
    compile_lock: threading.RLock | None = None,
) -> SolverPlan:
    try:
        param_names = tuple(inspect.signature(fun).parameters.keys())
    except (TypeError, ValueError):
        param_names = ()
    sym_table: dict[str, SymDim] = {}

    param_leaves, treedef = tree_flatten(init_params)
    param_paths = _leaf_paths(init_params)
    p0_name = param_names[0] if param_names else None
    param_arrs: list[np.ndarray] = []
    leaf_shapes: list[HybridShape] = []
    leaf_dtypes: list[np.dtype] = []
    for leaf, (path, _) in zip(param_leaves, param_paths):
        arr = np.asarray(leaf)
        dt = validate_dtype(arr.dtype)
        ax_map = _resolve_axis_map(dynamic_axes, 0, p0_name, path)
        shape = _make_hybrid_shape(arr.shape, ax_map, sym_table, force_batch_axis0=batch_axis_zero)
        param_arrs.append(arr)
        leaf_shapes.append(shape)
        leaf_dtypes.append(dt)

    flat_layout = FlatLayout.from_specs(treedef, leaf_shapes, leaf_dtypes)
    batch_sym: SymDim | None = None
    if batch_axis_zero and flat_layout.blocks:
        first_dim = flat_layout.blocks[0].shape.dims[0]
        if isinstance(first_dim, SymDim):
            batch_sym = first_dim

    param_specs: list[BufferSpec] = []
    extra_arrs: list[np.ndarray] = []
    static_positions: list[int] = []
    static_values: dict[str, Any] = {}
    for idx, arg in enumerate(args):
        pos = idx + 1
        arg_name = param_names[pos] if pos < len(param_names) else f"arg_{pos}"
        is_static = pos in static_argnums or arg_name in static_argnames
        if not is_static and not isinstance(arg, (np.ndarray, np.generic, tuple, list, dict)):
            is_static = True
        if is_static:
            static_positions.append(pos)
            static_values[arg_name] = freeze_static_value(arg)
            continue
        arg_leaves, _ = tree_flatten(arg)
        arg_paths = _leaf_paths(arg)
        if not all(isinstance(lf, (np.ndarray, np.generic, int, float, bool)) for lf in arg_leaves):
            static_positions.append(pos)
            static_values[arg_name] = freeze_static_value(arg)
            continue
        for leaf_i, (leaf, (path, _)) in enumerate(zip(arg_leaves, arg_paths)):
            arr = np.asarray(leaf)
            dt = validate_dtype(arr.dtype)
            ax_map = _resolve_axis_map(dynamic_axes, pos, arg_name, path)
            shape = _make_hybrid_shape(arr.shape, ax_map, sym_table)
            spec_name = arg_name if len(arg_leaves) == 1 else f"{arg_name}_{leaf_i}"
            extra_arrs.append(arr)
            param_specs.append(BufferSpec(spec_name, shape, dt))

    sym_dims_list: list[SymDim] = []
    seen_syms: set[SymDim] = set()
    for block in flat_layout.blocks:
        for s in block.shape.sym_dims:
            if s not in seen_syms:
                seen_syms.add(s)
                sym_dims_list.append(s)
    for spec in param_specs:
        for s in spec.shape.sym_dims:
            if s not in seen_syms:
                seen_syms.add(s)
                sym_dims_list.append(s)
    sym_dims = tuple(sym_dims_list)

    static_pos_tuple = tuple(static_positions)
    static_items = tuple(sorted(static_values.items()))
    meta_prefix = (
        solver_name,
        options.backend,
        has_bounds,
        static_pos_tuple,
        static_items,
        extra_key,
    )
    cache_key = (
        solver_name,
        options.backend,
        has_bounds,
        flat_layout.treedef,
        tuple((b.shape, b.dtype) for b in flat_layout.blocks),
        tuple((p.shape, p.dtype) for p in param_specs),
        static_pos_tuple,
        static_items,
        extra_key,
    )
    for candidate in cache.values():
        if isinstance(candidate, SolverPlan) and plan_matches_runtime(
            candidate, meta_prefix, treedef, param_arrs, extra_arrs
        ):
            hit = cache.get(candidate.cache_key)
            if hit is not None:
                return hit

    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    lock_ctx = compile_lock if compile_lock is not None else nullcontext()
    with lock_ctx:
        for candidate in cache.values():
            if isinstance(candidate, SolverPlan) and plan_matches_runtime(
                candidate, meta_prefix, treedef, param_arrs, extra_arrs
            ):
                hit = cache.get(candidate.cache_key)
                if hit is not None:
                    return hit

        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        active_compiler: OracleCompiler | None = oracle_compiler
        if (
            active_compiler is None
            and use_default_compiler
            and options.backend in ("llvm", "interpreter")
        ):
            active_compiler = DefaultOracleCompiler()

        bundle: OracleBundle | None = None
        native_runner: NativeSolverRunner | None = None
        if active_compiler is not None and options.backend != "python":
            request = OracleCompileRequest(
                solver_name=solver_name,
                fun=fun,
                flat_layout=flat_layout,
                sym_dims=sym_dims,
                param_specs=tuple(param_specs),
                dynamic_axes=dynamic_axes,
                static_argnums=static_argnums,
                static_argnames=static_argnames,
                static_values=static_values,
                options=options,
                required_oracles=required_oracles,
                has_bounds=has_bounds,
                eq_fun=eq_fun,
                ineq_fun=ineq_fun,
                sample_params=init_params,
                sample_args=args,
                static_arg_positions=static_pos_tuple,
                solver_config={} if solver_config is None else dict(solver_config),
            )
            compiled = active_compiler(request)
            if isinstance(compiled, CompiledOracle):
                bundle = compiled.bundle
                native_runner = compiled.native_runner
            elif isinstance(compiled, OracleBundle):
                bundle = compiled
                native_runner = getattr(compiled, "native_runner", None)
            else:
                raise VectroTypeError(
                    f"oracle_compiler must return CompiledOracle or OracleBundle, "
                    f"got {type(compiled)}"
                )

        final_layout = bundle.flat_layout if bundle is not None else flat_layout
        final_sym_dims = bundle.sym_dims if bundle is not None else sym_dims
        final_param_specs = bundle.param_specs if bundle is not None else tuple(param_specs)
        final_batch_sym = batch_sym
        if batch_axis_zero and final_layout.blocks:
            first_d = final_layout.blocks[0].shape.dims[0]
            if isinstance(first_d, SymDim):
                final_batch_sym = first_d

        final_key = (
            solver_name,
            options.backend,
            has_bounds,
            final_layout.treedef,
            tuple((b.shape, b.dtype) for b in final_layout.blocks),
            tuple((p.shape, p.dtype) for p in final_param_specs),
            static_pos_tuple,
            static_items,
            extra_key,
        )
        plan = SolverPlan(
            flat_layout=final_layout,
            sym_dims=final_sym_dims,
            param_specs=final_param_specs,
            static_arg_positions=static_pos_tuple,
            bundle=bundle,
            native_runner=native_runner,
            cache_key=final_key,
            batch_sym=final_batch_sym,
        )
        return cache.put(final_key, plan)


def extract_runtime_inputs(
    plan: SolverPlan,
    init_params: Any,
    args: tuple[Any, ...],
) -> tuple[np.ndarray, tuple[np.ndarray, ...], dict[SymDim, int]]:
    static_set = set(plan.static_arg_positions)
    extra_arrays: list[np.ndarray] = []
    for idx, arg in enumerate(args):
        if (idx + 1) in static_set:
            continue
        leaves, _ = tree_flatten(arg)
        for leaf in leaves:
            extra_arrays.append(np.ascontiguousarray(np.asarray(leaf)))
    extra_tuple = tuple(extra_arrays)

    if plan.bundle is not None:
        dim_values = plan.bundle.extract_dim_values(init_params, extra_tuple)
    else:
        dim_values = extract_dims(plan.flat_layout, plan.param_specs, init_params, extra_tuple)
    x0_flat = plan.flat_layout.pack(init_params, dim_values)
    return x0_flat, extra_tuple, dim_values


__all__ = [
    "OracleCompileRequest",
    "NativeSolveOutput",
    "NativeSolverRunner",
    "CompiledOracle",
    "OracleCompiler",
    "SolverPlan",
    "build_solver_plan",
    "normalize_dynamic_axes",
    "extract_runtime_inputs",
    "pack_bounds",
    "run_native_if_available",
]
