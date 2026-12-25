from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..compiler.ir.kernel_ir import BufferSpec
from ..compiler.runtime.abi import OracleBundle
from ..exceptions import VectroBoundsError, VectroShapeError, VectroTypeError
from ..typing.pytree import FlatLayout, PyTreeDef, tree_flatten
from ..typing.shapes import SymDim
from .base import SolverOptions, SolverResult, SolverStatus


@dataclass(frozen=True)
class OracleCompileRequest:
    solver_name: str
    fun: Callable[..., Any]
    flat_layout: FlatLayout
    sym_dims: tuple[SymDim, ...]
    param_specs: tuple[BufferSpec, ...]
    dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None
    static_argnums: tuple[int, ...]
    static_argnames: tuple[str, ...]
    static_values: dict[str, Any]
    options: SolverOptions
    required_oracles: tuple[str, ...]
    has_bounds: bool = False
    eq_fun: Callable[..., Any] | None = None
    ineq_fun: Callable[..., Any] | None = None
    sample_params: Any = None
    sample_args: tuple[Any, ...] = ()
    static_arg_positions: tuple[int, ...] = ()
    solver_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NativeSolveOutput:
    x_flat: np.ndarray
    value: float
    grad_norm: float
    constraint_violation: float
    num_iters: int
    num_fev: int
    status: SolverStatus
    converged: bool
    python_callbacks: int = 0
    ffi_calls: int = 1
    execution_mode: str = "native_fused"


@runtime_checkable
class NativeSolverRunner(Protocol):
    def __call__(
        self,
        x0_flat: np.ndarray,
        extra_args: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        bounds_flat: tuple[np.ndarray, np.ndarray] | None,
        options: SolverOptions,
        /,
    ) -> NativeSolveOutput: ...


@dataclass
class CompiledOracle:
    bundle: OracleBundle
    native_runner: NativeSolverRunner | None = None


@runtime_checkable
class OracleCompiler(Protocol):
    def __call__(self, request: OracleCompileRequest, /) -> CompiledOracle | OracleBundle: ...


@dataclass
class SolverPlan:
    flat_layout: FlatLayout
    sym_dims: tuple[SymDim, ...]
    param_specs: tuple[BufferSpec, ...]
    static_arg_positions: tuple[int, ...]
    bundle: OracleBundle | None
    native_runner: NativeSolverRunner | None
    cache_key: tuple[Any, ...]
    batch_sym: SymDim | None = None


def pack_bounds(
    bounds: tuple[Any, Any] | None,
    flat_layout: FlatLayout,
    dim_values: dict[SymDim, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    if bounds is None:
        return None
    lb_spec, ub_spec = bounds
    n = flat_layout.total_elems(dim_values)
    dt = flat_layout.dtype

    def pack_one(spec: Any, default_fill: float) -> np.ndarray:
        if spec is None:
            return np.full(n, default_fill, dtype=dt)
        if isinstance(spec, (int, float, np.generic)):
            return np.full(n, float(spec), dtype=dt)
        if isinstance(spec, np.ndarray) and spec.ndim == 0:
            return np.full(n, float(spec), dtype=dt)
        leaves, td = tree_flatten(spec)
        if td != flat_layout.treedef:
            if flat_layout.treedef.kind == "leaf" and not isinstance(spec, dict):
                arr = np.broadcast_to(
                    np.asarray(spec, dtype=dt),
                    flat_layout.blocks[0].shape.concrete(dim_values),
                )
                return np.ascontiguousarray(arr.reshape(-1), dtype=dt)
            raise VectroShapeError("Bounds PyTree structure mismatch with decision variables")
        out = np.empty(n, dtype=dt)
        for block, leaf in zip(flat_layout.blocks, leaves):
            start = block.offset_expr.eval(dim_values)
            length = block.size_expr.eval(dim_values)
            if length == 0:
                continue
            if leaf is None:
                out[start : start + length] = default_fill
            else:
                arr = np.broadcast_to(
                    np.asarray(leaf, dtype=dt), block.shape.concrete(dim_values)
                )
                out[start : start + length] = arr.reshape(-1)
        return out

    lb = pack_one(lb_spec, -np.inf)
    ub = pack_one(ub_spec, np.inf)
    if np.any(lb > ub):
        raise VectroBoundsError("Lower bound exceeds upper bound")
    return lb, ub


def run_native_if_available(
    plan: SolverPlan,
    x0_flat: np.ndarray,
    extra_args: tuple[np.ndarray, ...],
    dim_values: dict[SymDim, int],
    bounds_flat: tuple[np.ndarray, np.ndarray] | None,
    options: SolverOptions,
    compile_count: int,
) -> SolverResult | None:
    if plan.native_runner is None or options.backend != "llvm":
        return None
    out = plan.native_runner(x0_flat, extra_args, dim_values, bounds_flat, options)
    params = plan.flat_layout.unpack(
        np.asarray(out.x_flat, dtype=plan.flat_layout.dtype), dim_values
    )
    return SolverResult(
        params=params,
        value=float(out.value),
        grad_norm=float(out.grad_norm),
        constraint_violation=float(out.constraint_violation),
        num_iters=int(out.num_iters),
        num_fev=int(out.num_fev),
        status=out.status,
        converged=bool(out.converged),
        compile_count=compile_count,
        python_callbacks=int(out.python_callbacks),
        ffi_calls=int(out.ffi_calls),
        execution_mode=str(out.execution_mode),
    )


def plan_matches_runtime(
    plan: SolverPlan,
    meta_prefix: tuple[Any, ...],
    treedef: PyTreeDef,
    param_arrs: Sequence[np.ndarray],
    extra_arrs: Sequence[np.ndarray],
) -> bool:
    if len(plan.cache_key) < 9:
        return False
    if (
        plan.cache_key[0] != meta_prefix[0]
        or plan.cache_key[1] != meta_prefix[1]
        or plan.cache_key[2] != meta_prefix[2]
        or plan.cache_key[3] != treedef
        or plan.cache_key[6] != meta_prefix[3]
        or plan.cache_key[7] != meta_prefix[4]
        or plan.cache_key[8] != meta_prefix[5]
    ):
        return False
    if len(param_arrs) != len(plan.flat_layout.blocks) or len(extra_arrs) != len(plan.param_specs):
        return False
    dim_values: dict[SymDim, int] = {}
    for arr, blk in zip(param_arrs, plan.flat_layout.blocks):
        if arr.dtype != blk.dtype or arr.ndim != blk.shape.ndim:
            return False
        for length, dim in zip(arr.shape, blk.shape.dims):
            if isinstance(dim, SymDim):
                prev = dim_values.get(dim)
                if prev is not None and prev != length:
                    return False
                dim_values[dim] = int(length)
            elif length != dim:
                return False
    for arr, spec in zip(extra_arrs, plan.param_specs):
        if arr.dtype != spec.dtype or arr.ndim != spec.shape.ndim:
            return False
        for length, dim in zip(arr.shape, spec.shape.dims):
            if isinstance(dim, SymDim):
                prev = dim_values.get(dim)
                if prev is not None and prev != length:
                    return False
                dim_values[dim] = int(length)
            elif length != dim:
                return False
    return True


def extract_dims(
    flat_layout: FlatLayout,
    param_specs: tuple[BufferSpec, ...],
    params_tree: Any,
    extra_args: Sequence[np.ndarray],
) -> dict[SymDim, int]:
    leaves, treedef = tree_flatten(params_tree)
    if treedef != flat_layout.treedef:
        raise VectroShapeError("Decision variable PyTree mismatch")
    if len(extra_args) != len(param_specs):
        raise VectroShapeError(f"Expected {len(param_specs)} runtime args, got {len(extra_args)}")
    dim_values: dict[SymDim, int] = {}
    pairs = [
        (f"Decision leaf {b.index}", b.shape, b.dtype, np.asarray(lf))
        for b, lf in zip(flat_layout.blocks, leaves)
    ] + [(f"Arg {s.name!r}", s.shape, s.dtype, a) for s, a in zip(param_specs, extra_args)]
    for label, shape, dtype, arr in pairs:
        if arr.ndim != shape.ndim:
            raise VectroShapeError(f"{label} ndim mismatch: {arr.ndim} vs {shape.ndim}")
        if arr.dtype != dtype:
            raise VectroTypeError(f"{label} dtype mismatch: {arr.dtype} vs {dtype}")
        for axis, dim in enumerate(shape.dims):
            length = int(arr.shape[axis])
            if isinstance(dim, SymDim):
                if dim in dim_values and dim_values[dim] != length:
                    raise VectroShapeError(
                        f"Inconsistent dynamic dim {dim.name}: {dim_values[dim]} vs {length}"
                    )
                dim_values[dim] = length
            elif length != dim:
                raise VectroShapeError(
                    f"{label} static dim mismatch on axis {axis}: {length} vs {dim}"
                )
    return dim_values


__all__ = [
    "OracleCompileRequest",
    "NativeSolveOutput",
    "NativeSolverRunner",
    "CompiledOracle",
    "OracleCompiler",
    "SolverPlan",
    "pack_bounds",
    "run_native_if_available",
    "plan_matches_runtime",
    "extract_dims",
]
