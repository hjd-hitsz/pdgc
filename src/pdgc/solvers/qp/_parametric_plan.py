from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...compiler.ir.kernel_ir import BufferSpec
from ...compiler.passes.qp_structure import (
    QPBandedPlan,
    QPChainPlan,
    QPDensePlan,
    QPSparsePlan,
)
from ...exceptions import PDGCCompileError, PDGCShapeError
from ...typing.pytree import FlatLayout
from ...typing.shapes import SymDim
from .types import QPOptions, QPResult


@dataclass
class ParametricQPPlan:
    structure_kind: str
    plan: QPDensePlan | QPBandedPlan | QPSparsePlan | QPChainPlan
    flat_layout: FlatLayout
    sym_dims: tuple[SymDim, ...]
    param_specs: tuple[BufferSpec, ...]
    static_arg_positions: tuple[int, ...]
    cache_key: tuple[Any, ...]
    runner: Callable[..., QPResult]

    def kkt_dim(self, dim_values: Mapping[SymDim | str, int]) -> int:
        by_name: dict[str, SymDim] = {}
        for s in (*self.sym_dims, *self.plan.sym_dims):
            by_name[s.name] = s
        resolved: dict[SymDim, int] = {}
        for k, v in dim_values.items():
            if isinstance(k, SymDim):
                resolved[k] = int(v)
            elif k in by_name:
                resolved[by_name[k]] = int(v)
        if (
            isinstance(self.plan, QPChainPlan)
            and self.plan.t_dim in resolved
            and self.plan.tp1_dim not in resolved
        ):
            resolved[self.plan.tp1_dim] = resolved[self.plan.t_dim] + 1
        return self.plan.kkt_dim(resolved)

    @property
    def half_bandwidth(self) -> int | None:
        return self.plan.half_bandwidth if isinstance(self.plan, QPBandedPlan) else None

    @property
    def p_is_const(self) -> bool:
        return self.plan.p_is_const

    @property
    def a_is_const(self) -> bool:
        return self.plan.a_is_const

    @property
    def n_local_ineq_terms(self) -> int:
        if isinstance(self.plan, (QPBandedPlan, QPSparsePlan)):
            return len(self.plan.local_terms)
        if isinstance(self.plan, QPChainPlan):
            return len(self.plan.ineq_channels)
        return 0

    @property
    def n_saddle_ineq_terms(self) -> int:
        if isinstance(self.plan, QPSparsePlan):
            return sum(1 for t in self.plan.saddle_terms if not t.is_eq)
        return 0

    @property
    def n_saddle_terms(self) -> int:
        if isinstance(self.plan, QPSparsePlan):
            return len(self.plan.saddle_terms)
        return 0


def _is_axis_map(spec: Any) -> bool:
    return isinstance(spec, Mapping) and all(isinstance(k, int) for k in spec.keys())


def build_leaf_trace_spec(
    value: Any,
    explicit_spec: Any,
    dynamic_axes: Mapping[Any, Any] | None,
    sym_table: dict[str, SymDim],
    prefix: str = "",
) -> Any:
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        sub_specs = (
            explicit_spec
            if explicit_spec is not None and isinstance(explicit_spec, (tuple, list))
            else (None,) * len(value)
        )
        items = [
            build_leaf_trace_spec(
                v, s, dynamic_axes, sym_table, f"{prefix}.{i}" if prefix else str(i)
            )
            for i, (v, s) in enumerate(zip(value, sub_specs))
        ]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, dict):
        sub_map = (
            explicit_spec
            if isinstance(explicit_spec, Mapping) and not _is_axis_map(explicit_spec)
            else None
        )
        out_d: dict[Any, Any] = {}
        for k in sorted(value.keys()):
            sub_p = f"{prefix}.{k}" if prefix else str(k)
            sub_s = sub_map.get(k) if sub_map is not None else None
            if sub_s is None and dynamic_axes is not None:
                if sub_p in dynamic_axes:
                    sub_s = dynamic_axes[sub_p]
                elif k in dynamic_axes:
                    sub_s = dynamic_axes[k]
            out_d[k] = build_leaf_trace_spec(value[k], sub_s, dynamic_axes, sym_table, sub_p)
        return out_d

    axis_src = explicit_spec
    if axis_src is None and dynamic_axes is not None and prefix:
        if prefix in dynamic_axes:
            axis_src = dynamic_axes[prefix]
        else:
            tail = prefix.rsplit(".", 1)[-1]
            if tail in dynamic_axes:
                axis_src = dynamic_axes[tail]
    if not axis_src:
        return {}
    if not _is_axis_map(axis_src):
        raise PDGCShapeError(
            f"Expected int-keyed axis map for {prefix or 'leaf'}, got {axis_src!r}"
        )
    out_ax: dict[int, SymDim] = {}
    for ax, raw_sym in axis_src.items():
        if isinstance(raw_sym, SymDim):
            sym_table.setdefault(raw_sym.name, raw_sym)
            out_ax[int(ax)] = raw_sym
        elif isinstance(raw_sym, str):
            out_ax[int(ax)] = sym_table.setdefault(raw_sym, SymDim(raw_sym))
        else:
            raise PDGCShapeError(f"Invalid dynamic axis label {raw_sym!r}")
    return out_ax


def plan_matches_parametric(
    cand: ParametricQPPlan,
    meta: tuple[Any, ...],
    treedef: Any,
    x_arrs: list[np.ndarray],
    extra_arrs: list[np.ndarray],
) -> bool:
    if cand.cache_key[0] != meta or cand.cache_key[1] != treedef:
        return False
    if len(x_arrs) != len(cand.flat_layout.blocks) or len(extra_arrs) != len(cand.param_specs):
        return False
    dim_values: dict[SymDim, int] = {}
    for arr, blk in zip(x_arrs, cand.flat_layout.blocks):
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
    for arr, spec in zip(extra_arrs, cand.param_specs):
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


def resolve_qp_options(
    options: QPOptions | None,
    overrides: dict[str, Any],
) -> QPOptions:
    present = {k: v for k, v in overrides.items() if v is not None}
    if options is not None:
        if present:
            raise ValueError(
                "Pass either 'options' or individual option keyword arguments, not both"
            )
        out = options
    else:
        out = QPOptions(**present)
    if out.backend != "llvm":
        raise PDGCCompileError(f"ParametricQP requires backend='llvm', got {out.backend!r}")
    return out


__all__ = [
    "ParametricQPPlan",
    "build_leaf_trace_spec",
    "plan_matches_parametric",
    "resolve_qp_options",
]
