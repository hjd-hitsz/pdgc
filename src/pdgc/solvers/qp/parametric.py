from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ...compiler.ir.kernel_ir import BufferSpec
from ...compiler.passes.qp_structure import (
    QPDensePlan,
    QPSparsePlan,
    discover_sparse_qp_structure,
)
from ...compiler.runtime.cache import ShapePolyCache, freeze_static_value
from ...exceptions import PDGCCompileError, PDGCShapeError
from ...frontend.tracer.trace import trace_function
from ...typing.dtypes import is_float_dtype, validate_dtype
from ...typing.pytree import FlatLayout, tree_flatten
from ...typing.shapes import SymDim
from ..protocol import extract_dims, pack_bounds
from ._parametric_plan import (
    ParametricQPPlan,
    build_leaf_trace_spec,
    plan_matches_parametric,
    resolve_qp_options,
)
from ._parametric_runners import (
    build_dense_fused_runner,
    build_sparse_fused_runner,
    build_zero_symbolic_fused_runner,
)
from .types import QPOptions, QPResult, QPWarmStart


class ParametricQP:
    def __init__(
        self,
        obj_fun: Callable[..., Any],
        *,
        eq_fun: Callable[..., Any] | None = None,
        ineq_fun: Callable[..., Any] | None = None,
        ineq_bounds: tuple[Any, Any] | None = None,
        bounds: tuple[Any, Any] | None = None,
        options: QPOptions | None = None,
        max_outer: int | None = None,
        max_inner: int | None = None,
        eps_abs: float | None = None,
        eps_rel: float | None = None,
        sigma_init: float | None = None,
        rho_init: float | None = None,
        delta_init: float | None = None,
        ruiz_iters: int | None = None,
        linear_solver: str | None = None,
        backend: str | None = None,
        dynamic_axes: Mapping[Any, Any] | None = None,
        static_argnums: tuple[int, ...] = (),
        static_argnames: tuple[str, ...] = (),
        normal_fold_max_dim: int = 16,
    ) -> None:
        if ineq_bounds is not None:
            if ineq_fun is None:
                raise ValueError("ineq_bounds requires ineq_fun")
            if not isinstance(ineq_bounds, tuple) or len(ineq_bounds) != 2:
                raise ValueError("ineq_bounds must be a 2-tuple (l, u)")
        if bounds is not None and (not isinstance(bounds, tuple) or len(bounds) != 2):
            raise ValueError("bounds must be a 2-tuple (lb, ub)")
        if normal_fold_max_dim < 0:
            raise ValueError("normal_fold_max_dim must be >= 0")

        self.obj_fun = obj_fun
        self.eq_fun = eq_fun
        self.ineq_fun = ineq_fun
        self.ineq_bounds = ineq_bounds
        self.bounds = bounds
        self.options = resolve_qp_options(
            options,
            {
                "max_outer": max_outer,
                "max_inner": max_inner,
                "eps_abs": eps_abs,
                "eps_rel": eps_rel,
                "sigma_init": sigma_init,
                "rho_init": rho_init,
                "delta_init": delta_init,
                "ruiz_iters": ruiz_iters,
                "linear_solver": linear_solver,
                "backend": backend,
            },
        )
        self.dynamic_axes = dict(dynamic_axes) if dynamic_axes is not None else None
        self.static_argnums = tuple(static_argnums)
        self.static_argnames = tuple(static_argnames)
        self.normal_fold_max_dim = int(normal_fold_max_dim)
        self.cache: ShapePolyCache[ParametricQPPlan] = ShapePolyCache(max_entries=16)
        self._compile_lock = threading.RLock()
        try:
            self._param_names = tuple(inspect.signature(obj_fun).parameters.keys())
        except (TypeError, ValueError):
            self._param_names = ()

    def _split_runtime_args(
        self,
        sample_x: Any,
        args: tuple[Any, ...],
    ) -> tuple[
        Any, list[np.ndarray], list[np.ndarray], tuple[int, ...], tuple[tuple[str, Any], ...]
    ]:
        x_leaves, treedef = tree_flatten(sample_x)
        x_arrs = [np.asarray(lf) for lf in x_leaves]
        for arr in x_arrs:
            dt = validate_dtype(arr.dtype)
            if not is_float_dtype(dt):
                raise PDGCCompileError(f"ParametricQP decision variables must be float, got {dt}")
        extra_arrs: list[np.ndarray] = []
        static_pos: list[int] = []
        static_vals: dict[str, Any] = {}
        num_types = (np.ndarray, np.generic, int, float, bool)
        for idx, arg in enumerate(args):
            pos = idx + 1
            nm = self._param_names[pos] if pos < len(self._param_names) else f"arg_{pos}"
            is_st = pos in self.static_argnums or nm in self.static_argnames
            if not is_st and not isinstance(arg, (np.ndarray, np.generic, tuple, list, dict)):
                is_st = True
            if is_st:
                static_pos.append(pos)
                static_vals[nm] = freeze_static_value(arg)
                continue
            a_leaves, _ = tree_flatten(arg)
            if not all(isinstance(lf, num_types) for lf in a_leaves):
                static_pos.append(pos)
                static_vals[nm] = freeze_static_value(arg)
                continue
            for lf in a_leaves:
                arr = np.asarray(lf)
                validate_dtype(arr.dtype)
                extra_arrs.append(arr)
        return treedef, x_arrs, extra_arrs, tuple(static_pos), tuple(sorted(static_vals.items()))

    def compile(self, sample_x: Any, *args: Any) -> ParametricQPPlan:
        treedef, x_arrs, extra_arrs, static_pos, static_items = self._split_runtime_args(
            sample_x, args
        )
        meta = (
            self.options.backend,
            self.options.linear_solver,
            self.normal_fold_max_dim,
            static_pos,
            static_items,
        )
        for cand in self.cache.values():
            if plan_matches_parametric(cand, meta, treedef, x_arrs, extra_arrs):
                hit = self.cache.get(cand.cache_key)
                if hit is not None:
                    return hit

        with self._compile_lock:
            for cand in self.cache.values():
                if plan_matches_parametric(cand, meta, treedef, x_arrs, extra_arrs):
                    hit = self.cache.get(cand.cache_key)
                    if hit is not None:
                        return hit

            sym_table: dict[str, SymDim] = {}
            trace_dyn: dict[int | str, Any] = {}
            p0_nm = self._param_names[0] if self._param_names else None
            p0_raw = None
            if self.dynamic_axes is not None:
                if 0 in self.dynamic_axes:
                    p0_raw = self.dynamic_axes[0]
                elif p0_nm is not None and p0_nm in self.dynamic_axes:
                    p0_raw = self.dynamic_axes[p0_nm]
            trace_dyn[0] = build_leaf_trace_spec(sample_x, p0_raw, self.dynamic_axes, sym_table)

            static_set = set(static_pos)
            for idx, arg in enumerate(args):
                pos = idx + 1
                if pos in static_set:
                    continue
                nm = self._param_names[pos] if pos < len(self._param_names) else None
                raw_s = None
                if self.dynamic_axes is not None:
                    if pos in self.dynamic_axes:
                        raw_s = self.dynamic_axes[pos]
                    elif nm is not None and nm in self.dynamic_axes:
                        raw_s = self.dynamic_axes[nm]
                trace_dyn[pos] = build_leaf_trace_spec(arg, raw_s, self.dynamic_axes, sym_table)

            obj_fn, eq_fn, ineq_fn = self.obj_fun, self.eq_fun, self.ineq_fun
            l_in_spec = None if self.ineq_bounds is None else self.ineq_bounds[0]
            u_in_spec = None if self.ineq_bounds is None else self.ineq_bounds[1]
            lx_spec = None if self.bounds is None else self.bounds[0]
            ux_spec = None if self.bounds is None else self.bounds[1]
            lx_call = lx_spec if callable(lx_spec) else None
            ux_call = ux_spec if callable(ux_spec) else None

            def _eval_bound(spec: Any, theta: tuple[Any, ...]) -> Any:
                if spec is None:
                    return None
                return spec(*theta) if callable(spec) else spec

            def combined(x_arg: Any, *theta: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
                return (
                    obj_fn(x_arg, *theta),
                    None if eq_fn is None else eq_fn(x_arg, *theta),
                    None if ineq_fn is None else ineq_fn(x_arg, *theta),
                    _eval_bound(l_in_spec, theta),
                    _eval_bound(u_in_spec, theta),
                    None if lx_call is None else lx_call(*theta),
                    None if ux_call is None else ux_call(*theta),
                )

            program = trace_function(
                combined,
                (sample_x, *args),
                argnums=0,
                dynamic_axes=trace_dyn,
                static_argnums=static_pos,
                static_argnames=(),
            )
            x_specs = tuple(s for s in program.inputs if s.argpos == 0)
            extra_specs = tuple(s for s in program.inputs if s.argpos != 0)
            flat_layout = FlatLayout.from_specs(
                treedef, [s.shape for s in x_specs], [s.dtype for s in x_specs]
            )
            param_specs = tuple(BufferSpec(s.name, s.shape, s.dtype) for s in extra_specs)
            x_ids = tuple(s.node_id for s in x_specs)
            theta_ids = tuple(s.node_id for s in extra_specs)

            f_td, eq_td, in_td, l_td, u_td, lx_td, ux_td = program.out_treedef.children
            if f_td.num_leaves != 1:
                raise PDGCShapeError(
                    f"ParametricQP objective must be scalar, got {f_td.num_leaves}"
                )
            outs = program.output_ids
            cur = 0
            f_id = outs[cur]
            cur += 1
            eq_ids = outs[cur : cur + eq_td.num_leaves]
            cur += eq_td.num_leaves
            ineq_ids = outs[cur : cur + in_td.num_leaves]
            cur += in_td.num_leaves
            l_ids = outs[cur : cur + l_td.num_leaves] if l_td.num_leaves > 0 else None
            cur += l_td.num_leaves
            u_ids = outs[cur : cur + u_td.num_leaves] if u_td.num_leaves > 0 else None
            cur += u_td.num_leaves
            lx_ids = outs[cur : cur + lx_td.num_leaves] if lx_td.num_leaves > 0 else None
            cur += lx_td.num_leaves
            ux_ids = outs[cur : cur + ux_td.num_leaves] if ux_td.num_leaves > 0 else None

            qp_plan = discover_sparse_qp_structure(
                program.graph,
                x_ids,
                theta_ids,
                f_id,
                eq_ids,
                ineq_ids,
                flat_layout.dtype,
                l_in_ids=l_ids,
                u_in_ids=u_ids,
                lx_ids=lx_ids,
                ux_ids=ux_ids,
                normal_fold_max_dim=self.normal_fold_max_dim,
                linear_solver=self.options.linear_solver,
            )

            if isinstance(qp_plan, QPDensePlan):
                runner = build_dense_fused_runner(qp_plan, flat_layout)
            elif isinstance(qp_plan, QPSparsePlan):
                runner = build_sparse_fused_runner(qp_plan, flat_layout)
            else:
                runner = build_zero_symbolic_fused_runner(qp_plan, flat_layout)

            cache_key = (
                meta,
                flat_layout.treedef,
                tuple((b.shape, b.dtype) for b in flat_layout.blocks),
                tuple((p.shape, p.dtype) for p in param_specs),
            )
            compiled = ParametricQPPlan(
                structure_kind=qp_plan.structure_kind,
                plan=qp_plan,
                flat_layout=flat_layout,
                sym_dims=program.sym_dims,
                param_specs=param_specs,
                static_arg_positions=static_pos,
                cache_key=cache_key,
                runner=runner,
            )
            return self.cache.put(cache_key, compiled)

    def run(
        self,
        init_x: Any,
        *args: Any,
        warm_start: QPWarmStart | None = None,
    ) -> QPResult:
        plan = self.compile(init_x, *args)
        static_set = set(plan.static_arg_positions)
        extra_list: list[np.ndarray] = []
        for idx, arg in enumerate(args):
            if (idx + 1) in static_set:
                continue
            leaves, _ = tree_flatten(arg)
            for lf in leaves:
                extra_list.append(np.ascontiguousarray(np.asarray(lf)))
        extra_args = tuple(extra_list)
        dim_values = extract_dims(plan.flat_layout, plan.param_specs, init_x, extra_args)
        x0_flat = plan.flat_layout.pack(init_x, dim_values)
        n = int(x0_flat.size)
        dt = plan.flat_layout.dtype

        if self.bounds is None:
            bounds_const = (np.full(n, -np.inf, dtype=dt), np.full(n, np.inf, dtype=dt))
        else:
            lb_spec, ub_spec = self.bounds
            lb_c, ub_c = callable(lb_spec), callable(ub_spec)
            if lb_c and ub_c:
                bounds_const = (np.full(n, -np.inf, dtype=dt), np.full(n, np.inf, dtype=dt))
            elif not lb_c and not ub_c:
                packed = pack_bounds((lb_spec, ub_spec), plan.flat_layout, dim_values)
                assert packed is not None
                bounds_const = packed
            elif lb_c:
                packed = pack_bounds((None, ub_spec), plan.flat_layout, dim_values)
                assert packed is not None
                bounds_const = packed
            else:
                packed = pack_bounds((lb_spec, None), plan.flat_layout, dim_values)
                assert packed is not None
                bounds_const = packed

        return plan.runner(
            x0_flat,
            extra_args,
            dim_values,
            bounds_const,
            self.options,
            warm_start,
            self.cache.stats.compiles,
        )

    solve = run


__all__ = ["ParametricQPPlan", "ParametricQP"]
