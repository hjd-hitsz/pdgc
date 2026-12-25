from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ...compiler.runtime.abi import CompiledKernel
from ...typing.pytree import FlatLayout, tree_flatten
from ...typing.shapes import SymDim
from .._bridge_graphs import has_python_custom_op
from .plan import (
    CompiledOracle,
    NativeSolveOutput,
    NativeSolverRunner,
    OracleCompiler,
    OracleCompileRequest,
    SolverPlan,
    build_solver_plan,
    extract_runtime_inputs,
    normalize_dynamic_axes,
    pack_bounds,
    run_native_if_available,
)


def call_with_argnum(
    fn: Callable[..., Any],
    params: Any,
    args: tuple[Any, ...],
    argnums: int | Sequence[int],
) -> Any:
    if isinstance(argnums, int) and argnums == 0:
        return fn(params, *args)
    if isinstance(argnums, int):
        full = list(args)
        full.insert(argnums, params)
        return fn(*full)
    return fn(params, *args)


def invoke_compiled_kernel(
    kernel: CompiledKernel,
    flat_layout: FlatLayout,
    x_flat: np.ndarray,
    extra_vectors: tuple[np.ndarray, ...],
    extra_args: tuple[np.ndarray, ...],
    dim_values: dict[SymDim, int],
) -> tuple[np.ndarray, ...]:
    n_other = len(extra_vectors) + len(extra_args)
    if len(kernel.kernel_ir.inputs) == 1 + n_other:
        shape0 = kernel.kernel_ir.inputs[0].shape.concrete(dim_values)
        x_buf = np.ascontiguousarray(x_flat.reshape(shape0))
        inputs = [x_buf, *extra_vectors, *extra_args]
    else:
        tree = flat_layout.unpack(x_flat, dim_values)
        leaves, _ = tree_flatten(tree)
        inputs = [np.ascontiguousarray(np.asarray(lf)) for lf in leaves]
        inputs.extend(extra_vectors)
        inputs.extend(extra_args)
    return kernel.call(inputs, dim_values)


class ScalarOracle:
    def __init__(
        self,
        plan: SolverPlan,
        fun: Callable[..., Any],
        args: tuple[Any, ...],
        extra_arrays: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        *,
        argnums: int | Sequence[int] = 0,
        grad_fun: Callable[..., Any] | None = None,
        value_and_grad_fun: Callable[..., Any] | None = None,
        hvp_fun: Callable[..., Any] | None = None,
        hess_fun: Callable[..., Any] | None = None,
    ) -> None:
        self.plan = plan
        self.fun = fun
        self.args = args
        self.extra_arrays = extra_arrays
        self.dim_values = dim_values
        self.argnums = argnums
        self.grad_fun = grad_fun
        self.value_and_grad_fun = value_and_grad_fun
        self.hvp_fun = hvp_fun
        self.hess_fun = hess_fun
        self.nfev = 0
        self.python_callbacks = 0
        self.ffi_calls = 0

    def f(self, x_flat: np.ndarray) -> float:
        self.nfev += 1
        bundle = self.plan.bundle
        if bundle is not None and bundle.f_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.f_kernel.kernel_ir):
                self.python_callbacks += 1
            outs = invoke_compiled_kernel(
                bundle.f_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            return float(np.asarray(outs[0]).reshape(-1)[0])
        if bundle is not None and bundle.fg_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.fg_kernel.kernel_ir):
                self.python_callbacks += 1
            outs = invoke_compiled_kernel(
                bundle.fg_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            return float(np.asarray(outs[0]).reshape(-1)[0])
        self.python_callbacks += 1
        params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
        return float(np.asarray(call_with_argnum(self.fun, params, self.args, self.argnums)))

    def fg(self, x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        bundle = self.plan.bundle
        if bundle is not None and bundle.fg_kernel is not None:
            self.nfev += 1
            self.ffi_calls += 1
            if has_python_custom_op(bundle.fg_kernel.kernel_ir):
                self.python_callbacks += 1
            outs = invoke_compiled_kernel(
                bundle.fg_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            val = float(np.asarray(outs[0]).reshape(-1)[0])
            dt = self.plan.flat_layout.dtype
            if len(outs) == 2:
                grad = np.ascontiguousarray(np.asarray(outs[1], dtype=dt).reshape(-1))
            else:
                grad = np.ascontiguousarray(
                    np.concatenate([np.asarray(o, dtype=dt).reshape(-1) for o in outs[1:]]),
                    dtype=dt,
                )
            return val, grad

        if self.value_and_grad_fun is not None:
            self.nfev += 1
            self.python_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            val, grad_tree = call_with_argnum(
                self.value_and_grad_fun, params, self.args, self.argnums
            )
            return float(np.asarray(val)), self.plan.flat_layout.pack(grad_tree, self.dim_values)

        val = self.f(x_flat)
        if self.grad_fun is not None:
            self.python_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            grad_tree = call_with_argnum(self.grad_fun, params, self.args, self.argnums)
            return val, self.plan.flat_layout.pack(grad_tree, self.dim_values)

        dt = self.plan.flat_layout.dtype
        eps = float(np.finfo(dt).eps)
        step_scale = eps ** (1.0 / 3.0)
        n = x_flat.size
        grad = np.empty(n, dtype=dt)
        x_work = x_flat.copy()
        for i in range(n):
            xi = float(x_flat[i])
            h = step_scale * max(1.0, abs(xi))
            x_work[i] = xi + h
            fp = self.f(x_work)
            x_work[i] = xi - h
            fm = self.f(x_work)
            x_work[i] = xi
            grad[i] = (fp - fm) / (2.0 * h)
        return val, grad

    def hvp(self, x_flat: np.ndarray, v_flat: np.ndarray) -> np.ndarray:
        bundle = self.plan.bundle
        if bundle is not None and bundle.hvp_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.hvp_kernel.kernel_ir):
                self.python_callbacks += 1
            dt = self.plan.flat_layout.dtype
            n_blk = len(self.plan.flat_layout.blocks)
            if len(bundle.hvp_kernel.kernel_ir.inputs) == 2 * n_blk + len(self.extra_arrays):
                v_tree = self.plan.flat_layout.unpack(v_flat, self.dim_values)
                v_leaves, _ = tree_flatten(v_tree)
                v_vecs = tuple(np.ascontiguousarray(np.asarray(lf, dtype=dt)) for lf in v_leaves)
            else:
                v_vecs = (np.ascontiguousarray(v_flat, dtype=dt),)
            outs = invoke_compiled_kernel(
                bundle.hvp_kernel,
                self.plan.flat_layout,
                x_flat,
                v_vecs,
                self.extra_arrays,
                self.dim_values,
            )
            if len(outs) == 1:
                return np.ascontiguousarray(np.asarray(outs[0], dtype=dt).reshape(-1))
            return np.ascontiguousarray(
                np.concatenate([np.asarray(o, dtype=dt).reshape(-1) for o in outs]), dtype=dt
            )
        if self.hvp_fun is not None:
            self.python_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            vec = self.plan.flat_layout.unpack(v_flat, self.dim_values)
            out_tree = self.hvp_fun(params, vec, *self.args)
            return self.plan.flat_layout.pack(out_tree, self.dim_values)
        if self.hess_fun is not None:
            return self.hess(x_flat) @ v_flat

        v_norm = float(np.linalg.norm(v_flat))
        if v_norm == 0.0:
            return np.zeros_like(v_flat)
        dt = self.plan.flat_layout.dtype
        eps = float(np.finfo(dt).eps)
        has_analytic = (
            (bundle is not None and bundle.fg_kernel is not None)
            or self.grad_fun is not None
            or self.value_and_grad_fun is not None
        )
        h = (eps ** (1.0 / 3.0) if has_analytic else eps**0.25) / v_norm
        _, gp = self.fg(x_flat + h * v_flat)
        _, gm = self.fg(x_flat - h * v_flat)
        return (gp - gm) / (2.0 * h)

    def hess(self, x_flat: np.ndarray) -> np.ndarray:
        n = x_flat.size
        dt = self.plan.flat_layout.dtype
        if n == 0:
            return np.empty((0, 0), dtype=dt)
        if self.hess_fun is not None:
            self.python_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            raw = np.asarray(
                call_with_argnum(self.hess_fun, params, self.args, self.argnums), dtype=dt
            )
            return raw.reshape(n, n)
        h_mat = np.empty((n, n), dtype=dt)
        basis = np.zeros(n, dtype=dt)
        for j in range(n):
            basis[j] = 1.0
            h_mat[:, j] = self.hvp(x_flat, basis)
            basis[j] = 0.0
        return 0.5 * (h_mat + h_mat.T)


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
    "call_with_argnum",
    "invoke_compiled_kernel",
    "ScalarOracle",
]
