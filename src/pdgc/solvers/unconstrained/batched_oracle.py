from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ...typing.pytree import tree_flatten, tree_unflatten
from ...typing.shapes import SymDim
from .._bridge_graphs import has_python_custom_op
from .oracle import call_with_argnum, invoke_compiled_kernel
from .protocol import SolverPlan


class BatchedOracle:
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
        hess_fun: Callable[..., Any] | None = None,
    ) -> None:
        self.plan = plan
        self.fun = fun
        self.args = args
        self.extra_arrays = extra_arrays
        self.dim_values = dim_values
        self.argnums = argnums
        self.grad_fun = grad_fun
        self.hess_fun = hess_fun
        self.batch_size = int(dim_values[plan.batch_sym]) if plan.batch_sym is not None else 0
        self.local_dim = sum(block.shape.inner_size for block in plan.flat_layout.blocks)
        self.nfev = 0
        self.python_callbacks = 0
        self.ffi_calls = 0

    def pack_batch(self, tree: Any) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        if self.batch_size == 0 or self.local_dim == 0:
            return np.empty((self.batch_size, self.local_dim), dtype=dt)
        leaves, _ = tree_flatten(tree)
        cols = [
            np.asarray(leaf, dtype=dt).reshape(self.batch_size, block.shape.inner_size)
            for block, leaf in zip(self.plan.flat_layout.blocks, leaves)
        ]
        return np.ascontiguousarray(np.concatenate(cols, axis=1), dtype=dt)

    def unpack_batch(self, x_batch: np.ndarray) -> Any:
        leaves: list[np.ndarray] = []
        cursor = 0
        for block in self.plan.flat_layout.blocks:
            width = block.shape.inner_size
            shape = block.shape.concrete(self.dim_values)
            leaves.append(x_batch[:, cursor : cursor + width].reshape(shape))
            cursor += width
        return tree_unflatten(self.plan.flat_layout.treedef, leaves)

    def pack_bounds_batch(
        self, bounds_flat: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if bounds_flat is None:
            return None
        lb_tree = self.plan.flat_layout.unpack(bounds_flat[0], self.dim_values)
        ub_tree = self.plan.flat_layout.unpack(bounds_flat[1], self.dim_values)
        return self.pack_batch(lb_tree), self.pack_batch(ub_tree)

    def f_batch(self, x_batch: np.ndarray) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        if self.batch_size == 0:
            return np.empty(0, dtype=dt)
        self.nfev += 1
        bundle = self.plan.bundle
        if bundle is not None and bundle.f_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.f_kernel.kernel_ir):
                self.python_callbacks += 1
            x_flat = self.plan.flat_layout.pack(self.unpack_batch(x_batch), self.dim_values)
            outs = invoke_compiled_kernel(
                bundle.f_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            return np.asarray(outs[0], dtype=dt).reshape(self.batch_size)
        self.python_callbacks += 1
        params = self.unpack_batch(x_batch)
        vals = np.asarray(call_with_argnum(self.fun, params, self.args, self.argnums), dtype=dt)
        return vals.reshape(self.batch_size)

    def fg_batch(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dt = self.plan.flat_layout.dtype
        if self.batch_size == 0:
            return np.empty(0, dtype=dt), np.empty((0, self.local_dim), dtype=dt)
        bundle = self.plan.bundle
        if bundle is not None and bundle.fg_kernel is not None:
            self.nfev += 1
            self.ffi_calls += 1
            if has_python_custom_op(bundle.fg_kernel.kernel_ir):
                self.python_callbacks += 1
            x_flat = self.plan.flat_layout.pack(self.unpack_batch(x_batch), self.dim_values)
            outs = invoke_compiled_kernel(
                bundle.fg_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            f_vals = np.asarray(outs[0], dtype=dt).reshape(self.batch_size)
            if len(outs) == 2:
                g_flat = np.asarray(outs[1], dtype=dt).reshape(-1)
            else:
                g_flat = np.concatenate([np.asarray(o, dtype=dt).reshape(-1) for o in outs[1:]])
            g_tree = self.plan.flat_layout.unpack(g_flat, self.dim_values)
            return f_vals, self.pack_batch(g_tree)

        f_vals = self.f_batch(x_batch)
        if self.grad_fun is not None:
            self.python_callbacks += 1
            params = self.unpack_batch(x_batch)
            g_tree = call_with_argnum(self.grad_fun, params, self.args, self.argnums)
            return f_vals, self.pack_batch(g_tree)

        eps = float(np.finfo(dt).eps)
        step_scale = eps ** (1.0 / 3.0)
        grad = np.empty((self.batch_size, self.local_dim), dtype=dt)
        x_work = x_batch.copy()
        for j in range(self.local_dim):
            col = x_batch[:, j]
            h = step_scale * np.maximum(1.0, np.abs(col))
            x_work[:, j] = col + h
            fp = self.f_batch(x_work)
            x_work[:, j] = col - h
            fm = self.f_batch(x_work)
            x_work[:, j] = col
            grad[:, j] = (fp - fm) / (2.0 * h)
        return f_vals, grad

    def hess_batch(self, x_batch: np.ndarray) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        n = self.local_dim
        if self.batch_size == 0 or n == 0:
            return np.empty((self.batch_size, n, n), dtype=dt)
        if self.hess_fun is not None:
            self.python_callbacks += 1
            params = self.unpack_batch(x_batch)
            raw = np.asarray(
                call_with_argnum(self.hess_fun, params, self.args, self.argnums), dtype=dt
            )
            return raw.reshape(self.batch_size, n, n)

        eps = float(np.finfo(dt).eps)
        has_analytic = (
            (self.plan.bundle is not None and self.plan.bundle.fg_kernel is not None)
            or self.grad_fun is not None
        )
        step_scale = eps ** (1.0 / 3.0) if has_analytic else eps**0.25
        hess = np.empty((self.batch_size, n, n), dtype=dt)
        x_work = x_batch.copy()
        for j in range(n):
            col = x_batch[:, j]
            h = step_scale * np.maximum(1.0, np.abs(col))
            x_work[:, j] = col + h
            _, gp = self.fg_batch(x_work)
            x_work[:, j] = col - h
            _, gm = self.fg_batch(x_work)
            x_work[:, j] = col
            hess[:, :, j] = (gp - gm) / (2.0 * h[:, None])
        return 0.5 * (hess + np.swapaxes(hess, -1, -2))


__all__ = ["BatchedOracle"]
