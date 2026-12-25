from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ...compiler.runtime.abi import CompiledKernel
from ...typing.pytree import tree_flatten
from ...typing.shapes import SymDim
from .._bridge_graphs import has_python_custom_op
from ..unconstrained.oracle import (
    ScalarOracle,
    SolverPlan,
    call_with_argnum,
    invoke_compiled_kernel,
)


def flatten_constraint_values(raw: Any, dtype: np.dtype) -> np.ndarray:
    if raw is None:
        return np.empty(0, dtype=dtype)
    leaves, _ = tree_flatten(raw)
    if not leaves:
        return np.empty(0, dtype=dtype)
    parts: list[np.ndarray] = []
    for leaf in leaves:
        arr = np.asarray(leaf, dtype=dtype).reshape(-1)
        if arr.size > 0:
            parts.append(arr)
    if not parts:
        return np.empty(0, dtype=dtype)
    if len(parts) == 1:
        return np.ascontiguousarray(parts[0], dtype=dtype)
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=dtype)


class ConstraintOracle:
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
        hess_fun: Callable[..., Any] | None = None,
        eq_fun: Callable[..., Any] | None = None,
        ineq_fun: Callable[..., Any] | None = None,
        eq_jac_fun: Callable[..., Any] | None = None,
        ineq_jac_fun: Callable[..., Any] | None = None,
    ) -> None:
        self.plan = plan
        self.args = args
        self.extra_arrays = extra_arrays
        self.dim_values = dim_values
        self.argnums = argnums
        self.eq_fun = eq_fun
        self.ineq_fun = ineq_fun
        self.eq_jac_fun = eq_jac_fun
        self.ineq_jac_fun = ineq_jac_fun
        self.obj = ScalarOracle(
            plan,
            fun,
            args,
            extra_arrays,
            dim_values,
            argnums=argnums,
            grad_fun=grad_fun,
            value_and_grad_fun=value_and_grad_fun,
            hess_fun=hess_fun,
        )
        self.extra_fev = 0
        self.extra_callbacks = 0
        self.extra_ffi_calls = 0

    @property
    def nfev(self) -> int:
        return self.obj.nfev + self.extra_fev

    @property
    def python_callbacks(self) -> int:
        return self.obj.python_callbacks + self.extra_callbacks

    @property
    def ffi_calls(self) -> int:
        return self.obj.ffi_calls + self.extra_ffi_calls

    def f(self, x_flat: np.ndarray) -> float:
        return self.obj.f(x_flat)

    def fg(self, x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        return self.obj.fg(x_flat)

    def _eval_con_kernel(
        self, kernel: CompiledKernel, x_flat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        dt = self.plan.flat_layout.dtype
        n = x_flat.size
        self.extra_ffi_calls += 1
        if has_python_custom_op(kernel.kernel_ir):
            self.extra_callbacks += 1
        outs = invoke_compiled_kernel(
            kernel,
            self.plan.flat_layout,
            x_flat,
            (),
            self.extra_arrays,
            self.dim_values,
        )
        n_blk = len(self.plan.flat_layout.blocks)
        out_specs = kernel.kernel_ir.outputs
        if len(outs) < 1 + n_blk:
            return flatten_constraint_values(outs, dt), None
        if len(outs) == 2 and n_blk == 1:
            val = flatten_constraint_values(outs[0], dt)
            j_arr = np.asarray(outs[1], dtype=dt)
            blk0 = self.plan.flat_layout.blocks[0]
            if out_specs[0].shape.batch_dims == () and blk0.shape.batch_dims != ():
                b_nd = len(blk0.shape.batch_dims)
                r_nd = len(out_specs[0].shape.inner_shape)
                perm = (*range(b_nd, b_nd + r_nd), *range(b_nd), *range(b_nd + r_nd, j_arr.ndim))
                j_arr = np.transpose(j_arr, perm)
            return val, j_arr.reshape(val.size, n)
        if len(outs) % (1 + n_blk) != 0:
            return flatten_constraint_values(outs, dt), None
        n_r = len(outs) // (1 + n_blk)
        r_outs = outs[:n_r]
        val = flatten_constraint_values(r_outs, dt)
        m = val.size
        if m == 0 or n == 0:
            return val, np.empty((m, n), dtype=dt)
        jac = np.empty((m, n), dtype=dt)
        row_cur = 0
        for b_idx in range(n_r):
            m_b = int(np.asarray(r_outs[b_idx]).size)
            if m_b == 0:
                continue
            col_cur = 0
            r_spec = out_specs[b_idx]
            for k_idx, blk in enumerate(self.plan.flat_layout.blocks):
                n_k = blk.size_expr.eval(self.dim_values)
                j_arr = np.asarray(outs[n_r + b_idx * n_blk + k_idx], dtype=dt)
                if r_spec.shape.batch_dims == () and blk.shape.batch_dims != ():
                    b_nd = len(blk.shape.batch_dims)
                    r_nd = len(r_spec.shape.inner_shape)
                    perm = (
                        *range(b_nd, b_nd + r_nd),
                        *range(b_nd),
                        *range(b_nd + r_nd, j_arr.ndim),
                    )
                    j_arr = np.transpose(j_arr, perm)
                jac[row_cur : row_cur + m_b, col_cur : col_cur + n_k] = j_arr.reshape(m_b, n_k)
                col_cur += n_k
            row_cur += m_b
        return val, jac

    def eq(self, x_flat: np.ndarray) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        bundle = self.plan.bundle
        if bundle is not None and bundle.eq_kernel is not None:
            val, _ = self._eval_con_kernel(bundle.eq_kernel, x_flat)
            return val
        if self.eq_fun is None:
            return np.empty(0, dtype=dt)
        self.extra_callbacks += 1
        params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
        return flatten_constraint_values(
            call_with_argnum(self.eq_fun, params, self.args, self.argnums), dt
        )

    def ineq(self, x_flat: np.ndarray) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        bundle = self.plan.bundle
        if bundle is not None and bundle.ineq_kernel is not None:
            val, _ = self._eval_con_kernel(bundle.ineq_kernel, x_flat)
            return val
        if self.ineq_fun is None:
            return np.empty(0, dtype=dt)
        self.extra_callbacks += 1
        params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
        return flatten_constraint_values(
            call_with_argnum(self.ineq_fun, params, self.args, self.argnums), dt
        )

    def eq_and_jac(self, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dt = self.plan.flat_layout.dtype
        n = x_flat.size
        bundle = self.plan.bundle
        if bundle is not None and bundle.eq_kernel is not None:
            val, jac = self._eval_con_kernel(bundle.eq_kernel, x_flat)
            if jac is not None:
                return val, jac
        else:
            val = self.eq(x_flat)

        m = val.size
        if m == 0 or n == 0:
            return val, np.empty((m, n), dtype=dt)
        if self.eq_jac_fun is not None:
            self.extra_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            raw = call_with_argnum(self.eq_jac_fun, params, self.args, self.argnums)
            return val, np.asarray(raw, dtype=dt).reshape(m, n)
        return val, self._fd_jac(self.eq, x_flat, m)

    def ineq_and_jac(self, x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dt = self.plan.flat_layout.dtype
        n = x_flat.size
        bundle = self.plan.bundle
        if bundle is not None and bundle.ineq_kernel is not None:
            val, jac = self._eval_con_kernel(bundle.ineq_kernel, x_flat)
            if jac is not None:
                return val, jac
        else:
            val = self.ineq(x_flat)

        m = val.size
        if m == 0 or n == 0:
            return val, np.empty((m, n), dtype=dt)
        if self.ineq_jac_fun is not None:
            self.extra_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            raw = call_with_argnum(self.ineq_jac_fun, params, self.args, self.argnums)
            return val, np.asarray(raw, dtype=dt).reshape(m, n)
        return val, self._fd_jac(self.ineq, x_flat, m)

    def _fd_jac(
        self, fn: Callable[[np.ndarray], np.ndarray], x_flat: np.ndarray, m: int
    ) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        n = x_flat.size
        eps = float(np.finfo(dt).eps)
        step_scale = eps ** (1.0 / 3.0)
        jac = np.empty((m, n), dtype=dt)
        x_work = x_flat.copy()
        for j in range(n):
            xj = float(x_flat[j])
            h = step_scale * max(1.0, abs(xj))
            x_work[j] = xj + h
            vp = fn(x_work)
            x_work[j] = xj - h
            vm = fn(x_work)
            x_work[j] = xj
            jac[:, j] = (vp - vm) / (2.0 * h)
        return jac

    def alm_fg(
        self,
        x_flat: np.ndarray,
        lam_eq: np.ndarray,
        lam_ineq: np.ndarray,
        rho: float,
    ) -> tuple[float, np.ndarray]:
        dt = self.plan.flat_layout.dtype
        bundle = self.plan.bundle
        if bundle is not None and bundle.alm_fg_kernel is not None:
            self.extra_fev += 1
            self.extra_ffi_calls += 1
            if has_python_custom_op(bundle.alm_fg_kernel.kernel_ir):
                self.extra_callbacks += 1
            n_blk = len(self.plan.flat_layout.blocks)
            in_specs = bundle.alm_fg_kernel.kernel_ir.inputs
            lam_sh = in_specs[n_blk].shape.concrete(self.dim_values)
            mu_sh = in_specs[n_blk + 1].shape.concrete(self.dim_values)
            rho_arr = np.asarray(rho, dtype=dt)
            outs = invoke_compiled_kernel(
                bundle.alm_fg_kernel,
                self.plan.flat_layout,
                x_flat,
                (
                    np.ascontiguousarray(lam_eq, dtype=dt).reshape(lam_sh),
                    np.ascontiguousarray(lam_ineq, dtype=dt).reshape(mu_sh),
                    rho_arr,
                ),
                self.extra_arrays,
                self.dim_values,
            )
            val = float(np.asarray(outs[0]).reshape(-1)[0])
            if len(outs) == 2:
                grad = np.ascontiguousarray(np.asarray(outs[1], dtype=dt).reshape(-1))
            else:
                grad = np.ascontiguousarray(
                    np.concatenate([np.asarray(o, dtype=dt).reshape(-1) for o in outs[1:]]),
                    dtype=dt,
                )
            return val, grad

        val, grad = self.fg(x_flat)
        if lam_eq.size > 0:
            h_val, j_eq = self.eq_and_jac(x_flat)
            if h_val.size > 0:
                val += float(np.dot(lam_eq, h_val)) + 0.5 * rho * float(np.dot(h_val, h_val))
                grad = grad + j_eq.T @ (lam_eq + rho * h_val)
        if lam_ineq.size > 0:
            c_val, j_ineq = self.ineq_and_jac(x_flat)
            if c_val.size > 0:
                shifted = np.maximum(0.0, lam_ineq + rho * c_val)
                val += (0.5 / rho) * float(np.dot(shifted, shifted) - np.dot(lam_ineq, lam_ineq))
                grad = grad + j_ineq.T @ shifted
        return val, grad


__all__ = ["flatten_constraint_values", "ConstraintOracle"]
