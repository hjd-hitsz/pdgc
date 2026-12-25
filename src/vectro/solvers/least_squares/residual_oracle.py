from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

from ...typing.pytree import tree_flatten
from ...typing.shapes import SymDim
from .._bridge_graphs import has_python_custom_op
from ..unconstrained.oracle import SolverPlan, call_with_argnum, invoke_compiled_kernel


def flatten_residual_blocks(raw: Any, dtype: np.dtype) -> np.ndarray:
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


class ResidualOracle:
    def __init__(
        self,
        plan: SolverPlan,
        fun: Callable[..., Any],
        args: tuple[Any, ...],
        extra_arrays: tuple[np.ndarray, ...],
        dim_values: dict[SymDim, int],
        *,
        argnums: int | Sequence[int] = 0,
        jac_fun: Callable[..., Any] | None = None,
        jvp_fun: Callable[..., Any] | None = None,
        vjp_fun: Callable[..., Any] | None = None,
    ) -> None:
        self.plan = plan
        self.fun = fun
        self.args = args
        self.extra_arrays = extra_arrays
        self.dim_values = dim_values
        self.argnums = argnums
        self.jac_fun = jac_fun
        self.jvp_fun = jvp_fun
        self.vjp_fun = vjp_fun
        self.nfev = 0
        self.python_callbacks = 0
        self.ffi_calls = 0

    def r(self, x_flat: np.ndarray) -> np.ndarray:
        self.nfev += 1
        dt = self.plan.flat_layout.dtype
        bundle = self.plan.bundle
        if bundle is not None and bundle.r_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.r_kernel.kernel_ir):
                self.python_callbacks += 1
            outs = invoke_compiled_kernel(
                bundle.r_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            return flatten_residual_blocks(outs, dt)
        if bundle is not None and bundle.rj_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.rj_kernel.kernel_ir):
                self.python_callbacks += 1
            outs = invoke_compiled_kernel(
                bundle.rj_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            n_blk = len(self.plan.flat_layout.blocks)
            n_r = 1 if len(outs) == 2 else len(outs) // (1 + n_blk)
            return flatten_residual_blocks(outs[:n_r], dt)
        self.python_callbacks += 1
        params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
        raw = call_with_argnum(self.fun, params, self.args, self.argnums)
        return flatten_residual_blocks(raw, dt)

    def rj(self, x_flat: np.ndarray) -> tuple[np.ndarray, Any]:
        dt = self.plan.flat_layout.dtype
        n = x_flat.size
        bundle = self.plan.bundle
        if bundle is not None and bundle.rj_kernel is not None:
            self.nfev += 1
            self.ffi_calls += 1
            if has_python_custom_op(bundle.rj_kernel.kernel_ir):
                self.python_callbacks += 1
            outs = invoke_compiled_kernel(
                bundle.rj_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            n_blk = len(self.plan.flat_layout.blocks)
            out_specs = bundle.rj_kernel.kernel_ir.outputs
            if len(outs) == 2 and n_blk == 1:
                r_vec = flatten_residual_blocks(outs[0], dt)
                j_arr = np.asarray(outs[1], dtype=dt)
                blk0 = self.plan.flat_layout.blocks[0]
                if out_specs[0].shape.batch_dims == () and blk0.shape.batch_dims != ():
                    b_nd = len(blk0.shape.batch_dims)
                    r_nd = len(out_specs[0].shape.inner_shape)
                    perm = (
                        *range(b_nd, b_nd + r_nd),
                        *range(b_nd),
                        *range(b_nd + r_nd, j_arr.ndim),
                    )
                    j_arr = np.transpose(j_arr, perm)
                return r_vec, j_arr.reshape(r_vec.size, n)
            n_r = len(outs) // (1 + n_blk)
            r_outs = outs[:n_r]
            r_vec = flatten_residual_blocks(r_outs, dt)
            m = r_vec.size
            if m == 0 or n == 0:
                return r_vec, np.empty((m, n), dtype=dt)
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
            return r_vec, jac

        r_vec = self.r(x_flat)
        m = r_vec.size
        if m == 0 or n == 0:
            return r_vec, np.empty((m, n), dtype=dt)

        if self.jac_fun is not None:
            self.python_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            raw_jac = call_with_argnum(self.jac_fun, params, self.args, self.argnums)
            if sp_sparse.issparse(raw_jac):
                return r_vec, raw_jac.tocsc()
            if isinstance(raw_jac, (tuple, list, dict)):
                leaves, _ = tree_flatten(raw_jac)
                blocks = [
                    lf.tocsc()
                    if sp_sparse.issparse(lf)
                    else np.asarray(lf, dtype=dt).reshape(-1, n)
                    for lf in leaves
                    if (lf.shape[0] > 0 if sp_sparse.issparse(lf) else np.asarray(lf).size > 0)
                ]
                if not blocks:
                    return r_vec, np.empty((0, n), dtype=dt)
                if any(sp_sparse.issparse(b) for b in blocks):
                    return r_vec, sp_sparse.vstack(blocks, format="csc")
                return r_vec, np.vstack(blocks)
            return r_vec, np.asarray(raw_jac, dtype=dt).reshape(m, n)

        if bundle is not None and bundle.jvp_kernel is not None:
            jac = np.empty((m, n), dtype=dt)
            basis = np.zeros(n, dtype=dt)
            for j in range(n):
                basis[j] = 1.0
                jac[:, j] = self.jvp(x_flat, basis)
                basis[j] = 0.0
            return r_vec, jac

        eps = float(np.finfo(dt).eps)
        step_scale = eps ** (1.0 / 3.0)
        jac = np.empty((m, n), dtype=dt)
        x_work = x_flat.copy()
        for j in range(n):
            xj = float(x_flat[j])
            h = step_scale * max(1.0, abs(xj))
            x_work[j] = xj + h
            rp = self.r(x_work)
            x_work[j] = xj - h
            rm = self.r(x_work)
            x_work[j] = xj
            jac[:, j] = (rp - rm) / (2.0 * h)
        return r_vec, jac

    def has_matrix_free(self) -> bool:
        bundle = self.plan.bundle
        has_bundle = (
            bundle is not None and bundle.jvp_kernel is not None and bundle.vjp_kernel is not None
        )
        return has_bundle or (self.jvp_fun is not None and self.vjp_fun is not None)

    def jvp(self, x_flat: np.ndarray, v_flat: np.ndarray) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        bundle = self.plan.bundle
        if bundle is not None and bundle.jvp_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.jvp_kernel.kernel_ir):
                self.python_callbacks += 1
            n_blk = len(self.plan.flat_layout.blocks)
            if len(bundle.jvp_kernel.kernel_ir.inputs) == 2 * n_blk + len(self.extra_arrays):
                v_tree = self.plan.flat_layout.unpack(v_flat, self.dim_values)
                v_leaves, _ = tree_flatten(v_tree)
                v_vecs = tuple(np.ascontiguousarray(np.asarray(lf, dtype=dt)) for lf in v_leaves)
            else:
                v_vecs = (np.ascontiguousarray(v_flat, dtype=dt),)
            outs = invoke_compiled_kernel(
                bundle.jvp_kernel,
                self.plan.flat_layout,
                x_flat,
                v_vecs,
                self.extra_arrays,
                self.dim_values,
            )
            return flatten_residual_blocks(outs, dt)
        if self.jvp_fun is not None:
            self.python_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            vec = self.plan.flat_layout.unpack(v_flat, self.dim_values)
            raw = self.jvp_fun(params, vec, *self.args)
            return flatten_residual_blocks(raw, dt)
        raise RuntimeError("jvp unavailable without jvp_fun or jvp_kernel")

    def vjp(self, x_flat: np.ndarray, u_flat: np.ndarray) -> np.ndarray:
        dt = self.plan.flat_layout.dtype
        bundle = self.plan.bundle
        if bundle is not None and bundle.vjp_kernel is not None:
            self.ffi_calls += 1
            if has_python_custom_op(bundle.vjp_kernel.kernel_ir):
                self.python_callbacks += 1
            n_blk = len(self.plan.flat_layout.blocks)
            in_specs = bundle.vjp_kernel.kernel_ir.inputs
            n_cot = len(in_specs) - n_blk - len(self.extra_arrays)
            if n_cot >= 1 and len(in_specs) == n_blk + n_cot + len(self.extra_arrays):
                cot_vecs: list[np.ndarray] = []
                cursor = 0
                for c_idx in range(n_cot):
                    c_shape = in_specs[n_blk + c_idx].shape.concrete(self.dim_values)
                    c_sz = int(np.prod(c_shape)) if c_shape else 1
                    cot_vecs.append(
                        np.ascontiguousarray(u_flat[cursor : cursor + c_sz], dtype=dt).reshape(
                            c_shape
                        )
                    )
                    cursor += c_sz
                u_tuple = tuple(cot_vecs)
            else:
                u_tuple = (np.ascontiguousarray(u_flat, dtype=dt),)
            outs = invoke_compiled_kernel(
                bundle.vjp_kernel,
                self.plan.flat_layout,
                x_flat,
                u_tuple,
                self.extra_arrays,
                self.dim_values,
            )
            if len(outs) == 1:
                return np.ascontiguousarray(np.asarray(outs[0], dtype=dt).reshape(-1))
            return np.ascontiguousarray(
                np.concatenate([np.asarray(o, dtype=dt).reshape(-1) for o in outs]), dtype=dt
            )
        if self.vjp_fun is not None:
            self.python_callbacks += 1
            params = self.plan.flat_layout.unpack(x_flat, self.dim_values)
            out_tree = self.vjp_fun(params, u_flat, *self.args)
            return self.plan.flat_layout.pack(out_tree, self.dim_values)
        raise RuntimeError("vjp unavailable without vjp_fun or vjp_kernel")

    def normal_equations(
        self, x_flat: np.ndarray, mode: str
    ) -> tuple[np.ndarray, np.ndarray, Any, np.ndarray | None]:
        dt = self.plan.flat_layout.dtype
        n = x_flat.size
        bundle = self.plan.bundle
        if bundle is not None and bundle.gn_kernel is not None and mode in ("dense", "sparse"):
            self.nfev += 1
            self.ffi_calls += 1
            if has_python_custom_op(bundle.gn_kernel.kernel_ir):
                self.python_callbacks += 1
            outs = invoke_compiled_kernel(
                bundle.gn_kernel,
                self.plan.flat_layout,
                x_flat,
                (),
                self.extra_arrays,
                self.dim_values,
            )
            n_blk = len(self.plan.flat_layout.blocks)
            if len(outs) == 3 and n_blk == 1:
                r_vec = flatten_residual_blocks(outs[0], dt)
                g_vec = np.asarray(outs[1], dtype=dt).reshape(n)
                h_mat = np.asarray(outs[2], dtype=dt).reshape(n, n)
            else:
                n_r = len(outs) - n_blk - n_blk * n_blk
                r_vec = flatten_residual_blocks(outs[:n_r], dt)
                g_vec = np.concatenate(
                    [np.asarray(o, dtype=dt).reshape(-1) for o in outs[n_r : n_r + n_blk]]
                ).reshape(n)
                h_mat = np.empty((n, n), dtype=dt)
                h_outs = outs[n_r + n_blk :]
                spans = self.plan.flat_layout.slice_offsets(self.dim_values)
                for i, (r0, r1) in enumerate(spans):
                    for j, (c0, c1) in enumerate(spans):
                        h_mat[r0:r1, c0:c1] = np.asarray(
                            h_outs[i * n_blk + j], dtype=dt
                        ).reshape(r1 - r0, c1 - c0)
            diag = np.diag(h_mat).copy() if n > 0 else np.empty(0, dtype=dt)
            if mode == "sparse":
                return r_vec, g_vec, sp_sparse.csc_matrix(h_mat), diag
            return r_vec, g_vec, h_mat, diag

        if mode == "cg" and self.has_matrix_free():
            r_vec = self.r(x_flat)
            if r_vec.size == 0 or n == 0:
                return r_vec, np.zeros(n, dtype=dt), lambda v: np.zeros_like(v), None
            g_vec = self.vjp(x_flat, r_vec)

            def matvec(v: np.ndarray) -> np.ndarray:
                return self.vjp(x_flat, self.jvp(x_flat, v))

            return r_vec, g_vec, matvec, None

        r_vec, jac = self.rj(x_flat)
        if r_vec.size == 0 or n == 0:
            empty_h = (
                sp_sparse.csc_matrix((n, n), dtype=dt)
                if mode == "sparse"
                else np.zeros((n, n), dtype=dt)
            )
            return r_vec, np.zeros(n, dtype=dt), empty_h, np.zeros(n, dtype=dt)

        if sp_sparse.issparse(jac):
            g_vec = np.asarray(jac.T @ r_vec, dtype=dt).reshape(n)
            if mode == "cg":
                diag = np.asarray(jac.power(2).sum(axis=0), dtype=dt).reshape(n)
                op_cg = lambda v: np.asarray(jac.T @ (jac @ v), dtype=dt).reshape(n)
                return r_vec, g_vec, op_cg, diag
            if mode == "sparse":
                h_sp = (jac.T @ jac).tocsc()
                return r_vec, g_vec, h_sp, np.asarray(h_sp.diagonal(), dtype=dt)
            h_dense = np.asarray((jac.T @ jac).toarray(), dtype=dt)
            return r_vec, g_vec, h_dense, np.diag(h_dense).copy()

        g_vec = np.asarray(jac.T @ r_vec, dtype=dt).reshape(n)
        if mode == "cg":
            diag = np.sum(jac * jac, axis=0)
            return r_vec, g_vec, lambda v: jac.T @ (jac @ v), diag
        h_mat = jac.T @ jac
        diag = np.diag(h_mat).copy()
        if mode == "sparse":
            return r_vec, g_vec, sp_sparse.csc_matrix(h_mat), diag
        return r_vec, g_vec, h_mat, diag


__all__ = ["flatten_residual_blocks", "ResidualOracle"]
