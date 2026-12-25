from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..line_search.backtracking import batched_armijo_backtracking
from .batched_oracle import BatchedOracle
from .oracle import (
    OracleCompiler,
    SolverPlan,
    build_solver_plan,
    extract_runtime_inputs,
    normalize_dynamic_axes,
    pack_bounds,
    run_native_if_available,
)


class BatchedBFGS(Solver):
    def __init__(
        self,
        fun: Callable[..., Any],
        *,
        options: SolverOptions | None = None,
        max_iter: int | None = None,
        tol: float | None = None,
        gtol: float | None = None,
        xtol: float | None = None,
        ftol: float | None = None,
        backend: str | None = None,
        grad_fun: Callable[..., Any] | None = None,
        c1: float = 1e-4,
        bounds: tuple[Any, Any] | None = None,
        oracle_compiler: OracleCompiler | None = None,
        argnums: int | Sequence[int] = 0,
        dynamic_axes: Mapping[Any, Mapping[int, str | SymDim]] | None = None,
        static_argnums: Sequence[int] = (),
        static_argnames: Sequence[str] = (),
    ) -> None:
        super().__init__(
            fun,
            options=options,
            max_iter=max_iter,
            tol=tol,
            gtol=gtol,
            xtol=xtol,
            ftol=ftol,
            backend=backend,
            argnums=argnums,
            dynamic_axes=normalize_dynamic_axes(dynamic_axes),
            static_argnums=static_argnums,
            static_argnames=static_argnames,
        )
        self.grad_fun = grad_fun
        self.c1 = float(c1)
        self.bounds = bounds
        self.oracle_compiler = oracle_compiler

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        use_default = self.oracle_compiler is None and self.grad_fun is None
        return build_solver_plan(
            solver_name="batched_bfgs",
            fun=self.fun,
            init_params=init_params,
            args=args,
            options=self.options,
            cache=self.cache,
            dynamic_axes=self.dynamic_axes,
            static_argnums=self.static_argnums,
            static_argnames=self.static_argnames,
            required_oracles=("f", "fg"),
            oracle_compiler=self.oracle_compiler,
            has_bounds=self.bounds is not None,
            batch_axis_zero=True,
            use_default_compiler=use_default,
            compile_lock=self._compile_lock,
        )

    def run(self, init_params: Any, *args: Any) -> SolverResult:
        plan = self.compile(init_params, *args)
        x0_flat, extra_arrays, dim_values = extract_runtime_inputs(plan, init_params, args)
        bounds_flat = pack_bounds(self.bounds, plan.flat_layout, dim_values)
        native = run_native_if_available(
            plan,
            x0_flat,
            extra_arrays,
            dim_values,
            bounds_flat,
            self.options,
            self.cache.stats.compiles,
        )
        if native is not None:
            return native

        oracle = BatchedOracle(
            plan,
            self.fun,
            args,
            extra_arrays,
            dim_values,
            argnums=self.argnums,
            grad_fun=self.grad_fun,
        )
        batch = oracle.batch_size
        n = oracle.local_dim
        if batch == 0 or n == 0:
            mode = "python_fallback" if plan.bundle is None else "compiled_oracle"
            return SolverResult(
                params=plan.flat_layout.unpack(x0_flat, dim_values),
                value=0.0,
                grad_norm=0.0,
                constraint_violation=0.0,
                num_iters=0,
                num_fev=0,
                status=SolverStatus.CONVERGED,
                converged=True,
                compile_count=self.cache.stats.compiles,
                python_callbacks=0,
                ffi_calls=0,
                execution_mode=mode,
            )

        x = oracle.pack_batch(init_params)
        bounds_b = oracle.pack_bounds_batch(bounds_flat)
        if bounds_b is not None:
            x = np.minimum(np.maximum(x, bounds_b[0]), bounds_b[1])

        gtol = min(self.options.tol, self.options.gtol)
        f_vec, grad = oracle.fg_batch(x)
        if not np.all(np.isfinite(f_vec)) or not np.all(np.isfinite(grad)):
            mode = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                params=oracle.unpack_batch(x),
                value=float(np.sum(f_vec)),
                grad_norm=float("inf"),
                constraint_violation=0.0,
                num_iters=0,
                num_fev=oracle.nfev,
                status=SolverStatus.NUMERIC_ERROR,
                converged=False,
                compile_count=self.cache.stats.compiles,
                python_callbacks=oracle.python_callbacks,
                ffi_calls=oracle.ffi_calls,
                execution_mode=mode,
            )

        eye_n = np.eye(n, dtype=x.dtype)
        h_inv = np.broadcast_to(eye_n, (batch, n, n)).copy()
        scaled = np.zeros(batch, dtype=np.bool_)
        status = SolverStatus.MAX_ITER
        iters = 0

        for k in range(self.options.max_iter):
            if bounds_b is not None:
                pg = x - np.minimum(np.maximum(x - grad, bounds_b[0]), bounds_b[1])
                g_norms = np.max(np.abs(pg), axis=1)
            else:
                g_norms = np.max(np.abs(grad), axis=1)
            active = g_norms > gtol
            if not np.any(active):
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            p = -np.einsum("bij,bj->bi", h_inv, grad)
            if bounds_b is not None:
                lb_b, ub_b = bounds_b
                blocked = ((x <= lb_b) & (grad > 0.0)) | ((x >= ub_b) & (grad < 0.0))
                p = np.where(blocked, 0.0, p)
                bad = active & (np.sum(grad * p, axis=1) >= 0.0)
                if np.any(bad):
                    h_inv[bad] = eye_n
                    p[bad] = (
                        np.minimum(np.maximum(x[bad] - grad[bad], lb_b[bad]), ub_b[bad]) - x[bad]
                    )
            else:
                bad = active & (np.sum(grad * p, axis=1) >= 0.0)
                if np.any(bad):
                    h_inv[bad] = eye_n
                    p[bad] = -grad[bad]

            _, x_new, f_new, _, accepted = batched_armijo_backtracking(
                oracle.f_batch, x, f_vec, grad, p, active, bounds=bounds_b, c1=self.c1
            )
            failed = active & ~accepted
            if np.any(failed):
                h_inv[failed] = eye_n
                _, x_fb, f_fb, _, acc_fb = batched_armijo_backtracking(
                    oracle.f_batch, x, f_vec, grad, -grad, failed, bounds=bounds_b, c1=self.c1
                )
                recovered = failed & acc_fb
                if np.any(recovered):
                    x_new[recovered] = x_fb[recovered]
                    f_new[recovered] = f_fb[recovered]
                    accepted[recovered] = True

            if not np.any(accepted):
                status = SolverStatus.LINE_SEARCH_FAILED
                break

            _, g_new = oracle.fg_batch(x_new)
            if not np.all(np.isfinite(f_new)) or not np.all(np.isfinite(g_new)):
                status = SolverStatus.NUMERIC_ERROR
                break

            s_mat = x_new - x
            y_mat = g_new - grad
            sy = np.sum(s_mat * y_mat, axis=1)
            s_norm = np.linalg.norm(s_mat, axis=1)
            y_norm = np.linalg.norm(y_mat, axis=1)
            good = accepted & (sy > 1e-12 * s_norm * y_norm)
            if np.any(good):
                first = good & ~scaled
                if np.any(first):
                    yy = np.sum(y_mat[first] * y_mat[first], axis=1)
                    valid_yy = yy > 0.0
                    if np.any(valid_yy):
                        idx_first = np.flatnonzero(first)[valid_yy]
                        scale = sy[idx_first] / yy[valid_yy]
                        h_inv[idx_first] = scale[:, None, None] * eye_n[None, :, :]
                    scaled[first] = True
                idx = np.flatnonzero(good)
                s_g = s_mat[idx]
                y_g = y_mat[idx]
                h_g = h_inv[idx]
                rho = 1.0 / sy[idx]
                v_g = np.einsum("bij,bj->bi", h_g, y_g)
                yv = np.sum(y_g * v_g, axis=1)
                c_ss = rho * (1.0 + rho * yv)
                h_inv[idx] = (
                    h_g
                    + c_ss[:, None, None] * (s_g[:, :, None] * s_g[:, None, :])
                    - rho[:, None, None]
                    * (s_g[:, :, None] * v_g[:, None, :] + v_g[:, :, None] * s_g[:, None, :])
                )

            x = np.where(accepted[:, None], x_new, x)
            f_vec = np.where(accepted, f_new, f_vec)
            grad = np.where(accepted[:, None], g_new, grad)

        if bounds_b is not None:
            pg = x - np.minimum(np.maximum(x - grad, bounds_b[0]), bounds_b[1])
            grad_norm = float(np.max(np.abs(pg)))
        else:
            grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= gtol:
            status = SolverStatus.CONVERGED
        mode = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            params=oracle.unpack_batch(x),
            value=float(np.sum(f_vec)),
            grad_norm=grad_norm,
            constraint_violation=0.0,
            num_iters=iters,
            num_fev=oracle.nfev,
            status=status,
            converged=status == SolverStatus.CONVERGED,
            compile_count=self.cache.stats.compiles,
            python_callbacks=oracle.python_callbacks,
            ffi_calls=oracle.ffi_calls,
            execution_mode=mode,
        )


__all__ = ["BatchedBFGS"]
