from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..linear.base import LinearSolver
from ..linear.cg import CGLinearSolver
from ..linear.dense import DenseLinearSolver
from ..linear.sparse import SparseLinearSolver
from ..unconstrained.oracle import (
    OracleCompiler,
    SolverPlan,
    build_solver_plan,
    extract_runtime_inputs,
    normalize_dynamic_axes,
    pack_bounds,
    run_native_if_available,
)
from .residual_oracle import ResidualOracle


class LevenbergMarquardt(Solver):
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
        jac_fun: Callable[..., Any] | None = None,
        jvp_fun: Callable[..., Any] | None = None,
        vjp_fun: Callable[..., Any] | None = None,
        linear_solver: str | LinearSolver = "dense",
        tau: float = 1e-3,
        min_damping: float = 1e-12,
        max_damping: float = 1e16,
        max_inner_steps: int = 20,
        cg_tol: float = 1e-6,
        cg_max_iter: int | None = None,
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
        if isinstance(linear_solver, str) and linear_solver not in (
            "dense",
            "sparse",
            "cg",
            "auto",
            "qdldl",
        ):
            raise ValueError(f"Unsupported linear_solver: {linear_solver!r}")
        self.jac_fun = jac_fun
        self.jvp_fun = jvp_fun
        self.vjp_fun = vjp_fun
        self.linear_solver = linear_solver
        self.tau = float(tau)
        self.min_damping = float(min_damping)
        self.max_damping = float(max_damping)
        self.max_inner_steps = int(max_inner_steps)
        self.cg_tol = float(cg_tol)
        self.cg_max_iter = cg_max_iter
        self.bounds = bounds
        self.oracle_compiler = oracle_compiler

    def compile(self, init_params: Any, *args: Any) -> SolverPlan:
        mode = self.linear_solver if isinstance(self.linear_solver, str) else "custom"
        oracles = ("r", "jvp", "vjp") if mode == "cg" else ("r", "rj", "gn")
        use_default = (
            self.oracle_compiler is None
            and self.jac_fun is None
            and self.jvp_fun is None
            and self.vjp_fun is None
        )
        return build_solver_plan(
            solver_name="levenberg_marquardt",
            fun=self.fun,
            init_params=init_params,
            args=args,
            options=self.options,
            cache=self.cache,
            dynamic_axes=self.dynamic_axes,
            static_argnums=self.static_argnums,
            static_argnames=self.static_argnames,
            required_oracles=oracles,
            oracle_compiler=self.oracle_compiler,
            has_bounds=self.bounds is not None,
            extra_key=(mode,),
            use_default_compiler=use_default,
            solver_config={
                "linear_solver": mode,
                "tau": self.tau,
                "min_damping": self.min_damping,
                "max_damping": self.max_damping,
                "max_inner_steps": self.max_inner_steps,
                "cg_tol": self.cg_tol,
                "cg_max_iter": self.cg_max_iter,
            },
            compile_lock=self._compile_lock,
        )

    def run(self, init_params: Any, *args: Any) -> SolverResult:
        plan = self.compile(init_params, *args)
        x: np.ndarray
        x, extra_arrays, dim_values = extract_runtime_inputs(plan, init_params, args)
        bounds_flat = pack_bounds(self.bounds, plan.flat_layout, dim_values)
        native = run_native_if_available(
            plan, x, extra_arrays, dim_values, bounds_flat, self.options, self.cache.stats.compiles
        )
        if native is not None:
            return native

        oracle = ResidualOracle(
            plan,
            self.fun,
            args,
            extra_arrays,
            dim_values,
            argnums=self.argnums,
            jac_fun=self.jac_fun,
            jvp_fun=self.jvp_fun,
            vjp_fun=self.vjp_fun,
        )
        if bounds_flat is not None:
            x = np.minimum(np.maximum(x, bounds_flat[0]), bounds_flat[1])

        raw_mode = self.linear_solver if isinstance(self.linear_solver, str) else "dense"
        mode = "sparse" if raw_mode in ("auto", "qdldl") else raw_mode
        n, dt = x.size, plan.flat_layout.dtype
        gtol = min(self.options.tol, self.options.gtol)

        r_vec: np.ndarray
        grad: np.ndarray
        r_vec, grad, h_op, diag = oracle.normal_equations(x, mode)
        f_val = 0.5 * float(np.dot(r_vec, r_vec))
        if r_vec.size == 0 or n == 0:
            em = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                plan.flat_layout.unpack(x, dim_values), float(f_val), 0.0, 0.0, 0, oracle.nfev,
                SolverStatus.CONVERGED, True, self.cache.stats.compiles,
                oracle.python_callbacks, oracle.ffi_calls, em,
            )

        if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
            em = (
                "python_fallback"
                if (oracle.python_callbacks > 0 or plan.bundle is None)
                else "compiled_oracle"
            )
            return SolverResult(
                plan.flat_layout.unpack(x, dim_values), float(f_val), float("inf"), 0.0, 0,
                oracle.nfev, SolverStatus.NUMERIC_ERROR, False, self.cache.stats.compiles,
                oracle.python_callbacks, oracle.ffi_calls, em,
            )

        max_diag = float(np.max(diag)) if (diag is not None and diag.size > 0) else 1.0
        mu = max(self.min_damping, self.tau * (max_diag if max_diag > 0.0 else 1.0))
        nu = 2.0
        eye_dense = np.eye(n, dtype=dt) if mode == "dense" else None
        eye_sparse = sp_sparse.eye(n, format="csc", dtype=dt.type) if mode == "sparse" else None
        dense_solver = DenseLinearSolver(mode="cholesky", init_reg=1e-12)
        sparse_solver = SparseLinearSolver(init_reg=1e-12)

        status = SolverStatus.MAX_ITER
        iters = 0

        for k in range(self.options.max_iter):
            if bounds_flat is not None:
                grad_norm = float(
                    np.max(
                        np.abs(
                            x - np.minimum(np.maximum(x - grad, bounds_flat[0]), bounds_flat[1])
                        )
                    )
                )
            else:
                grad_norm = float(np.max(np.abs(grad)))
            if grad_norm <= gtol or float(np.max(np.abs(r_vec))) <= 1e-15:
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            accepted = False
            step_small = False
            free_idx: np.ndarray | None = None
            if bounds_flat is not None:
                lb_b, ub_b = bounds_flat
                binding = ((x <= lb_b) & (grad > 0.0)) | ((x >= ub_b) & (grad < 0.0))
                free_idx = np.flatnonzero(~binding)
            for _ in range(self.max_inner_steps):
                h_mat: Any = h_op
                p: np.ndarray
                if free_idx is not None:
                    nf = free_idx.size
                    p = np.zeros(n, dtype=dt)
                    if nf > 0:
                        g_f = grad[free_idx]
                        if mode == "dense" or not isinstance(self.linear_solver, str):
                            h_ff = h_mat[np.ix_(free_idx, free_idx)] + mu * np.eye(nf, dtype=dt)
                            lin = (
                                dense_solver.solve(h_ff, -g_f)
                                if isinstance(self.linear_solver, str)
                                else self.linear_solver.solve(h_ff, -g_f)
                            )
                        elif mode == "sparse":
                            h_ff_sp = (
                                h_mat[free_idx, :][:, free_idx]
                                + mu * sp_sparse.eye(nf, format="csc", dtype=dt.type)
                            ).tocsc()
                            lin = sparse_solver.solve(h_ff_sp, -g_f)
                        else:

                            def masked_op(
                                v_f: np.ndarray,
                                idx: np.ndarray = free_idx,
                                op: Any = h_mat,
                            ) -> np.ndarray:
                                full = np.zeros(n, dtype=dt)
                                full[idx] = v_f
                                out = np.asarray(op(full), dtype=dt).reshape(n)
                                return out[idx]

                            cg = CGLinearSolver(damping=mu)
                            precond = (
                                (
                                    lambda v, d=diag[free_idx], m=mu: v
                                    / np.maximum(d + m, 1e-8)
                                )
                                if diag is not None
                                else None
                            )
                            lin = cg.solve(
                                masked_op,
                                -g_f,
                                tol=self.cg_tol,
                                max_iter=self.cg_max_iter,
                                preconditioner=precond,
                            )
                        p[free_idx] = lin.solution
                elif isinstance(self.linear_solver, str):
                    if mode == "dense":
                        assert eye_dense is not None
                        lin = dense_solver.solve(h_mat + mu * eye_dense, -grad)
                    elif mode == "sparse":
                        assert eye_sparse is not None
                        lin = sparse_solver.solve((h_mat + mu * eye_sparse).tocsc(), -grad)
                    else:
                        cg = CGLinearSolver(damping=mu)
                        precond = (
                            (lambda v, d=diag, m=mu: v / np.maximum(d + m, 1e-8))
                            if diag is not None
                            else None
                        )
                        lin = cg.solve(
                            h_mat,
                            -grad,
                            tol=self.cg_tol,
                            max_iter=self.cg_max_iter,
                            preconditioner=precond,
                        )
                    p = lin.solution
                else:
                    assert eye_dense is not None
                    lin = self.linear_solver.solve(h_mat + mu * eye_dense, -grad)
                    p = lin.solution

                if not np.all(np.isfinite(p)):
                    mu = min(mu * nu, self.max_damping)
                    nu *= 2.0
                    continue

                x_trial: np.ndarray
                step: np.ndarray
                if bounds_flat is not None:
                    x_trial = np.minimum(np.maximum(x + p, bounds_flat[0]), bounds_flat[1])
                    step = x_trial - x
                    if callable(h_op):
                        h_step = np.asarray(h_op(step), dtype=dt).reshape(n)
                    else:
                        h_step = np.asarray(h_mat @ step, dtype=dt).reshape(n)
                    pred = -float(np.dot(grad, step) + 0.5 * np.dot(step, h_step))
                else:
                    x_trial = x + p
                    step = p
                    pred = 0.5 * float(np.dot(p, mu * p - grad))

                step_norm = float(np.linalg.norm(step))
                if step_norm <= self.options.xtol * (float(np.linalg.norm(x)) + self.options.xtol):
                    step_small = True
                    break

                r_trial = oracle.r(x_trial)
                f_trial = 0.5 * float(np.dot(r_trial, r_trial))
                actual = f_val - f_trial
                if np.isfinite(f_trial) and pred > 0.0 and actual > 0.0:
                    gain = actual / pred
                    f_drop = abs(f_val - f_trial)
                    x = x_trial
                    r_vec, grad, h_op, diag = oracle.normal_equations(x, mode)
                    f_val = 0.5 * float(np.dot(r_vec, r_vec))
                    factor = max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3)
                    mu = max(self.min_damping, mu * factor)
                    nu = 2.0
                    accepted = True
                    if f_drop <= self.options.ftol * max(1.0, abs(f_val)) and step_norm <= 1e-6:
                        step_small = True
                    break

                mu = min(mu * nu, self.max_damping)
                nu *= 2.0
                if mu >= self.max_damping:
                    break

            if step_small:
                status = SolverStatus.CONVERGED
                break
            if not accepted:
                status = SolverStatus.LINE_SEARCH_FAILED
                break

        if bounds_flat is not None:
            grad_norm = float(
                np.max(
                    np.abs(x - np.minimum(np.maximum(x - grad, bounds_flat[0]), bounds_flat[1]))
                )
            )
        else:
            grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= gtol or float(np.max(np.abs(r_vec))) <= 1e-15:
            status = SolverStatus.CONVERGED

        exec_mode = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            plan.flat_layout.unpack(x, dim_values), float(f_val), grad_norm, 0.0, iters,
            oracle.nfev, status, status == SolverStatus.CONVERGED, self.cache.stats.compiles,
            oracle.python_callbacks, oracle.ffi_calls, exec_mode,
        )


__all__ = ["LevenbergMarquardt"]
