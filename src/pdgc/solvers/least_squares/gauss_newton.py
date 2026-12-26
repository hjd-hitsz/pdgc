from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse

from ...exceptions import PDGCCompileError
from ...typing.shapes import SymDim
from ..base import Solver, SolverOptions, SolverResult, SolverStatus
from ..line_search.backtracking import armijo_backtracking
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


class GaussNewton(Solver):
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
        retract_fn: Callable[[Any, Any], Any] | None = None,
        tangent_dim: int | Sequence[int] | None = None,
        damping: float = 1e-8,
        c1: float = 1e-4,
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
        self.retract_fn = retract_fn
        self.tangent_dim = tangent_dim
        self.damping = float(damping)
        self.c1 = float(c1)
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
            solver_name="gauss_newton",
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
            extra_key=(
                mode,
                id(self.retract_fn) if self.retract_fn is not None else None,
                tuple(self.tangent_dim)
                if isinstance(self.tangent_dim, Sequence)
                else self.tangent_dim,
            ),
            use_default_compiler=use_default,
            solver_config={
                "linear_solver": mode,
                "retract_fn": self.retract_fn,
                "tangent_dim": self.tangent_dim,
                "damping": self.damping,
                "cg_tol": self.cg_tol,
                "cg_max_iter": self.cg_max_iter,
            },
            compile_lock=self._compile_lock,
        )

    def run(self, init_params: Any, *args: Any) -> SolverResult:
        plan = self.compile(init_params, *args)
        x, extra_arrays, dim_values = extract_runtime_inputs(plan, init_params, args)
        bounds_flat = pack_bounds(self.bounds, plan.flat_layout, dim_values)
        native = run_native_if_available(
            plan, x, extra_arrays, dim_values, bounds_flat, self.options, self.cache.stats.compiles
        )
        if native is not None:
            return native
        if self.retract_fn is not None:
            raise PDGCCompileError("retract_fn requires native fused sparse LLVM execution")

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
        if isinstance(self.linear_solver, str):
            if mode == "dense":
                lin_solver: LinearSolver = DenseLinearSolver(
                    mode="cholesky", init_reg=max(self.damping, 1e-10)
                )
            elif mode == "sparse":
                lin_solver = SparseLinearSolver(init_reg=max(self.damping, 1e-10))
            else:
                lin_solver = CGLinearSolver(damping=self.damping)
        else:
            lin_solver = self.linear_solver

        n = x.size
        dt = plan.flat_layout.dtype
        gtol = min(self.options.tol, self.options.gtol)
        status = SolverStatus.MAX_ITER
        iters = 0
        f_val = 0.0
        grad_norm = 0.0

        def cost_fn(x_try: np.ndarray) -> float:
            r_try = oracle.r(x_try)
            return 0.5 * float(np.dot(r_try, r_try))

        for k in range(self.options.max_iter):
            r_vec, grad, h_op, diag = oracle.normal_equations(x, mode)
            f_val = 0.5 * float(np.dot(r_vec, r_vec))
            if r_vec.size == 0 or n == 0:
                status = SolverStatus.CONVERGED
                grad_norm = 0.0
                break
            if not np.isfinite(f_val) or not np.all(np.isfinite(grad)):
                status = SolverStatus.NUMERIC_ERROR
                grad_norm = float("inf")
                break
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
            if grad_norm <= gtol:
                status = SolverStatus.CONVERGED
                break
            iters = k + 1

            if bounds_flat is not None:
                lb, ub = bounds_flat
                binding = ((x <= lb) & (grad > 0.0)) | ((x >= ub) & (grad < 0.0))
                free_idx = np.flatnonzero(~binding)
                p = np.zeros(n, dtype=dt)
                if free_idx.size > 0:
                    nf = free_idx.size
                    g_f = grad[free_idx]
                    if mode == "cg":

                        def masked_op(
                            v_f: np.ndarray, idx: np.ndarray = free_idx, op: Any = h_op
                        ) -> np.ndarray:
                            full = np.zeros(n, dtype=dt)
                            full[idx] = v_f
                            return np.asarray(op(full), dtype=dt).reshape(n)[idx]

                        precond = (
                            (
                                lambda v, d=diag[free_idx]: v / np.maximum(d + self.damping, 1e-8)
                            )
                            if diag is not None
                            else None
                        )
                        lin = lin_solver.solve(
                            masked_op,
                            -g_f,
                            tol=self.cg_tol,
                            max_iter=self.cg_max_iter,
                            preconditioner=precond,
                        )
                    elif mode == "sparse":
                        mat_f = (
                            h_op[free_idx, :][:, free_idx]
                            + self.damping * sp_sparse.eye(nf, format="csc", dtype=dt.type)
                        ).tocsc()
                        lin = lin_solver.solve(mat_f, -g_f)
                    else:
                        mat_f = h_op[np.ix_(free_idx, free_idx)]
                        if self.damping > 0.0:
                            mat_f = mat_f + self.damping * np.eye(nf, dtype=dt)
                        lin = lin_solver.solve(mat_f, -g_f)
                    if lin.converged or np.all(np.isfinite(lin.solution)):
                        p[free_idx] = lin.solution
                if float(np.dot(grad, p)) >= 0.0:
                    p = np.minimum(np.maximum(x - grad, lb), ub) - x
            else:
                if mode == "cg":
                    precond = (
                        (lambda v, d=diag: v / np.maximum(d + self.damping, 1e-8))
                        if diag is not None
                        else None
                    )
                    lin = lin_solver.solve(
                        h_op,
                        -grad,
                        tol=self.cg_tol,
                        max_iter=self.cg_max_iter,
                        preconditioner=precond,
                    )
                elif mode == "sparse":
                    mat = h_op + self.damping * sp_sparse.eye(n, format="csc", dtype=dt.type)
                    lin = lin_solver.solve(mat, -grad)
                else:
                    mat = h_op + self.damping * np.eye(n, dtype=dt) if self.damping > 0.0 else h_op
                    lin = lin_solver.solve(mat, -grad)
                p = lin.solution if lin.converged or np.all(np.isfinite(lin.solution)) else -grad
                if float(np.dot(grad, p)) >= 0.0:
                    p = -grad

            ls = armijo_backtracking(cost_fn, x, f_val, grad, p, bounds=bounds_flat, c1=self.c1)
            if not ls.success:
                ls = armijo_backtracking(
                    cost_fn, x, f_val, grad, -grad, bounds=bounds_flat, c1=self.c1
                )
                if not ls.success:
                    status = SolverStatus.LINE_SEARCH_FAILED
                    break

            x_step = float(np.max(np.abs(ls.x - x)))
            f_drop = abs(f_val - ls.value)
            x = ls.x
            f_val = ls.value
            if x_step <= self.options.xtol and f_drop <= self.options.ftol * max(1.0, abs(f_val)):
                r_end, g_end, _, _ = oracle.normal_equations(x, mode)
                f_val = 0.5 * float(np.dot(r_end, r_end))
                if bounds_flat is not None:
                    grad_norm = float(
                        np.max(
                            np.abs(
                                x
                                - np.minimum(
                                    np.maximum(x - g_end, bounds_flat[0]), bounds_flat[1]
                                )
                            )
                        )
                    )
                else:
                    grad_norm = float(np.max(np.abs(g_end)))
                status = SolverStatus.CONVERGED
                break

        if status == SolverStatus.MAX_ITER and n > 0:
            r_end, g_end, _, _ = oracle.normal_equations(x, mode)
            f_val = 0.5 * float(np.dot(r_end, r_end))
            if r_end.size == 0:
                grad_norm = 0.0
                status = SolverStatus.CONVERGED
            else:
                if bounds_flat is not None:
                    grad_norm = float(
                        np.max(
                            np.abs(
                                x
                                - np.minimum(
                                    np.maximum(x - g_end, bounds_flat[0]), bounds_flat[1]
                                )
                            )
                        )
                    )
                else:
                    grad_norm = float(np.max(np.abs(g_end)))
                if grad_norm <= gtol:
                    status = SolverStatus.CONVERGED

        exec_mode = (
            "python_fallback"
            if (oracle.python_callbacks > 0 or plan.bundle is None)
            else "compiled_oracle"
        )
        return SolverResult(
            params=plan.flat_layout.unpack(x, dim_values),
            value=float(f_val),
            grad_norm=grad_norm,
            constraint_violation=0.0,
            num_iters=iters,
            num_fev=oracle.nfev,
            status=status,
            converged=status == SolverStatus.CONVERGED,
            compile_count=self.cache.stats.compiles,
            python_callbacks=oracle.python_callbacks,
            ffi_calls=oracle.ffi_calls,
            execution_mode=exec_mode,
        )


__all__ = ["GaussNewton"]
