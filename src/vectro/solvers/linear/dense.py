from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import linalg as sp_linalg

from ...exceptions import VectroShapeError
from .base import LinearSolveResult, LinearSolverRegistry


@LinearSolverRegistry.register_class("dense", "cholesky")
@LinearSolverRegistry.register_class("lu", mode="lu")
class DenseLinearSolver:
    def __init__(
        self,
        *,
        mode: str = "cholesky",
        init_reg: float = 1e-8,
        reg_factor: float = 10.0,
        max_reg_tries: int = 12,
        symmetrize: bool = True,
    ) -> None:
        if mode not in ("cholesky", "lu"):
            raise ValueError(f"Unsupported dense solver mode: {mode!r}")
        self.mode = mode
        self.init_reg = float(init_reg)
        self.reg_factor = float(reg_factor)
        self.max_reg_tries = int(max_reg_tries)
        self.symmetrize = bool(symmetrize)

    def solve(
        self,
        operator: Any,
        rhs: np.ndarray,
        *,
        x0: np.ndarray | None = None,
        tol: float = 1e-8,
        max_iter: int | None = None,
        preconditioner: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> LinearSolveResult:
        mat = np.asarray(operator)
        b = np.asarray(rhs)
        if mat.ndim == 3:
            return self.solve_batched(mat, b)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise VectroShapeError(f"Expected square 2D matrix, got shape {mat.shape}")
        n = mat.shape[0]
        if n == 0:
            return LinearSolveResult(np.empty_like(b), True, 0, 0.0, 0.0)

        work = 0.5 * (mat + mat.T) if (self.mode == "cholesky" and self.symmetrize) else mat
        if self.mode == "cholesky":
            x, ok, tries, reg = self._solve_cholesky_single(work, b)
        else:
            x, ok, tries, reg = self._solve_lu_single(work, b)
        res = float(np.linalg.norm(mat @ x - b)) if ok else float(np.linalg.norm(b))
        return LinearSolveResult(x, ok, tries, res, reg)

    def solve_batched(
        self,
        matrices: np.ndarray,
        rhs: np.ndarray,
        *,
        mode: str | None = None,
    ) -> LinearSolveResult:
        mat = np.asarray(matrices)
        b = np.asarray(rhs)
        if mat.ndim != 3 or mat.shape[1] != mat.shape[2]:
            raise VectroShapeError(f"Expected batched (B, n, n) matrices, got shape {mat.shape}")
        batch, n, _ = mat.shape
        if batch == 0 or n == 0:
            return LinearSolveResult(np.empty_like(b), True, 0, 0.0, 0.0)

        active_mode = self.mode if mode is None else mode
        if active_mode == "cholesky":
            work = 0.5 * (mat + np.swapaxes(mat, -1, -2)) if self.symmetrize else mat
            try:
                chol = np.linalg.cholesky(work)
                y = np.linalg.solve(chol, b[..., None])
                x = np.linalg.solve(np.swapaxes(chol, -1, -2), y)[..., 0]
                res = float(np.max(np.linalg.norm(np.einsum("bij,bj->bi", mat, x) - b, axis=1)))
                return LinearSolveResult(x, True, 1, res, 0.0)
            except np.linalg.LinAlgError:
                x_out = np.empty_like(b)
                max_reg = 0.0
                max_tries = 1
                all_ok = True
                for idx in range(batch):
                    xi, ok, tries, reg = self._solve_cholesky_single(work[idx], b[idx])
                    x_out[idx] = xi
                    max_reg = max(max_reg, reg)
                    max_tries = max(max_tries, tries)
                    all_ok = all_ok and ok
                res = float(
                    np.max(np.linalg.norm(np.einsum("bij,bj->bi", mat, x_out) - b, axis=1))
                )
                return LinearSolveResult(x_out, all_ok, max_tries, res, max_reg)

        try:
            x = np.linalg.solve(mat, b[..., None])[..., 0]
            res = float(np.max(np.linalg.norm(np.einsum("bij,bj->bi", mat, x) - b, axis=1)))
            return LinearSolveResult(x, True, 1, res, 0.0)
        except np.linalg.LinAlgError:
            x_out = np.empty_like(b)
            max_reg = 0.0
            max_tries = 1
            all_ok = True
            for idx in range(batch):
                xi, ok, tries, reg = self._solve_lu_single(mat[idx], b[idx])
                x_out[idx] = xi
                max_reg = max(max_reg, reg)
                max_tries = max(max_tries, tries)
                all_ok = all_ok and ok
            res = float(np.max(np.linalg.norm(np.einsum("bij,bj->bi", mat, x_out) - b, axis=1)))
            return LinearSolveResult(x_out, all_ok, max_tries, res, max_reg)

    def _solve_cholesky_single(
        self, mat: np.ndarray, b: np.ndarray
    ) -> tuple[np.ndarray, bool, int, float]:
        n = mat.shape[0]
        try:
            fac = sp_linalg.cho_factor(mat, lower=True, check_finite=False)
            x = sp_linalg.cho_solve(fac, b, check_finite=False)
            if np.all(np.isfinite(x)):
                return np.asarray(x, dtype=b.dtype), True, 1, 0.0
        except (np.linalg.LinAlgError, ValueError):
            pass

        diag = np.diag(mat)
        min_diag = float(np.min(diag))
        scale = max(1.0, float(np.max(np.abs(diag))))
        reg = max(self.init_reg * scale, -min_diag + self.init_reg * scale)
        eye = np.eye(n, dtype=mat.dtype)
        for attempt in range(self.max_reg_tries):
            try:
                fac = sp_linalg.cho_factor(mat + reg * eye, lower=True, check_finite=False)
                x = sp_linalg.cho_solve(fac, b, check_finite=False)
                if np.all(np.isfinite(x)):
                    return np.asarray(x, dtype=b.dtype), True, attempt + 2, reg
            except (np.linalg.LinAlgError, ValueError):
                pass
            reg *= self.reg_factor
        return np.zeros_like(b), False, self.max_reg_tries + 1, reg

    def _solve_lu_single(
        self, mat: np.ndarray, b: np.ndarray
    ) -> tuple[np.ndarray, bool, int, float]:
        n = mat.shape[0]
        try:
            lu, piv = sp_linalg.lu_factor(mat, check_finite=False)
            x = sp_linalg.lu_solve((lu, piv), b, check_finite=False)
            if np.all(np.isfinite(x)):
                return np.asarray(x, dtype=b.dtype), True, 1, 0.0
        except (np.linalg.LinAlgError, ValueError):
            pass

        scale = max(1.0, float(np.max(np.abs(np.diag(mat)))))
        reg = self.init_reg * scale
        eye = np.eye(n, dtype=mat.dtype)
        for attempt in range(self.max_reg_tries):
            try:
                lu, piv = sp_linalg.lu_factor(mat + reg * eye, check_finite=False)
                x = sp_linalg.lu_solve((lu, piv), b, check_finite=False)
                if np.all(np.isfinite(x)):
                    return np.asarray(x, dtype=b.dtype), True, attempt + 2, reg
            except (np.linalg.LinAlgError, ValueError):
                pass
            reg *= self.reg_factor
        return np.zeros_like(b), False, self.max_reg_tries + 1, reg


__all__ = ["DenseLinearSolver"]
