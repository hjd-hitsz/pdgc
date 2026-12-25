from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import sparse as sp_sparse
from scipy.sparse import linalg as sp_splinalg

from ...exceptions import VectroShapeError
from .base import LinearSolveResult, LinearSolverRegistry


@LinearSolverRegistry.register_class("sparse")
class SparseLinearSolver:
    def __init__(
        self,
        *,
        init_reg: float = 1e-8,
        reg_factor: float = 10.0,
        max_reg_tries: int = 8,
    ) -> None:
        self.init_reg = float(init_reg)
        self.reg_factor = float(reg_factor)
        self.max_reg_tries = int(max_reg_tries)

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
        b = np.asarray(rhs).reshape(-1)
        n = b.size
        if n == 0:
            return LinearSolveResult(np.empty_like(b), True, 0, 0.0, 0.0)

        csc = (
            operator.tocsc()
            if sp_sparse.issparse(operator)
            else sp_sparse.csc_matrix(np.asarray(operator))
        )
        if csc.shape != (n, n):
            raise VectroShapeError(f"Expected sparse ({n}, {n}) matrix, got shape {csc.shape}")

        try:
            lu = sp_splinalg.splu(csc)
            x = np.asarray(lu.solve(b), dtype=b.dtype)
            if np.all(np.isfinite(x)):
                res = float(np.linalg.norm(csc @ x - b))
                return LinearSolveResult(x, True, 1, res, 0.0)
        except RuntimeError:
            pass

        diag = csc.diagonal()
        scale = max(1.0, float(np.max(np.abs(diag)))) if diag.size > 0 else 1.0
        reg = self.init_reg * scale
        eye = sp_sparse.eye(n, format="csc", dtype=csc.dtype)
        for attempt in range(self.max_reg_tries):
            try:
                lu = sp_splinalg.splu((csc + reg * eye).tocsc())
                x = np.asarray(lu.solve(b), dtype=b.dtype)
                if np.all(np.isfinite(x)):
                    res = float(np.linalg.norm(csc @ x - b))
                    return LinearSolveResult(x, True, attempt + 2, res, reg)
            except RuntimeError:
                pass
            reg *= self.reg_factor

        return LinearSolveResult(
            np.zeros_like(b), False, self.max_reg_tries + 1, float(np.linalg.norm(b)), reg
        )


__all__ = ["SparseLinearSolver"]
