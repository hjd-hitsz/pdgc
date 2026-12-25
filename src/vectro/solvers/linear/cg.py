from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .base import LinearSolveResult, LinearSolverRegistry


@LinearSolverRegistry.register_class("cg", "pcg")
class CGLinearSolver:
    def __init__(self, *, damping: float = 0.0, stop_on_non_spd: bool = True) -> None:
        self.damping = float(damping)
        self.stop_on_non_spd = bool(stop_on_non_spd)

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
        b = np.asarray(rhs)
        n = b.size
        if n == 0:
            return LinearSolveResult(np.empty_like(b), True, 0, 0.0, self.damping)

        b_norm = float(np.linalg.norm(b))
        if b_norm == 0.0:
            return LinearSolveResult(np.zeros_like(b), True, 0, 0.0, self.damping)

        is_callable = callable(operator)
        damping = self.damping

        def apply_op(v: np.ndarray) -> np.ndarray:
            av = np.asarray(operator(v) if is_callable else operator @ v, dtype=b.dtype).reshape(-1)
            return av + damping * v if damping != 0.0 else av

        x = np.zeros_like(b) if x0 is None else np.asarray(x0, dtype=b.dtype).copy()
        r = b - apply_op(x) if x0 is not None else b.copy()
        r_norm = float(np.linalg.norm(r))
        target = max(float(tol) * b_norm, 1e-15)
        if r_norm <= target:
            return LinearSolveResult(x, True, 0, r_norm, damping)

        z = preconditioner(r) if preconditioner is not None else r
        p = z.copy()
        rz = float(np.dot(r, z))
        limit = max(10, 2 * n) if max_iter is None else int(max_iter)

        for k in range(limit):
            ap = apply_op(p)
            pap = float(np.dot(p, ap))
            if not np.isfinite(pap) or pap <= 0.0:
                if self.stop_on_non_spd:
                    if k == 0:
                        return LinearSolveResult(b.copy(), False, 1, r_norm, damping)
                    return LinearSolveResult(x, False, k + 1, r_norm, damping)
                return LinearSolveResult(x, False, k + 1, r_norm, damping)

            alpha = rz / pap
            x = x + alpha * p
            r = r - alpha * ap
            r_norm = float(np.linalg.norm(r))
            if r_norm <= target:
                return LinearSolveResult(x, True, k + 1, r_norm, damping)

            z_next = preconditioner(r) if preconditioner is not None else r
            rz_next = float(np.dot(r, z_next))
            beta = rz_next / rz if rz != 0.0 else 0.0
            p = z_next + beta * p
            rz = rz_next

        return LinearSolveResult(x, False, limit, r_norm, damping)


__all__ = ["CGLinearSolver"]
