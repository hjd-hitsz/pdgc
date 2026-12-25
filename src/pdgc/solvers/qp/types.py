from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class QPStatus(Enum):
    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    PRIMAL_INFEASIBLE = "primal_infeasible"
    DUAL_INFEASIBLE = "dual_infeasible"
    NUMERIC_ERROR = "numeric_error"
    BOUNDS_ERROR = "bounds_error"


@dataclass(frozen=True)
class QPOptions:
    max_outer: int = 50
    max_inner: int = 40
    eps_abs: float = 1e-8
    eps_rel: float = 1e-8
    sigma_init: float = 1e-6
    rho_init: float = 1.0
    delta_init: float = 1e-4
    ruiz_iters: int = 10
    solve_mode: str = "ssn"
    linear_solver: str = "auto"
    backend: str = "llvm"


@dataclass(frozen=True)
class QPWarmStart:
    x: Any = None
    y: np.ndarray | None = None
    z: Any = None


@dataclass(frozen=True)
class QPProblem:
    P: Any
    q: np.ndarray
    A: Any = None
    l: np.ndarray | None = None
    u: np.ndarray | None = None
    lx: np.ndarray | None = None
    ux: np.ndarray | None = None


@dataclass(frozen=True)
class QPResult:
    x: Any
    y: np.ndarray
    z: Any
    value: float
    primal_residual: float
    dual_residual: float
    num_outer_iters: int
    num_inner_iters: int
    status: QPStatus
    converged: bool
    active_in: np.ndarray
    active_box: np.ndarray
    compile_count: int = 0
    python_callbacks: int = 0
    ffi_calls: int = 0
    execution_mode: str = "native_fused"
    kkt_cache: Any = None


@dataclass(frozen=True)
class BatchedQPResult:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    values: np.ndarray
    primal_residuals: np.ndarray
    dual_residuals: np.ndarray
    num_outer_iters: np.ndarray
    num_inner_iters: np.ndarray
    statuses: tuple[QPStatus, ...]
    converged: np.ndarray
    compile_count: int = 0
    python_callbacks: int = 0
    ffi_calls: int = 0
    execution_mode: str = "native_fused"


def decode_qp_status(rc: int) -> tuple[QPStatus, bool]:
    if rc == 0:
        return QPStatus.CONVERGED, True
    if rc == 1:
        return QPStatus.MAX_ITER, False
    if rc == 2:
        return QPStatus.PRIMAL_INFEASIBLE, False
    if rc == 3:
        return QPStatus.DUAL_INFEASIBLE, False
    if rc == 5:
        return QPStatus.BOUNDS_ERROR, False
    return QPStatus.NUMERIC_ERROR, False


__all__ = [
    "QPStatus",
    "QPOptions",
    "QPWarmStart",
    "QPProblem",
    "QPResult",
    "BatchedQPResult",
    "decode_qp_status",
]
