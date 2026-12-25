from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..compiler.runtime.cache import ShapePolyCache
from ..typing.shapes import SymDim


class SolverStatus(Enum):
    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    LINE_SEARCH_FAILED = "line_search_failed"
    NUMERIC_ERROR = "numeric_error"
    INFEASIBLE = "infeasible"


@dataclass(frozen=True)
class SolverOptions:
    max_iter: int = 200
    tol: float = 1e-6
    gtol: float = 1e-6
    xtol: float = 1e-9
    ftol: float = 1e-12
    backend: str = "llvm"


@dataclass
class SolverState:
    params: Any
    value: float
    grad_norm: float
    constraint_violation: float
    iter_num: int
    status: SolverStatus
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SolverResult:
    params: Any
    value: float
    grad_norm: float
    constraint_violation: float
    num_iters: int
    num_fev: int
    status: SolverStatus
    converged: bool
    compile_count: int = 0
    python_callbacks: int = 0
    ffi_calls: int = 0
    execution_mode: str = "compiled_oracle"


class Solver(ABC):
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
        argnums: int | Sequence[int] = 0,
        dynamic_axes: dict[str | int, dict[int, str | SymDim]] | None = None,
        static_argnums: Sequence[int] = (),
        static_argnames: Sequence[str] = (),
    ) -> None:
        individual = (max_iter, tol, gtol, xtol, ftol, backend)
        if options is not None and any(v is not None for v in individual):
            raise ValueError("Cannot pass both 'options' and individual option kwargs")
        self.fun = fun
        if options is not None:
            self.options = options
        else:
            defaults = SolverOptions()
            eff_gtol = (
                defaults.gtol
                if gtol is None and tol is None
                else (float(tol) if gtol is None and tol is not None else gtol)
            )
            self.options = SolverOptions(
                max_iter=defaults.max_iter if max_iter is None else max_iter,
                tol=defaults.tol if tol is None else tol,
                gtol=defaults.gtol if eff_gtol is None else eff_gtol,
                xtol=defaults.xtol if xtol is None else xtol,
                ftol=defaults.ftol if ftol is None else ftol,
                backend=defaults.backend if backend is None else backend,
            )
        self.argnums = argnums
        self.dynamic_axes = dynamic_axes
        self.static_argnums = tuple(static_argnums)
        self.static_argnames = tuple(static_argnames)
        self.cache: ShapePolyCache[Any] = ShapePolyCache()
        self._compile_lock = threading.RLock()

    @abstractmethod
    def compile(self, init_params: Any, *args: Any) -> Any: ...

    @abstractmethod
    def run(self, init_params: Any, *args: Any) -> SolverResult: ...


__all__ = [
    "SolverStatus",
    "SolverOptions",
    "SolverState",
    "SolverResult",
    "Solver",
]
