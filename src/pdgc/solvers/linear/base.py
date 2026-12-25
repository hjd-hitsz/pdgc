from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class LinearSolveResult:
    solution: np.ndarray
    converged: bool
    num_iters: int
    residual_norm: float
    regularization: float = 0.0


@runtime_checkable
class LinearSolver(Protocol):
    def solve(
        self,
        operator: Any,
        rhs: np.ndarray,
        *,
        x0: np.ndarray | None = None,
        tol: float = 1e-8,
        max_iter: int | None = None,
        preconditioner: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> LinearSolveResult: ...


class LinearSolverRegistry:
    _factories: dict[str, Callable[..., LinearSolver]] = {}

    @classmethod
    def register(cls, name: str, factory: Callable[..., LinearSolver]) -> None:
        cls._factories[name] = factory

    @classmethod
    def register_class(
        cls, *names: str, **default_kwargs: Any
    ) -> Callable[[type[Any]], type[Any]]:
        def decorator(target: type[Any]) -> type[Any]:
            for name in names:
                if default_kwargs:

                    def factory(
                        _target: type[Any] = target,
                        _defaults: dict[str, Any] = dict(default_kwargs),
                        **kwargs: Any,
                    ) -> LinearSolver:
                        merged = dict(_defaults)
                        merged.update(kwargs)
                        return _target(**merged)

                    cls._factories[name] = factory
                else:
                    cls._factories[name] = target
            return target

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> LinearSolver:
        if name not in cls._factories:
            raise ValueError(f"Unknown linear solver: {name!r}")
        return cls._factories[name](**kwargs)

    @classmethod
    def available(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._factories.keys()))

    @classmethod
    def has(cls, name: str) -> bool:
        return name in cls._factories


__all__ = [
    "LinearSolveResult",
    "LinearSolver",
    "LinearSolverRegistry",
]
