from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod

import numpy as np

from ..exceptions import PDGCShapeError, PDGCTypeError


@dataclass(frozen=True)
class SymDim:
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise PDGCShapeError(f"Invalid SymDim name: {self.name!r}")


@dataclass(frozen=True)
class DimTerm:
    coeff: int
    dims: tuple[SymDim, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "coeff", int(self.coeff))
        object.__setattr__(self, "dims", tuple(sorted(self.dims, key=lambda d: d.name)))

    def eval(self, dim_values: dict[SymDim, int]) -> int:
        value = self.coeff
        for dim in self.dims:
            if dim not in dim_values:
                raise PDGCShapeError(
                    f"Missing concrete length for dynamic dim {dim.name}"
                )
            value *= int(dim_values[dim])
        return value


@dataclass(frozen=True)
class DimExpr:
    terms: tuple[DimTerm, ...] = ()

    @classmethod
    def const(cls, value: int) -> DimExpr:
        iv = int(value)
        return cls(() if iv == 0 else (DimTerm(iv, ()),))

    @classmethod
    def from_shape(cls, shape: HybridShape) -> DimExpr:
        coeff = 1
        syms: list[SymDim] = []
        for dim in shape.dims:
            if isinstance(dim, SymDim):
                syms.append(dim)
            else:
                coeff *= dim
        return cls(() if coeff == 0 else (DimTerm(coeff, tuple(syms)),))

    def _canonical(self, raw_terms: list[DimTerm]) -> DimExpr:
        merged: dict[tuple[SymDim, ...], int] = {}
        for term in raw_terms:
            merged[term.dims] = merged.get(term.dims, 0) + term.coeff
        out = tuple(
            DimTerm(c, dims)
            for dims, c in sorted(
                merged.items(), key=lambda kv: tuple(d.name for d in kv[0])
            )
            if c != 0
        )
        return DimExpr(out)

    def __add__(self, other: DimExpr | int) -> DimExpr:
        rhs = DimExpr.const(other) if isinstance(other, int) else other
        return self._canonical([*self.terms, *rhs.terms])

    def __mul__(self, factor: int) -> DimExpr:
        iv = int(factor)
        if iv == 0:
            return DimExpr(())
        return DimExpr(tuple(DimTerm(t.coeff * iv, t.dims) for t in self.terms))

    def eval(self, dim_values: dict[SymDim, int]) -> int:
        return sum(term.eval(dim_values) for term in self.terms)


@dataclass(frozen=True)
class HybridShape:
    dims: tuple[int | SymDim, ...]

    def __post_init__(self) -> None:
        normalized: list[int | SymDim] = []
        for dim in self.dims:
            if isinstance(dim, SymDim):
                normalized.append(dim)
            elif isinstance(dim, (bool, np.bool_)) or not isinstance(
                dim, (int, np.integer)
            ):
                raise PDGCTypeError(f"Invalid shape dimension: {dim!r}")
            else:
                iv = int(dim)
                if iv < 0:
                    raise PDGCShapeError(
                        f"Shape dimension must be non-negative, got {iv}"
                    )
                normalized.append(iv)
        last_sym = max(
            (i for i, d in enumerate(normalized) if isinstance(d, SymDim)), default=-1
        )
        if last_sym > 0:
            for dim in normalized[:last_sym]:
                if isinstance(dim, int) and dim != 1:
                    raise PDGCShapeError(
                        f"Static dimension {dim} != 1 cannot precede SymDim in {tuple(normalized)}"
                    )
        object.__setattr__(self, "dims", tuple(normalized))

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def last_sym_index(self) -> int:
        return max(
            (i for i, d in enumerate(self.dims) if isinstance(d, SymDim)), default=-1
        )

    @property
    def batch_dims(self) -> tuple[int | SymDim, ...]:
        return self.dims[: self.last_sym_index + 1]

    @property
    def inner_shape(self) -> tuple[int, ...]:
        return tuple(
            int(d) for d in self.dims[self.last_sym_index + 1 :] if isinstance(d, int)
        )

    @property
    def batch_ndim(self) -> int:
        return len(self.batch_dims)

    @property
    def inner_size(self) -> int:
        return prod(self.inner_shape)

    @property
    def sym_dims(self) -> tuple[SymDim, ...]:
        seen: set[SymDim] = set()
        out: list[SymDim] = []
        for dim in self.dims:
            if isinstance(dim, SymDim) and dim not in seen:
                seen.add(dim)
                out.append(dim)
        return tuple(out)

    @property
    def is_static(self) -> bool:
        return self.last_sym_index == -1

    def total_size_expr(self) -> DimExpr:
        return DimExpr.from_shape(self)

    def concrete(self, dim_values: dict[SymDim, int]) -> tuple[int, ...]:
        out: list[int] = []
        for dim in self.dims:
            if isinstance(dim, SymDim):
                if dim not in dim_values:
                    raise PDGCShapeError(
                        f"Missing concrete length for dynamic dim {dim.name}"
                    )
                length = int(dim_values[dim])
                if length < 0:
                    raise PDGCShapeError(
                        f"Negative concrete length for {dim.name}: {length}"
                    )
                out.append(length)
            else:
                out.append(dim)
        return tuple(out)


def broadcast_hybrid_shapes(s1: HybridShape, s2: HybridShape) -> HybridShape:
    a = list(s1.dims)
    b = list(s2.dims)
    n = max(len(a), len(b))
    p1: list[int | SymDim] = [1] * (n - len(a)) + a
    p2: list[int | SymDim] = [1] * (n - len(b)) + b
    out: list[int | SymDim] = []
    for d1, d2 in zip(p1, p2):
        if d1 == d2:
            out.append(d1)
        elif d1 == 1:
            out.append(d2)
        elif d2 == 1:
            out.append(d1)
        else:
            raise PDGCShapeError(f"Cannot broadcast shapes {s1.dims} and {s2.dims}")
    return HybridShape(tuple(out))


def normalize_axis_tuple(
    axis: int | np.integer | Sequence[int | np.integer],
    ndim: int,
    allow_duplicate: bool = False,
) -> tuple[int, ...]:
    if isinstance(axis, (bool, np.bool_)):
        raise PDGCTypeError("Axis cannot be bool")
    if isinstance(axis, (int, np.integer)):
        raw_axes = (int(axis),)
    else:
        raw_axes = tuple(
            int(a)
            for a in axis
            if not isinstance(a, (bool, np.bool_)) and isinstance(a, (int, np.integer))
        )
        if len(raw_axes) != len(axis):
            raise PDGCTypeError(f"Invalid axis specification: {axis!r}")
    normalized: list[int] = []
    seen: set[int] = set()
    for a in raw_axes:
        norm = a + ndim if a < 0 else a
        if norm < 0 or norm >= ndim:
            raise ValueError(f"Axis {a} out of bounds for array of dimension {ndim}")
        if not allow_duplicate and norm in seen:
            raise ValueError(f"Duplicate axis {norm}")
        seen.add(norm)
        normalized.append(norm)
    return tuple(normalized)


__all__ = [
    "SymDim",
    "DimTerm",
    "DimExpr",
    "HybridShape",
    "broadcast_hybrid_shapes",
    "normalize_axis_tuple",
]
