from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..exceptions import VectroTypeError


def validate_dtype(dtype: Any) -> np.dtype:
    if dtype is None:
        raise VectroTypeError("dtype cannot be None")
    canonical = np.dtype(dtype)
    if canonical not in (
        np.dtype(np.float64),
        np.dtype(np.float32),
        np.dtype(np.int64),
        np.dtype(np.int32),
        np.dtype(np.bool_),
    ):
        raise VectroTypeError(f"Unsupported dtype: {canonical}")
    return canonical


def is_float_dtype(dtype: np.dtype) -> bool:
    return dtype in (np.dtype(np.float64), np.dtype(np.float32))


def is_int_dtype(dtype: np.dtype) -> bool:
    return dtype in (np.dtype(np.int64), np.dtype(np.int32))


def is_bool_dtype(dtype: np.dtype) -> bool:
    return dtype == np.dtype(np.bool_)


def cast_array(value: Any, dtype: np.dtype) -> np.ndarray:
    target = validate_dtype(dtype)
    return np.asarray(value).astype(target, copy=False)


def normalize_axis_tuple(
    axis: int | np.integer | Sequence[int | np.integer],
    ndim: int,
    allow_duplicate: bool = False,
) -> tuple[int, ...]:
    if isinstance(axis, (bool, np.bool_)):
        raise VectroTypeError("Axis cannot be bool")
    if isinstance(axis, (int, np.integer)):
        raw_axes = (int(axis),)
    else:
        raw_axes = tuple(
            int(a)
            for a in axis
            if not isinstance(a, (bool, np.bool_)) and isinstance(a, (int, np.integer))
        )
        if len(raw_axes) != len(axis):
            raise VectroTypeError(f"Invalid axis specification: {axis!r}")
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
    "validate_dtype",
    "is_float_dtype",
    "is_int_dtype",
    "is_bool_dtype",
    "cast_array",
    "normalize_axis_tuple",
]
