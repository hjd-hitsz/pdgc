from __future__ import annotations

from typing import Any

import numpy as np

from ..exceptions import PDGCTypeError


def validate_dtype(dtype: Any) -> np.dtype:
    if dtype is None:
        raise PDGCTypeError("dtype cannot be None")
    canonical = np.dtype(dtype)
    if canonical not in (
        np.dtype(np.float64),
        np.dtype(np.float32),
        np.dtype(np.int64),
        np.dtype(np.int32),
        np.dtype(np.bool_),
    ):
        raise PDGCTypeError(f"Unsupported dtype: {canonical}")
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


__all__ = [
    "validate_dtype",
    "is_float_dtype",
    "is_int_dtype",
    "is_bool_dtype",
    "cast_array",
]
