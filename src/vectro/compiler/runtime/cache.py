from __future__ import annotations

import hashlib
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np

from ...config import RuntimeConfig
from ...exceptions import VectroTypeError

T = TypeVar("T")


class _ReadonlyDigestCache:
    _lock = threading.Lock()
    _entries: dict[int, tuple[tuple[int, ...], str, int, str, Any]] = {}

    @classmethod
    def get_or_compute(cls, arr: np.ndarray) -> str:
        obj_id = id(arr)
        shape = arr.shape
        dtype_str = arr.dtype.str
        data_ptr = int(arr.ctypes.data)
        with cls._lock:
            cached = cls._entries.get(obj_id)
            if (
                cached is not None
                and cached[0] == shape
                and cached[1] == dtype_str
                and cached[2] == data_ptr
            ):
                return cached[3]
        digest = hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()

        def _cleanup(_ref: Any = None, key: int = obj_id) -> None:
            with cls._lock:
                cls._entries.pop(key, None)

        try:
            finalizer = weakref.finalize(arr, _cleanup)
        except TypeError:
            return digest
        with cls._lock:
            if len(cls._entries) >= 1024:
                cls._entries.clear()
            cls._entries[obj_id] = (shape, dtype_str, data_ptr, digest, finalizer)
        return digest


def freeze_static_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value).__qualname__, value)
    if isinstance(value, np.generic):
        return ("np.generic", value.dtype.str, value.tobytes())
    if isinstance(value, np.ndarray):
        if value.flags.c_contiguous and not value.flags.writeable:
            digest = _ReadonlyDigestCache.get_or_compute(value)
            return ("ndarray", value.shape, value.dtype.str, digest)
        contig = value if value.flags.c_contiguous else np.ascontiguousarray(value)
        digest = hashlib.blake2b(contig.tobytes(), digest_size=16).hexdigest()
        return ("ndarray", contig.shape, contig.dtype.str, digest)
    if isinstance(value, tuple):
        return ("tuple", tuple(freeze_static_value(v) for v in value))
    if isinstance(value, list):
        return ("list", tuple(freeze_static_value(v) for v in value))
    if isinstance(value, dict):
        items = tuple(
            sorted((freeze_static_value(k), freeze_static_value(v)) for k, v in value.items())
        )
        return ("dict", items)
    if isinstance(value, (set, frozenset)):
        items = tuple(sorted(freeze_static_value(v) for v in value))
        return (type(value).__qualname__, items)
    try:
        hash(value)
    except TypeError as exc:
        raise VectroTypeError(
            f"Unhashable static argument of type {type(value).__qualname__}"
        ) from exc
    return (type(value).__module__, type(value).__qualname__, value)


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    compiles: int = 0
    evictions: int = 0


class ShapePolyCache(Generic[T]):
    def __init__(self, max_entries: int | None = None) -> None:
        self._entries: OrderedDict[Any, T] = OrderedDict()
        self._lock = threading.RLock()
        self._max_entries = max_entries
        self.stats = CacheStats()

    def _effective_limit(self) -> int:
        if self._max_entries is not None:
            return max(1, int(self._max_entries))
        return max(1, int(RuntimeConfig.get("cache_max_entries")))

    def get(self, key: Any) -> T | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.stats.misses += 1
                return None
            self._entries.move_to_end(key)
            self.stats.hits += 1
            return entry

    def put(self, key: Any, value: T) -> T:
        with self._lock:
            is_new = key not in self._entries
            if is_new:
                self.stats.compiles += 1
            self._entries[key] = value
            self._entries.move_to_end(key)
            limit = self._effective_limit()
            while len(self._entries) > limit:
                self._entries.popitem(last=False)
                self.stats.evictions += 1
            return value

    def values(self) -> tuple[T, ...]:
        with self._lock:
            return tuple(self._entries.values())

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.stats = CacheStats()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


__all__ = ["freeze_static_value", "CacheStats", "ShapePolyCache"]
