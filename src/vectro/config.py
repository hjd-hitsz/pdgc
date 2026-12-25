from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class RuntimeConfig:
    _lock = threading.RLock()
    _local = threading.local()
    _state: dict[str, Any] = {}
    _initialized = False

    @classmethod
    def _default_threads(cls) -> int:
        raw = os.environ.get("VECTRO_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
        if raw is not None:
            try:
                val = int(raw)
                if val >= 1:
                    return val
            except ValueError:
                pass
        return max(1, min(os.cpu_count() or 1, 8))

    @classmethod
    def _ensure_init(cls) -> None:
        if cls._initialized:
            return
        cache_dir = os.environ.get("VECTRO_COMPILATION_CACHE_DIR") or None
        min_sec_raw = os.environ.get("VECTRO_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.1")
        max_ent_raw = os.environ.get("VECTRO_CACHE_MAX_ENTRIES", "128")
        min_batch_raw = os.environ.get("VECTRO_PARALLEL_MIN_BATCH", "256")
        simd_raw = os.environ.get("VECTRO_ENABLE_SIMD", "1")
        cls._state = {
            "compilation_cache_dir": cache_dir,
            "persistent_cache_min_compile_time_secs": max(0.0, float(min_sec_raw)),
            "cache_max_entries": max(1, int(max_ent_raw)),
            "num_threads": cls._default_threads(),
            "parallel_min_batch": max(1, int(min_batch_raw)),
            "enable_simd": simd_raw.strip().lower() not in ("0", "false", "no", "off"),
        }
        cls._initialized = True

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._initialized = False
            cls._ensure_init()
            if hasattr(cls._local, "thread_stack"):
                cls._local.thread_stack.clear()

    @classmethod
    def snapshot(cls) -> dict[str, Any]:
        with cls._lock:
            cls._ensure_init()
            out = dict(cls._state)
        out["num_threads"] = cls.get_num_threads()
        return out

    @classmethod
    def get(cls, key: str) -> Any:
        if key == "num_threads":
            return cls.get_num_threads()
        with cls._lock:
            cls._ensure_init()
            if key not in cls._state:
                raise KeyError(f"Unknown vectro config key: {key!r}")
            return cls._state[key]

    @classmethod
    def update(cls, key: str, value: Any) -> None:
        with cls._lock:
            cls._ensure_init()
            if key not in cls._state:
                raise KeyError(f"Unknown vectro config key: {key!r}")
            if key == "compilation_cache_dir":
                cls._state[key] = None if value is None or str(value) == "" else str(value)
            elif key == "persistent_cache_min_compile_time_secs":
                v = float(value)
                if v < 0.0:
                    raise ValueError("persistent_cache_min_compile_time_secs must be >= 0")
                cls._state[key] = v
            elif key in ("cache_max_entries", "num_threads", "parallel_min_batch"):
                iv = int(value)
                if iv < 1:
                    raise ValueError(f"{key} must be >= 1, got {iv}")
                cls._state[key] = iv
            elif key == "enable_simd":
                cls._state[key] = bool(value)

    @classmethod
    def get_num_threads(cls) -> int:
        stack: list[int] | None = getattr(cls._local, "thread_stack", None)
        if stack:
            return stack[-1]
        with cls._lock:
            cls._ensure_init()
            return int(cls._state["num_threads"])

    @classmethod
    def set_num_threads(cls, num_threads: int) -> None:
        cls.update("num_threads", num_threads)

    @classmethod
    def effective_threads(cls, batch_len: int) -> int:
        limit = cls.get_num_threads()
        if limit <= 1 or batch_len < int(cls.get("parallel_min_batch")):
            return 1
        return min(limit, int(batch_len))

    @classmethod
    def _push_thread_limit(cls, limit: int) -> None:
        iv = int(limit)
        if iv < 1:
            raise ValueError(f"Thread limit must be >= 1, got {iv}")
        stack: list[int] | None = getattr(cls._local, "thread_stack", None)
        if stack is None:
            stack = []
            cls._local.thread_stack = stack
        stack.append(iv)

    @classmethod
    def _pop_thread_limit(cls) -> None:
        stack: list[int] | None = getattr(cls._local, "thread_stack", None)
        if stack:
            stack.pop()


def get(key: str) -> Any:
    return RuntimeConfig.get(key)


def update(key: str, value: Any) -> None:
    RuntimeConfig.update(key, value)


def reset() -> None:
    RuntimeConfig.reset()


def get_config() -> dict[str, Any]:
    return RuntimeConfig.snapshot()


def update_config(key: str, value: Any) -> None:
    RuntimeConfig.update(key, value)


def reset_config() -> None:
    RuntimeConfig.reset()


def get_num_threads() -> int:
    return RuntimeConfig.get_num_threads()


def set_num_threads(num_threads: int) -> None:
    RuntimeConfig.set_num_threads(num_threads)


@contextmanager
def thread_limits(num_threads: int) -> Iterator[int]:
    RuntimeConfig._push_thread_limit(num_threads)
    try:
        yield RuntimeConfig.get_num_threads()
    finally:
        RuntimeConfig._pop_thread_limit()


__all__ = [
    "RuntimeConfig",
    "get",
    "update",
    "reset",
    "get_config",
    "update_config",
    "reset_config",
    "get_num_threads",
    "set_num_threads",
    "thread_limits",
]
