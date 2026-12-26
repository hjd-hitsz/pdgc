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
        raw = os.environ.get("PDGC_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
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
        cache_dir = os.environ.get("PDGC_COMPILATION_CACHE_DIR") or None
        min_sec_raw = os.environ.get("PDGC_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.1")
        max_ent_raw = os.environ.get("PDGC_CACHE_MAX_ENTRIES", "128")
        min_batch_raw = os.environ.get("PDGC_PARALLEL_MIN_BATCH", "256")
        simd_raw = os.environ.get("PDGC_ENABLE_SIMD", "1")
        unroll_raw = os.environ.get("PDGC_INNER_UNROLL_BUDGET", "64")
        blas_dim_raw = os.environ.get("PDGC_BLAS_MIN_DIM", "24")
        blas_flops_raw = os.environ.get("PDGC_BLAS_MIN_FLOPS", "32768")
        lapack_n_raw = os.environ.get("PDGC_LAPACK_MIN_N", "48")
        cuda_block_raw = os.environ.get("PDGC_CUDA_BLOCK_SIZE", "128")
        cuda_dev_raw = os.environ.get("PDGC_CUDA_DEVICE_ID", "0")
        cuda_libdev_raw = os.environ.get("PDGC_CUDA_USE_LIBDEVICE", "0")
        cls._state = {
            "compilation_cache_dir": cache_dir,
            "persistent_cache_min_compile_time_secs": max(0.0, float(min_sec_raw)),
            "cache_max_entries": max(1, int(max_ent_raw)),
            "num_threads": cls._default_threads(),
            "parallel_min_batch": max(1, int(min_batch_raw)),
            "enable_simd": simd_raw.strip().lower() not in ("0", "false", "no", "off"),
            "inner_unroll_budget": max(1, int(unroll_raw)),
            "blas_min_dim": max(1, int(blas_dim_raw)),
            "blas_min_flops": max(1, int(blas_flops_raw)),
            "lapack_min_n": max(1, int(lapack_n_raw)),
            "cuda_block_size": max(1, int(cuda_block_raw)),
            "cuda_device_id": max(0, int(cuda_dev_raw)),
            "cuda_use_libdevice": cuda_libdev_raw.strip().lower() in ("1", "true", "yes", "on"),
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
                raise KeyError(f"Unknown pdgc config key: {key!r}")
            return cls._state[key]

    @classmethod
    def update(cls, key: str, value: Any) -> None:
        with cls._lock:
            cls._ensure_init()
            if key not in cls._state:
                raise KeyError(f"Unknown pdgc config key: {key!r}")
            if key == "compilation_cache_dir":
                cls._state[key] = None if value is None or str(value) == "" else str(value)
            elif key == "persistent_cache_min_compile_time_secs":
                v = float(value)
                if v < 0.0:
                    raise ValueError("persistent_cache_min_compile_time_secs must be >= 0")
                cls._state[key] = v
            elif key in (
                "cache_max_entries",
                "num_threads",
                "parallel_min_batch",
                "inner_unroll_budget",
                "blas_min_dim",
                "blas_min_flops",
                "lapack_min_n",
                "cuda_block_size",
            ):
                iv = int(value)
                if iv < 1:
                    raise ValueError(f"{key} must be >= 1, got {iv}")
                cls._state[key] = iv
            elif key == "cuda_device_id":
                iv = int(value)
                if iv < 0:
                    raise ValueError(f"{key} must be >= 0, got {iv}")
                cls._state[key] = iv
            elif key in ("enable_simd", "cuda_use_libdevice"):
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
