from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from ...config import RuntimeConfig


class _RangeExecutorPool:
    _lock = threading.RLock()
    _pool: ThreadPoolExecutor | None = None
    _max_workers: int = 0

    @classmethod
    def acquire(cls, n_threads: int) -> ThreadPoolExecutor:
        needed = max(1, int(n_threads))
        with cls._lock:
            if cls._pool is None or cls._max_workers < needed:
                old = cls._pool
                cls._pool = ThreadPoolExecutor(
                    max_workers=needed,
                    thread_name_prefix="vectro",
                )
                cls._max_workers = needed
                if old is not None:
                    old.shutdown(wait=False)
            return cls._pool

    @classmethod
    def shutdown(cls) -> None:
        with cls._lock:
            if cls._pool is not None:
                cls._pool.shutdown(wait=True)
                cls._pool = None
                cls._max_workers = 0


def partition_aligned_ranges(
    total_len: int,
    n_chunks: int,
    simd_align: int,
) -> list[tuple[int, int]]:
    total = int(total_len)
    if total <= 0:
        return []
    align = max(1, int(simd_align))
    n_blocks = (total + align - 1) // align
    actual = min(max(1, int(n_chunks)), n_blocks)
    if actual <= 1:
        return [(0, total)]
    base_blocks, extra = divmod(n_blocks, actual)
    chunks: list[tuple[int, int]] = []
    pos = 0
    for idx in range(actual):
        blk = base_blocks + (1 if idx < extra else 0)
        end = min(total, pos + blk * align)
        if pos < end:
            chunks.append((pos, end))
        pos = end
    return chunks


def dispatch_range_chunks(
    total_len: int,
    simd_align: int,
    worker_fn: Callable[[int, int], int],
) -> int:
    total = int(total_len)
    if total <= 0:
        return int(worker_fn(0, 0))
    n_threads = RuntimeConfig.effective_threads(total)
    if n_threads <= 1:
        return int(worker_fn(0, total))
    chunks = partition_aligned_ranges(total, n_threads, simd_align)
    if len(chunks) <= 1:
        return int(worker_fn(0, total))

    pool = _RangeExecutorPool.acquire(len(chunks))
    futures: list[Future[int]] = [pool.submit(worker_fn, s, e) for s, e in chunks[1:]]
    statuses: list[int] = []
    first_exc: BaseException | None = None
    try:
        statuses.append(int(worker_fn(chunks[0][0], chunks[0][1])))
    except BaseException as exc:
        first_exc = exc
    for fut in futures:
        try:
            statuses.append(int(fut.result()))
        except BaseException as exc:
            if first_exc is None:
                first_exc = exc
    if first_exc is not None:
        raise first_exc
    for status in statuses:
        if status != 0:
            return status
    return 0


def shutdown_parallel_pool() -> None:
    _RangeExecutorPool.shutdown()


__all__ = [
    "partition_aligned_ranges",
    "dispatch_range_chunks",
    "shutdown_parallel_pool",
]
