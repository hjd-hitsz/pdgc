from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import llvmlite
import numpy as np
import scipy

import vectro as vt


@dataclass(frozen=True)
class BenchStat:
    name: str
    median_ms: float
    p25_ms: float
    p75_ms: float
    iqr_ms: float
    min_ms: float
    max_ms: float
    cold_compile_ms: float
    disk_cache_load_ms: float
    execution_mode: str
    ffi_calls: int
    python_callbacks: int
    compile_count: int
    checksum: float
    iters: int = 0
    value: Any = field(default=None, repr=False)
    extra: dict[str, Any] = field(default_factory=dict)


def summarize_samples(samples_ms: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples_ms must be non-empty")
    p25, med, p75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_ms": float(med),
        "p25_ms": float(p25),
        "p75_ms": float(p75),
        "iqr_ms": float(p75 - p25),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def checksum_tree(tree: Any) -> float:
    leaves, _ = vt.tree_flatten(tree)
    total = 0.0
    for leaf in leaves:
        arr = np.asarray(leaf, dtype=np.float64)
        total += float(np.sum(np.abs(arr)))
    return total


def measure_callable(
    name: str,
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    repeats: int = 7,
    cold_compile_ms: float = 0.0,
    disk_cache_load_ms: float = 0.0,
    execution_mode: str = "",
    ffi_calls: int = 0,
    python_callbacks: int = 0,
    compile_count: int = 0,
    checksum_fn: Callable[[Any], float] | None = None,
    iters_fn: Callable[[Any], int] | None = None,
    extra: dict[str, Any] | None = None,
) -> BenchStat:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    last: Any = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    summary = summarize_samples(samples)
    if isinstance(last, vt.SolverResult):
        execution_mode = execution_mode or last.execution_mode
        ffi_calls = ffi_calls or last.ffi_calls
        python_callbacks = python_callbacks or last.python_callbacks
        compile_count = compile_count or last.compile_count
    chk = float(checksum_fn(last)) if checksum_fn is not None else 0.0
    iters = (
        int(iters_fn(last))
        if iters_fn is not None
        else (last.num_iters if isinstance(last, vt.SolverResult) else 0)
    )
    return BenchStat(
        name=name,
        median_ms=summary["median_ms"],
        p25_ms=summary["p25_ms"],
        p75_ms=summary["p75_ms"],
        iqr_ms=summary["iqr_ms"],
        min_ms=summary["min_ms"],
        max_ms=summary["max_ms"],
        cold_compile_ms=cold_compile_ms,
        disk_cache_load_ms=disk_cache_load_ms,
        execution_mode=execution_mode,
        ffi_calls=ffi_calls,
        python_callbacks=python_callbacks,
        compile_count=compile_count,
        checksum=chk,
        iters=iters,
        value=last,
        extra=dict(extra) if extra is not None else {},
    )


def fmt_time(ms: float) -> str:
    if ms < 1.0:
        return f"{ms * 1000.0:7.1f} us"
    return f"{ms:7.3f} ms"


def fmt_stat(stat: BenchStat) -> str:
    if stat.median_ms < 1.0:
        return f"{stat.median_ms * 1000.0:7.1f} us (IQR {stat.iqr_ms * 1000.0:5.1f} us)"
    return f"{stat.median_ms:7.3f} ms (IQR {stat.iqr_ms:5.3f} ms)"


def stat_to_dict(stat: BenchStat) -> dict[str, Any]:
    return {
        "name": stat.name,
        "median_ms": stat.median_ms,
        "p25_ms": stat.p25_ms,
        "p75_ms": stat.p75_ms,
        "iqr_ms": stat.iqr_ms,
        "min_ms": stat.min_ms,
        "max_ms": stat.max_ms,
        "cold_compile_ms": stat.cold_compile_ms,
        "disk_cache_load_ms": stat.disk_cache_load_ms,
        "execution_mode": stat.execution_mode,
        "ffi_calls": stat.ffi_calls,
        "python_callbacks": stat.python_callbacks,
        "compile_count": stat.compile_count,
        "checksum": stat.checksum,
        "iters": stat.iters,
        "extra": stat.extra,
    }


def write_json_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    return parts[1].strip()
    return platform.processor() or platform.machine()


def _compiler_version() -> str:
    for cxx in ("g++", "clang++"):
        exe = shutil.which(cxx)
        if exe is None:
            continue
        out = subprocess.check_output([exe, "--version"], text=True, stderr=subprocess.STDOUT)
        first = out.splitlines()[0].strip() if out.splitlines() else cxx
        return first
    return "unavailable"


def collect_env_info() -> dict[str, Any]:
    return {
        "vectro": vt.get_version(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "llvmlite": llvmlite.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model_name(),
        "cpu_count": os.cpu_count() or 1,
        "cxx": _compiler_version(),
        "num_threads_default": vt.get_num_threads(),
    }


__all__ = [
    "BenchStat",
    "summarize_samples",
    "checksum_tree",
    "measure_callable",
    "fmt_time",
    "fmt_stat",
    "stat_to_dict",
    "write_json_report",
    "collect_env_info",
]
