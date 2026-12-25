from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import llvmlite

from ....config import RuntimeConfig


@dataclass
class DiskCacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0


class DiskObjectCache:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stats = DiskCacheStats()

    @property
    def stats(self) -> DiskCacheStats:
        with self._lock:
            return DiskCacheStats(
                hits=self._stats.hits,
                misses=self._stats.misses,
                writes=self._stats.writes,
            )

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = DiskCacheStats()

    def cache_dir(self) -> Path | None:
        raw = RuntimeConfig.get("compilation_cache_dir")
        if raw is None:
            return None
        return Path(str(raw))

    def enabled(self) -> bool:
        return self.cache_dir() is not None

    def make_key(
        self,
        target_triple: str,
        cpu_name: str,
        cpu_features: dict[str, Any],
        opt_level: int,
        enable_simd: bool,
        ir_text: str,
    ) -> str:
        active_feats = sorted(k for k, v in cpu_features.items() if v)
        meta = json.dumps(
            {
                "abi": 2,
                "llvmlite": llvmlite.__version__,
                "triple": target_triple,
                "cpu": cpu_name,
                "features": active_feats,
                "opt": int(opt_level),
                "simd": bool(enable_simd),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        h = hashlib.sha256()
        h.update(meta.encode("utf-8"))
        h.update(b"\x00")
        h.update(ir_text.encode("utf-8"))
        return h.hexdigest()

    def entry_path(self, key: str) -> Path | None:
        cdir = self.cache_dir()
        if cdir is None:
            return None
        return cdir / f"{key}.o"

    def get(self, key: str) -> bytes | None:
        path = self.entry_path(key)
        if path is None:
            return None
        if not path.is_file():
            with self._lock:
                self._stats.misses += 1
            return None
        try:
            data = path.read_bytes()
        except OSError:
            with self._lock:
                self._stats.misses += 1
            return None
        if not data:
            with self._lock:
                self._stats.misses += 1
            return None
        with self._lock:
            self._stats.hits += 1
        return data

    def put(self, key: str, obj_bytes: bytes, elapsed_secs: float) -> Path | None:
        cdir = self.cache_dir()
        if cdir is None or not obj_bytes:
            return None
        min_secs = float(RuntimeConfig.get("persistent_cache_min_compile_time_secs"))
        if elapsed_secs < min_secs:
            return None
        cdir.mkdir(parents=True, exist_ok=True)
        dst = cdir / f"{key}.o"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=str(cdir))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(obj_bytes)
                fh.flush()
            os.replace(tmp_name, dst)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        with self._lock:
            self._stats.writes += 1
        return dst


__all__ = ["DiskCacheStats", "DiskObjectCache"]
