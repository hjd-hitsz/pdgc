from __future__ import annotations

import os
import site
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import llvmlite.binding as llvm
import llvmlite.ir as ir

from ....config import RuntimeConfig
from ....exceptions import PDGCCompileError
from ..llvm._disk_cache import DiskObjectCache
from .driver import CUDAFunction, CUDAModule, cuda_device_info, get_cuda_context


def find_libdevice_bc() -> Path | None:
    candidates: list[Path] = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        raw = os.environ.get(env_key)
        if raw:
            candidates.append(Path(raw) / "nvvm" / "libdevice" / "libdevice.10.bc")
    candidates.append(Path("/usr/local/cuda/nvvm/libdevice/libdevice.10.bc"))
    candidates.append(Path("/usr/lib/nvidia-cuda-toolkit/libdevice/libdevice.10.bc"))

    site_dirs: list[str] = []
    if hasattr(site, "getsitepackages"):
        site_dirs.extend(site.getsitepackages())
    if hasattr(site, "getusersitepackages"):
        user_site = site.getusersitepackages()
        if isinstance(user_site, str):
            site_dirs.append(user_site)
    for entry in sys.path:
        if entry and entry not in site_dirs:
            site_dirs.append(entry)

    rel_paths = (
        Path("nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc"),
        Path("triton/backends/nvidia/lib/libdevice.10.bc"),
        Path("triton/third_party/cuda/lib/libdevice.10.bc"),
    )
    for base in site_dirs:
        root = Path(base)
        for rel in rel_paths:
            candidates.append(root / rel)

    for path in candidates:
        if path.is_file():
            return path
    return None


def select_nvptx_target(compute_cap: tuple[int, int]) -> tuple[str, str]:
    cap = (int(compute_cap[0]), int(compute_cap[1]))
    if cap >= (12, 0):
        return ("sm_120", "+ptx87")
    if cap >= (9, 0):
        return ("sm_90", "+ptx80")
    if cap >= (8, 9):
        return ("sm_89", "+ptx80")
    if cap >= (8, 0):
        return ("sm_80", "+ptx78")
    if cap >= (7, 5):
        return ("sm_75", "+ptx70")
    return ("sm_80", "+ptx78")


class CUDAJITEngine:
    _default_lock = threading.RLock()
    _default_instance: CUDAJITEngine | None = None

    def __init__(self, disk_cache: DiskObjectCache | None = None) -> None:
        self.disk_cache = disk_cache if disk_cache is not None else DiskObjectCache()

    @classmethod
    def default(cls) -> CUDAJITEngine:
        with cls._default_lock:
            if cls._default_instance is None:
                cls._default_instance = cls()
            return cls._default_instance

    def compile_ir(
        self,
        ir_text: str,
        entry_names: Sequence[str],
        *,
        opt_level: int = 3,
        device_id: int = 0,
        use_libdevice: bool = False,
    ) -> tuple[dict[str, CUDAFunction], CUDAModule, str]:
        if not entry_names:
            raise PDGCCompileError("entry_names must be non-empty")
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()

        opt = max(0, min(int(opt_level), 3))
        triple = "nvptx64-nvidia-cuda"
        info = cuda_device_info(device_id)
        cpu, features = select_nvptx_target(info["compute_cap"])
        ctx = get_cuda_context(device_id)

        cache_enabled = self.disk_cache.enabled()
        cache_key = ""
        if cache_enabled:
            cache_key = self.disk_cache.make_key(
                triple,
                cpu,
                {features: True, "libdevice": bool(use_libdevice)},
                opt,
                False,
                ir_text,
            )
            cached_ptx = self.disk_cache.get(cache_key)
            if cached_ptx is not None:
                ptx_text = cached_ptx.decode("utf-8")
                funcs, mod = ctx.load_ptx(ptx_text, entry_names)
                return funcs, mod, ptx_text

        t0 = time.perf_counter()
        target = llvm.Target.from_triple(triple)
        tm = target.create_target_machine(cpu=cpu, features=features, opt=opt)
        try:
            llmod = llvm.parse_assembly(ir_text)
            llmod.verify()
        except Exception as exc:
            raise PDGCCompileError(
                f"NVPTX LLVM IR verification failed for {entry_names[0]!r}: {exc}"
            ) from exc

        if use_libdevice:
            bc_path = find_libdevice_bc()
            if bc_path is None:
                raise PDGCCompileError(
                    "use_libdevice=True requested, but libdevice.10.bc not found"
                )
            libdev_mod = llvm.parse_bitcode(bc_path.read_bytes())
            llmod.link_in(libdev_mod, preserve=False)
            llmod.verify()

        if opt > 0:
            pto = llvm.create_pipeline_tuning_options(speed_level=opt)
            pto.loop_vectorization = False
            pb = llvm.create_pass_builder(tm, pto)
            pb.getModulePassManager().run(llmod, pb)

        ptx_text = str(tm.emit_assembly(llmod))
        elapsed = time.perf_counter() - t0

        if cache_enabled:
            min_secs = float(RuntimeConfig.get("persistent_cache_min_compile_time_secs"))
            if elapsed >= min_secs:
                self.disk_cache.put(cache_key, ptx_text.encode("utf-8"), elapsed)

        funcs, mod = ctx.load_ptx(ptx_text, entry_names)
        return funcs, mod, ptx_text

    def compile_module(
        self,
        module: ir.Module,
        entry_names: Sequence[str],
        *,
        opt_level: int = 3,
        device_id: int = 0,
        use_libdevice: bool = False,
    ) -> tuple[dict[str, CUDAFunction], CUDAModule, str]:
        return self.compile_ir(
            str(module),
            entry_names,
            opt_level=opt_level,
            device_id=device_id,
            use_libdevice=use_libdevice,
        )


__all__ = [
    "find_libdevice_bc",
    "select_nvptx_target",
    "CUDAJITEngine",
]
