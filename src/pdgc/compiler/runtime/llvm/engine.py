from __future__ import annotations

import ctypes
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import llvmlite.binding as llvm
import llvmlite.ir as ir
import numpy as np

from ....config import RuntimeConfig
from ....exceptions import (
    PDGCBoundsError,
    PDGCCompileError,
    PDGCError,
    PDGCShapeError,
    PDGCTypeError,
)
from ....typing.shapes import SymDim
from ...ir.kernel_ir import BatchLoop, KernelIR, SmallLinalgStage
from ..abi import KernelStatus, WorkspacePlan, WorkspacePool
from ..parallel import dispatch_range_chunks
from ._blas_symbols import required_blas_symbols
from ._disk_cache import DiskObjectCache
from ._simd_emit import detect_simd_width
from .kernel_emit import emit_kernel_module, range_entry_name


@dataclass
class _JITHandle:
    lljit: Any
    rt: Any
    target_machine: Any
    llvm_ir: str
    from_disk_cache: bool = False


def compile_module_to_object(llmod: Any, tm: Any) -> bytes:
    return bytes(tm.emit_object(llmod))


class LLVMJITEngine:
    _default_lock = threading.RLock()
    _default_instance: LLVMJITEngine | None = None

    def __init__(self, disk_cache: DiskObjectCache | None = None) -> None:
        self.disk_cache = disk_cache if disk_cache is not None else DiskObjectCache()

    @classmethod
    def default(cls) -> LLVMJITEngine:
        with cls._default_lock:
            if cls._default_instance is None:
                cls._default_instance = cls()
            return cls._default_instance

    def load_or_compile_module(
        self,
        ir_text: str,
        export_symbols: Sequence[str],
        opt_level: int = 3,
    ) -> tuple[dict[str, int], _JITHandle]:
        if not export_symbols:
            raise PDGCCompileError("export_symbols must be non-empty")
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()

        opt = max(0, min(int(opt_level), 3))
        triple = llvm.get_default_triple()
        cpu = llvm.get_host_cpu_name()
        feats = llvm.get_host_cpu_features()
        target = llvm.Target.from_triple(triple)
        tm = target.create_target_machine(cpu=cpu, features=feats.flatten(), opt=opt)
        primary = export_symbols[0]
        blas_syms = required_blas_symbols(ir_text)

        cache_enabled = self.disk_cache.enabled()
        cache_key = ""
        if cache_enabled:
            cache_key = self.disk_cache.make_key(
                triple,
                cpu,
                {str(k): bool(v) for k, v in feats.items()},
                opt,
                bool(RuntimeConfig.get("enable_simd")),
                ir_text,
            )
            cached_obj = self.disk_cache.get(cache_key)
            if cached_obj is not None:
                lljit = llvm.create_lljit_compiler(tm)
                jb = llvm.JITLibraryBuilder().add_object_img(cached_obj).add_current_process()
                for sym_name, sym_addr in blas_syms.items():
                    jb = jb.import_symbol(sym_name, sym_addr)
                for sym in export_symbols:
                    jb = jb.export_symbol(sym)
                rt = jb.link(lljit, f"{primary}_lib")
                addrs = {sym: int(rt[sym]) for sym in export_symbols}
                return addrs, _JITHandle(
                    lljit=lljit,
                    rt=rt,
                    target_machine=tm,
                    llvm_ir=ir_text,
                    from_disk_cache=True,
                )

        t0 = time.perf_counter()
        try:
            llmod = llvm.parse_assembly(ir_text)
            llmod.verify()
        except Exception as exc:
            raise PDGCCompileError(f"LLVM IR verification failed for {primary!r}: {exc}") from exc

        if opt > 0:
            pto = llvm.create_pipeline_tuning_options(speed_level=opt)
            pto.loop_vectorization = False
            pb = llvm.create_pass_builder(tm, pto)
            pb.getModulePassManager().run(llmod, pb)

        optimized_ir = str(llmod)
        lljit = llvm.create_lljit_compiler(tm)
        jb = llvm.JITLibraryBuilder().add_ir(optimized_ir).add_current_process()
        for sym_name, sym_addr in blas_syms.items():
            jb = jb.import_symbol(sym_name, sym_addr)
        for sym in export_symbols:
            jb = jb.export_symbol(sym)
        rt = jb.link(lljit, f"{primary}_lib")
        addrs = {sym: int(rt[sym]) for sym in export_symbols}
        elapsed = time.perf_counter() - t0

        if cache_enabled:
            min_secs = float(RuntimeConfig.get("persistent_cache_min_compile_time_secs"))
            if elapsed >= min_secs:
                obj_bytes = compile_module_to_object(llmod, tm)
                self.disk_cache.put(cache_key, obj_bytes, elapsed)

        return addrs, _JITHandle(
            lljit=lljit,
            rt=rt,
            target_machine=tm,
            llvm_ir=optimized_ir,
            from_disk_cache=False,
        )

    def compile_module(
        self,
        module: ir.Module,
        export_symbols: Sequence[str],
        opt_level: int = 3,
    ) -> tuple[dict[str, int], _JITHandle]:
        return self.load_or_compile_module(str(module), export_symbols, opt_level=opt_level)

    def compile_function(
        self,
        module: ir.Module,
        entry_name: str,
        opt_level: int = 3,
    ) -> tuple[int, _JITHandle]:
        addrs, handle = self.compile_module(module, (entry_name,), opt_level=opt_level)
        return addrs[entry_name], handle

    def compile_kernel(self, kernel_ir: KernelIR, opt_level: int = 3) -> LLVMKernel:
        module = emit_kernel_module(kernel_ir)
        rname = range_entry_name(kernel_ir.name)
        exports = (kernel_ir.name, rname) if rname in module.globals else (kernel_ir.name,)
        addrs, handle = self.compile_module(module, exports, opt_level=opt_level)
        return LLVMKernel(
            kernel_ir=kernel_ir,
            fn_address=addrs[kernel_ir.name],
            jit_handle=handle,
            range_fn_address=addrs.get(rname),
        )


def load_or_compile_module(
    ir_text: str,
    export_symbols: Sequence[str],
    opt_level: int = 3,
) -> tuple[dict[str, int], _JITHandle]:
    return LLVMJITEngine.default().load_or_compile_module(
        ir_text, export_symbols, opt_level=opt_level
    )


def compile_module_function(
    module: ir.Module,
    entry_name: str,
    opt_level: int = 3,
) -> tuple[int, _JITHandle]:
    return LLVMJITEngine.default().compile_function(module, entry_name, opt_level=opt_level)


class LLVMKernel:
    def __init__(
        self,
        kernel_ir: KernelIR,
        fn_address: int,
        jit_handle: _JITHandle,
        range_fn_address: int | None = None,
    ) -> None:
        self._kernel_ir = kernel_ir
        self._fn_address = int(fn_address)
        self._range_fn_address = int(range_fn_address) if range_fn_address is not None else None
        self._jit_handle = jit_handle
        self._ws_plan = WorkspacePlan(kernel_ir.workspaces)
        self._ws_pool = WorkspacePool(64)
        self._cfn = ctypes.CFUNCTYPE(
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        )(self._fn_address)
        self._range_cfn: Any | None = None
        self._range_dim: SymDim | int | None = None
        if self._range_fn_address is not None:
            self._range_cfn = ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
            )(self._range_fn_address)
            stage0 = kernel_ir.stages[0]
            assert isinstance(stage0, (BatchLoop, SmallLinalgStage))
            self._range_dim = stage0.loop_dims[0]

    @property
    def name(self) -> str:
        return self._kernel_ir.name

    @property
    def kernel_ir(self) -> KernelIR:
        return self._kernel_ir

    @property
    def fn_address(self) -> int:
        return self._fn_address

    @property
    def range_fn_address(self) -> int | None:
        return self._range_fn_address

    @property
    def llvm_ir(self) -> str | None:
        return self._jit_handle.llvm_ir

    @property
    def from_disk_cache(self) -> bool:
        return self._jit_handle.from_disk_cache

    def call(
        self,
        inputs: Sequence[np.ndarray],
        dim_values: dict[SymDim, int],
        outputs: Sequence[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, ...]:
        kir = self._kernel_ir
        if len(inputs) != len(kir.inputs):
            raise PDGCShapeError(
                f"Kernel {kir.name!r} expects {len(kir.inputs)} inputs, got {len(inputs)}"
            )
        sym_vals = np.empty(max(len(kir.sym_dims), 1), dtype=np.int64)
        for i, sym in enumerate(kir.sym_dims):
            if sym not in dim_values:
                raise PDGCShapeError(f"Missing concrete length for dynamic dim {sym.name}")
            v = int(dim_values[sym])
            if v < 0:
                raise PDGCShapeError(f"Negative concrete length for {sym.name}: {v}")
            sym_vals[i] = v

        in_arrays: list[np.ndarray] = []
        in_ptrs = (ctypes.c_void_p * max(len(kir.inputs), 1))()
        for i, (spec, raw) in enumerate(zip(kir.inputs, inputs)):
            arr = np.asarray(raw)
            if arr.dtype != spec.dtype:
                raise PDGCTypeError(
                    f"Input {spec.name!r} dtype mismatch: {arr.dtype} vs {spec.dtype}"
                )
            expected = spec.shape.concrete(dim_values)
            if arr.shape != expected:
                raise PDGCShapeError(
                    f"Input {spec.name!r} shape mismatch: {arr.shape} vs {expected}"
                )
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            in_arrays.append(arr)
            in_ptrs[i] = ctypes.c_void_p(arr.ctypes.data)

        out_arrays: list[np.ndarray] = []
        out_ptrs = (ctypes.c_void_p * max(len(kir.outputs), 1))()
        if outputs is None:
            for i, spec in enumerate(kir.outputs):
                arr = np.empty(spec.shape.concrete(dim_values), dtype=spec.dtype)
                out_arrays.append(arr)
                out_ptrs[i] = ctypes.c_void_p(arr.ctypes.data)
        else:
            if len(outputs) != len(kir.outputs):
                raise PDGCShapeError(
                    f"Kernel {kir.name!r} expects {len(kir.outputs)} outputs, got {len(outputs)}"
                )
            for i, (spec, arr) in enumerate(zip(kir.outputs, outputs)):
                if arr.dtype != spec.dtype:
                    raise PDGCTypeError(
                        f"Output {spec.name!r} dtype mismatch: {arr.dtype} vs {spec.dtype}"
                    )
                expected = spec.shape.concrete(dim_values)
                if arr.shape != expected:
                    raise PDGCShapeError(
                        f"Output {spec.name!r} shape mismatch: {arr.shape} vs {expected}"
                    )
                if not arr.flags.c_contiguous:
                    raise PDGCShapeError(f"Output {spec.name!r} must be C-contiguous")
                out_arrays.append(arr)
                out_ptrs[i] = ctypes.c_void_p(arr.ctypes.data)

        _, total_ws = self._ws_plan.resolve(dim_values)
        range_cfn = self._range_cfn
        range_dim = self._range_dim
        b0 = (
            (int(dim_values[range_dim]) if isinstance(range_dim, SymDim) else int(range_dim))
            if range_dim is not None
            else 0
        )
        use_parallel = (
            range_cfn is not None
            and range_dim is not None
            and RuntimeConfig.effective_threads(b0) > 1
        )
        if use_parallel and range_cfn is not None and range_dim is not None:
            simd_align = max((detect_simd_width(spec.dtype) for spec in kir.outputs), default=1)
            sym_i = sym_vals.ctypes.data
            in_i = ctypes.addressof(in_ptrs)
            out_i = ctypes.addressof(out_ptrs)

            def _run_chunk(start: int, end: int) -> int:
                ws_local = self._ws_pool.acquire(total_ws)
                return int(
                    range_cfn(sym_i, in_i, out_i, ws_local.ctypes.data, total_ws, start, end)
                )

            status = dispatch_range_chunks(b0, simd_align, _run_chunk)
        else:
            ws_buf = self._ws_pool.acquire(total_ws)
            status = int(
                self._cfn(
                    ctypes.c_void_p(sym_vals.ctypes.data),
                    ctypes.cast(in_ptrs, ctypes.c_void_p),
                    ctypes.cast(out_ptrs, ctypes.c_void_p),
                    ctypes.c_void_p(ws_buf.ctypes.data),
                    total_ws,
                )
            )

        if status == int(KernelStatus.OK):
            return tuple(out_arrays)
        if status == int(KernelStatus.ERR_BOUNDS):
            raise PDGCBoundsError(f"Out-of-bounds index in kernel {kir.name!r}")
        if status == int(KernelStatus.ERR_NUMERIC):
            raise PDGCError(f"Numeric failure in kernel {kir.name!r}")
        if status == int(KernelStatus.ERR_WORKSPACE):
            raise PDGCCompileError(f"Insufficient workspace buffer in kernel {kir.name!r}")
        raise PDGCError(f"Unknown kernel status {status} in kernel {kir.name!r}")


def compile_kernel_llvm(kernel_ir: KernelIR, opt_level: int = 3) -> LLVMKernel:
    return LLVMJITEngine.default().compile_kernel(kernel_ir, opt_level=opt_level)


__all__ = [
    "LLVMJITEngine",
    "LLVMKernel",
    "compile_module_to_object",
    "load_or_compile_module",
    "compile_module_function",
    "compile_kernel_llvm",
]
