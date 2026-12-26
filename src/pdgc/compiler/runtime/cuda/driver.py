from __future__ import annotations

import ctypes
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ....exceptions import PDGCCompileError, PDGCError, PDGCShapeError


class _CUDADriver:
    _lock = threading.RLock()
    _instance: _CUDADriver | None = None

    def __init__(self) -> None:
        lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        ci, cu, cu8, cu64 = ctypes.c_int, ctypes.c_uint, ctypes.c_uint8, ctypes.c_uint64
        csz, cvp, ccp, cf = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float
        ip, vpp, u64p = ctypes.POINTER(ci), ctypes.POINTER(cvp), ctypes.POINTER(cu64)
        szp, cpp, fp = ctypes.POINTER(csz), ctypes.POINTER(ccp), ctypes.POINTER(cf)

        signatures: list[tuple[str, list[Any]]] = [
            ("cuInit", [cu]),
            ("cuDriverGetVersion", [ip]),
            ("cuDeviceGetCount", [ip]),
            ("cuDeviceGet", [ip, ci]),
            ("cuDeviceGetName", [ccp, ci, ci]),
            ("cuDeviceGetAttribute", [ip, ci, ci]),
            ("cuDeviceTotalMem_v2", [szp, ci]),
            ("cuDevicePrimaryCtxRetain", [vpp, ci]),
            ("cuCtxSetCurrent", [cvp]),
            ("cuCtxPushCurrent_v2", [cvp]),
            ("cuCtxPopCurrent_v2", [vpp]),
            ("cuModuleLoadDataEx", [vpp, cvp, cu, ip, vpp]),
            ("cuModuleGetFunction", [vpp, cvp, ccp]),
            ("cuModuleUnload", [cvp]),
            ("cuMemAlloc_v2", [u64p, csz]),
            ("cuMemFree_v2", [cu64]),
            ("cuMemcpyHtoDAsync_v2", [cu64, cvp, csz, cvp]),
            ("cuMemcpyDtoHAsync_v2", [cvp, cu64, csz, cvp]),
            ("cuMemcpyDtoDAsync_v2", [cu64, cu64, csz, cvp]),
            ("cuMemsetD8Async", [cu64, cu8, csz, cvp]),
            ("cuStreamCreate", [vpp, cu]),
            ("cuStreamDestroy_v2", [cvp]),
            ("cuStreamSynchronize", [cvp]),
            ("cuLaunchKernel", [cvp, cu, cu, cu, cu, cu, cu, cu, cvp, vpp, vpp]),
            ("cuEventCreate", [vpp, cu]),
            ("cuEventDestroy_v2", [cvp]),
            ("cuEventRecord", [cvp, cvp]),
            ("cuEventSynchronize", [cvp]),
            ("cuEventElapsedTime", [fp, cvp, cvp]),
            ("cuGetErrorName", [ci, cpp]),
            ("cuGetErrorString", [ci, cpp]),
        ]
        self._fns: dict[str, Any] = {}
        for fn_name, argtypes in signatures:
            fn = getattr(lib, fn_name)
            fn.argtypes = argtypes
            fn.restype = ci
            self._fns[fn_name] = fn

        self.lib = lib
        self.call("cuInit", 0)

    @classmethod
    def get(cls) -> _CUDADriver:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def format_error(self, status: int) -> str:
        name_p, desc_p = ctypes.c_char_p(), ctypes.c_char_p()
        name, desc = f"CUDA_ERROR_{status}", ""
        if int(self._fns["cuGetErrorName"](status, ctypes.byref(name_p))) == 0 and name_p.value:
            name = name_p.value.decode("utf-8", errors="replace")
        if int(self._fns["cuGetErrorString"](status, ctypes.byref(desc_p))) == 0 and desc_p.value:
            desc = desc_p.value.decode("utf-8", errors="replace")
        return f"{name} ({status}): {desc}" if desc else f"{name} ({status})"

    def call(self, fn_name: str, *args: Any) -> None:
        status = int(self._fns[fn_name](*args))
        if status != 0:
            raise PDGCError(f"CUDA driver call {fn_name} failed: {self.format_error(status)}")


def cuda_available() -> bool:
    try:
        drv = _CUDADriver.get()
        count = ctypes.c_int(0)
        return int(drv._fns["cuDeviceGetCount"](ctypes.byref(count))) == 0 and count.value >= 1
    except Exception:
        return False


def cuda_device_info(device_id: int = 0) -> dict[str, Any]:
    drv = _CUDADriver.get()
    dev = ctypes.c_int(0)
    drv.call("cuDeviceGet", ctypes.byref(dev), int(device_id))

    name_buf = ctypes.create_string_buffer(256)
    drv.call("cuDeviceGetName", name_buf, 256, dev)

    major, minor = ctypes.c_int(0), ctypes.c_int(0)
    mp_count, max_threads = ctypes.c_int(0), ctypes.c_int(0)
    for out, attr in ((major, 75), (minor, 76), (mp_count, 16), (max_threads, 1)):
        drv.call("cuDeviceGetAttribute", ctypes.byref(out), attr, dev)

    total_mem = ctypes.c_size_t(0)
    drv.call("cuDeviceTotalMem_v2", ctypes.byref(total_mem), dev)
    driver_ver = ctypes.c_int(0)
    drv.call("cuDriverGetVersion", ctypes.byref(driver_ver))

    return {
        "device_id": int(device_id),
        "name": name_buf.value.decode("utf-8", errors="replace"),
        "compute_cap": (int(major.value), int(minor.value)),
        "multiprocessor_count": int(mp_count.value),
        "max_threads_per_block": int(max_threads.value),
        "total_mem_bytes": int(total_mem.value),
        "driver_version": int(driver_ver.value),
    }


class DeviceBuffer:
    def __init__(
        self, ptr: int, nbytes: int, capacity: int, pool: DeviceMemoryPool | None
    ) -> None:
        self.ptr = int(ptr)
        self.nbytes = int(nbytes)
        self.capacity = int(capacity)
        self.pool = pool

    def release(self) -> None:
        if self.ptr == 0:
            return
        if self.pool is not None:
            self.pool.release(self)
        else:
            self.ptr = 0
            self.nbytes = 0

    def __del__(self) -> None:
        if self.ptr != 0 and self.pool is not None and not sys.is_finalizing():
            self.pool.release(self)


class DeviceMemoryPool:
    def __init__(self, ctx: CUDAContext) -> None:
        self._ctx = ctx
        self._lock = threading.RLock()
        self._buckets: dict[int, list[int]] = {}

    def acquire(self, nbytes: int) -> DeviceBuffer:
        size = int(nbytes)
        if size < 0:
            raise ValueError(f"nbytes must be >= 0, got {size}")
        if size == 0:
            return DeviceBuffer(0, 0, 0, None)
        capacity = max(256, 1 << (size - 1).bit_length())
        with self._lock:
            bucket = self._buckets.get(capacity)
            if bucket:
                return DeviceBuffer(bucket.pop(), size, capacity, self)
        self._ctx.make_current()
        dptr = ctypes.c_uint64(0)
        self._ctx._driver.call("cuMemAlloc_v2", ctypes.byref(dptr), capacity)
        return DeviceBuffer(int(dptr.value), size, capacity, self)

    def release(self, buf: DeviceBuffer) -> None:
        ptr = buf.ptr
        if ptr == 0:
            return
        capacity = buf.capacity
        buf.ptr = 0
        buf.nbytes = 0
        buf.pool = None
        with self._lock:
            self._buckets.setdefault(capacity, []).append(ptr)

    def clear(self) -> None:
        with self._lock:
            ptrs = [ptr for bucket in self._buckets.values() for ptr in bucket]
            self._buckets.clear()
        if not ptrs or sys.is_finalizing():
            return
        self._ctx.make_current()
        for ptr in ptrs:
            self._ctx._driver.call("cuMemFree_v2", ctypes.c_uint64(ptr))


class CUDAModule:
    def __init__(self, handle: int, ctx: CUDAContext, ptx: str) -> None:
        self._handle = int(handle)
        self._ctx = ctx
        self._ptx = ptx

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def ptx(self) -> str:
        return self._ptx

    def get_function(self, name: str) -> CUDAFunction:
        self._ctx.make_current()
        drv = self._ctx._driver
        fn_handle = ctypes.c_void_p(0)
        status = int(
            drv._fns["cuModuleGetFunction"](
                ctypes.byref(fn_handle), ctypes.c_void_p(self._handle), name.encode("utf-8")
            )
        )
        if status != 0:
            err = drv.format_error(status)
            raise PDGCCompileError(f"CUDA kernel symbol {name!r} not found: {err}")
        return CUDAFunction(int(fn_handle.value or 0), name, self)

    def unload(self) -> None:
        if self._handle == 0:
            return
        handle, self._handle = self._handle, 0
        self._ctx.make_current()
        self._ctx._driver.call("cuModuleUnload", ctypes.c_void_p(handle))

    def __del__(self) -> None:
        if self._handle != 0 and not sys.is_finalizing():
            self.unload()


class CUDAFunction:
    def __init__(self, handle: int, name: str, module: CUDAModule) -> None:
        self._handle = int(handle)
        self._name = name
        self._module = module

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def name(self) -> str:
        return self._name

    @property
    def module(self) -> CUDAModule:
        return self._module

    def launch(
        self,
        grid_x: int,
        block_x: int,
        args_ptrs: Sequence[Any] | ctypes.Array[Any],
        *,
        shared_mem: int = 0,
        stream: int | None = None,
        grid_y: int = 1,
        grid_z: int = 1,
        block_y: int = 1,
        block_z: int = 1,
    ) -> None:
        ctx = self._module._ctx
        ctx.make_current()
        s = ctx.stream if stream is None else int(stream)
        n_args = len(args_ptrs)
        if n_args == 0:
            params: Any = None
        elif isinstance(args_ptrs, ctypes.Array) and args_ptrs._type_ is ctypes.c_void_p:
            params = args_ptrs
        else:
            params = (ctypes.c_void_p * n_args)()
            for i, arg in enumerate(args_ptrs):
                if isinstance(arg, ctypes.c_void_p):
                    params[i] = arg
                elif isinstance(arg, int):
                    params[i] = ctypes.c_void_p(arg)
                else:
                    params[i] = ctypes.cast(arg, ctypes.c_void_p)
        ctx._driver.call(
            "cuLaunchKernel",
            ctypes.c_void_p(self._handle),
            int(grid_x), int(grid_y), int(grid_z),
            int(block_x), int(block_y), int(block_z),
            int(shared_mem), ctypes.c_void_p(s), params, None,
        )


class CUDAContext:
    _lock = threading.RLock()
    _instances: dict[int, CUDAContext] = {}

    def __init__(self, device_id: int = 0) -> None:
        drv = _CUDADriver.get()
        self._driver = drv
        self._device_id = int(device_id)
        dev = ctypes.c_int(0)
        drv.call("cuDeviceGet", ctypes.byref(dev), self._device_id)
        self._device = int(dev.value)
        ctx_handle = ctypes.c_void_p(0)
        drv.call("cuDevicePrimaryCtxRetain", ctypes.byref(ctx_handle), dev)
        self._context = int(ctx_handle.value or 0)
        self.make_current()
        stream_handle = ctypes.c_void_p(0)
        drv.call("cuStreamCreate", ctypes.byref(stream_handle), 1)
        self._stream = int(stream_handle.value or 0)
        self.pool = DeviceMemoryPool(self)

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def stream(self) -> int:
        return self._stream

    def make_current(self) -> None:
        self._driver.call("cuCtxSetCurrent", ctypes.c_void_p(self._context))

    def push_current(self) -> None:
        self._driver.call("cuCtxPushCurrent_v2", ctypes.c_void_p(self._context))

    def pop_current(self) -> int:
        popped = ctypes.c_void_p(0)
        self._driver.call("cuCtxPopCurrent_v2", ctypes.byref(popped))
        return int(popped.value or 0)

    def alloc(self, nbytes: int) -> DeviceBuffer:
        return self.pool.acquire(nbytes)

    def htod(self, dst_ptr: int, src_arr: np.ndarray, stream: int | None = None) -> None:
        if not src_arr.flags.c_contiguous:
            raise PDGCShapeError("htod source array must be C-contiguous")
        if src_arr.nbytes == 0:
            return
        self.make_current()
        s = self._stream if stream is None else int(stream)
        self._driver.call(
            "cuMemcpyHtoDAsync_v2",
            ctypes.c_uint64(dst_ptr),
            ctypes.c_void_p(src_arr.ctypes.data),
            src_arr.nbytes,
            ctypes.c_void_p(s),
        )

    def dtoh(self, dst_arr: np.ndarray, src_ptr: int, stream: int | None = None) -> None:
        if not dst_arr.flags.c_contiguous:
            raise PDGCShapeError("dtoh destination array must be C-contiguous")
        if dst_arr.nbytes == 0:
            return
        self.make_current()
        s = self._stream if stream is None else int(stream)
        self._driver.call(
            "cuMemcpyDtoHAsync_v2",
            ctypes.c_void_p(dst_arr.ctypes.data),
            ctypes.c_uint64(src_ptr),
            dst_arr.nbytes,
            ctypes.c_void_p(s),
        )
        self.synchronize(s)

    def dtod(self, dst_ptr: int, src_ptr: int, nbytes: int, stream: int | None = None) -> None:
        if nbytes == 0:
            return
        self.make_current()
        s = self._stream if stream is None else int(stream)
        self._driver.call(
            "cuMemcpyDtoDAsync_v2",
            ctypes.c_uint64(dst_ptr), ctypes.c_uint64(src_ptr), int(nbytes), ctypes.c_void_p(s),
        )

    def memset_zero(self, dst_ptr: int, nbytes: int, stream: int | None = None) -> None:
        if nbytes == 0:
            return
        self.make_current()
        s = self._stream if stream is None else int(stream)
        self._driver.call(
            "cuMemsetD8Async", ctypes.c_uint64(dst_ptr), 0, int(nbytes), ctypes.c_void_p(s)
        )

    def synchronize(self, stream: int | None = None) -> None:
        self.make_current()
        s = self._stream if stream is None else int(stream)
        self._driver.call("cuStreamSynchronize", ctypes.c_void_p(s))

    def load_ptx(
        self, ptx_text: str, entry_names: Sequence[str]
    ) -> tuple[dict[str, CUDAFunction], CUDAModule]:
        self.make_current()
        drv = self._driver
        log_size = 16384
        err_buf = ctypes.create_string_buffer(log_size)
        options = (ctypes.c_int * 2)(5, 6)
        option_values = (ctypes.c_void_p * 2)(
            ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(log_size)
        )
        ptx_buf = ctypes.create_string_buffer(ptx_text.encode("utf-8"))
        mod_handle = ctypes.c_void_p(0)
        status = int(
            drv._fns["cuModuleLoadDataEx"](
                ctypes.byref(mod_handle),
                ctypes.cast(ptx_buf, ctypes.c_void_p),
                2, options, option_values,
            )
        )
        if status != 0:
            log_text = err_buf.value.decode("utf-8", errors="replace").strip()
            msg = f"CUDA PTX JIT load failed ({drv.format_error(status)})"
            raise PDGCCompileError(f"{msg}:\n{log_text}" if log_text else msg)
        module = CUDAModule(int(mod_handle.value or 0), self, ptx_text)
        try:
            funcs = {name: module.get_function(name) for name in entry_names}
        except Exception:
            module.unload()
            raise
        return funcs, module

    def time_call(self, fn: Callable[[], Any]) -> float:
        self.make_current()
        drv = self._driver
        start_ev, end_ev = ctypes.c_void_p(0), ctypes.c_void_p(0)
        drv.call("cuEventCreate", ctypes.byref(start_ev), 0)
        try:
            drv.call("cuEventCreate", ctypes.byref(end_ev), 0)
            try:
                sp = ctypes.c_void_p(self._stream)
                drv.call("cuEventRecord", start_ev, sp)
                fn()
                drv.call("cuEventRecord", end_ev, sp)
                drv.call("cuEventSynchronize", end_ev)
                elapsed = ctypes.c_float(0.0)
                drv.call("cuEventElapsedTime", ctypes.byref(elapsed), start_ev, end_ev)
                return float(elapsed.value)
            finally:
                drv._fns["cuEventDestroy_v2"](end_ev)
        finally:
            drv._fns["cuEventDestroy_v2"](start_ev)


def get_cuda_context(device_id: int = 0) -> CUDAContext:
    dev_id = int(device_id)
    with CUDAContext._lock:
        ctx = CUDAContext._instances.get(dev_id)
        if ctx is None:
            ctx = CUDAContext(dev_id)
            CUDAContext._instances[dev_id] = ctx
        return ctx


__all__ = [
    "cuda_available",
    "cuda_device_info",
    "DeviceBuffer",
    "DeviceMemoryPool",
    "CUDAModule",
    "CUDAFunction",
    "CUDAContext",
    "get_cuda_context",
]
