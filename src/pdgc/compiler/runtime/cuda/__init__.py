from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .device_array import (
    DeviceArray,
    has_cuda_array_interface,
    is_device_array,
    to_device,
    to_host,
)
from .driver import (
    CUDAContext,
    CUDAFunction,
    CUDAModule,
    DeviceBuffer,
    DeviceMemoryPool,
    cuda_available,
    cuda_device_info,
    get_cuda_context,
)
from .engine import CUDAJITEngine, find_libdevice_bc, select_nvptx_target
from .math_emit import emit_nvptx_math_call, needs_nvptx_math

if TYPE_CHECKING:
    from .kernel import CUDAKernel, compile_kernel_cuda
    from .kernel_emit import (
        CUDAInitOp,
        CUDAKernelPlan,
        CUDALaunchOp,
        CUDAScanOp,
        CUDAStageOp,
        emit_cuda_kernel_module,
    )


def __getattr__(name: str) -> Any:
    if name in ("CUDAKernel", "compile_kernel_cuda"):
        mod = importlib.import_module(".kernel", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in (
        "CUDAInitOp",
        "CUDALaunchOp",
        "CUDAScanOp",
        "CUDAStageOp",
        "CUDAKernelPlan",
        "emit_cuda_kernel_module",
    ):
        mod = importlib.import_module(".kernel_emit", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "cuda_available",
    "cuda_device_info",
    "DeviceBuffer",
    "DeviceMemoryPool",
    "CUDAModule",
    "CUDAFunction",
    "CUDAContext",
    "get_cuda_context",
    "DeviceArray",
    "is_device_array",
    "has_cuda_array_interface",
    "to_device",
    "to_host",
    "find_libdevice_bc",
    "select_nvptx_target",
    "CUDAJITEngine",
    "needs_nvptx_math",
    "emit_nvptx_math_call",
    "CUDAInitOp",
    "CUDALaunchOp",
    "CUDAScanOp",
    "CUDAStageOp",
    "CUDAKernelPlan",
    "emit_cuda_kernel_module",
    "CUDAKernel",
    "compile_kernel_cuda",
]
