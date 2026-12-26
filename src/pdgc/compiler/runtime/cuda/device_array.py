from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ....exceptions import PDGCError, PDGCShapeError, PDGCTypeError
from ....typing.dtypes import validate_dtype
from ....typing.pytree import tree_map
from .driver import DeviceBuffer, get_cuda_context


class DeviceArray:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: Any,
        buffer: DeviceBuffer | None,
        *,
        device_id: int = 0,
        ptr: int | None = None,
        owner: Any = None,
    ) -> None:
        canonical = validate_dtype(dtype)
        dims = tuple(int(d) for d in shape)
        for d in dims:
            if d < 0:
                raise PDGCShapeError(f"Negative dimension in DeviceArray shape: {dims}")
        size = math.prod(dims)
        nbytes = size * canonical.itemsize
        self._shape = dims
        self._dtype = canonical
        self._size = size
        self._nbytes = nbytes
        self._device_id = int(device_id)
        self._owner = owner
        if size == 0:
            self._buffer: DeviceBuffer | None = None
            self._ptr = 0
        elif buffer is not None:
            self._buffer = buffer
            self._ptr = buffer.ptr
        elif ptr is not None:
            self._buffer = None
            self._ptr = int(ptr)
        else:
            raise PDGCError("Non-empty DeviceArray requires a buffer or device pointer")

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return self._size

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def ptr(self) -> int:
        return self._ptr

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return {
            "shape": self._shape,
            "typestr": self._dtype.str,
            "data": (self._ptr, False),
            "version": 3,
            "strides": None,
        }

    @classmethod
    def from_numpy(cls, arr: Any, *, device_id: int = 0) -> DeviceArray:
        host = np.asarray(arr)
        dtype = validate_dtype(host.dtype)
        if not host.flags.c_contiguous:
            host = np.ascontiguousarray(host)
        if host.size == 0:
            return cls(host.shape, dtype, None, device_id=device_id)
        ctx = get_cuda_context(device_id)
        buf = ctx.alloc(host.nbytes)
        ctx.htod(buf.ptr, host)
        return cls(host.shape, dtype, buf, device_id=device_id)

    @classmethod
    def empty(
        cls,
        shape: Sequence[int] | int,
        dtype: Any = np.float64,
        *,
        device_id: int = 0,
    ) -> DeviceArray:
        dims = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        canonical = validate_dtype(dtype)
        for d in dims:
            if d < 0:
                raise PDGCShapeError(f"Negative dimension in DeviceArray.empty: {dims}")
        size = math.prod(dims)
        if size == 0:
            return cls(dims, canonical, None, device_id=device_id)
        buf = get_cuda_context(device_id).alloc(size * canonical.itemsize)
        return cls(dims, canonical, buf, device_id=device_id)

    @classmethod
    def zeros(
        cls,
        shape: Sequence[int] | int,
        dtype: Any = np.float64,
        *,
        device_id: int = 0,
    ) -> DeviceArray:
        arr = cls.empty(shape, dtype, device_id=device_id)
        if arr.nbytes > 0:
            get_cuda_context(device_id).memset_zero(arr.ptr, arr.nbytes)
        return arr

    @classmethod
    def from_cuda_array_interface(cls, obj: Any, *, device_id: int = 0) -> DeviceArray:
        if not hasattr(obj, "__cuda_array_interface__"):
            raise PDGCTypeError(
                f"Object of type {type(obj).__name__!r} has no __cuda_array_interface__"
            )
        iface = obj.__cuda_array_interface__
        if iface.get("mask") is not None:
            raise PDGCTypeError("Masked __cuda_array_interface__ arrays are not supported")
        dims = tuple(int(d) for d in iface["shape"])
        dtype = validate_dtype(np.dtype(iface["typestr"]))
        size = math.prod(dims)
        strides = iface.get("strides")
        if strides is not None:
            if len(strides) != len(dims):
                raise PDGCShapeError(
                    f"Stride rank mismatch in __cuda_array_interface__: {strides} vs {dims}"
                )
            if size > 0:
                expected = dtype.itemsize
                for dim, st in zip(reversed(dims), reversed(strides)):
                    if dim > 1 and int(st) != expected:
                        raise PDGCShapeError(
                            f"__cuda_array_interface__ array must be C-contiguous: "
                            f"shape={dims}, strides={strides}"
                        )
                    expected *= dim
        data_ptr = int(iface["data"][0])
        if size == 0:
            return cls(dims, dtype, None, device_id=device_id, owner=obj)
        if data_ptr == 0:
            raise PDGCError("Non-empty __cuda_array_interface__ has null data pointer")
        return cls(dims, dtype, None, device_id=device_id, ptr=data_ptr, owner=obj)

    def to_numpy(self) -> np.ndarray:
        out = np.empty(self._shape, dtype=self._dtype)
        if self._nbytes > 0:
            get_cuda_context(self._device_id).dtoh(out, self._ptr)
        return out

    def copy(self) -> DeviceArray:
        dst = DeviceArray.empty(self._shape, self._dtype, device_id=self._device_id)
        if self._nbytes > 0:
            get_cuda_context(self._device_id).dtod(dst.ptr, self._ptr, self._nbytes)
        return dst

    def __repr__(self) -> str:
        return (
            f"DeviceArray(shape={self._shape}, dtype={self._dtype}, device={self._device_id})"
        )


def is_device_array(obj: Any) -> bool:
    return isinstance(obj, DeviceArray)


def has_cuda_array_interface(obj: Any) -> bool:
    return hasattr(obj, "__cuda_array_interface__")


def to_device(tree: Any, *, device_id: int = 0) -> Any:
    def _convert(leaf: Any) -> DeviceArray:
        if isinstance(leaf, DeviceArray):
            if leaf.device_id == device_id:
                return leaf
            return DeviceArray.from_numpy(leaf.to_numpy(), device_id=device_id)
        if hasattr(leaf, "__cuda_array_interface__"):
            return DeviceArray.from_cuda_array_interface(leaf, device_id=device_id)
        return DeviceArray.from_numpy(leaf, device_id=device_id)

    return tree_map(_convert, tree)


def to_host(tree: Any) -> Any:
    def _convert(leaf: Any) -> np.ndarray:
        if isinstance(leaf, DeviceArray):
            return leaf.to_numpy()
        if hasattr(leaf, "__cuda_array_interface__"):
            return DeviceArray.from_cuda_array_interface(leaf).to_numpy()
        return np.asarray(leaf)

    return tree_map(_convert, tree)


__all__ = [
    "DeviceArray",
    "is_device_array",
    "has_cuda_array_interface",
    "to_device",
    "to_host",
]
