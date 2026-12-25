from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from math import prod
from typing import Protocol, runtime_checkable

import numpy as np

from ...exceptions import VectroShapeError, VectroTypeError
from ...typing.pytree import FlatLayout, tree_flatten
from ...typing.shapes import SymDim
from ..ir.kernel_ir import BufferSpec, KernelIR, WorkspaceBuf


class KernelStatus(IntEnum):
    OK = 0
    ERR_BOUNDS = 1
    ERR_NUMERIC = 2
    ERR_WORKSPACE = 3


@dataclass(frozen=True)
class WorkspaceSlice:
    name: str
    offset_bytes: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: np.dtype
    zero_init: bool


class WorkspacePlan:
    def __init__(self, buffers: Sequence[WorkspaceBuf], align_bytes: int = 64) -> None:
        self.buffers = tuple(buffers)
        self.align_bytes = int(align_bytes)

    def resolve(self, dim_values: dict[SymDim, int]) -> tuple[tuple[WorkspaceSlice, ...], int]:
        cursor = 0
        slices: list[WorkspaceSlice] = []
        align = self.align_bytes
        for buf in self.buffers:
            shape = buf.shape.concrete(dim_values)
            nbytes = prod(shape) * buf.dtype.itemsize
            rem = cursor % align
            if rem != 0:
                cursor += align - rem
            slices.append(WorkspaceSlice(buf.name, cursor, nbytes, shape, buf.dtype, buf.zero_init))
            cursor += nbytes
        rem = cursor % align
        if rem != 0:
            cursor += align - rem
        return tuple(slices), cursor


class WorkspacePool:
    def __init__(self, align_bytes: int = 64) -> None:
        self.align_bytes = int(align_bytes)
        self._local = threading.local()

    def acquire(self, nbytes: int) -> np.ndarray:
        needed = max(int(nbytes), 1)
        view: np.ndarray | None = getattr(self._local, "view", None)
        if view is None or view.size < needed:
            alloc = needed + self.align_bytes
            raw = np.empty(alloc, dtype=np.uint8)
            addr = raw.ctypes.data
            pad = (-addr) % self.align_bytes
            self._local.raw = raw
            view = raw[pad : pad + needed]
            self._local.view = view
        return view[:needed]


@runtime_checkable
class CompiledKernel(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def kernel_ir(self) -> KernelIR: ...

    @property
    def fn_address(self) -> int: ...

    @property
    def llvm_ir(self) -> str | None: ...

    def call(
        self,
        inputs: Sequence[np.ndarray],
        dim_values: dict[SymDim, int],
        outputs: Sequence[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, ...]: ...


@dataclass
class OracleBundle:
    flat_layout: FlatLayout
    sym_dims: tuple[SymDim, ...]
    param_specs: tuple[BufferSpec, ...]
    backend: str
    f_kernel: CompiledKernel | None = None
    fg_kernel: CompiledKernel | None = None
    hvp_kernel: CompiledKernel | None = None
    jvp_kernel: CompiledKernel | None = None
    vjp_kernel: CompiledKernel | None = None
    r_kernel: CompiledKernel | None = None
    rj_kernel: CompiledKernel | None = None
    gn_kernel: CompiledKernel | None = None
    eq_kernel: CompiledKernel | None = None
    ineq_kernel: CompiledKernel | None = None
    alm_fg_kernel: CompiledKernel | None = None
    compile_count: int = 1

    def extract_dim_values(
        self,
        params_tree: object,
        extra_args: Sequence[np.ndarray],
    ) -> dict[SymDim, int]:
        leaves, treedef = tree_flatten(params_tree)
        if treedef != self.flat_layout.treedef:
            raise VectroShapeError("Decision variable PyTree mismatch in OracleBundle")
        dim_values: dict[SymDim, int] = {}
        for block, leaf in zip(self.flat_layout.blocks, leaves):
            arr = np.asarray(leaf)
            if arr.ndim != block.shape.ndim:
                raise VectroShapeError(
                    f"Decision leaf {block.index} ndim mismatch: {arr.ndim} vs {block.shape.ndim}"
                )
            if arr.dtype != block.dtype:
                raise VectroTypeError(
                    f"Decision leaf {block.index} dtype mismatch: {arr.dtype} vs {block.dtype}"
                )
            for axis, dim in enumerate(block.shape.dims):
                length = int(arr.shape[axis])
                if isinstance(dim, SymDim):
                    if dim in dim_values and dim_values[dim] != length:
                        raise VectroShapeError(
                            f"Inconsistent length for dynamic dim {dim.name}: "
                            f"{dim_values[dim]} vs {length}"
                        )
                    dim_values[dim] = length
                elif length != dim:
                    raise VectroShapeError(
                        f"Decision leaf {block.index} static dim mismatch on axis {axis}: "
                        f"{length} vs {dim}"
                    )
        if len(extra_args) != len(self.param_specs):
            raise VectroShapeError(
                f"Expected {len(self.param_specs)} runtime args, got {len(extra_args)}"
            )
        for spec, raw in zip(self.param_specs, extra_args):
            arr = np.asarray(raw)
            if arr.ndim != spec.shape.ndim:
                raise VectroShapeError(
                    f"Arg {spec.name!r} ndim mismatch: {arr.ndim} vs {spec.shape.ndim}"
                )
            if arr.dtype != spec.dtype:
                raise VectroTypeError(
                    f"Arg {spec.name!r} dtype mismatch: {arr.dtype} vs {spec.dtype}"
                )
            for axis, dim in enumerate(spec.shape.dims):
                length = int(arr.shape[axis])
                if isinstance(dim, SymDim):
                    if dim in dim_values and dim_values[dim] != length:
                        raise VectroShapeError(
                            f"Inconsistent length for dynamic dim {dim.name}: "
                            f"{dim_values[dim]} vs {length}"
                        )
                    dim_values[dim] = length
                elif length != dim:
                    raise VectroShapeError(
                        f"Arg {spec.name!r} static dim mismatch on axis {axis}: "
                        f"{length} vs {dim}"
                    )
        return dim_values


__all__ = [
    "KernelStatus",
    "WorkspaceSlice",
    "WorkspacePlan",
    "WorkspacePool",
    "CompiledKernel",
    "OracleBundle",
]
