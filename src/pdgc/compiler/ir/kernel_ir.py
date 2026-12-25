from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ...typing.dtypes import validate_dtype
from ...typing.shapes import HybridShape, SymDim
from .tensor_ir import CustomOp, ScalarOp


@dataclass(frozen=True)
class ScalarNode:
    id: int
    op: ScalarOp
    args: tuple[Any, ...]
    dtype: np.dtype

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", validate_dtype(self.dtype))


@dataclass
class ScalarGraph:
    nodes: list[ScalarNode] = field(default_factory=list)
    regions: list[ScalarCondRegion] = field(default_factory=list)


@dataclass
class ScalarCondRegion:
    id: int
    pred_id: int
    env_ids: tuple[int, ...]
    true_graph: ScalarGraph
    false_graph: ScalarGraph
    true_outs: tuple[int, ...]
    false_outs: tuple[int, ...]


@dataclass(frozen=True)
class DirectLoad:
    buf_name: str
    dim_map: tuple[int | None, ...]
    inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int, ...]


@dataclass(frozen=True)
class ScalarLoad:
    buf_name: str
    inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int, ...]


@dataclass(frozen=True)
class GatherLoad:
    table_name: str
    idx_buf_name: str
    idx_dim_map: tuple[int | None, ...]
    idx_inner_shape: tuple[int, ...]
    table_inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int, ...]


@dataclass(frozen=True)
class GatherWindowLoad:
    table_name: str
    base_buf_name: str
    base_dim_map: tuple[int | None, ...]
    width: int
    table_inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int, ...]
    offset: int = 0


@dataclass(frozen=True)
class StridedLoad:
    buf_name: str
    dim_map: tuple[int | None, ...]
    batch_inner_stride: int
    base_offset: int
    axis_strides: tuple[tuple[int, int], ...]
    inner_shape: tuple[int, ...]
    inner_strides: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int, ...]


@dataclass(frozen=True)
class DirectStore:
    buf_name: str
    dim_map: tuple[int | None, ...]
    inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int | None, ...]
    accumulate: bool = False


@dataclass(frozen=True)
class StridedStore:
    buf_name: str
    dim_map: tuple[int | None, ...]
    batch_inner_stride: int
    base_offset: int
    axis_strides: tuple[tuple[int, int], ...]
    inner_shape: tuple[int, ...]
    inner_strides: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int | None, ...]
    accumulate: bool = True


class ReduceOpKind(Enum):
    SUM = "sum"
    MAX = "max"
    MIN = "min"


@dataclass(frozen=True)
class ReduceStore:
    buf_name: str
    out_dim_map: tuple[int | None, ...]
    inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int | None, ...]
    kind: ReduceOpKind = ReduceOpKind.SUM


@dataclass(frozen=True)
class ScatterAdd:
    buf_name: str
    idx_buf_name: str
    idx_dim_map: tuple[int | None, ...]
    idx_inner_shape: tuple[int, ...]
    table_inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int | None, ...]


@dataclass(frozen=True)
class ScatterAddWindow:
    buf_name: str
    base_buf_name: str
    base_dim_map: tuple[int | None, ...]
    width: int
    table_inner_shape: tuple[int, ...]
    dtype: np.dtype
    node_ids: tuple[int | None, ...]
    offset: int = 0


@dataclass(frozen=True)
class SparseBlockAccum:
    buf_name: str
    row_idx_buf: str
    col_idx_buf: str
    idx_dim_map: tuple[int | None, ...]
    block_shape: tuple[int, int]
    dtype: np.dtype
    node_ids: tuple[int | None, ...]


@dataclass(frozen=True)
class CSCSparseAccum:
    buf_name: str
    scatter_map_buf: str
    map_dim_map: tuple[int | None, ...]
    block_nnz: int
    dtype: np.dtype
    node_ids: tuple[int | None, ...]


class SmallLinalgKind(Enum):
    MATMUL = "matmul"
    CHOLESKY = "cholesky"
    TRSM = "trsm"
    LU_SOLVE = "lu_solve"


@dataclass(frozen=True)
class SmallLinalgStage:
    id: int
    loop_dims: tuple[SymDim, ...]
    kind: SmallLinalgKind
    input_bufs: tuple[str, ...]
    input_dim_maps: tuple[tuple[int | None, ...], ...]
    input_inner_shapes: tuple[tuple[int, ...], ...]
    output_buf: str
    output_dim_map: tuple[int | None, ...]
    output_inner_shape: tuple[int, ...]
    dtype: np.dtype
    lower: bool = True
    trans: bool = False
    trans_a: bool = False
    trans_b: bool = False
    work_buf: str | None = None
    ipiv_buf: str | None = None
    rhs_work_buf: str | None = None
    use_blas: bool = False


@dataclass(frozen=True)
class BatchPermuteStage:
    id: int
    src_buf: str
    dst_buf: str
    src_batch_dims: tuple[int | SymDim, ...]
    perm: tuple[int, ...]
    inner_shape: tuple[int, ...]
    dtype: np.dtype


@dataclass(frozen=True)
class BatchLoop:
    id: int
    loop_dims: tuple[SymDim | int, ...]
    loads: tuple[DirectLoad | ScalarLoad | GatherLoad | GatherWindowLoad | StridedLoad, ...] = ()
    stores: tuple[DirectStore, ...] = ()
    reductions: tuple[ReduceStore, ...] = ()
    scatters: tuple[ScatterAdd | ScatterAddWindow, ...] = ()
    sparse_accums: tuple[SparseBlockAccum, ...] = ()
    body: ScalarGraph = field(default_factory=ScalarGraph)
    csc_accums: tuple[CSCSparseAccum, ...] = ()
    strided_stores: tuple[StridedStore, ...] = ()
    parallelizable: bool = False


@dataclass(frozen=True)
class ScanStage:
    id: int
    length_dim: int | SymDim
    reverse: bool
    init_bufs: tuple[str, ...]
    xs_bufs: tuple[str, ...]
    env_bufs: tuple[str, ...]
    carry_out_bufs: tuple[str, ...]
    carry_tmp_bufs: tuple[str, ...]
    y_out_bufs: tuple[str, ...]
    body_ws_start_buf: str | None
    body_ws_bufs: tuple[str, ...]
    body_kernel: KernelIR


KernelStage = BatchLoop | SmallLinalgStage | BatchPermuteStage | ScanStage


@dataclass(frozen=True)
class BufferSpec:
    name: str
    shape: HybridShape
    dtype: np.dtype

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", validate_dtype(self.dtype))


@dataclass(frozen=True)
class WorkspaceBuf:
    name: str
    shape: HybridShape
    dtype: np.dtype
    zero_init: bool
    per_thread_scratch: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", validate_dtype(self.dtype))


@dataclass(frozen=True)
class GatherBound:
    target_buf: str
    target_dim: SymDim | None
    index_name: str
    index_shape: HybridShape
    min_offset: int
    max_offset_exclusive: int


@dataclass(frozen=True)
class KernelIR:
    name: str
    sym_dims: tuple[SymDim, ...]
    inputs: tuple[BufferSpec, ...]
    outputs: tuple[BufferSpec, ...]
    workspaces: tuple[WorkspaceBuf, ...] = ()
    stages: tuple[KernelStage, ...] = ()
    custom_ops: dict[str, CustomOp] = field(default_factory=dict)

    def gather_bounds(self) -> tuple[GatherBound, ...]:
        specs: dict[str, BufferSpec | WorkspaceBuf] = {}
        for spec in (*self.inputs, *self.outputs, *self.workspaces):
            specs[spec.name] = spec
        merged: dict[tuple[str, str], list[Any]] = {}

        def add_bound(target: str, index: str, min_off: int, max_exc: int) -> None:
            tgt = specs.get(target)
            idx = specs.get(index)
            if tgt is None or idx is None:
                return
            key = (target, index)
            existing = merged.get(key)
            if existing is None:
                first = tgt.shape.dims[0] if tgt.shape.dims else None
                target_dim = first if isinstance(first, SymDim) else None
                merged[key] = [target_dim, idx.shape, min_off, max_exc]
            else:
                existing[2] = min(existing[2], min_off)
                existing[3] = max(existing[3], max_exc)

        for stage in self.stages:
            if not isinstance(stage, BatchLoop):
                continue
            for load in stage.loads:
                if isinstance(load, GatherLoad):
                    add_bound(load.table_name, load.idx_buf_name, 0, 1)
                elif isinstance(load, GatherWindowLoad):
                    add_bound(
                        load.table_name,
                        load.base_buf_name,
                        load.offset,
                        load.offset + load.width,
                    )
            for scatter in stage.scatters:
                if isinstance(scatter, ScatterAdd):
                    add_bound(scatter.buf_name, scatter.idx_buf_name, 0, 1)
                elif isinstance(scatter, ScatterAddWindow):
                    add_bound(
                        scatter.buf_name,
                        scatter.base_buf_name,
                        scatter.offset,
                        scatter.offset + scatter.width,
                    )
            for sp in stage.sparse_accums:
                add_bound(sp.buf_name, sp.row_idx_buf, 0, 1)
                add_bound(sp.buf_name, sp.col_idx_buf, 0, 1)
            for csc in stage.csc_accums:
                add_bound(csc.buf_name, csc.scatter_map_buf, 0, 1)

        bounds: list[GatherBound] = []
        for target, index in sorted(merged):
            target_dim, idx_shape, lo, hi = merged[(target, index)]
            bounds.append(
                GatherBound(
                    target_buf=target,
                    target_dim=target_dim,
                    index_name=index,
                    index_shape=idx_shape,
                    min_offset=lo,
                    max_offset_exclusive=hi,
                )
            )
        return tuple(bounds)


__all__ = [
    "ScalarNode",
    "ScalarCondRegion",
    "ScalarGraph",
    "DirectLoad",
    "ScalarLoad",
    "GatherLoad",
    "GatherWindowLoad",
    "StridedLoad",
    "DirectStore",
    "StridedStore",
    "ReduceOpKind",
    "ReduceStore",
    "ScatterAdd",
    "ScatterAddWindow",
    "SparseBlockAccum",
    "CSCSparseAccum",
    "SmallLinalgKind",
    "SmallLinalgStage",
    "BatchPermuteStage",
    "ScanStage",
    "BatchLoop",
    "KernelStage",
    "BufferSpec",
    "WorkspaceBuf",
    "GatherBound",
    "KernelIR",
]
