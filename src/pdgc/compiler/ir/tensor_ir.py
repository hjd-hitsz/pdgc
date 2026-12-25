from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ...typing.dtypes import validate_dtype
from ...typing.pytree import PyTreeDef
from ...typing.shapes import HybridShape, SymDim
from ._tensor_payloads import (
    AffineScatterAddPayload,
    AffineSlicePayload,
    BatchPermutePayload,
    BroadcastPayload,
    CholeskyPayload,
    ConcatInnerPayload,
    CondOutPayload,
    ConstPayload,
    CustomADOutPayload,
    CustomOp,
    DimSizePayload,
    ElementwisePayload,
    EnvArgPayload,
    GatherPayload,
    GatherWindowPayload,
    InputPayload,
    LuSolvePayload,
    MatmulPayload,
    OpaqueCallPayload,
    OpPayload,
    ReducePayload,
    ReshapeInnerPayload,
    ScalarOp,
    ScanOutPayload,
    ScatterAdd2DPayload,
    ScatterAddPayload,
    ScatterAddWindowPayload,
    SliceInnerPayload,
    StopGradientPayload,
    TrsmPayload,
)


class TensorOp(Enum):
    INPUT = "input"
    CONST = "const"
    ENV_ARG = "env_arg"
    DIM_SIZE = "dim_size"
    ELEMENTWISE = "elementwise"
    BROADCAST = "broadcast"
    SLICE_INNER = "slice_inner"
    AFFINE_SLICE = "affine_slice"
    AFFINE_SCATTER_ADD = "affine_scatter_add"
    CONCAT_INNER = "concat_inner"
    RESHAPE_INNER = "reshape_inner"
    BATCH_PERMUTE = "batch_permute"
    INNER_REDUCE_SUM = "inner_reduce_sum"
    BATCH_REDUCE_SUM = "batch_reduce_sum"
    INNER_REDUCE_MAX = "inner_reduce_max"
    BATCH_REDUCE_MAX = "batch_reduce_max"
    INNER_REDUCE_MIN = "inner_reduce_min"
    BATCH_REDUCE_MIN = "batch_reduce_min"
    INNER_LOGSUMEXP = "inner_logsumexp"
    MATMUL = "matmul"
    CHOLESKY = "cholesky"
    TRSM = "trsm"
    LU_SOLVE = "lu_solve"
    GATHER = "gather"
    GATHER_WINDOW = "gather_window"
    SCATTER_ADD = "scatter_add"
    SCATTER_ADD_WINDOW = "scatter_add_window"
    SCATTER_ADD_2D = "scatter_add_2d"
    COND_OUT = "cond_out"
    OPAQUE_CALL = "opaque_call"
    STOP_GRADIENT = "stop_gradient"
    CUSTOM_AD_OUT = "custom_ad_out"
    SCAN_OUT = "scan_out"


@dataclass(frozen=True)
class TensorNode:
    id: int
    op: TensorOp
    args: tuple[int, ...]
    shape: HybridShape
    dtype: np.dtype
    payload: OpPayload

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", validate_dtype(self.dtype))


@dataclass
class TensorGraph:
    nodes: list[TensorNode] = field(default_factory=list)
    regions: list[TensorCondRegion] = field(default_factory=list)
    custom_ad_regions: list[TensorCustomADRegion] = field(default_factory=list)
    scan_regions: list[TensorScanRegion] = field(default_factory=list)


@dataclass
class TensorCondRegion:
    id: int
    pred_id: int
    env_ids: tuple[int, ...]
    true_graph: TensorGraph
    false_graph: TensorGraph
    true_outs: tuple[int, ...]
    false_outs: tuple[int, ...]


@dataclass
class TensorCustomADRegion:
    id: int
    kind: str
    name: str
    input_ids: tuple[int, ...]
    primal_graph: TensorGraph
    primal_outs: tuple[int, ...]
    fwd_graph: TensorGraph | None = None
    fwd_primal_outs: tuple[int, ...] = ()
    fwd_res_outs: tuple[int, ...] = ()
    bwd_graph: TensorGraph | None = None
    bwd_outs: tuple[int | None, ...] = ()
    jvp_graph: TensorGraph | None = None
    jvp_primal_outs: tuple[int, ...] = ()
    jvp_tan_outs: tuple[int, ...] = ()


@dataclass
class TensorScanRegion:
    id: int
    length_dim: int | SymDim
    reverse: bool
    init_ids: tuple[int, ...]
    xs_ids: tuple[int, ...]
    env_ids: tuple[int, ...]
    body_graph: TensorGraph
    body_carry_outs: tuple[int, ...]
    body_y_outs: tuple[int, ...]


@dataclass(frozen=True)
class GraphInputSpec:
    name: str
    node_id: int
    shape: HybridShape
    dtype: np.dtype
    argpos: int
    is_diff: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", validate_dtype(self.dtype))


@dataclass(frozen=True)
class TracedProgram:
    graph: TensorGraph
    inputs: tuple[GraphInputSpec, ...]
    output_ids: tuple[int, ...]
    in_treedef: PyTreeDef
    out_treedef: PyTreeDef
    sym_dims: tuple[SymDim, ...]
    static_values: dict[str, Any]
    signature_key: tuple[Any, ...]


__all__ = [
    "ScalarOp",
    "TensorOp",
    "CustomOp",
    "InputPayload",
    "ConstPayload",
    "EnvArgPayload",
    "DimSizePayload",
    "ElementwisePayload",
    "BroadcastPayload",
    "SliceInnerPayload",
    "AffineSlicePayload",
    "AffineScatterAddPayload",
    "ConcatInnerPayload",
    "ReshapeInnerPayload",
    "BatchPermutePayload",
    "ReducePayload",
    "MatmulPayload",
    "CholeskyPayload",
    "TrsmPayload",
    "LuSolvePayload",
    "GatherPayload",
    "GatherWindowPayload",
    "ScatterAddPayload",
    "ScatterAddWindowPayload",
    "ScatterAdd2DPayload",
    "CondOutPayload",
    "OpaqueCallPayload",
    "StopGradientPayload",
    "CustomADOutPayload",
    "ScanOutPayload",
    "OpPayload",
    "TensorNode",
    "TensorCondRegion",
    "TensorCustomADRegion",
    "TensorScanRegion",
    "TensorGraph",
    "GraphInputSpec",
    "TracedProgram",
]
