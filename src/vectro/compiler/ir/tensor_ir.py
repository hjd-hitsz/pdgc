from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ...typing.dtypes import validate_dtype
from ...typing.pytree import PyTreeDef
from ...typing.shapes import HybridShape, SymDim


class ScalarOp(Enum):
    CONST = "const"
    LOAD = "load"
    ENV_ARG = "env_arg"
    COND_OUT = "cond_out"
    OPAQUE_CALL = "opaque_call"
    CAST = "cast"
    DIM_SIZE = "dim_size"
    NEG = "neg"
    ABS = "abs"
    SIGN = "sign"
    FLOOR = "floor"
    CEIL = "ceil"
    SQRT = "sqrt"
    EXP = "exp"
    EXPM1 = "expm1"
    LOG = "log"
    LOG1P = "log1p"
    SIN = "sin"
    COS = "cos"
    TAN = "tan"
    ARCSIN = "arcsin"
    ARCCOS = "arccos"
    ARCTAN = "arctan"
    TANH = "tanh"
    SINH = "sinh"
    COSH = "cosh"
    ASINH = "asinh"
    ACOSH = "acosh"
    ATANH = "atanh"
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    POW = "pow"
    FMOD = "fmod"
    MAX = "max"
    MIN = "min"
    HYPOT = "hypot"
    ATAN2 = "atan2"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    EQ = "eq"
    NE = "ne"
    AND = "and"
    OR = "or"
    NOT = "not"
    SELECT = "select"


class TensorOp(Enum):
    INPUT = "input"
    CONST = "const"
    ENV_ARG = "env_arg"
    DIM_SIZE = "dim_size"
    ELEMENTWISE = "elementwise"
    BROADCAST = "broadcast"
    SLICE_INNER = "slice_inner"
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


@dataclass(frozen=True)
class CustomOp:
    name: str
    in_shapes: tuple[HybridShape, ...]
    in_dtypes: tuple[np.dtype, ...]
    out_shapes: tuple[HybridShape, ...]
    out_dtypes: tuple[np.dtype, ...]
    py_fwd: Callable[..., Any]
    vjp_rule: Callable[..., Any] | None = None
    jvp_rule: Callable[..., Any] | None = None
    c_fwd_addr: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "in_dtypes", tuple(validate_dtype(d) for d in self.in_dtypes)
        )
        object.__setattr__(
            self, "out_dtypes", tuple(validate_dtype(d) for d in self.out_dtypes)
        )


@dataclass(frozen=True)
class InputPayload:
    name: str
    index: int
    argpos: int
    is_diff: bool = False


@dataclass(frozen=True)
class ConstPayload:
    value: Any = None
    fill: Any = None
    weak: bool = False


@dataclass(frozen=True)
class EnvArgPayload:
    slot: int


@dataclass(frozen=True)
class DimSizePayload:
    sym: SymDim


@dataclass(frozen=True)
class ElementwisePayload:
    scalar_op: ScalarOp


@dataclass(frozen=True)
class BroadcastPayload:
    pass


@dataclass(frozen=True)
class SliceInnerPayload:
    index_map: tuple[int, ...]
    out_inner: tuple[int, ...]


@dataclass(frozen=True)
class ConcatInnerPayload:
    axis: int
    stack: bool


@dataclass(frozen=True)
class ReshapeInnerPayload:
    pass


@dataclass(frozen=True)
class BatchPermutePayload:
    perm: tuple[int, ...]


@dataclass(frozen=True)
class ReducePayload:
    axes: tuple[int, ...]
    keepdims: bool
    batch_ndim: int


@dataclass(frozen=True)
class MatmulPayload:
    pass


@dataclass(frozen=True)
class CholeskyPayload:
    pass


@dataclass(frozen=True)
class TrsmPayload:
    lower: bool = True
    trans: bool = False


@dataclass(frozen=True)
class LuSolvePayload:
    pass


@dataclass(frozen=True)
class GatherPayload:
    pass


@dataclass(frozen=True)
class GatherWindowPayload:
    width: int
    offset: int = 0


@dataclass(frozen=True)
class ScatterAddPayload:
    pass


@dataclass(frozen=True)
class ScatterAddWindowPayload:
    width: int
    offset: int = 0


@dataclass(frozen=True)
class ScatterAdd2DPayload:
    pass


@dataclass(frozen=True)
class CondOutPayload:
    region_id: int
    slot: int


@dataclass(frozen=True)
class OpaqueCallPayload:
    custom_op: CustomOp
    call_id: int
    out_slot: int


OpPayload = (
    InputPayload
    | ConstPayload
    | EnvArgPayload
    | DimSizePayload
    | ElementwisePayload
    | BroadcastPayload
    | SliceInnerPayload
    | ConcatInnerPayload
    | ReshapeInnerPayload
    | BatchPermutePayload
    | ReducePayload
    | MatmulPayload
    | CholeskyPayload
    | TrsmPayload
    | LuSolvePayload
    | GatherPayload
    | GatherWindowPayload
    | ScatterAddPayload
    | ScatterAddWindowPayload
    | ScatterAdd2DPayload
    | CondOutPayload
    | OpaqueCallPayload
)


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


@dataclass
class TensorCondRegion:
    id: int
    pred_id: int
    env_ids: tuple[int, ...]
    true_graph: TensorGraph
    false_graph: TensorGraph
    true_outs: tuple[int, ...]
    false_outs: tuple[int, ...]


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
    "OpPayload",
    "TensorNode",
    "TensorCondRegion",
    "TensorGraph",
    "GraphInputSpec",
    "TracedProgram",
]
