from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeGuard

import numpy as np

from ..compiler.ir.tensor_ir import (
    BroadcastPayload,
    ConstPayload,
    ElementwisePayload,
    EnvArgPayload,
    InputPayload,
    OpPayload,
    ScalarOp,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from ..exceptions import VectroScopeError, VectroShapeError, VectroTypeError
from ..typing.dtypes import (
    cast_array,
    is_bool_dtype,
    is_float_dtype,
    is_int_dtype,
    validate_dtype,
)
from ..typing.shapes import HybridShape, SymDim
from .traced_array import TracedArray
from .tracer.dim_inference import DimInference


class GraphBuilder:
    def __init__(
        self,
        graph: TensorGraph | None = None,
        dims: DimInference | None = None,
        *,
        allow_level1_ops: bool = True,
        default_float_dtype: Any = np.float64,
        parent_builder: GraphBuilder | None = None,
        capture_fn: Callable[[TracedArray], TracedArray] | None = None,
    ) -> None:
        self.graph: TensorGraph = TensorGraph() if graph is None else graph
        self.dims: DimInference = DimInference() if dims is None else dims
        self.allow_level1_ops: bool = bool(allow_level1_ops)
        dt = validate_dtype(default_float_dtype)
        if not is_float_dtype(dt):
            raise VectroTypeError(f"default_float_dtype must be float, got {dt}")
        self.default_float_dtype: np.dtype = dt
        self.parent_builder: GraphBuilder | None = parent_builder
        self._capture_fn: Callable[[TracedArray], TracedArray] | None = capture_fn
        self._input_count: int = 0
        self._call_count: int = 0

    def is_traced(self, value: Any) -> TypeGuard[TracedArray]:
        return isinstance(value, TracedArray)

    def assert_owned(self, arr: TracedArray) -> None:
        if arr.builder is not self:
            raise VectroScopeError("TracedArray belongs to a different GraphBuilder scope")

    def can_capture_from(self, ancestor: GraphBuilder) -> bool:
        cur: GraphBuilder | None = self
        while cur is not None and cur is not ancestor:
            if cur._capture_fn is None:
                return False
            cur = cur.parent_builder
        return cur is ancestor

    def capture(self, arr: TracedArray) -> TracedArray:
        if arr.builder is self:
            return arr
        if self._capture_fn is None or self.parent_builder is None:
            raise VectroScopeError("TracedArray belongs to a different GraphBuilder scope")
        return self._capture_fn(self.parent_builder.capture(arr))

    def resolve_builder(self, *values: Any) -> GraphBuilder:
        target: GraphBuilder = self
        for val in values:
            if isinstance(val, TracedArray):
                other = val.builder
                if other is target:
                    continue
                if other.can_capture_from(target):
                    target = other
                elif not target.can_capture_from(other):
                    raise VectroScopeError("TracedArray belongs to a different GraphBuilder scope")
        return target

    def next_call_id(self) -> int:
        cid = self._call_count
        self._call_count += 1
        return cid

    def node(self, node_id: int) -> TensorNode:
        return self.graph.nodes[node_id]

    def emit(
        self,
        op: TensorOp,
        args: tuple[int, ...],
        shape: HybridShape,
        dtype: np.dtype,
        payload: OpPayload,
    ) -> int:
        nid = len(self.graph.nodes)
        self.graph.nodes.append(TensorNode(nid, op, args, shape, dtype, payload))
        return nid

    def wrap(self, node_id: int, *, weak: bool = False) -> TracedArray:
        node = self.graph.nodes[node_id]
        return TracedArray(self, node_id, node.shape, node.dtype, weak=weak)

    def input(
        self,
        name: str,
        shape: HybridShape,
        dtype: Any,
        argpos: int,
        *,
        is_diff: bool = False,
    ) -> TracedArray:
        dt = validate_dtype(dtype)
        resolved = self.dims.resolve_shape(shape)
        idx = self._input_count
        self._input_count += 1
        nid = self.emit(
            TensorOp.INPUT,
            (),
            resolved,
            dt,
            InputPayload(name=name, index=idx, argpos=argpos, is_diff=is_diff),
        )
        return self.wrap(nid)

    def env_arg(
        self,
        slot: int,
        shape: HybridShape,
        dtype: Any,
        *,
        weak: bool = False,
    ) -> TracedArray:
        dt = validate_dtype(dtype)
        resolved = self.dims.resolve_shape(shape)
        nid = self.emit(TensorOp.ENV_ARG, (), resolved, dt, EnvArgPayload(slot=slot))
        return self.wrap(nid, weak=weak)

    def const(self, value: Any, *, dtype: Any = None, weak: bool = False) -> TracedArray:
        if isinstance(value, TracedArray):
            raise VectroTypeError("Cannot wrap live TracedArray inside ConstPayload")
        if dtype is not None:
            dt = validate_dtype(dtype)
            arr = cast_array(value, dt)
        elif isinstance(value, np.generic):
            dt = validate_dtype(value.dtype)
            arr = np.asarray(value, dtype=dt)
        elif isinstance(value, bool):
            dt = np.dtype(np.bool_)
            arr = np.asarray(value, dtype=dt)
        elif isinstance(value, int):
            dt = np.dtype(np.int64)
            arr = np.asarray(value, dtype=dt)
        elif isinstance(value, float):
            dt = self.default_float_dtype
            arr = np.asarray(value, dtype=dt)
        else:
            raw = np.asarray(value)
            if raw.dtype == np.dtype(object):
                raise VectroTypeError(f"Unsupported object array constant: {value!r}")
            dt = validate_dtype(raw.dtype)
            arr = raw.astype(dt, copy=True)
        shape = HybridShape(arr.shape)
        nid = self.emit(
            TensorOp.CONST,
            (),
            shape,
            dt,
            ConstPayload(value=arr.copy(), weak=weak),
        )
        return self.wrap(nid, weak=weak)

    def const_fill(
        self,
        shape: HybridShape,
        fill_value: Any,
        dtype: Any,
        *,
        weak: bool = False,
    ) -> TracedArray:
        if isinstance(fill_value, TracedArray):
            raise VectroTypeError("Cannot store live TracedArray in ConstPayload(fill=...)")
        dt = validate_dtype(dtype)
        arr = cast_array(fill_value, dt)
        if arr.ndim != 0:
            raise VectroTypeError(f"const_fill requires scalar fill_value, got shape {arr.shape}")
        scalar = arr.item()
        resolved = self.dims.resolve_shape(shape)
        nid = self.emit(
            TensorOp.CONST,
            (),
            resolved,
            dt,
            ConstPayload(fill=scalar, weak=weak),
        )
        return self.wrap(nid, weak=weak)

    def cast(self, value: Any, dtype: Any) -> TracedArray:
        arr = self.lift(value)
        target = validate_dtype(dtype)
        if arr.dtype == target:
            return arr
        shape = self.dims.resolve_shape(arr.hybrid_shape)
        nid = self.emit(
            TensorOp.ELEMENTWISE,
            (arr.node_id,),
            shape,
            target,
            ElementwisePayload(scalar_op=ScalarOp.CAST),
        )
        return self.wrap(nid)

    def broadcast_to(self, arr: TracedArray, target_shape: HybridShape) -> TracedArray:
        arr = self.capture(arr)
        cur = self.dims.resolve_shape(arr.hybrid_shape)
        tgt = self.dims.resolve_shape(target_shape)
        if cur == tgt:
            return arr
        if cur.ndim > tgt.ndim:
            raise VectroShapeError(f"Cannot broadcast shape {cur.dims} to {tgt.dims}")
        pad = tgt.ndim - cur.ndim
        for i in range(cur.ndim):
            cd = cur.dims[i]
            td = tgt.dims[pad + i]
            if cd == td or cd == 1:
                continue
            if (
                isinstance(cd, SymDim)
                and self.dims.is_provisional(cd)
                and self.dims.concrete_length(cd) == 1
            ):
                self.dims.demote(cd, "broadcast_to length-1 provisional dim")
                continue
            if self.dims.resolve_dim(cd) != self.dims.resolve_dim(td):
                raise VectroShapeError(f"Cannot broadcast shape {cur.dims} to {tgt.dims}")
        nid = self.emit(
            TensorOp.BROADCAST,
            (arr.node_id,),
            tgt,
            arr.dtype,
            BroadcastPayload(),
        )
        return self.wrap(nid, weak=arr.weak)

    def _classify_value(self, value: Any) -> tuple[np.dtype, bool]:
        if isinstance(value, TracedArray):
            return value.dtype, value.weak
        if isinstance(value, np.generic):
            return validate_dtype(value.dtype), False
        if isinstance(value, bool):
            return np.dtype(np.bool_), True
        if isinstance(value, int):
            return np.dtype(np.int64), True
        if isinstance(value, float):
            return self.default_float_dtype, True
        arr = np.asarray(value)
        if arr.dtype == np.dtype(object):
            raise VectroTypeError(f"Unsupported value for tracing: {value!r}")
        return validate_dtype(arr.dtype), False

    def resolve_common_dtype(self, *values: Any) -> np.dtype:
        strong: list[np.dtype] = []
        weak_dtypes: list[np.dtype] = []
        for val in values:
            dt, is_weak = self._classify_value(val)
            if is_weak:
                weak_dtypes.append(dt)
            else:
                strong.append(dt)
        if strong:
            target = strong[0]
            for dt in strong[1:]:
                if dt != target:
                    raise VectroTypeError(f"Dtype mismatch: {target} vs {dt}")
            for wdt in weak_dtypes:
                if is_bool_dtype(wdt) != is_bool_dtype(target):
                    raise VectroTypeError(f"Cannot align weak {wdt} with strong {target}")
                if is_float_dtype(wdt) and is_int_dtype(target):
                    raise VectroTypeError(
                        f"Cannot truncate weak float to integer dtype {target}"
                    )
            return target
        if not weak_dtypes:
            return self.default_float_dtype
        has_bool = any(is_bool_dtype(d) for d in weak_dtypes)
        if has_bool:
            if not all(is_bool_dtype(d) for d in weak_dtypes):
                raise VectroTypeError("Cannot mix bool and numeric weak scalars")
            return np.dtype(np.bool_)
        if any(is_float_dtype(d) for d in weak_dtypes):
            return self.default_float_dtype
        return np.dtype(np.int64)

    def _coerce_weak_traced(self, arr: TracedArray, target: np.dtype) -> TracedArray:
        if arr.dtype == target:
            return arr
        if is_bool_dtype(arr.dtype) != is_bool_dtype(target):
            raise VectroTypeError(f"Cannot align weak {arr.dtype} with {target}")
        if is_float_dtype(arr.dtype) and is_int_dtype(target):
            raise VectroTypeError(f"Cannot truncate weak float to integer dtype {target}")
        node = self.node(arr.node_id)
        if node.op == TensorOp.CONST and isinstance(node.payload, ConstPayload):
            if node.payload.value is not None:
                return self.const(node.payload.value, dtype=target, weak=True)
            if node.payload.fill is not None:
                return self.const_fill(node.shape, node.payload.fill, target, weak=True)
        return self.cast(arr, target)

    def lift(self, value: Any, *, hint_dtype: Any = None) -> TracedArray:
        if isinstance(value, TracedArray):
            value = self.capture(value)
            if hint_dtype is None:
                return value
            target = validate_dtype(hint_dtype)
            if value.dtype == target:
                return value
            if value.weak:
                return self._coerce_weak_traced(value, target)
            raise VectroTypeError(f"Dtype mismatch: {value.dtype} vs {target}")
        if isinstance(value, np.generic):
            dt = validate_dtype(value.dtype)
            if hint_dtype is not None and dt != validate_dtype(hint_dtype):
                raise VectroTypeError(f"Strong scalar dtype {dt} != {validate_dtype(hint_dtype)}")
            return self.const(value, dtype=dt, weak=False)
        if isinstance(value, bool):
            target = np.dtype(np.bool_) if hint_dtype is None else validate_dtype(hint_dtype)
            if not is_bool_dtype(target):
                raise VectroTypeError(f"Cannot align Python bool with {target}")
            return self.const(value, dtype=target, weak=True)
        if isinstance(value, int):
            target = np.dtype(np.int64) if hint_dtype is None else validate_dtype(hint_dtype)
            if is_bool_dtype(target):
                raise VectroTypeError(f"Cannot align Python int with {target}")
            return self.const(value, dtype=target, weak=True)
        if isinstance(value, float):
            target = self.default_float_dtype if hint_dtype is None else validate_dtype(hint_dtype)
            if not is_float_dtype(target):
                raise VectroTypeError(
                    f"Cannot truncate weak float {value!r} to integer/bool dtype {target}"
                )
            return self.const(value, dtype=target, weak=True)
        raw = np.asarray(value)
        if raw.dtype == np.dtype(object):
            raise VectroTypeError(f"Unsupported value for tracing: {value!r}")
        dt = validate_dtype(raw.dtype)
        if hint_dtype is not None and dt != validate_dtype(hint_dtype):
            raise VectroTypeError(f"Strong array dtype {dt} != {validate_dtype(hint_dtype)}")
        return self.const(raw, dtype=dt, weak=False)

    def lift2(self, a: Any, b: Any) -> tuple[TracedArray, TracedArray]:
        common = self.resolve_common_dtype(a, b)
        return self.lift(a, hint_dtype=common), self.lift(b, hint_dtype=common)

    def lift_many(self, *values: Any) -> tuple[TracedArray, ...]:
        common = self.resolve_common_dtype(*values)
        return tuple(self.lift(v, hint_dtype=common) for v in values)


__all__ = ["GraphBuilder", "TracedArray"]
