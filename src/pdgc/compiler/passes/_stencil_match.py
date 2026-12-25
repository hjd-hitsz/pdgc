from __future__ import annotations

from typing import Any

import numpy as np

from ...typing.dtypes import is_int_dtype
from ..ir.tensor_ir import (
    ConcatInnerPayload,
    ConstPayload,
    ElementwisePayload,
    ScalarOp,
    TensorNode,
    TensorOp,
)


def uniform_const(node: TensorNode) -> tuple[bool, Any]:
    if node.op != TensorOp.CONST:
        return False, None
    payload = node.payload
    assert isinstance(payload, ConstPayload)
    if payload.fill is not None:
        return True, payload.fill
    if payload.value is None:
        return False, None
    if isinstance(payload.value, np.ndarray):
        if payload.value.size == 1:
            return True, payload.value.reshape(-1)[0].item()
        return False, None
    if isinstance(payload.value, np.generic):
        return True, payload.value.item()
    return True, payload.value


def _const_int_vector(node: TensorNode) -> list[int] | None:
    if node.op != TensorOp.CONST or not is_int_dtype(node.dtype):
        return None
    if not node.shape.is_static or node.shape.ndim == 0:
        return None
    if any(d != 1 for d in node.shape.dims[:-1]):
        return None
    payload = node.payload
    assert isinstance(payload, ConstPayload)
    width = node.shape.inner_shape[-1]
    if payload.fill is not None:
        return [int(payload.fill)] * width
    if payload.value is None:
        return None
    arr = np.asarray(payload.value)
    if arr.size != width:
        return None
    return [int(v) for v in arr.reshape(-1)]


def extract_base_and_offset(node_id: int, nodes: list[TensorNode]) -> tuple[int, int] | None:
    node = nodes[node_id]
    if node.op == TensorOp.ELEMENTWISE:
        payload = node.payload
        assert isinstance(payload, ElementwisePayload)
        if payload.scalar_op == ScalarOp.ADD:
            a, b = node.args
            ok_b, val_b = uniform_const(nodes[b])
            if ok_b and is_int_dtype(nodes[a].dtype) and nodes[a].shape.inner_shape == ():
                return a, int(val_b)
            ok_a, val_a = uniform_const(nodes[a])
            if ok_a and is_int_dtype(nodes[b].dtype) and nodes[b].shape.inner_shape == ():
                return b, int(val_a)
        elif payload.scalar_op == ScalarOp.SUB:
            a, b = node.args
            ok_b, val_b = uniform_const(nodes[b])
            if ok_b and is_int_dtype(nodes[a].dtype) and nodes[a].shape.inner_shape == ():
                return a, -int(val_b)
    if is_int_dtype(node.dtype) and node.shape.inner_shape == ():
        return node_id, 0
    return None


def _unwrap_singleton_base(node_id: int, nodes: list[TensorNode]) -> int | None:
    cur = node_id
    while True:
        node = nodes[cur]
        if node.op in (TensorOp.BROADCAST, TensorOp.RESHAPE_INNER):
            src = nodes[node.args[0]]
            if src.shape.inner_shape == () and is_int_dtype(src.dtype):
                return src.id
            if src.shape.inner_shape == (1,) and is_int_dtype(src.dtype):
                cur = src.id
                continue
            return None
        if node.shape.inner_shape == () and is_int_dtype(node.dtype):
            return cur
        return None


def match_stencil_root(root_id: int, nodes: list[TensorNode]) -> tuple[int, int, int] | None:
    root = nodes[root_id]
    if not is_int_dtype(root.dtype):
        return None
    if root.op == TensorOp.ELEMENTWISE:
        payload = root.payload
        assert isinstance(payload, ElementwisePayload)
        if payload.scalar_op in (ScalarOp.ADD, ScalarOp.SUB):
            a, b = root.args
            vec = _const_int_vector(nodes[b])
            base_cand = _unwrap_singleton_base(a, nodes)
            sign = -1 if payload.scalar_op == ScalarOp.SUB else 1
            if vec is None and payload.scalar_op == ScalarOp.ADD:
                vec = _const_int_vector(nodes[a])
                base_cand = _unwrap_singleton_base(b, nodes)
                sign = 1
            if vec is not None and base_cand is not None and len(vec) >= 1:
                offs = [sign * v for v in vec]
                width = len(offs)
                if root.shape.dims != nodes[base_cand].shape.dims + (width,):
                    return None
                if all(offs[k] == offs[0] + k for k in range(width)):
                    return base_cand, width, offs[0]
    if root.op == TensorOp.CONCAT_INNER:
        payload = root.payload
        assert isinstance(payload, ConcatInnerPayload)
        if payload.stack and payload.axis == root.shape.ndim - 1 and len(root.args) >= 1:
            parsed = [extract_base_and_offset(aid, nodes) for aid in root.args]
            if all(p is not None for p in parsed):
                bases = [p[0] for p in parsed if p is not None]
                offs = [p[1] for p in parsed if p is not None]
                width = len(offs)
                base_id = bases[0]
                if (
                    all(b == base_id for b in bases)
                    and root.shape.dims == nodes[base_id].shape.dims + (width,)
                    and all(offs[k] == offs[0] + k for k in range(width))
                ):
                    return base_id, width, offs[0]
    return None


__all__ = ["uniform_const", "extract_base_and_offset", "match_stencil_root"]
