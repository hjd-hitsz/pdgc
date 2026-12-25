from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vectro.compiler.ir.tensor_ir import (
    ConstPayload,
    ElementwisePayload,
    ScalarOp,
    TensorOp,
)
from vectro.exceptions import VectroTypeError, VectroUnsupportedOpError
from vectro.frontend import DimInference, GraphBuilder, TracedArray
from vectro.typing.shapes import HybridShape, SymDim


def _make_builder() -> tuple[GraphBuilder, SymDim]:
    dims = DimInference()
    b = SymDim("B")
    dims.register(b, 5, locked=True, explicit=True)
    return GraphBuilder(dims=dims), b


def test_traced_array_protocols_and_guards() -> None:
    gb, b = _make_builder()
    x = gb.input("x", HybridShape((b, 3)), np.float64, 0)
    assert isinstance(x, TracedArray)
    assert x.__array_priority__ == 1000.0
    assert x.ndim == 2
    assert x.shape == (b, 3)
    assert x.dtype == np.dtype(np.float64)
    with pytest.raises(VectroTypeError):
        np.asarray(x)
    with pytest.raises(TypeError):
        bool(x)
    with pytest.raises(TypeError):
        int(x)
    with pytest.raises(TypeError):
        float(x)
    with pytest.raises(TypeError):
        x.__index__()
    with pytest.raises(VectroUnsupportedOpError):
        x[0] = 1.0
    with pytest.raises(VectroUnsupportedOpError):
        np.fft.fft(x)
    with pytest.raises(VectroUnsupportedOpError):
        np.add.reduce(x)
    with pytest.raises(VectroUnsupportedOpError):
        np.add(x, x, out=np.zeros((5, 3)))
    with pytest.raises(VectroUnsupportedOpError):
        np.add(x, x, where=True)
    assert x.__array_ufunc__(np.add, "__call__", x, 1.0) is not NotImplemented


def test_strict_dtype_discipline_no_float_to_int_truncation() -> None:
    gb, b = _make_builder()
    f64 = gb.input("f64", HybridShape((b, 2)), np.float64, 0)
    f32 = gb.input("f32", HybridShape((b, 2)), np.float32, 1)
    i64 = gb.input("i64", HybridShape((b, 2)), np.int64, 2)
    i32 = gb.input("i32", HybridShape((b, 2)), np.int32, 3)
    bl = gb.input("bl", HybridShape((b, 2)), np.bool_, 4)

    assert (f32 + 1).dtype == np.dtype(np.float32)
    assert (f32 + 0.5).dtype == np.dtype(np.float32)
    assert (i32 + 1).dtype == np.dtype(np.int32)
    assert (i64 + 2).dtype == np.dtype(np.int64)
    assert (f64 + 1).dtype == np.dtype(np.float64)
    assert (bl & True).dtype == np.dtype(np.bool_)

    with pytest.raises(VectroTypeError):
        _ = i32 + 0.5
    with pytest.raises(VectroTypeError):
        _ = i64 + 0.25
    with pytest.raises(VectroTypeError):
        _ = f32 + f64
    with pytest.raises(VectroTypeError):
        _ = f32 + np.float64(1.0)
    with pytest.raises(VectroTypeError):
        _ = i32 + i64
    with pytest.raises(VectroTypeError):
        _ = i32 + f32
    with pytest.raises(VectroTypeError):
        _ = f64 + True
    with pytest.raises(VectroTypeError):
        _ = bl + 1

    casted = f32.astype(np.float64)
    assert casted.dtype == np.dtype(np.float64)
    np_astype = getattr(np, "astype", None)
    if np_astype is not None:
        assert np_astype(i32, np.float32).dtype == np.dtype(np.float32)


def test_all_scalar_ops_coverage() -> None:
    gb, b = _make_builder()
    x = gb.input("x", HybridShape((b, 3)), np.float64, 0)
    y = gb.input("y", HybridShape((b, 3)), np.float64, 1)
    m = gb.input("m", HybridShape((b, 3)), np.bool_, 2)

    unary_calls = [
        (np.negative, ScalarOp.NEG),
        (np.abs, ScalarOp.ABS),
        (np.sign, ScalarOp.SIGN),
        (np.floor, ScalarOp.FLOOR),
        (np.ceil, ScalarOp.CEIL),
        (np.sqrt, ScalarOp.SQRT),
        (np.exp, ScalarOp.EXP),
        (np.expm1, ScalarOp.EXPM1),
        (np.log, ScalarOp.LOG),
        (np.log1p, ScalarOp.LOG1P),
        (np.sin, ScalarOp.SIN),
        (np.cos, ScalarOp.COS),
        (np.tan, ScalarOp.TAN),
        (np.arcsin, ScalarOp.ARCSIN),
        (np.arccos, ScalarOp.ARCCOS),
        (np.arctan, ScalarOp.ARCTAN),
        (np.tanh, ScalarOp.TANH),
        (np.sinh, ScalarOp.SINH),
        (np.cosh, ScalarOp.COSH),
        (np.arcsinh, ScalarOp.ASINH),
        (np.arccosh, ScalarOp.ACOSH),
        (np.arctanh, ScalarOp.ATANH),
    ]
    for fn, expected in unary_calls:
        out = fn(x)
        node = gb.node(out.node_id)
        assert node.op == TensorOp.ELEMENTWISE
        assert node.payload == ElementwisePayload(scalar_op=expected)

    binary_calls = [
        (np.add, ScalarOp.ADD),
        (np.subtract, ScalarOp.SUB),
        (np.multiply, ScalarOp.MUL),
        (np.true_divide, ScalarOp.DIV),
        (np.power, ScalarOp.POW),
        (np.fmod, ScalarOp.FMOD),
        (np.maximum, ScalarOp.MAX),
        (np.minimum, ScalarOp.MIN),
        (np.hypot, ScalarOp.HYPOT),
        (np.arctan2, ScalarOp.ATAN2),
    ]
    for fn, expected in binary_calls:
        out = fn(x, y)
        node = gb.node(out.node_id)
        assert node.op == TensorOp.ELEMENTWISE
        assert node.payload == ElementwisePayload(scalar_op=expected)

    cmp_calls = [
        (x < y, ScalarOp.LT),
        (x <= y, ScalarOp.LE),
        (x > y, ScalarOp.GT),
        (x >= y, ScalarOp.GE),
        (x == y, ScalarOp.EQ),
        (x != y, ScalarOp.NE),
    ]
    for out, expected in cmp_calls:
        assert out.dtype == np.dtype(np.bool_)
        assert gb.node(out.node_id).payload == ElementwisePayload(scalar_op=expected)

    assert gb.node((~m).node_id).payload == ElementwisePayload(scalar_op=ScalarOp.NOT)
    assert gb.node((m & m).node_id).payload == ElementwisePayload(scalar_op=ScalarOp.AND)
    assert gb.node((m | m).node_id).payload == ElementwisePayload(scalar_op=ScalarOp.OR)
    assert np.logaddexp(x, y).dtype == np.dtype(np.float64)


def test_where_constant_dtype_inference_regression() -> None:
    gb, b = _make_builder()
    mask = gb.input("m", HybridShape((b,)), np.bool_, 0)

    r_int: Any = np.where(mask, 1, 2)
    assert isinstance(r_int, TracedArray)
    assert r_int.dtype == np.dtype(np.int64)
    assert gb.node(r_int.node_id).payload == ElementwisePayload(scalar_op=ScalarOp.SELECT)

    r_bool = np.where(mask, True, False)
    assert r_bool.dtype == np.dtype(np.bool_)

    r_i32 = np.where(mask, np.int32(1), np.int32(2))
    assert r_i32.dtype == np.dtype(np.int32)

    r_f32 = np.where(mask, np.float32(1.0), 0)
    assert r_f32.dtype == np.dtype(np.float32)

    r_mixed_weak = np.where(mask, 1.5, 0)
    assert r_mixed_weak.dtype == np.dtype(np.float64)

    with pytest.raises(VectroTypeError):
        np.where(mask, np.int32(1), 0.5)

    with pytest.raises(VectroUnsupportedOpError):
        np.where(mask)


def test_clip_scalar_first_arg_and_keyword_compat() -> None:
    gb, b = _make_builder()
    lo_f32 = gb.input("lo", HybridShape((b,)), np.float32, 0)
    hi_f32 = gb.input("hi", HybridShape((b,)), np.float32, 1)
    lo_i32 = gb.input("loi", HybridShape((b,)), np.int32, 2)
    hi_i32 = gb.input("hii", HybridShape((b,)), np.int32, 3)

    c1 = np.clip(0.5, lo_f32, hi_f32)
    assert c1.dtype == np.dtype(np.float32)
    assert c1.shape == (b,)

    c2 = np.clip(lo_f32, a_min=0.0, a_max=1.0)
    assert c2.dtype == np.dtype(np.float32)

    np_any: Any = np
    c3 = np_any.clip(lo_f32, min=0.0, max=1.0)
    assert c3.dtype == np.dtype(np.float32)

    c4 = np.clip(1, lo_f32, None)
    assert c4.dtype == np.dtype(np.float32)

    with pytest.raises(VectroTypeError):
        np.clip(0.5, lo_i32, hi_i32)

    with pytest.raises(VectroUnsupportedOpError):
        np.clip(lo_f32, 0.0, 1.0, out=np.zeros(5, dtype=np.float32))


def test_zeros_ones_full_like_no_live_traced_in_const_payload() -> None:
    gb, b = _make_builder()
    x = gb.input("x", HybridShape((b, 3)), np.float32, 0)
    live = gb.input("s", HybridShape(()), np.float32, 1)
    xi = gb.input("xi", HybridShape((b, 3)), np.int32, 2)

    z1 = np.zeros_like(x)
    assert z1.shape == (b, 3) and z1.dtype == np.dtype(np.float32)

    z2 = np.zeros_like(x, shape=4)
    assert z2.shape == (4,)

    np_any: Any = np
    o1: Any = np_any.ones_like(x, dtype=np.float64, shape=(b, 2))
    assert o1.shape == (b, 2) and o1.dtype == np.dtype(np.float64)

    f_live: Any = np.full_like(x, live)
    assert isinstance(f_live, TracedArray)
    assert f_live.shape == (b, 3) and f_live.dtype == np.dtype(np.float32)
    assert gb.node(f_live.node_id).op == TensorOp.BROADCAST
    for node in gb.graph.nodes:
        if isinstance(node.payload, ConstPayload):
            assert not isinstance(node.payload.fill, TracedArray)
            assert not isinstance(node.payload.value, TracedArray)

    with pytest.raises(VectroTypeError):
        gb.const_fill(HybridShape((b, 3)), live, np.float32)

    with pytest.raises(VectroTypeError):
        np.full_like(xi, 0.5)
