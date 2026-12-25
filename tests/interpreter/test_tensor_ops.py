from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from vectro.compiler.ir import (
    BatchPermutePayload,
    BroadcastPayload,
    CholeskyPayload,
    ConcatInnerPayload,
    ConstPayload,
    DimSizePayload,
    ElementwisePayload,
    GatherPayload,
    GatherWindowPayload,
    InputPayload,
    LuSolvePayload,
    MatmulPayload,
    ReducePayload,
    ReshapeInnerPayload,
    ScalarOp,
    ScatterAdd2DPayload,
    ScatterAddPayload,
    ScatterAddWindowPayload,
    SliceInnerPayload,
    TensorGraph,
    TensorNode,
    TensorOp,
    TrsmPayload,
)
from vectro.compiler.runtime.interpreter import eval_tensor_graph
from vectro.exceptions import VectroBoundsError, VectroShapeError, VectroTypeError
from vectro.testing import assert_allclose_tree, check_zero_batch_safety
from vectro.typing import HybridShape, SymDim


@pytest.mark.parametrize("dt", [np.dtype(np.float64), np.dtype(np.float32)])
def test_all_unary_and_binary_math_ops_preserve_dtype(dt: np.dtype) -> None:
    b = SymDim("B")
    shape = HybridShape((b,))
    x_small = np.array([0.2, 0.5, -0.3], dtype=dt)
    x_pos = np.array([1.2, 2.5, 3.7], dtype=dt)
    y_pos = np.array([0.8, 1.5, 2.2], dtype=dt)

    unary_cases = [
        (ScalarOp.NEG, x_small, np.negative(x_small)),
        (ScalarOp.ABS, x_small, np.abs(x_small)),
        (ScalarOp.SIGN, x_small, np.sign(x_small)),
        (ScalarOp.FLOOR, x_pos, np.floor(x_pos)),
        (ScalarOp.CEIL, x_pos, np.ceil(x_pos)),
        (ScalarOp.SQRT, x_pos, np.sqrt(x_pos)),
        (ScalarOp.EXP, x_small, np.exp(x_small)),
        (ScalarOp.EXPM1, x_small, np.expm1(x_small)),
        (ScalarOp.LOG, x_pos, np.log(x_pos)),
        (ScalarOp.LOG1P, x_pos, np.log1p(x_pos)),
        (ScalarOp.SIN, x_small, np.sin(x_small)),
        (ScalarOp.COS, x_small, np.cos(x_small)),
        (ScalarOp.TAN, x_small, np.tan(x_small)),
        (ScalarOp.ARCSIN, x_small, np.arcsin(x_small)),
        (ScalarOp.ARCCOS, x_small, np.arccos(x_small)),
        (ScalarOp.ARCTAN, x_small, np.arctan(x_small)),
        (ScalarOp.TANH, x_small, np.tanh(x_small)),
        (ScalarOp.SINH, x_small, np.sinh(x_small)),
        (ScalarOp.COSH, x_small, np.cosh(x_small)),
        (ScalarOp.ASINH, x_small, np.arcsinh(x_small)),
        (ScalarOp.ACOSH, x_pos, np.arccosh(x_pos)),
        (ScalarOp.ATANH, x_small, np.arctanh(x_small)),
    ]
    for sop, x_in, expected in unary_cases:
        g = TensorGraph(
            nodes=[
                TensorNode(0, TensorOp.INPUT, (), shape, dt, InputPayload("x", 0, 0)),
                TensorNode(1, TensorOp.ELEMENTWISE, (0,), shape, dt, ElementwisePayload(sop)),
            ]
        )
        (out,) = eval_tensor_graph(g, (1,), {"x": x_in})
        assert out.dtype == dt
        np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)

    binary_cases = [
        (ScalarOp.ADD, np.add(x_pos, y_pos)),
        (ScalarOp.SUB, np.subtract(x_pos, y_pos)),
        (ScalarOp.MUL, np.multiply(x_pos, y_pos)),
        (ScalarOp.DIV, np.divide(x_pos, y_pos)),
        (ScalarOp.POW, np.power(x_pos, y_pos)),
        (ScalarOp.FMOD, np.fmod(x_pos, y_pos)),
        (ScalarOp.MAX, np.maximum(x_pos, y_pos)),
        (ScalarOp.MIN, np.minimum(x_pos, y_pos)),
        (ScalarOp.HYPOT, np.hypot(x_pos, y_pos)),
        (ScalarOp.ATAN2, np.arctan2(x_pos, y_pos)),
    ]
    for sop, expected in binary_cases:
        g = TensorGraph(
            nodes=[
                TensorNode(0, TensorOp.INPUT, (), shape, dt, InputPayload("x", 0, 0)),
                TensorNode(1, TensorOp.INPUT, (), shape, dt, InputPayload("y", 1, 1)),
                TensorNode(2, TensorOp.ELEMENTWISE, (0, 1), shape, dt, ElementwisePayload(sop)),
            ]
        )
        (out,) = eval_tensor_graph(g, (2,), {"x": x_pos, "y": y_pos})
        assert out.dtype == dt
        np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


def test_comparisons_logic_select_cast_and_int_div() -> None:
    b = SymDim("B")
    i32 = np.dtype(np.int32)
    f32 = np.dtype(np.float32)
    bl = np.dtype(np.bool_)
    shape = HybridShape((b,))

    a = np.array([-7, 7, -7, 0], dtype=i32)
    c = np.array([2, -2, -2, 3], dtype=i32)
    g = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), shape, i32, InputPayload("a", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), shape, i32, InputPayload("c", 1, 1)),
            TensorNode(
                2, TensorOp.ELEMENTWISE, (0, 1), shape, i32, ElementwisePayload(ScalarOp.DIV)
            ),
            TensorNode(3, TensorOp.ELEMENTWISE, (0, 1), shape, bl, ElementwisePayload(ScalarOp.LT)),
            TensorNode(4, TensorOp.ELEMENTWISE, (0, 1), shape, bl, ElementwisePayload(ScalarOp.LE)),
            TensorNode(5, TensorOp.ELEMENTWISE, (0, 1), shape, bl, ElementwisePayload(ScalarOp.GT)),
            TensorNode(6, TensorOp.ELEMENTWISE, (0, 1), shape, bl, ElementwisePayload(ScalarOp.GE)),
            TensorNode(7, TensorOp.ELEMENTWISE, (0, 1), shape, bl, ElementwisePayload(ScalarOp.EQ)),
            TensorNode(8, TensorOp.ELEMENTWISE, (0, 1), shape, bl, ElementwisePayload(ScalarOp.NE)),
            TensorNode(
                9, TensorOp.ELEMENTWISE, (3, 8), shape, bl, ElementwisePayload(ScalarOp.AND)
            ),
            TensorNode(
                10, TensorOp.ELEMENTWISE, (3, 7), shape, bl, ElementwisePayload(ScalarOp.OR)
            ),
            TensorNode(11, TensorOp.ELEMENTWISE, (3,), shape, bl, ElementwisePayload(ScalarOp.NOT)),
            TensorNode(
                12, TensorOp.ELEMENTWISE, (3, 0, 1), shape, i32, ElementwisePayload(ScalarOp.SELECT)
            ),
            TensorNode(
                13, TensorOp.ELEMENTWISE, (2,), shape, f32, ElementwisePayload(ScalarOp.CAST)
            ),
        ]
    )
    outs = eval_tensor_graph(g, (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13), {"a": a, "c": c})
    assert outs[0].dtype == i32
    np.testing.assert_array_equal(outs[0], np.array([-3, -3, 3, 0], dtype=i32))
    np.testing.assert_array_equal(outs[1], a < c)
    np.testing.assert_array_equal(outs[2], a <= c)
    np.testing.assert_array_equal(outs[3], a > c)
    np.testing.assert_array_equal(outs[4], a >= c)
    np.testing.assert_array_equal(outs[5], a == c)
    np.testing.assert_array_equal(outs[6], a != c)
    np.testing.assert_array_equal(outs[7], (a < c) & (a != c))
    np.testing.assert_array_equal(outs[8], (a < c) | (a == c))
    np.testing.assert_array_equal(outs[9], ~(a < c))
    np.testing.assert_array_equal(outs[10], np.where(a < c, a, c))
    assert outs[11].dtype == f32
    np.testing.assert_allclose(outs[11], np.array([-3.0, -3.0, 3.0, 0.0], dtype=f32))


def test_slice_inner_zero_batch_and_structural_ops() -> None:
    p, t = SymDim("P"), SymDim("T")
    f64 = np.dtype(np.float64)
    i64 = np.dtype(np.int64)

    g = TensorGraph(
        nodes=[
            TensorNode(
                0, TensorOp.INPUT, (), HybridShape((p, t, 2, 3)), f64, InputPayload("x", 0, 0)
            ),
            TensorNode(
                1,
                TensorOp.SLICE_INNER,
                (0,),
                HybridShape((p, t, 3)),
                f64,
                SliceInnerPayload(index_map=(0, 2, 5), out_inner=(3,)),
            ),
            TensorNode(
                2,
                TensorOp.SLICE_INNER,
                (0,),
                HybridShape((p, t, 0)),
                f64,
                SliceInnerPayload(index_map=(), out_inner=(0,)),
            ),
            TensorNode(3, TensorOp.CONST, (), HybridShape((p, t, 2)), f64, ConstPayload(fill=1.5)),
            TensorNode(
                4,
                TensorOp.CONCAT_INNER,
                (1, 3),
                HybridShape((p, t, 5)),
                f64,
                ConcatInnerPayload(axis=2, stack=False),
            ),
            TensorNode(
                5,
                TensorOp.CONCAT_INNER,
                (1, 1),
                HybridShape((p, t, 2, 3)),
                f64,
                ConcatInnerPayload(axis=2, stack=True),
            ),
            TensorNode(
                6, TensorOp.RESHAPE_INNER, (5,), HybridShape((p, t, 6)), f64, ReshapeInnerPayload()
            ),
            TensorNode(
                7,
                TensorOp.BATCH_PERMUTE,
                (4,),
                HybridShape((t, p, 5)),
                f64,
                BatchPermutePayload(perm=(1, 0)),
            ),
            TensorNode(8, TensorOp.DIM_SIZE, (), HybridShape(()), i64, DimSizePayload(p)),
            TensorNode(
                9, TensorOp.CONST, (), HybridShape((3,)), f64, ConstPayload(value=[1.0, 2.0, 3.0])
            ),
            TensorNode(
                10, TensorOp.BROADCAST, (9,), HybridShape((p, t, 3)), f64, BroadcastPayload()
            ),
        ]
    )

    x_val = np.arange(2 * 3 * 2 * 3, dtype=f64).reshape(2, 3, 2, 3)
    outs = eval_tensor_graph(g, (1, 2, 4, 5, 6, 7, 8, 10), {"x": x_val})
    expected_slice = x_val.reshape(2, 3, 6)[..., [0, 2, 5]]
    np.testing.assert_allclose(outs[0], expected_slice)
    assert outs[1].shape == (2, 3, 0)
    expected_cat = np.concatenate([expected_slice, np.full((2, 3, 2), 1.5)], axis=2)
    np.testing.assert_allclose(outs[2], expected_cat)
    np.testing.assert_allclose(outs[3], np.stack([expected_slice, expected_slice], axis=2))
    np.testing.assert_allclose(outs[4], outs[3].reshape(2, 3, 6))
    np.testing.assert_allclose(outs[5], np.transpose(expected_cat, (1, 0, 2)))
    assert outs[6].shape == () and outs[6].dtype == i64 and int(outs[6].item()) == 2
    assert outs[7].shape == (2, 3, 3)

    x_zero = np.empty((0, 3, 2, 3), dtype=f64)
    z_outs = check_zero_batch_safety(
        eval_tensor_graph,
        g,
        (1, 2, 4, 5, 6, 7, 8, 10),
        {"x": x_zero},
        expected_shapes=[
            (0, 3, 3),
            (0, 3, 0),
            (0, 3, 5),
            (0, 3, 2, 3),
            (0, 3, 6),
            (3, 0, 5),
            (),
            (0, 3, 3),
        ],
        expected_dtypes=[f64, f64, f64, f64, f64, f64, i64, f64],
    )
    assert int(z_outs[6].item()) == 0


def test_reductions_dtype_preservation_and_logsumexp() -> None:
    b = SymDim("B")
    i32 = np.dtype(np.int32)
    f32 = np.dtype(np.float32)

    g_int = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((b, 3)), i32, InputPayload("x", 0, 0)),
            TensorNode(
                1,
                TensorOp.INNER_REDUCE_SUM,
                (0,),
                HybridShape((b,)),
                i32,
                ReducePayload((1,), False, 1),
            ),
            TensorNode(
                2,
                TensorOp.BATCH_REDUCE_SUM,
                (0,),
                HybridShape((3,)),
                i32,
                ReducePayload((0,), False, 1),
            ),
            TensorNode(
                3,
                TensorOp.INNER_REDUCE_MAX,
                (0,),
                HybridShape((b, 1)),
                i32,
                ReducePayload((1,), True, 1),
            ),
            TensorNode(
                4,
                TensorOp.BATCH_REDUCE_MIN,
                (0,),
                HybridShape((3,)),
                i32,
                ReducePayload((0,), False, 1),
            ),
        ]
    )
    xi = np.array([[-5, -2, -9], [4, -1, 7]], dtype=i32)
    ri = eval_tensor_graph(g_int, (1, 2, 3, 4), {"x": xi})
    assert all(r.dtype == i32 for r in ri)
    np.testing.assert_array_equal(ri[0], np.array([-16, 10], dtype=i32))
    np.testing.assert_array_equal(ri[1], np.array([-1, -3, -2], dtype=i32))
    np.testing.assert_array_equal(ri[2], np.array([[-2], [7]], dtype=i32))
    np.testing.assert_array_equal(ri[3], np.array([-5, -2, -9], dtype=i32))

    zi = check_zero_batch_safety(
        eval_tensor_graph,
        g_int,
        (1, 2, 3, 4),
        {"x": np.empty((0, 3), dtype=i32)},
        expected_shapes=[(0,), (3,), (0, 1), (3,)],
        expected_dtypes=[i32, i32, i32, i32],
    )
    np.testing.assert_array_equal(zi[1], np.zeros(3, dtype=i32))
    np.testing.assert_array_equal(zi[3], np.full(3, np.iinfo(i32).max, dtype=i32))

    g_lse = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((b, 3)), f32, InputPayload("x", 0, 0)),
            TensorNode(
                1,
                TensorOp.INNER_LOGSUMEXP,
                (0,),
                HybridShape((b,)),
                f32,
                ReducePayload((1,), False, 1),
            ),
            TensorNode(
                2,
                TensorOp.INNER_LOGSUMEXP,
                (0,),
                HybridShape((b, 1)),
                f32,
                ReducePayload((1,), True, 1),
            ),
            TensorNode(
                3,
                TensorOp.BATCH_REDUCE_MAX,
                (0,),
                HybridShape((3,)),
                f32,
                ReducePayload((0,), False, 1),
            ),
        ]
    )
    xf = np.array([[100.0, 101.0, 99.0], [-np.inf, -np.inf, -np.inf]], dtype=f32)
    rf = eval_tensor_graph(g_lse, (1, 2, 3), {"x": xf})
    assert all(r.dtype == f32 for r in rf)
    expected_row0 = np.float32(101.0 + np.log(np.exp(-1.0) + 1.0 + np.exp(-2.0)))
    np.testing.assert_allclose(rf[0][0], expected_row0, rtol=1e-5)
    assert np.isneginf(rf[0][1])
    assert rf[1].shape == (2, 1)

    zf = check_zero_batch_safety(
        eval_tensor_graph,
        g_lse,
        (1, 2, 3),
        {"x": np.empty((0, 3), dtype=f32)},
        expected_shapes=[(0,), (0, 1), (3,)],
        expected_dtypes=[f32, f32, f32],
    )
    assert np.all(np.isneginf(zf[2]))


@pytest.mark.parametrize("dt", [np.dtype(np.float64), np.dtype(np.float32)])
def test_linalg_ops_batched_1d_2d_and_zero_batch(dt: np.dtype) -> None:
    b = SymDim("B")
    g = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((b, 3, 3)), dt, InputPayload("A", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), HybridShape((b, 3)), dt, InputPayload("v", 1, 1)),
            TensorNode(2, TensorOp.INPUT, (), HybridShape((b, 3, 2)), dt, InputPayload("M", 2, 2)),
            TensorNode(3, TensorOp.CHOLESKY, (0,), HybridShape((b, 3, 3)), dt, CholeskyPayload()),
            TensorNode(4, TensorOp.MATMUL, (3, 2), HybridShape((b, 3, 2)), dt, MatmulPayload()),
            TensorNode(
                5,
                TensorOp.TRSM,
                (3, 1),
                HybridShape((b, 3)),
                dt,
                TrsmPayload(lower=True, trans=False),
            ),
            TensorNode(
                6,
                TensorOp.TRSM,
                (3, 2),
                HybridShape((b, 3, 2)),
                dt,
                TrsmPayload(lower=True, trans=True),
            ),
            TensorNode(7, TensorOp.LU_SOLVE, (0, 1), HybridShape((b, 3)), dt, LuSolvePayload()),
            TensorNode(8, TensorOp.LU_SOLVE, (0, 2), HybridShape((b, 3, 2)), dt, LuSolvePayload()),
        ]
    )
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((3, 3, 3)).astype(dt)
    a_spd = np.matmul(raw, np.swapaxes(raw, -1, -2)) + (2.0 * np.eye(3, dtype=dt))[None, :, :]
    v = rng.standard_normal((3, 3)).astype(dt)
    m = rng.standard_normal((3, 3, 2)).astype(dt)

    L, LM, tr1, tr2, lu1, lu2 = eval_tensor_graph(
        g, (3, 4, 5, 6, 7, 8), {"A": a_spd, "v": v, "M": m}
    )
    assert all(arr.dtype == dt for arr in (L, LM, tr1, tr2, lu1, lu2))
    rtol = 1e-5 if dt == np.float32 else 1e-11
    atol = 1e-5 if dt == np.float32 else 1e-11
    np.testing.assert_allclose(np.matmul(L, np.swapaxes(L, -1, -2)), a_spd, rtol=rtol, atol=atol)
    np.testing.assert_allclose(LM, np.matmul(L, m), rtol=rtol, atol=atol)
    for i in range(3):
        np.testing.assert_allclose(
            tr1[i], scipy.linalg.solve_triangular(L[i], v[i], lower=True), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            tr2[i],
            scipy.linalg.solve_triangular(L[i], m[i], lower=True, trans=1),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(lu1[i], np.linalg.solve(a_spd[i], v[i]), rtol=rtol, atol=atol)
        np.testing.assert_allclose(lu2[i], np.linalg.solve(a_spd[i], m[i]), rtol=rtol, atol=atol)

    check_zero_batch_safety(
        eval_tensor_graph,
        g,
        (3, 4, 5, 6, 7, 8),
        {
            "A": np.empty((0, 3, 3), dtype=dt),
            "v": np.empty((0, 3), dtype=dt),
            "M": np.empty((0, 3, 2), dtype=dt),
        },
        expected_shapes=[(0, 3, 3), (0, 3, 2), (0, 3), (0, 3, 2), (0, 3), (0, 3, 2)],
        expected_dtypes=[dt] * 6,
    )


def test_gather_scatter_and_bounds_errors() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)

    g = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("tbl", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("idx", 1, 1)),
            TensorNode(2, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("base", 2, 2)),
            TensorNode(3, TensorOp.INPUT, (), HybridShape((e,)), i32, InputPayload("col", 3, 3)),
            TensorNode(
                4, TensorOp.INPUT, (), HybridShape((n, n, 2, 2)), f64, InputPayload("H0", 4, 4)
            ),
            TensorNode(5, TensorOp.GATHER, (0, 1), HybridShape((e, 2)), f64, GatherPayload()),
            TensorNode(
                6,
                TensorOp.GATHER_WINDOW,
                (0, 2),
                HybridShape((e, 2, 2)),
                f64,
                GatherWindowPayload(2, offset=1),
            ),
            TensorNode(
                7, TensorOp.SCATTER_ADD, (0, 1, 5), HybridShape((n, 2)), f64, ScatterAddPayload()
            ),
            TensorNode(
                8,
                TensorOp.SCATTER_ADD_WINDOW,
                (0, 2, 6),
                HybridShape((n, 2)),
                f64,
                ScatterAddWindowPayload(2, offset=1),
            ),
            TensorNode(
                9,
                TensorOp.SCATTER_ADD_2D,
                (4, 1, 3, 6),
                HybridShape((n, n, 2, 2)),
                f64,
                ScatterAdd2DPayload(),
            ),
        ]
    )

    tbl = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=f64)
    idx = np.array([1, 1, 3], dtype=i32)
    base = np.array([0, 1, 1], dtype=i32)
    col = np.array([2, 2, 0], dtype=i32)
    h0 = np.zeros((4, 4, 2, 2), dtype=f64)

    g1, gw, s1, sw, s2d = eval_tensor_graph(
        g, (5, 6, 7, 8, 9), {"tbl": tbl, "idx": idx, "base": base, "col": col, "H0": h0}
    )
    assert_allclose_tree(g1, tbl[idx])
    expected_gw = np.stack([tbl[1:3], tbl[2:4], tbl[2:4]], axis=0)
    assert_allclose_tree(gw, expected_gw)

    expected_s1 = tbl.copy()
    np.add.at(expected_s1, idx, g1)
    assert_allclose_tree(s1, expected_s1)

    expected_sw = tbl.copy()
    for bi, wv in zip(base, expected_gw):
        expected_sw[bi + 1] += wv[0]
        expected_sw[bi + 2] += wv[1]
    assert_allclose_tree(sw, expected_sw)

    expected_s2d = np.zeros((4, 4, 2, 2), dtype=f64)
    np.add.at(expected_s2d, (idx, col), expected_gw)
    assert_allclose_tree(s2d, expected_s2d)

    check_zero_batch_safety(
        eval_tensor_graph,
        g,
        (5, 6, 7, 8, 9),
        {
            "tbl": tbl,
            "idx": np.empty((0,), dtype=i32),
            "base": np.empty((0,), dtype=i32),
            "col": np.empty((0,), dtype=i32),
            "H0": h0,
        },
        expected_shapes=[(0, 2), (0, 2, 2), (4, 2), (4, 2), (4, 4, 2, 2)],
    )

    for bad_idx in (np.array([-1, 0, 1], dtype=i32), np.array([0, 4, 1], dtype=i32)):
        with pytest.raises(VectroBoundsError):
            eval_tensor_graph(
                g, (5,), {"tbl": tbl, "idx": bad_idx, "base": base, "col": col, "H0": h0}
            )
    for bad_base in (np.array([-2, 0, 0], dtype=i32), np.array([0, 2, 0], dtype=i32)):
        with pytest.raises(VectroBoundsError):
            eval_tensor_graph(
                g, (6,), {"tbl": tbl, "idx": idx, "base": bad_base, "col": col, "H0": h0}
            )
    with pytest.raises(VectroBoundsError):
        eval_tensor_graph(
            g,
            (9,),
            {"tbl": tbl, "idx": idx, "base": base, "col": np.array([0, 4, 0], dtype=i32), "H0": h0},
        )
    with pytest.raises(VectroTypeError):
        g_bad = TensorGraph(
            nodes=[
                TensorNode(
                    0, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("tbl", 0, 0)
                ),
                TensorNode(
                    1, TensorOp.INPUT, (), HybridShape((e,)), f64, InputPayload("idx", 1, 1)
                ),
                TensorNode(2, TensorOp.GATHER, (0, 1), HybridShape((e, 2)), f64, GatherPayload()),
            ]
        )
        eval_tensor_graph(g_bad, (2,), {"tbl": tbl, "idx": np.array([0.0], dtype=f64)})

    with pytest.raises(VectroShapeError):
        g_bad_ax = TensorGraph(
            nodes=[
                TensorNode(
                    0, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("tbl", 0, 0)
                ),
                TensorNode(
                    1,
                    TensorOp.INNER_REDUCE_SUM,
                    (0,),
                    HybridShape((2,)),
                    f64,
                    ReducePayload((0,), False, 1),
                ),
            ]
        )
        eval_tensor_graph(g_bad_ax, (1,), {"tbl": tbl})

    with pytest.raises(VectroShapeError):
        g_bad_cat = TensorGraph(
            nodes=[
                TensorNode(
                    0, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("tbl", 0, 0)
                ),
                TensorNode(
                    1,
                    TensorOp.CONCAT_INNER,
                    (0, 0),
                    HybridShape((n, 2)),
                    f64,
                    ConcatInnerPayload(axis=0, stack=False),
                ),
            ]
        )
        eval_tensor_graph(g_bad_cat, (1,), {"tbl": np.empty((0, 2), dtype=f64)})


def test_trsm_upper_and_static_a_with_batched_vector_b_equal_n() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((3, 3)), f64, InputPayload("U", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), HybridShape((b, 3)), f64, InputPayload("v", 1, 1)),
            TensorNode(2, TensorOp.INPUT, (), HybridShape((3,)), f64, InputPayload("v0", 2, 2)),
            TensorNode(
                3,
                TensorOp.TRSM,
                (0, 1),
                HybridShape((b, 3)),
                f64,
                TrsmPayload(lower=False, trans=False),
            ),
            TensorNode(
                4,
                TensorOp.TRSM,
                (0, 2),
                HybridShape((3,)),
                f64,
                TrsmPayload(lower=False, trans=True),
            ),
            TensorNode(5, TensorOp.LU_SOLVE, (0, 1), HybridShape((b, 3)), f64, LuSolvePayload()),
            TensorNode(6, TensorOp.LU_SOLVE, (0, 2), HybridShape((3,)), f64, LuSolvePayload()),
        ]
    )
    u = np.array([[2.0, 0.5, -1.0], [0.0, 3.0, 0.4], [0.0, 0.0, 4.0]], dtype=f64)
    v = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0], [0.2, -0.4, 1.5]], dtype=f64)
    v0 = np.array([1.0, -2.0, 3.0], dtype=f64)
    o3, o4, o5, o6 = eval_tensor_graph(g, (3, 4, 5, 6), {"U": u, "v": v, "v0": v0})
    for i in range(3):
        np.testing.assert_allclose(o3[i], scipy.linalg.solve_triangular(u, v[i], lower=False))
        np.testing.assert_allclose(o5[i], np.linalg.solve(u, v[i]))
    np.testing.assert_allclose(o4, scipy.linalg.solve_triangular(u, v0, lower=False, trans=1))
    np.testing.assert_allclose(o6, np.linalg.solve(u, v0))
