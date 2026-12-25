from __future__ import annotations

import numpy as np
import pytest

from vectro.compiler.ir import (
    CondOutPayload,
    ConstPayload,
    CustomOp,
    ElementwisePayload,
    EnvArgPayload,
    InputPayload,
    OpaqueCallPayload,
    ScalarOp,
    TensorCondRegion,
    TensorGraph,
    TensorNode,
    TensorOp,
)
from vectro.compiler.runtime.interpreter import eval_tensor_graph
from vectro.exceptions import VectroShapeError, VectroTypeError
from vectro.testing import assert_allclose_tree, check_zero_batch_safety
from vectro.typing import HybridShape, SymDim


def _make_counting_cond_graph(
    pred_shape: HybridShape,
    x_shape: HybridShape,
    y_shape: HybridShape,
    out_shape: HybridShape,
    counts: dict[str, int],
) -> TensorGraph:
    f64 = np.dtype(np.float64)
    bl = np.dtype(np.bool_)

    def true_fwd(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        counts["true"] += 1
        return x + y

    def false_fwd(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        counts["false"] += 1
        return x - 2.0 * y

    t_op = CustomOp("t_branch", (x_shape, y_shape), (f64, f64), (out_shape,), (f64,), true_fwd)
    f_op = CustomOp("f_branch", (x_shape, y_shape), (f64, f64), (out_shape,), (f64,), false_fwd)

    true_graph = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.ENV_ARG, (), x_shape, f64, EnvArgPayload(0)),
            TensorNode(1, TensorOp.ENV_ARG, (), y_shape, f64, EnvArgPayload(1)),
            TensorNode(
                2, TensorOp.OPAQUE_CALL, (0, 1), out_shape, f64, OpaqueCallPayload(t_op, 10, 0)
            ),
        ]
    )
    false_graph = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.ENV_ARG, (), x_shape, f64, EnvArgPayload(0)),
            TensorNode(1, TensorOp.ENV_ARG, (), y_shape, f64, EnvArgPayload(1)),
            TensorNode(
                2, TensorOp.OPAQUE_CALL, (0, 1), out_shape, f64, OpaqueCallPayload(f_op, 20, 0)
            ),
        ]
    )
    region = TensorCondRegion(
        id=0,
        pred_id=0,
        env_ids=(1, 2),
        true_graph=true_graph,
        false_graph=false_graph,
        true_outs=(2,),
        false_outs=(2,),
    )
    return TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), pred_shape, bl, InputPayload("pred", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), x_shape, f64, InputPayload("x", 1, 1)),
            TensorNode(2, TensorOp.INPUT, (), y_shape, f64, InputPayload("y", 2, 2)),
            TensorNode(3, TensorOp.COND_OUT, (), out_shape, f64, CondOutPayload(0, 0)),
        ],
        regions=[region],
    )


def test_cond_zero_size_pred_strict_short_circuit() -> None:
    b = SymDim("B")
    counts = {"true": 0, "false": 0}
    g = _make_counting_cond_graph(
        HybridShape((b,)),
        HybridShape((b, 3)),
        HybridShape((b, 3)),
        HybridShape((b, 3)),
        counts,
    )
    (out,) = check_zero_batch_safety(
        eval_tensor_graph,
        g,
        (3,),
        {
            "pred": np.empty((0,), dtype=np.bool_),
            "x": np.empty((0, 3), dtype=np.float64),
            "y": np.empty((0, 3), dtype=np.float64),
        },
        expected_shapes=[(0, 3)],
        expected_dtypes=[np.float64],
    )
    assert out.shape == (0, 3)
    assert counts == {"true": 0, "false": 0}


def test_cond_scalar_pred_with_batched_outputs_short_circuits() -> None:
    p, t = SymDim("P"), SymDim("T")
    counts = {"true": 0, "false": 0}
    g = _make_counting_cond_graph(
        HybridShape(()),
        HybridShape((p, t, 2)),
        HybridShape((p, t, 2)),
        HybridShape((p, t, 2)),
        counts,
    )
    x = np.arange(12, dtype=np.float64).reshape(2, 3, 2)
    y = np.ones((2, 3, 2), dtype=np.float64) * 0.5

    (out_t,) = eval_tensor_graph(g, (3,), {"pred": np.bool_(True), "x": x, "y": y})
    assert_allclose_tree(out_t, x + y)
    assert counts == {"true": 1, "false": 0}

    (out_f,) = eval_tensor_graph(g, (3,), {"pred": np.bool_(False), "x": x, "y": y})
    assert_allclose_tree(out_f, x - 2.0 * y)
    assert counts == {"true": 1, "false": 1}


def test_cond_multidim_batch_and_broadcast_operands() -> None:
    p, t, b = SymDim("P"), SymDim("T"), SymDim("B")
    f64 = np.dtype(np.float64)
    bl = np.dtype(np.bool_)

    def make_arith_cond(
        pred_shape: HybridShape,
        x_shape: HybridShape,
        y_shape: HybridShape,
        out_shape: HybridShape,
    ) -> TensorGraph:
        true_graph = TensorGraph(
            nodes=[
                TensorNode(0, TensorOp.ENV_ARG, (), x_shape, f64, EnvArgPayload(0)),
                TensorNode(1, TensorOp.ENV_ARG, (), y_shape, f64, EnvArgPayload(1)),
                TensorNode(
                    2,
                    TensorOp.ELEMENTWISE,
                    (0, 1),
                    out_shape,
                    f64,
                    ElementwisePayload(ScalarOp.ADD),
                ),
            ]
        )
        false_graph = TensorGraph(
            nodes=[
                TensorNode(0, TensorOp.ENV_ARG, (), x_shape, f64, EnvArgPayload(0)),
                TensorNode(1, TensorOp.ENV_ARG, (), y_shape, f64, EnvArgPayload(1)),
                TensorNode(
                    2,
                    TensorOp.ELEMENTWISE,
                    (0, 1),
                    out_shape,
                    f64,
                    ElementwisePayload(ScalarOp.SUB),
                ),
            ]
        )
        region = TensorCondRegion(0, 0, (1, 2), true_graph, false_graph, (2,), (2,))
        return TensorGraph(
            nodes=[
                TensorNode(0, TensorOp.INPUT, (), pred_shape, bl, InputPayload("pred", 0, 0)),
                TensorNode(1, TensorOp.INPUT, (), x_shape, f64, InputPayload("x", 1, 1)),
                TensorNode(2, TensorOp.INPUT, (), y_shape, f64, InputPayload("y", 2, 2)),
                TensorNode(3, TensorOp.COND_OUT, (), out_shape, f64, CondOutPayload(0, 0)),
            ],
            regions=[region],
        )

    g_pt = make_arith_cond(
        HybridShape((p, t)),
        HybridShape((p, 1, 3)),
        HybridShape((1, t, 3)),
        HybridShape((p, t, 3)),
    )
    pred_pt = np.array([[True, False, True], [False, True, False]], dtype=bl)
    x_pt = np.arange(6, dtype=f64).reshape(2, 1, 3)
    y_pt = np.arange(9, dtype=f64).reshape(1, 3, 3) * 0.5
    (out_pt,) = eval_tensor_graph(g_pt, (3,), {"pred": pred_pt, "x": x_pt, "y": y_pt})
    assert_allclose_tree(out_pt, np.where(pred_pt[..., None], x_pt + y_pt, x_pt - y_pt))

    g_1b = make_arith_cond(
        HybridShape((1, b)),
        HybridShape((1, b, 2)),
        HybridShape((b, 2)),
        HybridShape((1, b, 2)),
    )
    pred_1b = np.array([[True, False, True, False]], dtype=bl)
    x_1b = np.arange(8, dtype=f64).reshape(1, 4, 2)
    y_1b = np.arange(8, dtype=f64).reshape(4, 2) + 1.0
    (out_1b,) = eval_tensor_graph(g_1b, (3,), {"pred": pred_1b, "x": x_1b, "y": y_1b})
    assert_allclose_tree(out_1b, np.where(pred_1b[..., None], x_1b + y_1b, x_1b - y_1b))

    g_bb = make_arith_cond(
        HybridShape((b, b)),
        HybridShape((b, 1, 2)),
        HybridShape((1, b, 2)),
        HybridShape((b, b, 2)),
    )
    pred_bb = np.array([[True, False, True], [False, True, True], [True, False, False]], dtype=bl)
    x_bb = np.arange(6, dtype=f64).reshape(3, 1, 2)
    y_bb = np.arange(6, dtype=f64).reshape(1, 3, 2) * 2.0
    (out_bb,) = eval_tensor_graph(g_bb, (3,), {"pred": pred_bb, "x": x_bb, "y": y_bb})
    assert_allclose_tree(out_bb, np.where(pred_bb[..., None], x_bb + y_bb, x_bb - y_bb))

    g_const = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((p, t)), bl, InputPayload("pred", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), HybridShape((p, t)), f64, InputPayload("x", 1, 1)),
            TensorNode(2, TensorOp.COND_OUT, (), HybridShape((p, t)), f64, CondOutPayload(0, 0)),
        ],
        regions=[
            TensorCondRegion(
                id=0,
                pred_id=0,
                env_ids=(1,),
                true_graph=TensorGraph(
                    nodes=[
                        TensorNode(
                            0, TensorOp.ENV_ARG, (), HybridShape((p, t)), f64, EnvArgPayload(0)
                        )
                    ]
                ),
                false_graph=TensorGraph(
                    nodes=[
                        TensorNode(
                            0, TensorOp.CONST, (), HybridShape(()), f64, ConstPayload(fill=-9.0)
                        )
                    ]
                ),
                true_outs=(0,),
                false_outs=(0,),
            )
        ],
    )
    x_mat = np.arange(6, dtype=f64).reshape(2, 3)
    (out_c,) = eval_tensor_graph(g_const, (2,), {"pred": pred_pt, "x": x_mat})
    assert_allclose_tree(out_c, np.where(pred_pt, x_mat, -9.0))


def test_multi_output_opaque_call_caches_once_and_validates() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    f32 = np.dtype(np.float32)
    calls = {"n": 0}

    def multi_fwd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        calls["n"] += 1
        vec = x * 2.0
        mat = x[:, :, None] * x[:, None, :]
        return vec, mat

    op = CustomOp(
        name="outer_and_scale",
        in_shapes=(HybridShape((b, 3)),),
        in_dtypes=(f64,),
        out_shapes=(HybridShape((b, 3)), HybridShape((b, 3, 3))),
        out_dtypes=(f64, f64),
        py_fwd=multi_fwd,
    )
    g = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((b, 3)), f64, InputPayload("x", 0, 0)),
            TensorNode(
                1, TensorOp.OPAQUE_CALL, (0,), HybridShape((b, 3)), f64, OpaqueCallPayload(op, 7, 0)
            ),
            TensorNode(
                2,
                TensorOp.OPAQUE_CALL,
                (0,),
                HybridShape((b, 3, 3)),
                f64,
                OpaqueCallPayload(op, 7, 1),
            ),
        ]
    )
    x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]], dtype=f64)
    out0, out1 = eval_tensor_graph(g, (1, 2), {"x": x})
    assert calls["n"] == 1
    assert_allclose_tree(out0, x * 2.0)
    assert_allclose_tree(out1, x[:, :, None] * x[:, None, :])

    check_zero_batch_safety(
        eval_tensor_graph,
        g,
        (1, 2),
        {"x": np.empty((0, 3), dtype=f64)},
        expected_shapes=[(0, 3), (0, 3, 3)],
        expected_dtypes=[f64, f64],
    )
    assert calls["n"] == 2

    bad_dtype_op = CustomOp(
        "bad_dt",
        (HybridShape((b, 3)),),
        (f64,),
        (HybridShape((b, 3)),),
        (f64,),
        lambda z: z.astype(f32),
    )
    g_bad_dt = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((b, 3)), f64, InputPayload("x", 0, 0)),
            TensorNode(
                1,
                TensorOp.OPAQUE_CALL,
                (0,),
                HybridShape((b, 3)),
                f64,
                OpaqueCallPayload(bad_dtype_op, 1, 0),
            ),
        ]
    )
    with pytest.raises(VectroTypeError):
        eval_tensor_graph(g_bad_dt, (1,), {"x": x})

    bad_shape_op = CustomOp(
        "bad_sh",
        (HybridShape((b, 3)),),
        (f64,),
        (HybridShape((b, 3)),),
        (f64,),
        lambda z: z[:, :2],
    )
    g_bad_sh = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((b, 3)), f64, InputPayload("x", 0, 0)),
            TensorNode(
                1,
                TensorOp.OPAQUE_CALL,
                (0,),
                HybridShape((b, 3)),
                f64,
                OpaqueCallPayload(bad_shape_op, 1, 0),
            ),
        ]
    )
    with pytest.raises(VectroShapeError):
        eval_tensor_graph(g_bad_sh, (1,), {"x": x})


def test_input_validation_and_dict_index_vs_argpos_isolation() -> None:
    f64 = np.dtype(np.float64)
    f32 = np.dtype(np.float32)

    g = TensorGraph(
        nodes=[
            TensorNode(
                0,
                TensorOp.INPUT,
                (),
                HybridShape((2,)),
                f64,
                InputPayload("leaf_a", index=0, argpos=0),
            ),
            TensorNode(
                1,
                TensorOp.INPUT,
                (),
                HybridShape((2,)),
                f64,
                InputPayload("leaf_b", index=1, argpos=0),
            ),
            TensorNode(
                2,
                TensorOp.INPUT,
                (),
                HybridShape(()),
                f32,
                InputPayload("scale", index=2, argpos=1),
            ),
            TensorNode(
                3,
                TensorOp.ELEMENTWISE,
                (2,),
                HybridShape(()),
                f64,
                ElementwisePayload(ScalarOp.CAST),
            ),
            TensorNode(
                4,
                TensorOp.ELEMENTWISE,
                (0, 1),
                HybridShape((2,)),
                f64,
                ElementwisePayload(ScalarOp.SUB),
            ),
            TensorNode(
                5,
                TensorOp.ELEMENTWISE,
                (4, 3),
                HybridShape((2,)),
                f64,
                ElementwisePayload(ScalarOp.MUL),
            ),
        ]
    )
    a = np.array([10.0, 20.0], dtype=f64)
    b_arr = np.array([3.0, 4.0], dtype=f64)
    s = np.float32(2.5)

    (out_dict,) = eval_tensor_graph(g, (5,), {"leaf_b": b_arr, "scale": s, "leaf_a": a})
    (out_seq,) = eval_tensor_graph(g, (5,), [a, b_arr, s])
    assert_allclose_tree(out_dict, (a - b_arr) * 2.5)
    assert_allclose_tree(out_seq, out_dict)

    with pytest.raises(VectroTypeError):
        eval_tensor_graph(g, (5,), {"leaf_a": a, "leaf_b": b_arr, "scale": 2.5})
    with pytest.raises(VectroShapeError):
        eval_tensor_graph(
            g, (5,), {"leaf_a": a, "leaf_b": b_arr, "scale": np.array([2.5], dtype=f32)}
        )
    with pytest.raises(VectroShapeError):
        eval_tensor_graph(
            g, (5,), {"leaf_a": np.array(1.0, dtype=f64), "leaf_b": b_arr, "scale": s}
        )
    with pytest.raises(VectroTypeError):
        eval_tensor_graph(g, (5,), a)


def test_cond_all_true_false_static_and_unrelated_symdim() -> None:
    b, n = SymDim("B"), SymDim("N")
    f64 = np.dtype(np.float64)
    bl = np.dtype(np.bool_)

    counts = {"true": 0, "false": 0}
    g_1d = _make_counting_cond_graph(
        HybridShape((b,)),
        HybridShape((b, 2)),
        HybridShape((b, 2)),
        HybridShape((b, 2)),
        counts,
    )
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=f64)
    y = np.array([[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]], dtype=f64)
    (out_all_t,) = eval_tensor_graph(
        g_1d, (3,), {"pred": np.array([True, True, True], dtype=bl), "x": x, "y": y}
    )
    assert_allclose_tree(out_all_t, x + y)
    assert counts == {"true": 1, "false": 0}

    (out_all_f,) = eval_tensor_graph(
        g_1d, (3,), {"pred": np.array([False, False, False], dtype=bl), "x": x, "y": y}
    )
    assert_allclose_tree(out_all_f, x - 2.0 * y)
    assert counts == {"true": 1, "false": 1}

    pred_mix = np.array([True, False, True], dtype=bl)
    (out_mix,) = eval_tensor_graph(g_1d, (3,), {"pred": pred_mix, "x": x, "y": y})
    assert_allclose_tree(out_mix, np.where(pred_mix[:, None], x + y, x - 2.0 * y))
    assert counts == {"true": 2, "false": 2}

    g_static = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((3,)), bl, InputPayload("pred", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), HybridShape((3, 2)), f64, InputPayload("x", 1, 1)),
            TensorNode(2, TensorOp.COND_OUT, (), HybridShape((3, 2)), f64, CondOutPayload(0, 0)),
        ],
        regions=[
            TensorCondRegion(
                id=0,
                pred_id=0,
                env_ids=(1,),
                true_graph=TensorGraph(
                    nodes=[
                        TensorNode(
                            0, TensorOp.ENV_ARG, (), HybridShape((3, 2)), f64, EnvArgPayload(0)
                        ),
                        TensorNode(
                            1,
                            TensorOp.ELEMENTWISE,
                            (0,),
                            HybridShape((3, 2)),
                            f64,
                            ElementwisePayload(ScalarOp.NEG),
                        ),
                    ]
                ),
                false_graph=TensorGraph(
                    nodes=[
                        TensorNode(
                            0, TensorOp.ENV_ARG, (), HybridShape((3, 2)), f64, EnvArgPayload(0)
                        ),
                    ]
                ),
                true_outs=(1,),
                false_outs=(0,),
            )
        ],
    )
    (out_st,) = eval_tensor_graph(g_static, (2,), {"pred": pred_mix, "x": x})
    assert_allclose_tree(out_st, np.where(pred_mix[:, None], -x, x))

    def sum_tbl_and_scale(tbl: np.ndarray, row: np.ndarray) -> np.ndarray:
        return row + np.sum(tbl)

    t_op = CustomOp(
        "tbl_add",
        (HybridShape((n, 2)), HybridShape((1, b, 2))),
        (f64, f64),
        (HybridShape((1, b, 2)),),
        (f64,),
        sum_tbl_and_scale,
    )
    g_unrel = TensorGraph(
        nodes=[
            TensorNode(0, TensorOp.INPUT, (), HybridShape((1, b)), bl, InputPayload("pred", 0, 0)),
            TensorNode(1, TensorOp.INPUT, (), HybridShape((n, 2)), f64, InputPayload("tbl", 1, 1)),
            TensorNode(2, TensorOp.INPUT, (), HybridShape((1, b, 2)), f64, InputPayload("x", 2, 2)),
            TensorNode(3, TensorOp.COND_OUT, (), HybridShape((1, b, 2)), f64, CondOutPayload(0, 0)),
        ],
        regions=[
            TensorCondRegion(
                id=0,
                pred_id=0,
                env_ids=(1, 2),
                true_graph=TensorGraph(
                    nodes=[
                        TensorNode(
                            0, TensorOp.ENV_ARG, (), HybridShape((n, 2)), f64, EnvArgPayload(0)
                        ),
                        TensorNode(
                            1, TensorOp.ENV_ARG, (), HybridShape((1, b, 2)), f64, EnvArgPayload(1)
                        ),
                        TensorNode(
                            2,
                            TensorOp.OPAQUE_CALL,
                            (0, 1),
                            HybridShape((1, b, 2)),
                            f64,
                            OpaqueCallPayload(t_op, 99, 0),
                        ),
                    ]
                ),
                false_graph=TensorGraph(
                    nodes=[
                        TensorNode(
                            0, TensorOp.ENV_ARG, (), HybridShape((1, b, 2)), f64, EnvArgPayload(1)
                        ),
                    ]
                ),
                true_outs=(2,),
                false_outs=(0,),
            )
        ],
    )
    tbl = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=f64)
    x_1b = x.reshape(1, 3, 2)
    p_1b = pred_mix.reshape(1, 3)
    (out_unrel,) = eval_tensor_graph(g_unrel, (3,), {"pred": p_1b, "tbl": tbl, "x": x_1b})
    assert_allclose_tree(out_unrel, np.where(p_1b[..., None], x_1b + np.sum(tbl), x_1b))
