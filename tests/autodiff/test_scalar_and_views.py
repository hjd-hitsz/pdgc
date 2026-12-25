from __future__ import annotations

import numpy as np
import pytest

from vectro.compiler.autodiff import jvp_graph, vjp_graph
from vectro.compiler.autodiff._graph_ops import GraphEmitter
from vectro.compiler.ir.tensor_ir import ScalarOp, TensorGraph, TensorOp
from vectro.typing.shapes import HybridShape, SymDim

from ._eval import eval_tensor_graph
from ._gradcheck import check_vjp_and_jvp


@pytest.mark.parametrize(
    ("scalar_op", "x_vals"),
    [
        (ScalarOp.NEG, np.array([-1.3, 0.2, 2.4])),
        (ScalarOp.ABS, np.array([-1.7, 0.8, 2.1])),
        (ScalarOp.SQRT, np.array([0.5, 1.8, 3.6])),
        (ScalarOp.EXP, np.array([-0.7, 0.3, 1.1])),
        (ScalarOp.EXPM1, np.array([-0.4, 0.05, 0.9])),
        (ScalarOp.LOG, np.array([0.4, 1.2, 3.5])),
        (ScalarOp.LOG1P, np.array([-0.3, 0.2, 2.5])),
        (ScalarOp.SIN, np.array([-1.1, 0.4, 2.2])),
        (ScalarOp.COS, np.array([-0.8, 0.5, 1.9])),
        (ScalarOp.TAN, np.array([-0.6, 0.2, 0.7])),
        (ScalarOp.ARCSIN, np.array([-0.5, 0.1, 0.6])),
        (ScalarOp.ARCCOS, np.array([-0.6, 0.2, 0.5])),
        (ScalarOp.ARCTAN, np.array([-1.5, 0.3, 2.1])),
        (ScalarOp.TANH, np.array([-1.2, 0.1, 1.4])),
        (ScalarOp.SINH, np.array([-0.9, 0.2, 1.1])),
        (ScalarOp.COSH, np.array([-0.8, 0.3, 1.0])),
        (ScalarOp.ASINH, np.array([-1.4, 0.2, 1.8])),
        (ScalarOp.ACOSH, np.array([1.3, 2.1, 3.4])),
        (ScalarOp.ATANH, np.array([-0.6, 0.1, 0.55])),
    ],
)
def test_unary_scalar_ops_vjp_jvp(scalar_op: ScalarOp, x_vals: np.ndarray) -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((b,)), f64)
    y_id = em.elem(scalar_op, (x_id,))
    check_vjp_and_jvp(g, (y_id,), (x_id,), {x_id: x_vals.astype(f64)}, {b: x_vals.size})


@pytest.mark.parametrize(
    ("scalar_op", "a_vals", "b_vals"),
    [
        (ScalarOp.ADD, np.array([1.2, -0.5, 2.3]), np.array([-0.7, 1.4, 0.6])),
        (ScalarOp.SUB, np.array([1.2, -0.5, 2.3]), np.array([-0.7, 1.4, 0.6])),
        (ScalarOp.MUL, np.array([1.2, -0.5, 2.3]), np.array([-0.7, 1.4, 0.6])),
        (ScalarOp.DIV, np.array([1.2, -0.5, 2.3]), np.array([0.8, -1.4, 1.6])),
        (ScalarOp.POW, np.array([0.6, 1.5, 2.3]), np.array([1.3, -0.7, 2.1])),
        (ScalarOp.FMOD, np.array([5.3, -4.2, 2.7]), np.array([1.9, 1.5, -1.2])),
        (ScalarOp.MAX, np.array([1.2, -0.5, 2.3]), np.array([0.7, 1.4, 2.3])),
        (ScalarOp.MIN, np.array([1.2, -0.5, 2.3]), np.array([0.7, 1.4, 2.3])),
        (ScalarOp.HYPOT, np.array([0.8, -1.5, 2.1]), np.array([-1.2, 0.7, 1.3])),
        (ScalarOp.ATAN2, np.array([0.8, -1.5, 2.1]), np.array([-1.2, -0.7, 1.3])),
    ],
)
def test_binary_scalar_ops_vjp_jvp(
    scalar_op: ScalarOp,
    a_vals: np.ndarray,
    b_vals: np.ndarray,
) -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    a_id = em.add_input("a", HybridShape((b,)), f64)
    b_id = em.add_input("b", HybridShape((b,)), f64)
    y_id = em.elem(scalar_op, (a_id, b_id))
    check_vjp_and_jvp(
        g,
        (y_id,),
        (a_id, b_id),
        {a_id: a_vals.astype(f64), b_id: b_vals.astype(f64)},
        {b: a_vals.size},
    )


def test_pow_const_exponent_negative_and_zero_no_warning() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((b,)), f64)
    c3 = em.const_fill(3.0, HybridShape((b,)), f64)
    c0 = em.const_fill(0.0, HybridShape((b,)), f64)
    y1 = em.elem(ScalarOp.POW, (x_id, c3))
    y2 = em.elem(ScalarOp.POW, (x_id, c0))
    y = em.elem(ScalarOp.ADD, (y1, y2))
    x_val = np.array([-2.0, 0.0, 1.5], dtype=f64)
    check_vjp_and_jvp(g, (y,), (x_id,), {x_id: x_val}, {b: 3})


def test_hypot_atan2_at_origin_zero_warning() -> None:
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    a_id = em.add_input("a", HybridShape((2,)), f64)
    b_id = em.add_input("b", HybridShape((2,)), f64)
    h_id = em.elem(ScalarOp.HYPOT, (a_id, b_id))
    t_id = em.elem(ScalarOp.ATAN2, (a_id, b_id))
    y_id = em.elem(ScalarOp.ADD, (h_id, t_id))

    a_val = np.array([0.0, 3.0], dtype=f64)
    b_val = np.array([0.0, 4.0], dtype=f64)
    vjp_res = vjp_graph(g, (y_id,), (a_id, b_id))
    cot = np.array([1.0, 1.0], dtype=f64)
    grads = eval_tensor_graph(
        vjp_res.graph,
        {a_id: a_val, b_id: b_val, vjp_res.cotangent_input_ids[0]: cot},
        {},
        vjp_res.grad_output_ids,
    )
    assert np.all(np.isfinite(grads[0])) and np.all(np.isfinite(grads[1]))
    assert grads[0][0] == 0.0 and grads[1][0] == 0.0

    jvp_res = jvp_graph(g, (y_id,), (a_id, b_id))
    tans = eval_tensor_graph(
        jvp_res.graph,
        {
            a_id: a_val,
            b_id: b_val,
            jvp_res.tangent_input_ids[0]: np.ones(2, dtype=f64),
            jvp_res.tangent_input_ids[1]: np.ones(2, dtype=f64),
        },
        {},
        jvp_res.tangent_output_ids,
    )
    assert np.all(np.isfinite(tans[0])) and tans[0][0] == 0.0


def test_select_cast_and_nondiff_ops() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    f32 = np.dtype(np.float32)
    bool_dt = np.dtype(np.bool_)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((b,)), f64)
    y_id = em.add_input("y", HybridShape((b,)), f64)
    cond_id = em.elem(ScalarOp.GT, (x_id, y_id), dtype=bool_dt)
    sin_x = em.elem(ScalarOp.SIN, (x_id,))
    exp_y = em.elem(ScalarOp.EXP, (y_id,))
    sel = em.elem(ScalarOp.SELECT, (cond_id, sin_x, exp_y))
    fl = em.elem(ScalarOp.FLOOR, (x_id,))
    out_f64 = em.elem(ScalarOp.ADD, (sel, fl))
    check_vjp_and_jvp(
        g,
        (out_f64,),
        (x_id, y_id),
        {x_id: np.array([1.2, -0.5, 2.3], dtype=f64), y_id: np.array([0.4, 0.3, -1.0], dtype=f64)},
        {b: 3},
    )

    g2 = TensorGraph()
    em2 = GraphEmitter(g2)
    x32 = em2.add_input("x32", HybridShape((3,)), f32)
    x64 = em2.elem(ScalarOp.CAST, (x32,), dtype=f64)
    y64 = em2.elem(ScalarOp.MUL, (x64, x64))
    vjp_res = vjp_graph(g2, (y64,), (x32,))
    jvp_res = jvp_graph(g2, (y64,), (x32,))
    assert vjp_res.graph.nodes[vjp_res.grad_output_ids[0]].dtype == f32
    assert jvp_res.graph.nodes[jvp_res.tangent_output_ids[0]].dtype == f64
    xv = np.array([1.5, -2.0, 0.5], dtype=f32)
    cv = np.array([1.0, 2.0, -3.0], dtype=f64)
    (grad32,) = eval_tensor_graph(
        vjp_res.graph,
        {x32: xv, vjp_res.cotangent_input_ids[0]: cv},
        {},
        vjp_res.grad_output_ids,
    )
    assert grad32.dtype == f32
    assert np.allclose(grad32, (2.0 * xv.astype(f64) * cv).astype(f32), atol=1e-6)


def test_broadcast_views_and_batch_permute() -> None:
    b, t = SymDim("B"), SymDim("T")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    s_id = em.add_input("s", HybridShape(()), f64)
    v_id = em.add_input("v", HybridShape((1, 3)), f64)
    w_id = em.add_input("w", HybridShape((b, 1, 3)), f64)
    x_id = em.add_input("x", HybridShape((b, t, 3)), f64)

    target = HybridShape((b, t, 3))
    a1 = em.elem(ScalarOp.ADD, (em.broadcast(s_id, target), em.broadcast(v_id, target)))
    a2 = em.elem(ScalarOp.MUL, (em.broadcast(w_id, target), x_id))
    comb = em.elem(ScalarOp.ADD, (a1, a2))

    sl_rep = em.slice_inner(comb, (0, 0, 2, 1), (2, 2))
    sl_bij = em.slice_inner(sl_rep, (2, 0, 3, 1), (4,))
    cat = em.concat_inner((sl_bij, comb), axis=2, stack=False, out_shape=HybridShape((b, t, 7)))
    stk = em.concat_inner((comb, a1), axis=2, stack=True, out_shape=HybridShape((b, t, 2, 3)))
    stk_flat = em.reshape_inner(stk, HybridShape((b, t, 6)))
    cat2 = em.concat_inner((cat, stk_flat), axis=2, stack=False, out_shape=HybridShape((b, t, 13)))
    perm = em.batch_permute(cat2, (1, 0))

    rng = np.random.default_rng(7)
    inputs = {
        s_id: np.asarray(1.25, dtype=f64),
        v_id: rng.standard_normal((1, 3)),
        w_id: rng.standard_normal((2, 1, 3)),
        x_id: rng.standard_normal((2, 3, 3)),
    }
    check_vjp_and_jvp(g, (perm,), (s_id, v_id, w_id, x_id), inputs, {b: 2, t: 3})


def test_reductions_and_logsumexp() -> None:
    b, t = SymDim("B"), SymDim("T")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((b, t, 4)), f64)

    r_sum_in = em.reduce(TensorOp.INNER_REDUCE_SUM, x_id, (2,), keepdims=False)
    r_sum_b1 = em.reduce(TensorOp.BATCH_REDUCE_SUM, x_id, (1,), keepdims=False)
    r_sum_b0k = em.reduce(TensorOp.BATCH_REDUCE_SUM, x_id, (0,), keepdims=True)
    r_max_in = em.reduce(TensorOp.INNER_REDUCE_MAX, x_id, (2,), keepdims=False)
    r_min_b1 = em.reduce(TensorOp.BATCH_REDUCE_MIN, x_id, (1,), keepdims=False)
    r_max_b01 = em.reduce(TensorOp.BATCH_REDUCE_MAX, x_id, (0, 1), keepdims=False)
    r_lse = em.reduce(TensorOp.INNER_LOGSUMEXP, x_id, (2,), keepdims=False)

    rng = np.random.default_rng(11)
    x_val = rng.standard_normal((2, 3, 4)) + np.asarray(50.0, dtype=f64)
    check_vjp_and_jvp(
        g,
        (r_sum_in, r_sum_b1, r_sum_b0k, r_max_in, r_min_b1, r_max_b01, r_lse),
        (x_id,),
        {x_id: x_val},
        {b: 2, t: 3},
    )


def test_reduce_max_min_tie_subgradient() -> None:
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((4,)), f64)
    y_max = em.reduce(TensorOp.INNER_REDUCE_MAX, x_id, (0,), keepdims=False)
    y_min = em.reduce(TensorOp.INNER_REDUCE_MIN, x_id, (0,), keepdims=False)

    x_tie = np.array([3.0, 1.0, 3.0, 1.0], dtype=f64)
    vjp_res = vjp_graph(g, (y_max, y_min), (x_id,))
    (grad,) = eval_tensor_graph(
        vjp_res.graph,
        {
            x_id: x_tie,
            vjp_res.cotangent_input_ids[0]: np.asarray(1.0, dtype=f64),
            vjp_res.cotangent_input_ids[1]: np.asarray(0.0, dtype=f64),
        },
        {},
        vjp_res.grad_output_ids,
    )
    assert np.allclose(grad, np.array([0.5, 0.0, 0.5, 0.0], dtype=f64))
    (grad_min,) = eval_tensor_graph(
        vjp_res.graph,
        {
            x_id: x_tie,
            vjp_res.cotangent_input_ids[0]: np.asarray(0.0, dtype=f64),
            vjp_res.cotangent_input_ids[1]: np.asarray(1.0, dtype=f64),
        },
        {},
        vjp_res.grad_output_ids,
    )
    assert np.allclose(grad_min, np.array([0.0, 0.5, 0.0, 0.5], dtype=f64))


def test_batch_reduce_with_trailing_one_dim() -> None:
    t, b = SymDim("T"), SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((t, 1, b, 3)), f64)
    y_id = em.reduce(TensorOp.BATCH_REDUCE_SUM, x_id, (2,), keepdims=False)
    rng = np.random.default_rng(19)
    check_vjp_and_jvp(
        g,
        (y_id,),
        (x_id,),
        {x_id: rng.standard_normal((2, 1, 3, 3))},
        {t: 2, b: 3},
    )
