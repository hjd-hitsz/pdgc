from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from vectro.compiler.autodiff import hvp_graph, jvp_graph, vjp_graph
from vectro.compiler.autodiff._graph_ops import GraphEmitter
from vectro.compiler.ir.tensor_ir import (
    CustomOp,
    OpaqueCallPayload,
    ScalarOp,
    TensorGraph,
    TensorOp,
)
from vectro.exceptions import VectroUnsupportedOpError
from vectro.typing.shapes import HybridShape, SymDim

from ._eval import eval_tensor_graph
from ._gradcheck import check_vjp_and_jvp


def test_cond_singular_division_zero_nan_zero_warning_scalar_and_batched() -> None:
    f64 = np.dtype(np.float64)
    bool_dt = np.dtype(np.bool_)

    g_scalar = TensorGraph()
    em = GraphEmitter(g_scalar)
    x_id = em.add_input("x", HybridShape(()), f64)
    zero_id = em.const_fill(0.0, HybridShape(()), f64)
    pred_id = em.elem(ScalarOp.GT, (x_id, zero_id), dtype=bool_dt)

    t_graph = TensorGraph()
    t_em = GraphEmitter(t_graph)
    tx = t_em.add_env_arg(0, HybridShape(()), f64)
    t_out = t_em.elem(ScalarOp.DIV, (t_em.const_fill(1.0, HybridShape(()), f64), tx))

    f_graph = TensorGraph()
    f_em = GraphEmitter(f_graph)
    fx = f_em.add_env_arg(0, HybridShape(()), f64)
    f_out = f_em.elem(ScalarOp.MUL, (fx, fx))

    rid = em.add_region(pred_id, (x_id,), t_graph, f_graph, (t_out,), (f_out,))
    y_id = em.add_cond_out(rid, 0, HybridShape(()), f64)

    hres = hvp_graph(g_scalar, y_id, (x_id,))
    val0, grad0, hvp0 = eval_tensor_graph(
        hres.graph,
        {x_id: np.asarray(0.0, dtype=f64), hres.tangent_input_ids[0]: np.asarray(1.0, dtype=f64)},
        {},
        (hres.value_id, hres.grad_ids[0], hres.hvp_ids[0]),
    )
    assert val0 == 0.0 and grad0 == 0.0 and hvp0 == 2.0

    val2, grad2, hvp2 = eval_tensor_graph(
        hres.graph,
        {x_id: np.asarray(2.0, dtype=f64), hres.tangent_input_ids[0]: np.asarray(1.0, dtype=f64)},
        {},
        (hres.value_id, hres.grad_ids[0], hres.hvp_ids[0]),
    )
    assert np.isclose(val2, 0.5)
    assert np.isclose(grad2, -0.25)
    assert np.isclose(hvp2, 0.25)

    b = SymDim("B")
    g_batch = TensorGraph()
    em_b = GraphEmitter(g_batch)
    xb = em_b.add_input("x", HybridShape((b,)), f64)
    zero_b = em_b.const_fill(0.0, HybridShape((b,)), f64)
    pred_b = em_b.elem(ScalarOp.GT, (xb, zero_b), dtype=bool_dt)

    tb_g = TensorGraph()
    tb_em = GraphEmitter(tb_g)
    tbx = tb_em.add_env_arg(0, HybridShape((b,)), f64)
    tb_out = tb_em.elem(
        ScalarOp.ADD,
        (
            tb_em.elem(ScalarOp.DIV, (tb_em.const_fill(1.0, HybridShape((b,)), f64), tbx)),
            tb_em.elem(ScalarOp.LOG, (tbx,)),
        ),
    )

    fb_g = TensorGraph()
    fb_em = GraphEmitter(fb_g)
    fbx = fb_em.add_env_arg(0, HybridShape((b,)), f64)
    fb_out = fb_em.elem(ScalarOp.MUL, (fbx, fbx))

    rid_b = em_b.add_region(pred_b, (xb,), tb_g, fb_g, (tb_out,), (fb_out,))
    yb = em_b.add_cond_out(rid_b, 0, HybridShape((b,)), f64)
    loss_b = em_b.reduce(TensorOp.BATCH_REDUCE_SUM, yb, (0,), keepdims=False)

    hres_b = hvp_graph(g_batch, loss_b, (xb,))
    x_mix = np.array([-2.0, 0.0, 2.0, 4.0], dtype=f64)
    v_mix = np.ones(4, dtype=f64)
    _, grad_mix, hvp_mix = eval_tensor_graph(
        hres_b.graph,
        {xb: x_mix, hres_b.tangent_input_ids[0]: v_mix},
        {b: 4},
        (hres_b.value_id, hres_b.grad_ids[0], hres_b.hvp_ids[0]),
    )
    assert np.all(np.isfinite(grad_mix)) and np.all(np.isfinite(hvp_mix))
    expected_grad = np.array([-4.0, 0.0, -0.25 + 0.5, -1.0 / 16.0 + 0.25], dtype=f64)
    expected_hvp = np.array([2.0, 2.0, 0.25 - 0.25, 2.0 / 64.0 - 1.0 / 16.0], dtype=f64)
    assert np.allclose(grad_mix, expected_grad, atol=1e-12)
    assert np.allclose(hvp_mix, expected_hvp, atol=1e-12)


def test_cond_multi_output_and_nested() -> None:
    f64 = np.dtype(np.float64)
    bool_dt = np.dtype(np.bool_)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((3,)), f64)
    y_id = em.add_input("y", HybridShape((3,)), f64)
    flag1 = em.add_input("flag1", HybridShape(()), bool_dt)
    flag2 = em.add_input("flag2", HybridShape(()), bool_dt)

    tg = TensorGraph()
    tem = GraphEmitter(tg)
    tx = tem.add_env_arg(0, HybridShape((3,)), f64)
    ty = tem.add_env_arg(1, HybridShape((3,)), f64)
    tf2 = tem.add_env_arg(2, HybridShape(()), bool_dt)

    in_tg = TensorGraph()
    in_tem = GraphEmitter(in_tg)
    itx = in_tem.add_env_arg(0, HybridShape((3,)), f64)
    ity = in_tem.add_env_arg(1, HybridShape((3,)), f64)
    in_t_out = in_tem.elem(ScalarOp.MUL, (itx, ity))

    in_fg = TensorGraph()
    in_fem = GraphEmitter(in_fg)
    ifx = in_fem.add_env_arg(0, HybridShape((3,)), f64)
    in_f_out = in_fem.elem(ScalarOp.COS, (ifx,))

    in_rid = tem.add_region(tf2, (tx, ty), in_tg, in_fg, (in_t_out,), (in_f_out,))
    t0 = tem.add_cond_out(in_rid, 0, HybridShape((3,)), f64)
    t1 = tem.elem(ScalarOp.SIN, (tx,))

    fg = TensorGraph()
    fem = GraphEmitter(fg)
    fx = fem.add_env_arg(0, HybridShape((3,)), f64)
    f0 = fx
    f1 = fem.elem(ScalarOp.EXP, (fx,))

    rid = em.add_region(flag1, (x_id, y_id, flag2), tg, fg, (t0, t1), (f0, f1))
    o0 = em.add_cond_out(rid, 0, HybridShape((3,)), f64)
    o1 = em.add_cond_out(rid, 1, HybridShape((3,)), f64)
    xv = np.array([0.5, -1.2, 0.8], dtype=f64)
    yv = np.array([1.3, 0.7, -0.4], dtype=f64)
    for v1 in (True, False):
        for v2 in (True, False):
            check_vjp_and_jvp(
                g,
                (o0, o1),
                (x_id, y_id),
                {
                    x_id: xv,
                    y_id: yv,
                    flag1: np.asarray(v1, dtype=bool_dt),
                    flag2: np.asarray(v2, dtype=bool_dt),
                },
                {},
            )


def test_opaque_call_custom_op_and_callback_rules() -> None:
    f64 = np.dtype(np.float64)
    shape = HybridShape((3,))

    vjp_op = CustomOp(
        name="scale_add_vjp",
        in_shapes=(shape,) * 6,
        in_dtypes=(f64,) * 6,
        out_shapes=(shape, shape),
        out_dtypes=(f64, f64),
        py_fwd=lambda x, y, o0, o1, c0, c1: (2.0 * x * c0 + y * c1, 3.0 * c0 + x * c1),
    )
    jvp_op = CustomOp(
        name="scale_add_jvp",
        in_shapes=(shape,) * 4,
        in_dtypes=(f64,) * 4,
        out_shapes=(shape, shape),
        out_dtypes=(f64, f64),
        py_fwd=lambda x, y, tx, ty: (2.0 * x * tx + 3.0 * ty, y * tx + x * ty),
    )
    fwd_op = CustomOp(
        name="scale_add",
        in_shapes=(shape, shape),
        in_dtypes=(f64, f64),
        out_shapes=(shape, shape),
        out_dtypes=(f64, f64),
        py_fwd=lambda x, y: (x * x + 3.0 * y, x * y),
        vjp_rule=cast(Any, vjp_op),
        jvp_rule=cast(Any, jvp_op),
    )

    g1 = TensorGraph()
    em1 = GraphEmitter(g1)
    x1 = em1.add_input("x", shape, f64)
    y1 = em1.add_input("y", shape, f64)
    o0 = em1.add_node(
        TensorOp.OPAQUE_CALL, (x1, y1), shape, f64, OpaqueCallPayload(fwd_op, call_id=0, out_slot=0)
    )
    o1 = em1.add_node(
        TensorOp.OPAQUE_CALL, (x1, y1), shape, f64, OpaqueCallPayload(fwd_op, call_id=0, out_slot=1)
    )
    xv = np.array([1.2, -0.7, 2.1], dtype=f64)
    yv = np.array([-0.5, 1.4, 0.3], dtype=f64)
    check_vjp_and_jvp(g1, (o0, o1), (x1, y1), {x1: xv, y1: yv}, {})

    def cb_vjp(
        graph: TensorGraph,
        in_ids: tuple[int, ...],
        out_ids: tuple[int, ...],
        cot_ids: tuple[int, ...],
    ) -> tuple[int, ...]:
        cb_em = GraphEmitter(graph)
        x_in = in_ids[0]
        c_in = cot_ids[0]
        three = cb_em.const_fill(3.0, shape, f64)
        x2 = cb_em.elem(ScalarOp.MUL, (x_in, x_in))
        return (cb_em.elem(ScalarOp.MUL, (c_in, cb_em.elem(ScalarOp.MUL, (three, x2)))),)

    def cb_jvp(
        graph: TensorGraph,
        in_ids: tuple[int, ...],
        out_ids: tuple[int, ...],
        tan_ids: tuple[int, ...],
    ) -> tuple[int, ...]:
        cb_em = GraphEmitter(graph)
        x_in = in_ids[0]
        t_in = tan_ids[0]
        three = cb_em.const_fill(3.0, shape, f64)
        x2 = cb_em.elem(ScalarOp.MUL, (x_in, x_in))
        return (cb_em.elem(ScalarOp.MUL, (t_in, cb_em.elem(ScalarOp.MUL, (three, x2)))),)

    cb_op = CustomOp(
        name="cube_cb",
        in_shapes=(shape,),
        in_dtypes=(f64,),
        out_shapes=(shape,),
        out_dtypes=(f64,),
        py_fwd=lambda x: x**3,
        vjp_rule=cb_vjp,
        jvp_rule=cb_jvp,
    )
    g2 = TensorGraph()
    em2 = GraphEmitter(g2)
    x2 = em2.add_input("x", shape, f64)
    y2 = em2.add_node(
        TensorOp.OPAQUE_CALL, (x2,), shape, f64, OpaqueCallPayload(cb_op, call_id=0, out_slot=0)
    )
    check_vjp_and_jvp(g2, (y2,), (x2,), {x2: xv}, {})

    no_rule_op = CustomOp(
        name="no_ad",
        in_shapes=(shape,),
        in_dtypes=(f64,),
        out_shapes=(shape,),
        out_dtypes=(f64,),
        py_fwd=lambda x: x,
    )
    g3 = TensorGraph()
    em3 = GraphEmitter(g3)
    x3 = em3.add_input("x", shape, f64)
    y3 = em3.add_node(
        TensorOp.OPAQUE_CALL,
        (x3,),
        shape,
        f64,
        OpaqueCallPayload(no_rule_op, call_id=0, out_slot=0),
    )
    with pytest.raises(VectroUnsupportedOpError):
        vjp_graph(g3, (y3,), (x3,))
    with pytest.raises(VectroUnsupportedOpError):
        jvp_graph(g3, (y3,), (x3,))
