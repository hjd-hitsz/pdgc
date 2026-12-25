from __future__ import annotations

import numpy as np
import pytest

from vectro.compiler.autodiff import hvp_graph, jvp_graph, vjp_graph
from vectro.compiler.autodiff._graph_ops import GraphEmitter
from vectro.compiler.autodiff._shape_ops import transpose_last2
from vectro.compiler.ir.tensor_ir import CholeskyPayload, ScalarOp, TensorGraph, TensorOp
from vectro.exceptions import VectroUnsupportedOpError
from vectro.typing.shapes import HybridShape, SymDim

from ._eval import eval_tensor_graph
from ._gradcheck import check_vjp_and_jvp


@pytest.mark.parametrize("n", [4, 6])
def test_matmul_all_four_combinations(n: int) -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    a_mat = em.add_input("a_mat", HybridShape((b, n, n)), f64)
    b_mat = em.add_input("b_mat", HybridShape((n, n)), f64)
    v1 = em.add_input("v1", HybridShape((b, n)), f64)
    v2 = em.add_input("v2", HybridShape((n,)), f64)

    mm = em.matmul(a_mat, b_mat, HybridShape((b, n, n)))
    mv = em.matmul(a_mat, v2, HybridShape((b, n)))
    vm = em.matmul(v1, b_mat, HybridShape((b, n)))
    vv = em.matmul(v1, v2, HybridShape((b,)))

    rng = np.random.default_rng(100 + n)
    inputs = {
        a_mat: rng.standard_normal((2, n, n)),
        b_mat: rng.standard_normal((n, n)),
        v1: rng.standard_normal((2, n)),
        v2: rng.standard_normal((n,)),
    }
    check_vjp_and_jvp(g, (mm, mv, vm, vv), (a_mat, b_mat, v1, v2), inputs, {b: 2})


@pytest.mark.parametrize("n", [4, 6])
def test_cholesky_vjp_jvp_and_hvp(n: int) -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((b, n, n)), f64)
    xt = transpose_last2(em, x_id)
    xtx = em.matmul(xt, x_id, HybridShape((b, n, n)))
    eye = em.broadcast(
        em.const_value(2.5 * np.eye(n, dtype=f64), HybridShape((n, n)), f64),
        HybridShape((b, n, n)),
    )
    spd = em.elem(ScalarOp.ADD, (xtx, eye))
    l_id = em.add_node(TensorOp.CHOLESKY, (spd,), HybridShape((b, n, n)), f64, CholeskyPayload())

    rng = np.random.default_rng(200 + n)
    x_val = rng.standard_normal((2, n, n)) * 0.4
    check_vjp_and_jvp(g, (l_id,), (x_id,), {x_id: x_val}, {b: 2})

    l_sq = em.elem(ScalarOp.MUL, (l_id, l_id))
    w_arr = rng.standard_normal((n, n))
    w_id = em.broadcast(
        em.const_value(w_arr, HybridShape((n, n)), f64), HybridShape((b, n, n))
    )
    weighted = em.elem(ScalarOp.MUL, (l_sq, w_id))
    s1 = em.reduce(TensorOp.INNER_REDUCE_SUM, weighted, (1, 2), keepdims=False)
    loss_id = em.reduce(TensorOp.BATCH_REDUCE_SUM, s1, (0,), keepdims=False)

    hres = hvp_graph(g, loss_id, (x_id,))
    v_dir = rng.standard_normal((2, n, n))
    _, g0, hvp0 = eval_tensor_graph(
        hres.graph,
        {x_id: x_val, hres.tangent_input_ids[0]: v_dir},
        {b: 2},
        (hres.value_id, hres.grad_ids[0], hres.hvp_ids[0]),
    )
    eps = 1e-6
    (gp,) = eval_tensor_graph(
        hres.graph,
        {x_id: x_val + eps * v_dir, hres.tangent_input_ids[0]: v_dir},
        {b: 2},
        (hres.grad_ids[0],),
    )
    (gm,) = eval_tensor_graph(
        hres.graph,
        {x_id: x_val - eps * v_dir, hres.tangent_input_ids[0]: v_dir},
        {b: 2},
        (hres.grad_ids[0],),
    )
    assert np.max(np.abs(hvp0 - (gp - gm) / (2.0 * eps))) < 1e-7
    assert np.all(np.isfinite(g0))


@pytest.mark.parametrize("n", [4, 6])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("rhs_2d", [True, False])
def test_trsm_all_modes(n: int, lower: bool, trans: bool, rhs_2d: bool) -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    a_id = em.add_input("a", HybridShape((b, n, n)), f64)
    rhs_shape = HybridShape((b, n, 3)) if rhs_2d else HybridShape((b, n))
    b_id = em.add_input("b", rhs_shape, f64)
    x_id = em.trsm(a_id, b_id, rhs_shape, lower=lower, trans=trans)

    rng = np.random.default_rng(300 + n * 10 + int(lower) * 4 + int(trans) * 2 + int(rhs_2d))
    a_val = rng.standard_normal((2, n, n)) * 0.25 + 2.0 * np.eye(n, dtype=f64)
    b_val = rng.standard_normal((2, n, 3) if rhs_2d else (2, n))
    check_vjp_and_jvp(g, (x_id,), (a_id, b_id), {a_id: a_val, b_id: b_val}, {b: 2})

    vjp_res = vjp_graph(g, (x_id,), (a_id,))
    (ga,) = eval_tensor_graph(
        vjp_res.graph,
        {a_id: a_val, b_id: b_val, vjp_res.cotangent_input_ids[0]: np.ones_like(b_val)},
        {b: 2},
        vjp_res.grad_output_ids,
    )
    unused_mask = (
        np.triu(np.ones((n, n), dtype=bool), 1)
        if lower
        else np.tril(np.ones((n, n), dtype=bool), -1)
    )
    assert np.all(ga[:, unused_mask] == 0.0)


@pytest.mark.parametrize("n", [4, 6])
@pytest.mark.parametrize("rhs_2d", [True, False])
def test_lu_solve_vjp_jvp(n: int, rhs_2d: bool) -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    g = TensorGraph()
    em = GraphEmitter(g)
    a_id = em.add_input("a", HybridShape((b, n, n)), f64)
    rhs_shape = HybridShape((b, n, 2)) if rhs_2d else HybridShape((b, n))
    b_id = em.add_input("b", rhs_shape, f64)
    x_id = em.lu_solve(a_id, b_id, rhs_shape)

    rng = np.random.default_rng(400 + n * 4 + int(rhs_2d))
    a_val = rng.standard_normal((2, n, n)) * 0.3 + 2.5 * np.eye(n, dtype=f64)
    b_val = rng.standard_normal((2, n, 2) if rhs_2d else (2, n))
    check_vjp_and_jvp(g, (x_id,), (a_id, b_id), {a_id: a_val, b_id: b_val}, {b: 2})


def test_gather_and_scatter_add_duals() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    g = TensorGraph()
    em = GraphEmitter(g)
    table_id = em.add_input("table", HybridShape((n, 3)), f64)
    idx_id = em.add_input("idx", HybridShape((e,)), i32)
    upd_id = em.add_input("upd", HybridShape((e, 3)), f64)

    g1 = em.gather(table_id, idx_id, HybridShape((e, 3)))
    g2 = em.gather(table_id, idx_id, HybridShape((e, 3)))
    s_in = em.elem(ScalarOp.ADD, (em.elem(ScalarOp.MUL, (g1, g2)), upd_id))
    out_id = em.scatter_add(table_id, idx_id, s_in)

    rng = np.random.default_rng(501)
    inputs = {
        table_id: rng.standard_normal((5, 3)),
        idx_id: np.array([0, 2, 2, 4, 1, 0], dtype=i32),
        upd_id: rng.standard_normal((6, 3)),
    }
    check_vjp_and_jvp(g, (out_id,), (table_id, upd_id), inputs, {n: 5, e: 6})


def test_gather_window_and_scatter_add_window_duals_and_empty_batch() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    g = TensorGraph()
    em = GraphEmitter(g)
    cp_id = em.add_input("cp", HybridShape((n, 2)), f64)
    base_id = em.add_input("base", HybridShape((e,)), i32)
    tgt_id = em.add_input("tgt", HybridShape((n, 2)), f64)

    win = em.gather_window(cp_id, base_id, width=4, offset=1, out_shape=HybridShape((e, 4, 2)))
    win_sq = em.elem(ScalarOp.MUL, (win, win))
    out_id = em.scatter_add_window(tgt_id, base_id, win_sq, width=4, offset=0)

    rng = np.random.default_rng(502)
    inputs = {
        cp_id: rng.standard_normal((8, 2)),
        base_id: np.array([0, 1, 2, 1, 3], dtype=i32),
        tgt_id: rng.standard_normal((8, 2)),
    }
    check_vjp_and_jvp(g, (out_id,), (cp_id, tgt_id), inputs, {n: 8, e: 5})

    empty_inputs = {
        cp_id: rng.standard_normal((8, 2)),
        base_id: np.empty((0,), dtype=i32),
        tgt_id: rng.standard_normal((8, 2)),
    }
    vjp_res = vjp_graph(g, (out_id,), (cp_id, tgt_id))
    cot = rng.standard_normal((8, 2))
    g_cp, g_tgt = eval_tensor_graph(
        vjp_res.graph,
        {**empty_inputs, vjp_res.cotangent_input_ids[0]: cot},
        {n: 8, e: 0},
        vjp_res.grad_output_ids,
    )
    assert np.all(g_cp == 0.0)
    assert np.allclose(g_tgt, cot)


def test_scatter_add_2d_vjp_and_jvp() -> None:
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    e = SymDim("E")
    n = SymDim("N")
    m = SymDim("M")

    g_static = TensorGraph()
    em_s = GraphEmitter(g_static)
    tgt_s = em_s.add_input("tgt", HybridShape((4, 3, 2, 2)), f64)
    ri_s = em_s.add_input("ri", HybridShape((e,)), i32)
    ci_s = em_s.add_input("ci", HybridShape((e,)), i32)
    val_s = em_s.add_input("val", HybridShape((e, 2, 2)), f64)
    out_s = em_s.scatter_add_2d(tgt_s, ri_s, ci_s, val_s)
    rng = np.random.default_rng(503)
    check_vjp_and_jvp(
        g_static,
        (out_s,),
        (tgt_s, val_s),
        {
            tgt_s: rng.standard_normal((4, 3, 2, 2)),
            ri_s: np.array([0, 2, 2, 3], dtype=i32),
            ci_s: np.array([1, 0, 0, 2], dtype=i32),
            val_s: rng.standard_normal((4, 2, 2)),
        },
        {e: 4},
    )

    g_mixed = TensorGraph()
    em_m = GraphEmitter(g_mixed)
    tgt_m = em_m.add_input("tgt", HybridShape((n, 3, 2, 2)), f64)
    ri_m = em_m.add_input("ri", HybridShape((e,)), i32)
    ci_m = em_m.add_input("ci", HybridShape((e,)), i32)
    val_m = em_m.add_input("val", HybridShape((e, 2, 2)), f64)
    out_m = em_m.scatter_add_2d(tgt_m, ri_m, ci_m, val_m)
    check_vjp_and_jvp(
        g_mixed,
        (out_m,),
        (tgt_m, val_m),
        {
            tgt_m: rng.standard_normal((5, 3, 2, 2)),
            ri_m: np.array([0, 4, 2, 4], dtype=i32),
            ci_m: np.array([2, 1, 0, 1], dtype=i32),
            val_m: rng.standard_normal((4, 2, 2)),
        },
        {n: 5, e: 4},
    )

    g_dyn = TensorGraph()
    em_d = GraphEmitter(g_dyn)
    tgt_d = em_d.add_input("tgt", HybridShape((n, m, 2, 2)), f64)
    ri_d = em_d.add_input("ri", HybridShape((e,)), i32)
    ci_d = em_d.add_input("ci", HybridShape((e,)), i32)
    val_d = em_d.add_input("val", HybridShape((e, 2, 2)), f64)
    out_d = em_d.scatter_add_2d(tgt_d, ri_d, ci_d, val_d)
    jvp_d = jvp_graph(g_dyn, (out_d,), (tgt_d, val_d))
    (t_out,) = eval_tensor_graph(
        jvp_d.graph,
        {
            tgt_d: np.zeros((4, 4, 2, 2), dtype=f64),
            ri_d: np.array([1, 1], dtype=i32),
            ci_d: np.array([2, 2], dtype=i32),
            val_d: np.ones((2, 2, 2), dtype=f64),
            jvp_d.tangent_input_ids[0]: np.zeros((4, 4, 2, 2), dtype=f64),
            jvp_d.tangent_input_ids[1]: np.full((2, 2, 2), 3.0, dtype=f64),
        },
        {n: 4, m: 4, e: 2},
        jvp_d.tangent_output_ids,
    )
    assert np.allclose(t_out[1, 2], 6.0)
    with pytest.raises(VectroUnsupportedOpError):
        vjp_graph(g_dyn, (out_d,), (val_d,))

    g_scl = TensorGraph()
    em_sc = GraphEmitter(g_scl)
    tgt_sc = em_sc.add_input("tgt", HybridShape((n, m, 2, 2)), f64)
    ri_sc = em_sc.add_input("ri", HybridShape(()), i32)
    ci_sc = em_sc.add_input("ci", HybridShape(()), i32)
    val_sc = em_sc.add_input("val", HybridShape((2, 2)), f64)
    out_sc = em_sc.scatter_add_2d(tgt_sc, ri_sc, ci_sc, val_sc)
    check_vjp_and_jvp(
        g_scl,
        (out_sc,),
        (tgt_sc, val_sc),
        {
            tgt_sc: rng.standard_normal((3, 3, 2, 2)),
            ri_sc: np.asarray(1, dtype=i32),
            ci_sc: np.asarray(2, dtype=i32),
            val_sc: rng.standard_normal((2, 2)),
        },
        {n: 3, m: 3},
    )


def test_matmul_static_and_lu_trsm_batch_broadcast_hvp() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    rng = np.random.default_rng(555)

    g_st = TensorGraph()
    em = GraphEmitter(g_st)
    a = em.add_input("a", HybridShape((4, 6)), f64)
    u = em.add_input("u", HybridShape((6,)), f64)
    v = em.add_input("v", HybridShape((6,)), f64)
    mv = em.matmul(a, u, HybridShape((4,)))
    vm = em.matmul(u, transpose_last2(em, a), HybridShape((4,)))
    vv = em.matmul(u, v, HybridShape(()))
    check_vjp_and_jvp(
        g_st,
        (mv, vm, vv),
        (a, u, v),
        {
            a: rng.standard_normal((4, 6)),
            u: rng.standard_normal((6,)),
            v: rng.standard_normal((6,)),
        },
        {},
    )

    g_bc = TensorGraph()
    em_bc = GraphEmitter(g_bc)
    mat_s = em_bc.add_input("A", HybridShape((4, 4)), f64)
    rhs_b = em_bc.add_input("B", HybridShape((b, 4, 2)), f64)
    x_lu = em_bc.lu_solve(mat_s, rhs_b, HybridShape((b, 4, 2)))
    x_tr = em_bc.trsm(mat_s, x_lu, HybridShape((b, 4, 2)), lower=True, trans=False)
    a_val = rng.standard_normal((4, 4)) * 0.2 + 3.0 * np.eye(4, dtype=f64)
    b_val = rng.standard_normal((3, 4, 2))
    check_vjp_and_jvp(g_bc, (x_tr,), (mat_s, rhs_b), {mat_s: a_val, rhs_b: b_val}, {b: 3})

    sq = em_bc.elem(ScalarOp.MUL, (x_tr, x_tr))
    s_in = em_bc.reduce(TensorOp.INNER_REDUCE_SUM, sq, (1, 2), keepdims=False)
    loss = em_bc.reduce(TensorOp.BATCH_REDUCE_SUM, s_in, (0,), keepdims=False)
    hres = hvp_graph(g_bc, loss, (mat_s, rhs_b))
    va = rng.standard_normal((4, 4))
    vb = rng.standard_normal((3, 4, 2))
    h_a, h_b = eval_tensor_graph(
        hres.graph,
        {
            mat_s: a_val,
            rhs_b: b_val,
            hres.tangent_input_ids[0]: va,
            hres.tangent_input_ids[1]: vb,
        },
        {b: 3},
        hres.hvp_ids,
    )
    eps = 1e-6
    gp_a, gp_b = eval_tensor_graph(
        hres.graph,
        {
            mat_s: a_val + eps * va,
            rhs_b: b_val + eps * vb,
            hres.tangent_input_ids[0]: va,
            hres.tangent_input_ids[1]: vb,
        },
        {b: 3},
        hres.grad_ids,
    )
    gm_a, gm_b = eval_tensor_graph(
        hres.graph,
        {
            mat_s: a_val - eps * va,
            rhs_b: b_val - eps * vb,
            hres.tangent_input_ids[0]: va,
            hres.tangent_input_ids[1]: vb,
        },
        {b: 3},
        hres.grad_ids,
    )
    assert np.max(np.abs(h_a - (gp_a - gm_a) / (2.0 * eps))) < 1e-7
    assert np.max(np.abs(h_b - (gp_b - gm_b) / (2.0 * eps))) < 1e-7

