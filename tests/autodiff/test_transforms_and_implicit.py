from __future__ import annotations

import numpy as np
import pytest

from vectro.compiler.autodiff import (
    gauss_newton_graph,
    hvp_graph,
    implicit_vjp_graphs,
    jacfwd_graph,
    jacrev_graph,
    jvp_graph,
    value_and_grad_graph,
    vjp_graph,
)
from vectro.compiler.autodiff._graph_ops import GraphEmitter
from vectro.compiler.ir.tensor_ir import ScalarOp, TensorGraph, TensorOp
from vectro.exceptions import VectroShapeError, VectroTypeError
from vectro.typing.shapes import HybridShape, SymDim

from ._eval import eval_tensor_graph


def test_value_and_grad_and_hvp_composite_symmetry() -> None:
    n, e = SymDim("N"), SymDim("E")
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    g = TensorGraph()
    em = GraphEmitter(g)
    cp_id = em.add_input("cp", HybridShape((n, 3)), f64)
    base_id = em.add_input("base", HybridShape((e,)), i32)

    win = em.gather_window(cp_id, base_id, width=4, offset=0, out_shape=HybridShape((e, 4, 3)))
    win_lse = em.reduce(TensorOp.INNER_LOGSUMEXP, win, (1,), keepdims=False)
    sq = em.elem(ScalarOp.MUL, (win_lse, win_lse))
    s_in = em.reduce(TensorOp.INNER_REDUCE_SUM, sq, (1,), keepdims=False)
    loss_id = em.reduce(TensorOp.BATCH_REDUCE_SUM, s_in, (0,), keepdims=False)

    vg = value_and_grad_graph(g, loss_id, (cp_id,))
    hres = hvp_graph(g, loss_id, (cp_id,))

    rng = np.random.default_rng(650)
    cp_val = rng.standard_normal((7, 3))
    base_val = np.array([0, 1, 2, 3], dtype=i32)
    u_dir = rng.standard_normal((7, 3))
    v_dir = rng.standard_normal((7, 3))

    val_vg, grad_vg = eval_tensor_graph(
        vg.graph, {cp_id: cp_val, base_id: base_val}, {n: 7, e: 4}, (vg.value_id, vg.grad_ids[0])
    )
    val_h, grad_h, hv = eval_tensor_graph(
        hres.graph,
        {cp_id: cp_val, base_id: base_val, hres.tangent_input_ids[0]: v_dir},
        {n: 7, e: 4},
        (hres.value_id, hres.grad_ids[0], hres.hvp_ids[0]),
    )
    (hu,) = eval_tensor_graph(
        hres.graph,
        {cp_id: cp_val, base_id: base_val, hres.tangent_input_ids[0]: u_dir},
        {n: 7, e: 4},
        (hres.hvp_ids[0],),
    )
    assert np.isclose(val_vg, val_h, atol=1e-12)
    assert np.allclose(grad_vg, grad_h, atol=1e-12)
    assert np.isclose(float(np.sum(u_dir * hv)), float(np.sum(v_dir * hu)), atol=1e-11)

    eps = 1e-6
    (gp,) = eval_tensor_graph(
        vg.graph, {cp_id: cp_val + eps * v_dir, base_id: base_val}, {n: 7, e: 4}, (vg.grad_ids[0],)
    )
    (gm,) = eval_tensor_graph(
        vg.graph, {cp_id: cp_val - eps * v_dir, base_id: base_val}, {n: 7, e: 4}, (vg.grad_ids[0],)
    )
    assert np.max(np.abs(hv - (gp - gm) / (2.0 * eps))) < 1e-7


def test_jacrev_jacfwd_static_and_batched() -> None:
    f64 = np.dtype(np.float64)
    rng = np.random.default_rng(601)

    g_static = TensorGraph()
    em = GraphEmitter(g_static)
    x_id = em.add_input("x", HybridShape((4,)), f64)
    a_id = em.const_value(rng.standard_normal((6, 4)), HybridShape((6, 4)), f64)
    ax = em.matmul(a_id, x_id, HybridShape((6,)))
    y_id = em.elem(ScalarOp.ADD, (em.elem(ScalarOp.SIN, (ax,)), em.elem(ScalarOp.MUL, (ax, ax))))

    x_val = rng.standard_normal((4,))
    jr = jacrev_graph(g_static, y_id, (x_id,))
    jf = jacfwd_graph(g_static, y_id, (x_id,))
    (jac_r,) = eval_tensor_graph(jr.graph, {x_id: x_val}, {}, jr.jac_ids)
    (jac_f,) = eval_tensor_graph(jf.graph, {x_id: x_val}, {}, jf.jac_ids)
    assert jac_r.shape == (6, 4) and jac_f.shape == (6, 4)
    assert np.allclose(jac_r, jac_f, atol=1e-12)

    eps = 1e-6
    jac_fd = np.zeros((6, 4), dtype=f64)
    for j in range(4):
        e_j = np.zeros(4, dtype=f64)
        e_j[j] = eps
        (yp,) = eval_tensor_graph(g_static, {x_id: x_val + e_j}, {}, (y_id,))
        (ym,) = eval_tensor_graph(g_static, {x_id: x_val - e_j}, {}, (y_id,))
        jac_fd[:, j] = (yp - ym) / (2.0 * eps)
    assert np.max(np.abs(jac_r - jac_fd)) < 1e-7

    b = SymDim("B")
    g_batch = TensorGraph()
    em_b = GraphEmitter(g_batch)
    xb = em_b.add_input("xb", HybridShape((b, 3)), f64)
    ps = em_b.add_input("ps", HybridShape((2,)), f64)
    w_mat = em_b.const_value(rng.standard_normal((4, 3)), HybridShape((4, 3)), f64)
    u_mat = em_b.const_value(rng.standard_normal((4, 2)), HybridShape((4, 2)), f64)
    p1 = em_b.matmul(em_b.broadcast(w_mat, HybridShape((b, 4, 3))), xb, HybridShape((b, 4)))
    p2 = em_b.broadcast(em_b.matmul(u_mat, ps, HybridShape((4,))), HybridShape((b, 4)))
    yb = em_b.elem(ScalarOp.TANH, (em_b.elem(ScalarOp.ADD, (p1, p2)),))

    jr_b = jacrev_graph(g_batch, yb, (xb,))
    jf_b = jacfwd_graph(g_batch, yb, (xb, ps))
    xb_v = rng.standard_normal((3, 3))
    ps_v = rng.standard_normal((2,))
    (j_xb_r,) = eval_tensor_graph(jr_b.graph, {xb: xb_v, ps: ps_v}, {b: 3}, jr_b.jac_ids)
    j_xb_f, j_ps_f = eval_tensor_graph(jf_b.graph, {xb: xb_v, ps: ps_v}, {b: 3}, jf_b.jac_ids)
    assert j_xb_r.shape == (3, 4, 3) and j_ps_f.shape == (3, 4, 2)
    assert np.allclose(j_xb_r, j_xb_f, atol=1e-12)
    with pytest.raises(VectroShapeError):
        jacrev_graph(g_batch, yb, (ps,))

    g_s_out = TensorGraph()
    em_so = GraphEmitter(g_s_out)
    xs = em_so.add_input("xs", HybridShape((b, 3)), f64)
    exp_xs = em_so.elem(ScalarOp.EXP, (xs,))
    ys = em_so.reduce(TensorOp.BATCH_REDUCE_SUM, exp_xs, (0,), keepdims=False)
    jr_so = jacrev_graph(g_s_out, ys, (xs,))
    (j_so,) = eval_tensor_graph(jr_so.graph, {xs: xb_v}, {b: 3}, jr_so.jac_ids)
    assert j_so.shape == (3, 3, 3)
    with pytest.raises(VectroShapeError):
        jacfwd_graph(g_s_out, ys, (xs,))


def test_gauss_newton_weighted_unweighted_and_batched() -> None:
    f64 = np.dtype(np.float64)
    rng = np.random.default_rng(701)
    b = SymDim("B")

    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((3,)), f64)
    y_id = em.add_input("y", HybridShape((2,)), f64)
    w_mat_id = em.add_input("W", HybridShape((4, 4)), f64)
    w_scl_id = em.add_input("w_s", HybridShape(()), f64)
    a1 = em.const_value(rng.standard_normal((4, 3)), HybridShape((4, 3)), f64)
    a2 = em.const_value(rng.standard_normal((4, 2)), HybridShape((4, 2)), f64)
    r_lin = em.elem(
        ScalarOp.ADD,
        (em.matmul(a1, x_id, HybridShape((4,))), em.matmul(a2, y_id, HybridShape((4,)))),
    )
    r_id = em.elem(ScalarOp.ADD, (r_lin, em.elem(ScalarOp.SIN, (r_lin,))))

    gn = gauss_newton_graph(g, r_id, (x_id, y_id), weight_id=w_mat_id)
    gn_unw = gauss_newton_graph(g, r_id, (x_id,))
    gn_scl = gauss_newton_graph(g, r_id, (x_id,), weight_id=w_scl_id)
    xv = rng.standard_normal((3,))
    yv = rng.standard_normal((2,))
    q = rng.standard_normal((4, 4))
    wv = q.T @ q + np.eye(4, dtype=f64)
    base_in = {x_id: xv, y_id: yv, w_mat_id: wv, w_scl_id: np.asarray(2.5, dtype=f64)}
    r_out, jx, jy, gx, gy, h00, h01, h10, h11 = eval_tensor_graph(
        gn.graph,
        base_in,
        {},
        (
            gn.residual_id,
            gn.jacobian_ids[0],
            gn.jacobian_ids[1],
            gn.grad_ids[0],
            gn.grad_ids[1],
            gn.hessian_block_ids[0][0],
            gn.hessian_block_ids[0][1],
            gn.hessian_block_ids[1][0],
            gn.hessian_block_ids[1][1],
        ),
    )
    assert np.allclose(gx, jx.T @ wv @ r_out, atol=1e-12)
    assert np.allclose(gy, jy.T @ wv @ r_out, atol=1e-12)
    assert np.allclose(h00, jx.T @ wv @ jx, atol=1e-12)
    assert np.allclose(h01, jx.T @ wv @ jy, atol=1e-12)
    assert np.allclose(h10, jy.T @ wv @ jx, atol=1e-12)
    assert np.allclose(h11, jy.T @ wv @ jy, atol=1e-12)

    (h_unw,) = eval_tensor_graph(gn_unw.graph, base_in, {}, (gn_unw.hessian_block_ids[0][0],))
    (h_scl,) = eval_tensor_graph(gn_scl.graph, base_in, {}, (gn_scl.hessian_block_ids[0][0],))
    assert np.allclose(h_unw, jx.T @ jx, atol=1e-12)
    assert np.allclose(h_scl, 2.5 * (jx.T @ jx), atol=1e-12)

    eps = 1e-6
    gx_fd = np.zeros_like(xv)
    for i in range(3):
        d = np.zeros_like(xv)
        d[i] = eps
        (rp,) = eval_tensor_graph(g, {**base_in, x_id: xv + d}, {}, (r_id,))
        (rm,) = eval_tensor_graph(g, {**base_in, x_id: xv - d}, {}, (r_id,))
        gx_fd[i] = (0.5 * float(rp @ wv @ rp) - 0.5 * float(rm @ wv @ rm)) / (2.0 * eps)
    assert np.max(np.abs(gx - gx_fd)) < 1e-7

    g_bat = TensorGraph()
    em_b = GraphEmitter(g_bat)
    theta_id = em_b.add_input("theta", HybridShape((3,)), f64)
    feat_id = em_b.add_input("feat", HybridShape((b, 2, 3)), f64)
    w_diag_id = em_b.add_input("w_diag", HybridShape((b, 2)), f64)
    rb = em_b.matmul(feat_id, theta_id, HybridShape((b, 2)))
    gn_b = gauss_newton_graph(g_bat, rb, (theta_id,), weight_id=w_diag_id)

    fv = rng.standard_normal((5, 2, 3))
    wdv = rng.uniform(0.5, 2.0, size=(5, 2))
    tv = rng.standard_normal((3,))
    _, j_b, g_b, h_b = eval_tensor_graph(
        gn_b.graph,
        {theta_id: tv, feat_id: fv, w_diag_id: wdv},
        {b: 5},
        (gn_b.residual_id, gn_b.jacobian_ids[0], gn_b.grad_ids[0], gn_b.hessian_block_ids[0][0]),
    )
    assert j_b.shape == (5, 2, 3) and g_b.shape == (3,) and h_b.shape == (3, 3)
    h_ref = sum(fv[k].T @ np.diag(wdv[k]) @ fv[k] for k in range(5))
    assert np.allclose(h_b, h_ref, atol=1e-12)


def test_implicit_vjp_graphs_nonlinear_root() -> None:
    f64 = np.dtype(np.float64)
    rng = np.random.default_rng(801)
    n = 4
    a_mat = rng.standard_normal((n, n)) * 0.2 + 3.0 * np.eye(n, dtype=f64)

    g_opt = TensorGraph()
    em = GraphEmitter(g_opt)
    x_id = em.add_input("x_star", HybridShape((n,)), f64)
    theta_id = em.add_input("theta", HybridShape((n,)), f64)
    a_id = em.const_value(a_mat, HybridShape((n, n)), f64)
    ax = em.matmul(a_id, x_id, HybridShape((n,)))
    ax_sin = em.elem(ScalarOp.ADD, (ax, em.elem(ScalarOp.SIN, (x_id,))))
    f_out = em.elem(ScalarOp.SUB, (ax_sin, theta_id))

    imp = implicit_vjp_graphs(g_opt, f_out, (x_id,), (theta_id,))

    def solve_star(theta: np.ndarray) -> np.ndarray:
        x = np.zeros(n, dtype=f64)
        for _ in range(25):
            res = a_mat @ x + np.sin(x) - theta
            if np.max(np.abs(res)) < 1e-14:
                break
            jac = a_mat + np.diag(np.cos(x))
            x = x - np.linalg.solve(jac, res)
        return x

    theta_val = np.array([0.8, -1.1, 0.5, 1.4], dtype=f64)
    x_star = solve_star(theta_val)
    x_bar = rng.standard_normal((n,))

    df_dx_t = np.zeros((n, n), dtype=f64)
    for k in range(n):
        ek = np.zeros(n, dtype=f64)
        ek[k] = 1.0
        (col,) = eval_tensor_graph(
            imp.adjoint_x.graph,
            {x_id: x_star, theta_id: theta_val, imp.adjoint_x.cotangent_input_ids[0]: ek},
            {},
            imp.adjoint_x.grad_output_ids,
        )
        df_dx_t[:, k] = col

    v_star = np.linalg.solve(df_dx_t, x_bar)
    (theta_bar,) = eval_tensor_graph(
        imp.neg_adjoint_theta.graph,
        {x_id: x_star, theta_id: theta_val, imp.neg_adjoint_theta.cotangent_input_ids[0]: v_star},
        {},
        imp.neg_adjoint_theta.grad_output_ids,
    )

    eps = 1e-6
    theta_bar_fd = np.zeros(n, dtype=f64)
    for k in range(n):
        d = np.zeros(n, dtype=f64)
        d[k] = eps
        xp = solve_star(theta_val + d)
        xm = solve_star(theta_val - d)
        theta_bar_fd[k] = float(np.dot(x_bar, xp - xm)) / (2.0 * eps)
    assert np.max(np.abs(theta_bar - theta_bar_fd)) < 1e-7


def test_immutability_and_fail_fast_contracts() -> None:
    f64 = np.dtype(np.float64)
    i32 = np.dtype(np.int32)
    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((3,)), f64)
    k_id = em.add_input("k", HybridShape((3,)), i32)
    y_id = em.elem(ScalarOp.MUL, (x_id, x_id))
    orig_len = len(g.nodes)

    _ = vjp_graph(g, (y_id,), (x_id,))
    _ = jvp_graph(g, (y_id,), (x_id,))
    _ = jacrev_graph(g, y_id, (x_id,))
    _ = jacfwd_graph(g, y_id, (x_id,))
    _ = gauss_newton_graph(g, y_id, (x_id,))
    assert len(g.nodes) == orig_len

    with pytest.raises(VectroShapeError):
        value_and_grad_graph(g, y_id, (x_id,))
    with pytest.raises(VectroTypeError):
        vjp_graph(g, (y_id,), (k_id,))
    with pytest.raises(VectroTypeError):
        jvp_graph(g, (k_id,), (x_id,))
    with pytest.raises(VectroShapeError):
        implicit_vjp_graphs(g, y_id, (), (x_id,))


def test_disconnected_wrt_duplicates_and_gn_per_batch_exact_hessian() -> None:
    b = SymDim("B")
    f64 = np.dtype(np.float64)
    rng = np.random.default_rng(901)

    g = TensorGraph()
    em = GraphEmitter(g)
    x_id = em.add_input("x", HybridShape((b, 3)), f64)
    unused_id = em.add_input("u", HybridShape((2,)), f64)
    a_mat = em.broadcast(
        em.const_value(rng.standard_normal((2, 3)), HybridShape((2, 3)), f64),
        HybridShape((b, 2, 3)),
    )
    r_id = em.matmul(a_mat, x_id, HybridShape((b, 2)))

    gn = gauss_newton_graph(g, r_id, (x_id,))
    xv = rng.standard_normal((4, 3))
    r_v, j_v, g_v, h_v = eval_tensor_graph(
        gn.graph,
        {x_id: xv, unused_id: np.zeros(2, dtype=f64)},
        {b: 4},
        (gn.residual_id, gn.jacobian_ids[0], gn.grad_ids[0], gn.hessian_block_ids[0][0]),
    )
    assert j_v.shape == (4, 2, 3) and g_v.shape == (4, 3) and h_v.shape == (4, 3, 3)

    half = em.const_fill(0.5, HybridShape((b, 2)), f64)
    sq = em.elem(ScalarOp.MUL, (half, em.elem(ScalarOp.MUL, (r_id, r_id))))
    loss = em.reduce(
        TensorOp.BATCH_REDUCE_SUM,
        em.reduce(TensorOp.INNER_REDUCE_SUM, sq, (1,), keepdims=False),
        (0,),
        keepdims=False,
    )
    hres = hvp_graph(g, loss, (x_id, unused_id))
    v_dir = rng.standard_normal((4, 3))
    g_x, g_u, hvp_x, hvp_u = eval_tensor_graph(
        hres.graph,
        {
            x_id: xv,
            unused_id: np.zeros(2, dtype=f64),
            hres.tangent_input_ids[0]: v_dir,
            hres.tangent_input_ids[1]: np.ones(2, dtype=f64),
        },
        {b: 4},
        (*hres.grad_ids, *hres.hvp_ids),
    )
    assert np.allclose(g_x, g_v, atol=1e-12)
    assert np.all(g_u == 0.0) and np.all(hvp_u == 0.0)
    assert np.allclose(hvp_x, np.matmul(h_v, v_dir[..., None])[..., 0], atol=1e-12)
    assert r_v.shape == (4, 2)

    vjp_dup = vjp_graph(g, (r_id, r_id), (x_id, unused_id))
    c1 = rng.standard_normal((4, 2))
    c2 = rng.standard_normal((4, 2))
    gx_dup, gu_dup = eval_tensor_graph(
        vjp_dup.graph,
        {
            x_id: xv,
            unused_id: np.zeros(2, dtype=f64),
            vjp_dup.cotangent_input_ids[0]: c1,
            vjp_dup.cotangent_input_ids[1]: c2,
        },
        {b: 4},
        vjp_dup.grad_output_ids,
    )
    expected = np.matmul(np.swapaxes(j_v, -1, -2), (c1 + c2)[..., None])[..., 0]
    assert np.allclose(gx_dup, expected, atol=1e-12) and np.all(gu_dup == 0.0)

