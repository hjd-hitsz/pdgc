from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import sparse as sp_sparse

import pdgc as pg
from pdgc.exceptions import PDGCBoundsError, PDGCError, PDGCShapeError, PDGCTypeError
from pdgc.frontend import QPDiffStats, qp_diff_stats, qp_solve, qp_solve_sparse
from pdgc.testing import check_grad


def _make_spd(rng: np.random.Generator, n: int, shift: float = 1.5) -> np.ndarray:
    mat = rng.standard_normal((n, n))
    return mat.T @ mat + shift * np.eye(n, dtype=np.float64)


def _to_sparse_qp(
    p_dense: np.ndarray, a_dense: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p_u = sp_sparse.csc_matrix(sp_sparse.triu(sp_sparse.csc_matrix(p_dense)))
    p_u.sum_duplicates()
    p_u.sort_indices()
    a_c = sp_sparse.csc_matrix(a_dense)
    a_c.sum_duplicates()
    a_c.sort_indices()
    return (
        p_u.indptr.astype(np.int64),
        p_u.indices.astype(np.int64),
        p_u.data.astype(np.float64),
        a_c.indptr.astype(np.int64),
        a_c.indices.astype(np.int64),
        a_c.data.astype(np.float64),
    )


def test_dense_unconstrained_eager_jit_and_gradcheck() -> None:
    rng = np.random.default_rng(101)
    n = 4
    p0 = _make_spd(rng, n)
    q0 = rng.standard_normal(n)
    w = rng.standard_normal(n)

    x_eager = qp_solve(p0, q0)
    x_ref = -np.linalg.solve(p0, q0)
    np.testing.assert_allclose(x_eager, x_ref, rtol=1e-9, atol=1e-9)

    j_solve = pg.jit(lambda p_in, q_in: qp_solve(p_in, q_in))
    np.testing.assert_allclose(j_solve(p0, q0), x_ref, rtol=1e-9, atol=1e-9)

    def loss(params: tuple[Any, Any]) -> Any:
        p_in, q_in = params
        x = qp_solve(p_in, q_in)
        return 0.5 * np.sum((x - w) ** 2)

    g_llvm = pg.grad(loss)
    g_interp = pg.grad(loss, backend="interpreter")
    check_grad(loss, g_llvm, (p0, q0), eps=1e-6, rtol=1e-5, atol=1e-6)
    gl_p, gl_q = g_llvm((p0, q0))
    gi_p, gi_q = g_interp((p0, q0))
    np.testing.assert_allclose(gl_p, gi_p, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gl_q, gi_q, rtol=1e-10, atol=1e-10)


def test_dense_equality_constrained_gradcheck() -> None:
    rng = np.random.default_rng(102)
    n, m = 5, 2
    p0 = _make_spd(rng, n)
    q0 = rng.standard_normal(n)
    a0 = rng.standard_normal((m, n))
    b0 = rng.standard_normal(m)
    w = rng.standard_normal(n)

    kkt = np.block([[p0, a0.T], [a0, np.zeros((m, m))]])
    x_ref = np.linalg.solve(kkt, np.concatenate([-q0, b0]))[:n]
    np.testing.assert_allclose(qp_solve(p0, q0, a0, b0, b0), x_ref, rtol=1e-8, atol=1e-8)

    def loss(params: tuple[Any, Any, Any, Any]) -> Any:
        p_in, q_in, a_in, b_in = params
        x = qp_solve(p_in, q_in, a_in, b_in, b_in)
        return np.sum(w * x) + 0.25 * np.sum(x * x)

    check_grad(loss, pg.grad(loss), (p0, q0, a0, b0), eps=1e-6, rtol=1e-5, atol=1e-6)


def test_dense_inequality_one_and_two_sided_gradcheck() -> None:
    p0 = np.array([[4.0, 0.5, 0.2], [0.5, 3.0, -0.3], [0.2, -0.3, 2.5]], dtype=np.float64)
    q0 = np.array([-6.0, 5.0, -1.0], dtype=np.float64)
    a0 = np.array(
        [
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.4],
            [0.3, -0.2, 1.0],
            [1.0, -1.0, 0.5],
        ],
        dtype=np.float64,
    )
    l0 = np.array([-5.0, -0.4, -10.0, -10.0], dtype=np.float64)
    u0 = np.array([0.6, 5.0, 10.0, 10.0], dtype=np.float64)
    w = np.array([1.3, -0.7, 0.9], dtype=np.float64)

    x_star = qp_solve(p0, q0, a0, l0, u0)
    ax = a0 @ x_star
    assert np.isclose(ax[0], u0[0], atol=1e-8)
    assert np.isclose(ax[1], l0[1], atol=1e-8)
    assert l0[2] + 0.1 < ax[2] < u0[2] - 0.1
    assert l0[3] + 0.1 < ax[3] < u0[3] - 0.1

    def loss(params: tuple[Any, Any, Any, Any, Any]) -> Any:
        p_in, q_in, a_in, l_in, u_in = params
        x = qp_solve(p_in, q_in, a_in, l_in, u_in)
        return 0.5 * np.sum((x - w) ** 2)

    g_fn = pg.grad(loss)
    check_grad(loss, g_fn, (p0, q0, a0, l0, u0), eps=1e-6, rtol=1e-5, atol=1e-6)
    _, _, _, g_l, g_u = g_fn((p0, q0, a0, l0, u0))
    assert abs(float(g_l[0])) < 1e-12 and abs(float(g_u[0])) > 1e-3
    assert abs(float(g_u[1])) < 1e-12 and abs(float(g_l[1])) > 1e-3
    assert abs(float(g_l[2])) < 1e-12 and abs(float(g_u[2])) < 1e-12
    assert abs(float(g_l[3])) < 1e-12 and abs(float(g_u[3])) < 1e-12

    u_one = np.array([0.6, 5.0], dtype=np.float64)
    a_one = a0[:2]

    def loss_one_sided(u_in: Any) -> Any:
        x = qp_solve(p0, q0, a_one, None, u_in)
        return np.sum(w * x)

    check_grad(loss_one_sided, pg.grad(loss_one_sided), u_one, eps=1e-6, rtol=1e-5, atol=1e-6)


def test_dense_box_constrained_gradcheck() -> None:
    p0 = np.array(
        [
            [3.0, 0.4, -0.2, 0.1],
            [0.4, 2.5, 0.3, -0.2],
            [-0.2, 0.3, 4.0, 0.5],
            [0.1, -0.2, 0.5, 2.0],
        ],
        dtype=np.float64,
    )
    q0 = np.array([-8.0, 7.0, -0.5, 0.2], dtype=np.float64)
    lx0 = np.array([-2.0, -0.5, -3.0], dtype=np.float64)
    ux0 = np.array([0.7, 2.0, 3.0], dtype=np.float64)
    fix0 = np.array([0.4], dtype=np.float64)
    w = np.array([0.8, -1.1, 0.6, 1.5], dtype=np.float64)

    def loss(params: tuple[Any, Any, Any, Any, Any]) -> Any:
        p_in, q_in, lx_in, ux_in, f_in = params
        lx_full = np.concatenate([lx_in, f_in])
        ux_full = np.concatenate([ux_in, f_in])
        x = qp_solve(p_in, q_in, lx=lx_full, ux=ux_full)
        return 0.5 * np.sum((x - w) ** 2)

    check_grad(loss, pg.grad(loss), (p0, q0, lx0, ux0, fix0), eps=1e-6, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("ruiz_iters", [0, 5])
def test_dense_mixed_eq_ineq_box_gradcheck_and_vjp(ruiz_iters: int) -> None:
    p0 = np.array(
        [
            [5.0, 0.6, -0.4, 0.2, 0.1],
            [0.6, 4.0, 0.3, -0.2, 0.0],
            [-0.4, 0.3, 3.5, 0.5, -0.3],
            [0.2, -0.2, 0.5, 3.0, 0.4],
            [0.1, 0.0, -0.3, 0.4, 2.5],
        ],
        dtype=np.float64,
    )
    q0 = np.array([-9.0, 8.0, -4.0, 6.0, -1.0], dtype=np.float64)
    a0 = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0],
            [0.5, -0.3, 1.0, 0.2, 0.0],
            [0.0, 0.4, -0.5, 1.0, 0.6],
            [0.2, 0.2, 0.2, 0.2, 1.0],
        ],
        dtype=np.float64,
    )
    b_eq0 = np.array([0.8], dtype=np.float64)
    l_in0 = np.array([-4.0, -0.3, -10.0], dtype=np.float64)
    u_in0 = np.array([0.4, 4.0, 10.0], dtype=np.float64)
    lx0 = np.array([-3.0, -0.6, -3.0, -0.5, -3.0], dtype=np.float64)
    ux0 = np.array([0.9, 3.0, 3.0, 3.0, 3.0], dtype=np.float64)
    w = np.array([1.1, -0.4, 0.7, -0.9, 0.5], dtype=np.float64)

    def loss(params: tuple[Any, ...]) -> Any:
        p_in, q_in, a_in, b_in, li_in, ui_in, lx_in, ux_in = params
        l_full = np.concatenate([b_in, li_in])
        u_full = np.concatenate([b_in, ui_in])
        x = qp_solve(p_in, q_in, a_in, l_full, u_full, lx_in, ux_in, ruiz_iters=ruiz_iters)
        return 0.5 * np.sum((x - w) ** 2)

    params0 = (p0, q0, a0, b_eq0, l_in0, u_in0, lx0, ux0)
    vg_fn = pg.value_and_grad(loss)
    val, grads = vg_fn(params0)
    assert np.isfinite(float(val))
    check_grad(loss, pg.grad(loss), params0, eps=1e-6, rtol=1e-5, atol=1e-6)
    out_p, pullback = pg.vjp(loss, params0)
    np.testing.assert_allclose(out_p, val, rtol=1e-12, atol=1e-12)
    (vjp_grads,) = pullback(np.asarray(1.0, dtype=np.float64))
    for g_vg, g_vjp in zip(grads, vjp_grads):
        np.testing.assert_allclose(g_vg, g_vjp, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("ruiz_iters", [0, 5])
def test_sparse_mixed_qp_gradcheck_and_dense_parity(ruiz_iters: int) -> None:
    p0 = np.array(
        [
            [5.0, 0.6, 0.0, 0.2, 0.0],
            [0.6, 4.0, 0.3, 0.0, 0.0],
            [0.0, 0.3, 3.5, 0.5, -0.3],
            [0.2, 0.0, 0.5, 3.0, 0.4],
            [0.0, 0.0, -0.3, 0.4, 2.5],
        ],
        dtype=np.float64,
    )
    q0 = np.array([-9.0, 8.0, -4.0, 6.0, -1.0], dtype=np.float64)
    a0 = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0],
            [0.5, 0.0, 1.0, 0.2, 0.0],
            [0.0, 0.4, -0.5, 1.0, 0.0],
            [0.0, 0.2, 0.0, 0.2, 1.0],
        ],
        dtype=np.float64,
    )
    p_ap, p_ai, p_ax0, a_ap, a_ai, a_ax0 = _to_sparse_qp(p0, a0)
    b_eq0 = np.array([0.8], dtype=np.float64)
    l_in0 = np.array([-4.0, -0.3, -10.0], dtype=np.float64)
    u_in0 = np.array([0.4, 4.0, 10.0], dtype=np.float64)
    lx0 = np.array([-3.0, -0.6, -3.0, -0.5, -3.0], dtype=np.float64)
    ux0 = np.array([0.9, 3.0, 3.0, 3.0, 3.0], dtype=np.float64)
    w = np.array([1.1, -0.4, 0.7, -0.9, 0.5], dtype=np.float64)
    n, m = 5, 4

    def loss_sparse(params: tuple[Any, ...]) -> Any:
        pax_in, q_in, aax_in, b_in, li_in, ui_in, lx_in, ux_in = params
        l_full = np.concatenate([b_in, li_in])
        u_full = np.concatenate([b_in, ui_in])
        x = qp_solve_sparse(
            p_ap, p_ai, pax_in, q_in, a_ap, a_ai, aax_in,
            l_full, u_full, lx_in, ux_in, n=n, m=m, ruiz_iters=ruiz_iters,
        )
        return 0.5 * np.sum((x - w) ** 2)

    params_sp = (p_ax0, q0, a_ax0, b_eq0, l_in0, u_in0, lx0, ux0)
    g_sp = pg.grad(loss_sparse)
    check_grad(loss_sparse, g_sp, params_sp, eps=1e-6, rtol=1e-5, atol=1e-6)

    def loss_dense_q(q_in: Any) -> Any:
        l_full = np.concatenate([b_eq0, l_in0])
        u_full = np.concatenate([b_eq0, u_in0])
        x = qp_solve(p0, q_in, a0, l_full, u_full, lx0, ux0, ruiz_iters=ruiz_iters)
        return 0.5 * np.sum((x - w) ** 2)

    g_q_dense = pg.grad(loss_dense_q)(q0)
    g_q_sparse = g_sp(params_sp)[1]
    np.testing.assert_allclose(g_q_sparse, g_q_dense, rtol=1e-7, atol=1e-7)


def test_zero_refactorization_and_multi_qp_graph() -> None:
    rng = np.random.default_rng(107)
    n, m = 4, 2
    p0 = _make_spd(rng, n)
    q0 = rng.standard_normal(n)
    a0 = rng.standard_normal((m, n))
    l0 = np.array([-0.5, -10.0], dtype=np.float64)
    u0 = np.array([0.2, 10.0], dtype=np.float64)
    lx0 = np.full(n, -1.0, dtype=np.float64)
    ux0 = np.full(n, 1.0, dtype=np.float64)
    p_ap, p_ai, p_ax0, a_ap, a_ai, a_ax0 = _to_sparse_qp(p0, a0)

    def dual_qp_loss(q_in: Any) -> Any:
        x1 = qp_solve(p0, q_in, a0, l0, u0, lx0, ux0)
        x2 = qp_solve(p0, 0.5 * q_in + 0.1, a0, l0, u0, lx0, ux0)
        xs = qp_solve_sparse(
            p_ap, p_ai, p_ax0, q_in, a_ap, a_ai, a_ax0, l0, u0, lx0, ux0, n=n, m=m
        )
        return 0.5 * np.sum((x1 - x2) ** 2) + 0.5 * np.sum(xs * xs)

    s_before = qp_diff_stats()
    assert isinstance(s_before, QPDiffStats)
    g_fn = pg.grad(dual_qp_loss)
    g_val = g_fn(q0)
    s_after = qp_diff_stats()

    assert np.all(np.isfinite(g_val))
    assert s_after.forward_solves - s_before.forward_solves == 3
    assert s_after.backward_solves - s_before.backward_solves == 3
    assert s_after.factor_cache_hits - s_before.factor_cache_hits == 3
    assert s_after.triangular_solves > s_before.triangular_solves
    assert s_after.refactorizations == 0
    check_grad(dual_qp_loss, g_fn, q0, eps=1e-6, rtol=1e-5, atol=1e-6)


def test_bilevel_optimization_lbfgs_dense_and_sparse() -> None:
    p0 = np.array([[3.0, 0.4, 0.0], [0.4, 2.5, -0.3], [0.0, -0.3, 2.0]], dtype=np.float64)
    a0 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    l0 = np.array([-2.0, -2.0], dtype=np.float64)
    u0 = np.array([1.0, 1.2], dtype=np.float64)
    lx0 = np.array([-1.5, -1.5, -1.5], dtype=np.float64)
    ux0 = np.array([1.5, 1.5, 1.5], dtype=np.float64)
    x_target = np.array([0.6, 0.4, 0.5], dtype=np.float64)
    assert np.all(a0 @ x_target <= u0 + 1e-12) and np.all(a0 @ x_target >= l0 - 1e-12)

    def outer_dense(theta: Any) -> Any:
        x_star = qp_solve(p0, theta, a0, l0, u0, lx0, ux0)
        return 0.5 * np.sum((x_star - x_target) ** 2)

    s0 = qp_diff_stats()
    theta0 = np.array([-2.5, -1.5, -0.2], dtype=np.float64)
    solver_d = pg.LBFGS(
        outer_dense,
        options=pg.SolverOptions(max_iter=40, tol=1e-8, gtol=1e-8, backend="llvm"),
    )
    res_d = solver_d.run(theta0)
    assert res_d.converged
    assert res_d.execution_mode == "native_fused"
    assert res_d.ffi_calls == 1
    assert res_d.python_callbacks == 0
    assert res_d.value < 1e-12
    x_opt_d = qp_solve(p0, res_d.params, a0, l0, u0, lx0, ux0)
    np.testing.assert_allclose(x_opt_d, x_target, rtol=1e-6, atol=1e-6)

    p_ap, p_ai, p_ax0, a_ap, a_ai, a_ax0 = _to_sparse_qp(p0, a0)

    def outer_sparse(theta: Any) -> Any:
        x_star = qp_solve_sparse(
            p_ap, p_ai, p_ax0, theta, a_ap, a_ai, a_ax0, l0, u0, lx0, ux0, n=3, m=2
        )
        return 0.5 * np.sum((x_star - x_target) ** 2)

    solver_s = pg.LBFGS(
        outer_sparse,
        options=pg.SolverOptions(max_iter=40, tol=1e-8, gtol=1e-8, backend="llvm"),
    )
    res_s = solver_s.run(theta0)
    s1 = qp_diff_stats()
    assert res_s.converged
    assert res_s.execution_mode == "native_fused"
    assert res_s.ffi_calls == 1
    assert res_s.python_callbacks == 0
    assert res_s.value < 1e-12
    x_opt_s = qp_solve_sparse(
        p_ap, p_ai, p_ax0, res_s.params, a_ap, a_ai, a_ax0, l0, u0, lx0, ux0, n=3, m=2
    )
    np.testing.assert_allclose(x_opt_s, x_target, rtol=1e-6, atol=1e-6)
    assert s1.refactorizations == 0 and s1.backward_solves > s0.backward_solves


def test_float32_sparse_m0_and_fail_fast_contracts() -> None:
    p32 = np.array([[3.0, 0.5], [0.5, 2.0]], dtype=np.float32)
    q32 = np.array([-2.0, 1.0], dtype=np.float32)
    x32 = qp_solve(p32, q32, eps_abs=1e-5, eps_rel=1e-5)
    np.testing.assert_allclose(x32, -np.linalg.solve(p32, q32), rtol=1e-4, atol=1e-4)
    g32 = pg.grad(lambda q_in: 0.5 * np.sum(qp_solve(p32, q_in, eps_abs=1e-5, eps_rel=1e-5) ** 2))
    grad_q32 = g32(q32)
    expected_g32 = -np.linalg.solve(p32, -np.linalg.solve(p32, q32))
    np.testing.assert_allclose(grad_q32, expected_g32, rtol=1e-3, atol=1e-3)

    p_ap = np.array([0, 1, 3], dtype=np.int64)
    p_ai = np.array([0, 0, 1], dtype=np.int64)
    p_ax = np.array([3.0, 0.5, 2.0], dtype=np.float64)
    a_ap = np.array([0, 0, 0], dtype=np.int64)
    a_ai = np.empty(0, dtype=np.int64)
    a_ax = np.empty(0, dtype=np.float64)
    q64 = np.array([-2.0, 1.0], dtype=np.float64)
    x_m0 = qp_solve_sparse(p_ap, p_ai, p_ax, q64, a_ap, a_ai, a_ax, n=2, m=0)
    np.testing.assert_allclose(x_m0, -np.linalg.solve(p32.astype(np.float64), q64), atol=1e-9)

    with pytest.raises(PDGCShapeError):
        qp_solve(p32.astype(np.float64), q64, None, np.zeros(1), np.ones(1))
    with pytest.raises(PDGCTypeError):
        qp_solve(p32, q64)
    with pytest.raises(PDGCBoundsError):
        qp_solve(p32.astype(np.float64), q64, lx=np.array([2.0, 0.0]), ux=np.array([1.0, 1.0]))
    with pytest.raises(PDGCError):
        qp_solve(
            p32.astype(np.float64),
            q64,
            np.array([[1.0, 0.0], [1.0, 0.0]]),
            np.array([2.0, -5.0]),
            np.array([3.0, 0.0]),
        )
