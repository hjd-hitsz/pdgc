from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse as sp_sparse

from vectro.solvers.line_search import (
    armijo_backtracking,
    batched_armijo_backtracking,
    steihaug_toint_cg,
    strong_wolfe_line_search,
    update_trust_region_radius,
)
from vectro.solvers.linear import (
    CGLinearSolver,
    DenseLinearSolver,
    LinearSolveResult,
    LinearSolverRegistry,
    SparseLinearSolver,
)


def test_armijo_backtracking_unconstrained_and_boxed() -> None:
    def f(x: np.ndarray) -> float:
        return float(0.5 * np.dot(x - np.array([2.0, -1.0]), x - np.array([2.0, -1.0])))

    x0 = np.array([0.0, 0.0])
    g0 = x0 - np.array([2.0, -1.0])
    res = armijo_backtracking(f, x0, f(x0), g0, -g0)
    assert res.success
    assert res.value < f(x0)
    assert np.allclose(res.x, np.array([2.0, -1.0]))

    lb = np.array([-0.5, -0.5])
    ub = np.array([0.5, 0.5])
    res_box = armijo_backtracking(f, x0, f(x0), g0, -10.0 * g0, bounds=(lb, ub))
    assert res_box.success
    assert np.all(res_box.x >= lb) and np.all(res_box.x <= ub)
    assert res_box.value < f(x0)

    bad = armijo_backtracking(f, x0, f(x0), g0, g0)
    assert not bad.success


def test_batched_armijo_backtracking_zero_and_nonzero_batch() -> None:
    def f_batch(x: np.ndarray) -> np.ndarray:
        return 0.5 * np.sum((x - 1.5) ** 2, axis=1)

    x_empty = np.empty((0, 3), dtype=np.float64)
    a0, xb0, fb0, nfev0, acc0 = batched_armijo_backtracking(
        f_batch,
        x_empty,
        np.empty(0),
        np.empty((0, 3)),
        np.empty((0, 3)),
        np.empty(0, dtype=np.bool_),
    )
    assert a0.shape == (0,) and xb0.shape == (0, 3) and fb0.shape == (0,)
    assert nfev0 == 0 and acc0.shape == (0,)

    rng = np.random.default_rng(7)
    x = rng.normal(size=(12, 3))
    f0 = f_batch(x)
    g0 = x - 1.5
    p = -2.0 * g0
    active = np.ones(12, dtype=np.bool_)
    alpha, x_new, f_new, nfev, accepted = batched_armijo_backtracking(
        f_batch, x, f0, g0, p, active, bounds=(np.full((12, 3), -1.0), np.full((12, 3), 1.0))
    )
    assert nfev >= 1
    assert np.all(accepted)
    assert np.all(alpha > 0.0)
    assert np.all(f_new < f0)
    assert np.all(x_new <= 1.0) and np.all(x_new >= -1.0)


def test_strong_wolfe_line_search_conditions() -> None:
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        val = float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)
        g0 = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2)
        g1 = 200.0 * (x[1] - x[0] ** 2)
        return val, np.array([g0, g1], dtype=np.float64)

    x0 = np.array([-1.2, 1.0])
    f0, g0 = fg(x0)
    p = -g0 / np.linalg.norm(g0)
    res = strong_wolfe_line_search(fg, x0, f0, g0, p, c1=1e-4, c2=0.9)
    assert res.success
    assert res.grad is not None
    dg0 = float(np.dot(g0, p))
    dg1 = float(np.dot(res.grad, p))
    assert res.value <= f0 + 1e-4 * res.alpha * dg0 + 1e-12
    assert abs(dg1) <= 0.9 * abs(dg0) + 1e-12


def test_steihaug_toint_cg_spd_boundary_and_negative_curvature() -> None:
    h_spd = np.array([[4.0, 1.0], [1.0, 3.0]])
    g = np.array([2.0, -1.0])
    exact = np.linalg.solve(h_spd, -g)

    tr_int = steihaug_toint_cg(g, lambda v: h_spd @ v, radius=10.0, tol=1e-12)
    assert not tr_int.hit_boundary
    assert not tr_int.negative_curvature
    assert np.allclose(tr_int.step, exact, atol=1e-10)
    assert tr_int.pred_reduction > 0.0

    tr_bnd = steihaug_toint_cg(g, lambda v: h_spd @ v, radius=0.1, tol=1e-12)
    assert tr_bnd.hit_boundary
    assert not tr_bnd.negative_curvature
    assert np.isclose(np.linalg.norm(tr_bnd.step), 0.1, atol=1e-10)

    h_indef = np.array([[-2.0, 0.0], [0.0, 3.0]])
    tr_neg = steihaug_toint_cg(np.array([1.0, 0.5]), lambda v: h_indef @ v, radius=0.5)
    assert tr_neg.hit_boundary
    assert tr_neg.negative_curvature
    assert np.isclose(np.linalg.norm(tr_neg.step), 0.5, atol=1e-10)
    assert tr_neg.pred_reduction > 0.0

    rho, r_up, acc_up = update_trust_region_radius(1.0, 0.9, 1.0, True)
    assert np.isclose(rho, 0.9) and acc_up and np.isclose(r_up, 2.0)
    _, r_down, acc_down = update_trust_region_radius(1.0, -0.1, 1.0, False)
    assert not acc_down and np.isclose(r_down, 0.25)


def test_linear_solvers_registry_cg_dense_batched_sparse() -> None:
    avail = LinearSolverRegistry.available()
    for name in ("cg", "pcg", "dense", "cholesky", "lu", "sparse"):
        assert name in avail

    class CustomSolver:
        def solve(self, operator, rhs, *, x0=None, tol=1e-8, max_iter=None, preconditioner=None):
            sol = np.linalg.solve(np.asarray(operator), np.asarray(rhs))
            return LinearSolveResult(sol, True, 1, 0.0, 0.0)

    LinearSolverRegistry.register("test_custom_lin", CustomSolver)
    assert LinearSolverRegistry.has("test_custom_lin")
    with pytest.raises(ValueError):
        LinearSolverRegistry.create("nonexistent_solver_xyz")

    rng = np.random.default_rng(42)
    m = rng.normal(size=(8, 8))
    a_spd = m.T @ m + 2.0 * np.eye(8)
    b = rng.normal(size=8)
    expected = np.linalg.solve(a_spd, b)

    cg_res = CGLinearSolver().solve(lambda v: a_spd @ v, b, tol=1e-12)
    assert cg_res.converged and np.allclose(cg_res.solution, expected, atol=1e-9)

    diag_inv = 1.0 / np.diag(a_spd)
    pcg_res = CGLinearSolver().solve(
        a_spd, b, tol=1e-12, preconditioner=lambda r: diag_inv * r
    )
    assert pcg_res.converged and np.allclose(pcg_res.solution, expected, atol=1e-9)

    dense_chol = DenseLinearSolver(mode="cholesky").solve(a_spd, b)
    assert dense_chol.converged and np.allclose(dense_chol.solution, expected, atol=1e-12)

    a_indef = np.diag([-5.0, 2.0, 3.0])
    b3 = np.array([1.0, 2.0, 3.0])
    reg_res = DenseLinearSolver(mode="cholesky").solve(a_indef, b3)
    assert reg_res.converged and reg_res.regularization > 5.0
    assert float(np.dot(b3, reg_res.solution)) > 0.0

    a_nonsym = np.array([[3.0, 2.0, -1.0], [1.0, -4.0, 2.0], [2.0, 1.0, 5.0]])
    lu_solver = LinearSolverRegistry.create("lu")
    lu_res = lu_solver.solve(a_nonsym, b3)
    assert lu_res.converged and np.allclose(a_nonsym @ lu_res.solution, b3, atol=1e-12)

    batch_empty = DenseLinearSolver(mode="cholesky").solve_batched(
        np.empty((0, 4, 4)), np.empty((0, 4))
    )
    assert batch_empty.converged and batch_empty.solution.shape == (0, 4)

    mats = rng.normal(size=(16, 4, 4))
    a_batch = np.einsum("bik,bjk->bij", mats, mats) + np.eye(4)[None, :, :]
    b_batch = rng.normal(size=(16, 4))
    res_b = DenseLinearSolver(mode="cholesky").solve_batched(a_batch, b_batch)
    assert res_b.converged
    assert np.allclose(np.einsum("bij,bj->bi", a_batch, res_b.solution), b_batch, atol=1e-10)

    a_batch_mixed = a_batch.copy()
    a_batch_mixed[3] = -np.eye(4)
    res_mixed = DenseLinearSolver(mode="cholesky").solve_batched(a_batch_mixed, b_batch)
    assert res_mixed.converged and res_mixed.regularization > 1.0

    a_sp = sp_sparse.csc_matrix(
        np.diag(np.full(20, 4.0)) - np.diag(np.ones(19), k=1) - np.diag(np.ones(19), k=-1)
    )
    b_sp = rng.normal(size=20)
    sp_res = SparseLinearSolver().solve(a_sp, b_sp)
    assert sp_res.converged and sp_res.residual_norm < 1e-11
