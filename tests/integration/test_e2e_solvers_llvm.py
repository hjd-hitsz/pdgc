from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import optimize as sp_opt

import vectro as vt


def _pure_rosenbrock(x: np.ndarray) -> Any:
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def test_e2e_lbfgs_lbfgsb_bfgs_newton_cg_llvm_zero_callbacks() -> None:
    x0 = np.array([-1.2, 1.0, -1.2, 1.0], dtype=np.float64)
    ref = sp_opt.minimize(lambda v: float(_pure_rosenbrock(v)), x0, method="L-BFGS-B")
    opts = vt.SolverOptions(max_iter=500, tol=1e-7, gtol=1e-7, backend="llvm")

    lbfgs_s = vt.LBFGS(_pure_rosenbrock, history_size=12, options=opts)
    res_lbfgs = lbfgs_s.run(x0)
    assert res_lbfgs.converged
    assert res_lbfgs.python_callbacks == 0
    assert all(p.native_runner is not None for p in lbfgs_s.cache.values())
    assert np.allclose(res_lbfgs.params, ref.x, atol=1e-4)

    lb = np.array([-0.5, -0.5, 0.2, -0.5], dtype=np.float64)
    ub = np.array([0.8, 0.7, 0.9, 0.6], dtype=np.float64)
    ref_b = sp_opt.minimize(
        lambda v: float(_pure_rosenbrock(v)), x0, method="L-BFGS-B", bounds=list(zip(lb, ub))
    )
    lbfgsb_s = vt.LBFGSB(_pure_rosenbrock, bounds=(lb, ub), options=opts)
    res_lbfgsb = lbfgsb_s.run(x0)
    assert res_lbfgsb.converged
    assert res_lbfgsb.python_callbacks == 0
    assert all(p.native_runner is not None for p in lbfgsb_s.cache.values())
    assert np.all(res_lbfgsb.params >= lb - 1e-12) and np.all(res_lbfgsb.params <= ub + 1e-12)
    assert np.allclose(res_lbfgsb.params, ref_b.x, atol=1e-3)

    res_bfgs = vt.BFGS(_pure_rosenbrock, options=opts).run(x0)
    assert res_bfgs.converged
    assert res_bfgs.python_callbacks == 0
    assert np.allclose(res_bfgs.params, np.ones(4), atol=1e-4)

    res_dn = vt.DenseNewton(_pure_rosenbrock, options=opts).run(x0)
    assert res_dn.converged
    assert res_dn.python_callbacks == 0
    assert np.allclose(res_dn.params, np.ones(4), atol=1e-5)

    ncg_s = vt.NewtonCG(_pure_rosenbrock, options=opts)
    res_ncg = ncg_s.run(x0)
    assert res_ncg.converged
    assert res_ncg.python_callbacks == 0
    assert all(p.native_runner is not None for p in ncg_s.cache.values())
    assert np.allclose(res_ncg.params, np.ones(4), atol=1e-5)

    def nonconvex(x: np.ndarray) -> np.ndarray:
        return (x[0] ** 2 - 1.0) ** 2 + (x[1] - 0.5) ** 2

    res_tr = vt.TrustRegionNewtonCG(
        nonconvex, options=vt.SolverOptions(max_iter=100, tol=1e-8, gtol=1e-8, backend="llvm")
    ).run(np.array([0.05, -2.0]))
    assert res_tr.converged
    assert res_tr.python_callbacks == 0
    assert np.isclose(abs(res_tr.params[0]), 1.0, atol=1e-5)
    assert np.isclose(res_tr.params[1], 0.5, atol=1e-5)


def test_e2e_dynamic_polymorphism_lbfgs_newton_cg_batched_solvers() -> None:
    def dyn_quad(x: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
        diff = x - target
        return 0.5 * np.sum(weights * diff * diff) + 0.05 * np.sum(diff**4)

    opts = vt.SolverOptions(max_iter=150, tol=1e-8, gtol=1e-8, backend="llvm")
    lbfgs_dyn = vt.LBFGS(dyn_quad, options=opts)
    ncg_dyn = vt.NewtonCG(dyn_quad, options=opts)

    rng = np.random.default_rng(314)
    for n_len in (4, 16, 64, 0):
        x0 = np.zeros((n_len, 3), dtype=np.float64)
        tgt = rng.uniform(-2.0, 2.0, size=(n_len, 3))
        w = rng.uniform(1.0, 4.0, size=(n_len, 3))

        r_lb = lbfgs_dyn.run(x0, tgt, w)
        assert r_lb.converged
        assert r_lb.python_callbacks == 0
        assert r_lb.compile_count == 1
        if n_len > 0:
            assert np.allclose(r_lb.params, tgt, atol=1e-5)

        r_nc = ncg_dyn.run(x0, tgt, w)
        assert r_nc.converged
        assert r_nc.python_callbacks == 0
        assert r_nc.compile_count == 1
        if n_len > 0:
            assert np.allclose(r_nc.params, tgt, atol=1e-6)

    assert lbfgs_dyn.cache.stats.compiles == 1
    assert ncg_dyn.cache.stats.compiles == 1
    assert all(p.native_runner is not None for p in lbfgs_dyn.cache.values())
    assert all(p.native_runner is not None for p in ncg_dyn.cache.values())

    def batched_obj(x: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
        diff = x - target
        return 0.5 * np.sum(weights * diff * diff, axis=1) + 0.05 * np.sum(diff**4, axis=1)

    b_bfgs = vt.BatchedBFGS(batched_obj, options=opts)
    b_newton = vt.BatchedNewton(batched_obj, options=opts)
    for batch in (1, 16, 64, 0):
        x0 = rng.normal(size=(batch, 3))
        tgt = rng.uniform(-1.5, 1.5, size=(batch, 3))
        w = rng.uniform(1.0, 3.0, size=(batch, 3))

        rb = b_bfgs.run(x0, tgt, w)
        assert rb.converged
        assert rb.python_callbacks == 0
        assert rb.compile_count == 1
        if batch > 0:
            assert np.allclose(rb.params, tgt, atol=1e-5)

        rn = b_newton.run(x0, tgt, w)
        assert rn.converged
        assert rn.python_callbacks == 0
        assert rn.compile_count == 1
        if batch > 0:
            assert np.allclose(rn.params, tgt, atol=1e-6)

    assert b_bfgs.cache.stats.compiles == 1
    assert b_newton.cache.stats.compiles == 1
    assert all(p.native_runner is not None for p in b_newton.cache.values())


@pytest.mark.parametrize("linear_mode", ["dense", "sparse", "cg"])
def test_e2e_gauss_newton_and_lm_llvm_zero_callbacks_and_polymorphic(linear_mode: str) -> None:
    def exp_residual(params: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
        return params[0] * np.exp(-params[1] * t) + params[2] - y

    truth = np.array([2.5, 1.3, 0.5], dtype=np.float64)
    x0 = np.array([1.0, 0.5, 0.0], dtype=np.float64)
    opts = vt.SolverOptions(max_iter=100, tol=1e-8, gtol=1e-8, backend="llvm")
    dyn = {1: {0: "M"}, 2: {0: "M"}}

    gn = vt.GaussNewton(exp_residual, linear_solver=linear_mode, dynamic_axes=dyn, options=opts)
    lm = vt.LevenbergMarquardt(
        exp_residual, linear_solver=linear_mode, dynamic_axes=dyn, options=opts
    )

    rng = np.random.default_rng(77)
    for m_samples in (12, 40, 80):
        t = np.linspace(0.0, 4.0, m_samples)
        y = truth[0] * np.exp(-truth[1] * t) + truth[2] + 0.005 * rng.normal(size=m_samples)
        ref = sp_opt.least_squares(exp_residual, x0, args=(t, y))

        r_gn = gn.run(x0, t, y)
        assert r_gn.converged
        assert r_gn.python_callbacks == 0
        assert r_gn.compile_count == 1
        assert np.allclose(r_gn.params, ref.x, atol=1e-5)

        r_lm = lm.run(x0, t, y)
        assert r_lm.converged
        assert r_lm.python_callbacks == 0
        assert r_lm.compile_count == 1
        assert np.allclose(r_lm.params, ref.x, atol=1e-5)

    assert gn.cache.stats.compiles == 1
    assert lm.cache.stats.compiles == 1


def test_e2e_alm_and_sqp_llvm_zero_callbacks_match_scipy_slsqp() -> None:
    def obj(x: np.ndarray) -> np.ndarray:
        return (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2 + 0.5 * (x[2] + 1.0) ** 2

    def eq_c(x: np.ndarray) -> np.ndarray:
        return np.stack([x[0] ** 2 + x[1] ** 2 - 1.0])

    def ineq_c(x: np.ndarray) -> np.ndarray:
        return np.stack([x[0] + x[1] + x[2] - 1.0, -x[0] - 0.5])

    x0 = np.array([0.5, 0.5, 0.0], dtype=np.float64)
    lb = np.array([-2.0, -2.0, -0.4], dtype=np.float64)
    ub = np.array([2.0, 2.0, 2.0], dtype=np.float64)

    ref = sp_opt.minimize(
        lambda v: float(obj(v)),
        x0,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[
            {"type": "eq", "fun": eq_c},
            {"type": "ineq", "fun": lambda v: -ineq_c(v)},
        ],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    assert ref.success

    alm = vt.AugmentedLagrangian(
        obj,
        eq_fun=eq_c,
        ineq_fun=ineq_c,
        bounds=(lb, ub),
        inner_solver="lbfgsb",
        options=vt.SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6, backend="llvm"),
    )
    res_alm = alm.run(x0)
    assert res_alm.converged
    assert res_alm.python_callbacks == 0
    assert all(p.native_runner is not None for p in alm.cache.values())
    assert res_alm.constraint_violation < 1e-5
    assert np.allclose(res_alm.params, ref.x, atol=1e-3)
    assert abs(res_alm.value - float(ref.fun)) < 1e-4

    sqp = vt.SQP(
        obj,
        eq_fun=eq_c,
        ineq_fun=ineq_c,
        bounds=(lb, ub),
        options=vt.SolverOptions(max_iter=80, tol=1e-6, gtol=1e-6, backend="llvm"),
    )
    res_sqp = sqp.run(x0)
    assert res_sqp.converged
    assert res_sqp.python_callbacks == 0
    assert res_sqp.constraint_violation < 1e-6
    assert np.allclose(res_sqp.params, ref.x, atol=1e-4)
    assert abs(res_sqp.value - float(ref.fun)) < 1e-5

    def dyn_obj(x: np.ndarray, a_mat: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
        return 0.5 * np.sum((x - np.array([2.0, 2.0])) ** 2)

    def dyn_ineq(x: np.ndarray, a_mat: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
        return np.matmul(a_mat, x) - b_vec

    alm_dyn = vt.AugmentedLagrangian(
        dyn_obj,
        ineq_fun=dyn_ineq,
        dynamic_axes={1: {0: "M"}, 2: {0: "M"}},
        inner_solver="lbfgs",
        options=vt.SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6, backend="llvm"),
    )
    a1 = np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    b1 = np.array([1.0, 0.8], dtype=np.float64)
    a2 = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    b2 = np.array([1.0, 0.8, 0.9, 1.0], dtype=np.float64)

    r1 = alm_dyn.run(np.zeros(2), a1, b1)
    r2 = alm_dyn.run(np.zeros(2), a2, b2)
    assert r1.converged and r1.python_callbacks == 0 and r1.compile_count == 1
    assert r2.converged and r2.python_callbacks == 0 and r2.compile_count == 1
    assert np.allclose(r1.params, np.array([0.5, 0.5]), atol=1e-3)
    assert np.allclose(r2.params, np.array([0.5, 0.5]), atol=1e-3)
    assert alm_dyn.cache.stats.compiles == 1
    assert all(p.native_runner is not None for p in alm_dyn.cache.values())
