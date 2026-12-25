from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize as sp_opt

from vectro.solvers.base import SolverOptions
from vectro.solvers.constrained import (
    SQP,
    AugmentedLagrangian,
    DefaultQPSubsolver,
    QPResult,
    QPSubproblem,
)


def _nlp_obj(x: np.ndarray) -> float:
    return float((x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2 + 0.5 * (x[2] + 1.0) ** 2)


def _nlp_grad(x: np.ndarray) -> np.ndarray:
    return np.array([2.0 * (x[0] - 2.0), 2.0 * (x[1] - 1.0), x[2] + 1.0])


def _nlp_eq(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] ** 2 + x[1] ** 2 - 1.0])


def _nlp_eq_jac(x: np.ndarray) -> np.ndarray:
    return np.array([[2.0 * x[0], 2.0 * x[1], 0.0]])


def _nlp_ineq(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] + x[1] + x[2] - 1.0, -x[0] - 0.5])


def _nlp_ineq_jac(x: np.ndarray) -> np.ndarray:
    return np.array([[1.0, 1.0, 1.0], [-1.0, 0.0, 0.0]])


def test_alm_and_sqp_nonconvex_nlp_match_scipy_slsqp() -> None:
    x0 = np.array([0.5, 0.5, 0.0])
    lb = np.array([-2.0, -2.0, -0.4])
    ub = np.array([2.0, 2.0, 2.0])

    ref = sp_opt.minimize(
        _nlp_obj,
        x0,
        jac=_nlp_grad,
        method="SLSQP",
        bounds=list(zip(lb, ub)),
        constraints=[
            {"type": "eq", "fun": _nlp_eq, "jac": _nlp_eq_jac},
            {"type": "ineq", "fun": lambda x: -_nlp_ineq(x), "jac": lambda x: -_nlp_ineq_jac(x)},
        ],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    assert ref.success

    alm = AugmentedLagrangian(
        _nlp_obj,
        eq_fun=_nlp_eq,
        ineq_fun=_nlp_ineq,
        bounds=(lb, ub),
        grad_fun=_nlp_grad,
        eq_jac_fun=_nlp_eq_jac,
        ineq_jac_fun=_nlp_ineq_jac,
        inner_solver="lbfgsb",
        options=SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6),
    ).run(x0)
    assert alm.converged
    assert alm.constraint_violation < 1e-5
    assert np.allclose(alm.params, ref.x, atol=1e-3)
    assert abs(alm.value - float(ref.fun)) < 1e-4

    sqp = SQP(
        _nlp_obj,
        eq_fun=_nlp_eq,
        ineq_fun=_nlp_ineq,
        bounds=(lb, ub),
        grad_fun=_nlp_grad,
        eq_jac_fun=_nlp_eq_jac,
        ineq_jac_fun=_nlp_ineq_jac,
        options=SolverOptions(max_iter=80, tol=1e-6, gtol=1e-6),
    ).run(x0)
    assert sqp.converged
    assert sqp.constraint_violation < 1e-6
    assert np.allclose(sqp.params, ref.x, atol=1e-4)
    assert abs(sqp.value - float(ref.fun)) < 1e-5


@pytest.mark.parametrize("inner", ["lbfgs", "lbfgsb", "newton_cg", "trust_region"])
def test_alm_all_inner_solvers_converge(inner: str) -> None:
    def f(x: np.ndarray) -> float:
        return float((x[0] - 1.5) ** 2 + (x[1] - 1.5) ** 2)

    def eq(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] ** 2 + x[1] ** 2 - 1.0])

    def ineq(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] - 0.6])

    x0 = np.array([0.2, 0.8])
    res = AugmentedLagrangian(
        f,
        eq_fun=eq,
        ineq_fun=ineq,
        inner_solver=inner,
        options=SolverOptions(max_iter=35, tol=1e-5, gtol=1e-5, backend="python"),
    ).run(x0)
    assert res.converged
    assert res.constraint_violation < 1e-5
    expected = np.array([0.6, 0.8])
    assert np.allclose(res.params, expected, atol=1e-3)


def test_alm_and_sqp_empty_zero_dim_constraint_channels_and_pytree() -> None:
    def f_tree(p: dict[str, np.ndarray], eq_mask: np.ndarray, ineq_mask: np.ndarray) -> float:
        return float(np.sum((p["x"] - 2.0) ** 2) + np.sum((p["y"] + 1.0) ** 2))

    def eq_dyn(p: dict[str, np.ndarray], eq_mask: np.ndarray, ineq_mask: np.ndarray) -> np.ndarray:
        if eq_mask.shape[0] == 0:
            return np.empty(0, dtype=p["x"].dtype)
        return np.array([float(p["x"][0] + p["y"][0])])

    def ineq_dyn(
        p: dict[str, np.ndarray], eq_mask: np.ndarray, ineq_mask: np.ndarray
    ) -> np.ndarray:
        if ineq_mask.shape[0] == 0:
            return np.empty(0, dtype=p["x"].dtype)
        return np.array([float(p["x"][0] - 1.0)])

    dyn = {1: {0: "Me"}, 2: {0: "Mi"}}
    init = {"x": np.array([0.0]), "y": np.array([0.0])}
    opts = SolverOptions(max_iter=40, tol=1e-5, gtol=1e-5, backend="python")

    alm = AugmentedLagrangian(
        f_tree, eq_fun=eq_dyn, ineq_fun=ineq_dyn, dynamic_axes=dyn, options=opts
    )
    sqp = SQP(f_tree, eq_fun=eq_dyn, ineq_fun=ineq_dyn, dynamic_axes=dyn, options=opts)

    empty = np.empty(0, dtype=np.float64)
    one = np.ones(1, dtype=np.float64)

    r_alm_none = alm.run(init, empty, empty)
    assert r_alm_none.converged
    assert r_alm_none.constraint_violation == 0.0
    assert np.allclose(r_alm_none.params["x"], [2.0], atol=1e-4)
    assert np.allclose(r_alm_none.params["y"], [-1.0], atol=1e-4)

    r_alm_eq_only = alm.run(init, one, empty)
    assert r_alm_eq_only.converged
    assert r_alm_eq_only.constraint_violation < 1e-5
    assert np.allclose(r_alm_eq_only.params["x"], [1.5], atol=1e-3)
    assert np.allclose(r_alm_eq_only.params["y"], [-1.5], atol=1e-3)
    assert r_alm_eq_only.compile_count == 1

    r_alm_ineq_only = alm.run(init, empty, one)
    assert r_alm_ineq_only.converged
    assert r_alm_ineq_only.constraint_violation < 1e-5
    assert np.allclose(r_alm_ineq_only.params["x"], [1.0], atol=1e-3)
    assert np.allclose(r_alm_ineq_only.params["y"], [-1.0], atol=1e-3)
    assert r_alm_ineq_only.compile_count == 1

    r_sqp_none = sqp.run(init, empty, empty)
    assert r_sqp_none.converged
    assert np.allclose(r_sqp_none.params["x"], [2.0], atol=1e-4)

    r_sqp_eq = sqp.run(init, one, empty)
    assert r_sqp_eq.converged and r_sqp_eq.compile_count == 1
    assert np.allclose(r_sqp_eq.params["x"], [1.5], atol=1e-4)

    r_sqp_ineq = sqp.run(init, empty, one)
    assert r_sqp_ineq.converged and r_sqp_ineq.compile_count == 1
    assert np.allclose(r_sqp_ineq.params["x"], [1.0], atol=1e-4)


def test_sqp_pluggable_qp_subsolver_and_rosenbrock_disk() -> None:
    calls: list[int] = []
    inner_qp = DefaultQPSubsolver()

    class CountingQPSubsolver:
        def solve(self, problem: QPSubproblem) -> QPResult:
            calls.append(problem.g.size)
            return inner_qp.solve(problem)

    def rosen2(x: np.ndarray) -> float:
        return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)

    def g_rosen2(x: np.ndarray) -> np.ndarray:
        return np.array(
            [
                -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2),
                200.0 * (x[1] - x[0] ** 2),
            ]
        )

    def disk_ineq(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] ** 2 + x[1] ** 2 - 1.0])

    def disk_jac(x: np.ndarray) -> np.ndarray:
        return np.array([[2.0 * x[0], 2.0 * x[1]]])

    x0 = np.array([-0.5, 0.5])
    ref = sp_opt.minimize(
        rosen2,
        x0,
        jac=g_rosen2,
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda x: -disk_ineq(x), "jac": lambda x: -disk_jac(x)}
        ],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    assert ref.success

    res = SQP(
        rosen2,
        ineq_fun=disk_ineq,
        grad_fun=g_rosen2,
        ineq_jac_fun=disk_jac,
        qp_subsolver=CountingQPSubsolver(),
        options=SolverOptions(max_iter=120, tol=1e-6, gtol=1e-6),
    ).run(x0)
    assert res.converged
    assert len(calls) == res.num_iters and len(calls) > 0
    assert res.constraint_violation < 1e-6
    assert np.allclose(res.params, ref.x, atol=1e-4)
