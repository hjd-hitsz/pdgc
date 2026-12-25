from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import pdgc as pg


def _all_solvers() -> list[type[Any]]:
    return [
        pg.LBFGS,
        pg.LBFGSB,
        pg.BFGS,
        pg.BatchedBFGS,
        pg.DenseNewton,
        pg.BatchedNewton,
        pg.NewtonCG,
        pg.TrustRegionNewtonCG,
        pg.GaussNewton,
        pg.LevenbergMarquardt,
        pg.AugmentedLagrangian,
        pg.SQP,
    ]


def _quad(x: Any) -> Any:
    return 0.5 * np.sum(x * x)


@pytest.mark.parametrize("solver_cls", _all_solvers())
def test_all_solvers_accept_direct_option_kwargs(solver_cls: type[Any]) -> None:
    solver = solver_cls(
        _quad,
        max_iter=12,
        tol=1e-4,
        gtol=2e-4,
        xtol=3e-5,
        ftol=4e-6,
        backend="interpreter",
    )
    assert solver.options == pg.SolverOptions(
        max_iter=12,
        tol=1e-4,
        gtol=2e-4,
        xtol=3e-5,
        ftol=4e-6,
        backend="interpreter",
    )


def test_direct_option_tol_maps_to_gtol_and_conflicts_fail_fast() -> None:
    solver = pg.LBFGS(_quad, max_iter=20, tol=1e-4)
    assert solver.options.max_iter == 20
    assert solver.options.tol == 1e-4
    assert solver.options.gtol == 1e-4
    assert solver.options.xtol == pg.SolverOptions().xtol
    assert solver.options.ftol == pg.SolverOptions().ftol
    assert solver.options.backend == "llvm"

    solver2 = pg.LBFGS(_quad, tol=1e-4, gtol=1e-2)
    assert solver2.options.tol == 1e-4
    assert solver2.options.gtol == 1e-2

    conflict_calls: list[dict[str, Any]] = [
        {"max_iter": 5},
        {"tol": 1e-4},
        {"gtol": 1e-4},
        {"xtol": 1e-4},
        {"ftol": 1e-4},
        {"backend": "llvm"},
    ]
    for kw in conflict_calls:
        with pytest.raises(ValueError):
            pg.LBFGS(_quad, options=pg.SolverOptions(), **kw)


def test_lbfgs_direct_kwargs_runs_native_fused() -> None:
    def loss(pts: Any, target: Any) -> Any:
        diff = pts - target
        return 0.5 * np.sum(diff * diff)

    solver = pg.LBFGS(
        loss,
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
        max_iter=60,
        tol=1e-8,
        backend="llvm",
    )
    target = np.array([[1.0, 2.0], [3.0, -1.0]])
    res = solver.run(np.zeros_like(target), target)
    assert res.converged
    assert res.execution_mode == "native_fused"
    assert res.ffi_calls == 1
    assert res.python_callbacks == 0
    np.testing.assert_allclose(res.params, target, rtol=1e-6, atol=1e-6)
