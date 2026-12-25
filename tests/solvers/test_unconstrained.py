from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from scipy import optimize as sp_opt

from vectro.compiler.ir.kernel_ir import BufferSpec, KernelIR
from vectro.compiler.runtime.abi import OracleBundle
from vectro.solvers.base import SolverOptions, SolverStatus
from vectro.solvers.unconstrained import (
    BFGS,
    LBFGS,
    LBFGSB,
    BatchedBFGS,
    BatchedNewton,
    CompiledOracle,
    DenseNewton,
    NativeSolveOutput,
    NewtonCG,
    OracleCompileRequest,
    TrustRegionNewtonCG,
)
from vectro.typing.shapes import HybridShape, SymDim


def _rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def _rosenbrock_grad(x: np.ndarray) -> np.ndarray:
    g = np.zeros_like(x)
    g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return g


def _rosenbrock_hess(x: np.ndarray) -> np.ndarray:
    n = x.size
    h = np.zeros((n, n), dtype=x.dtype)
    for i in range(n - 1):
        h[i, i] += 1200.0 * x[i] ** 2 - 400.0 * x[i + 1] + 2.0
        h[i, i + 1] -= 400.0 * x[i]
        h[i + 1, i] -= 400.0 * x[i]
        h[i + 1, i + 1] += 200.0
    return h


def _rosenbrock_hvp(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _rosenbrock_hess(x) @ v


@pytest.mark.parametrize("dim", [2, 20, 100])
def test_lbfgs_rosenbrock_matches_scipy(dim: int) -> None:
    x0 = np.full(dim, -1.2, dtype=np.float64)
    x0[1::2] = 1.0
    ref = sp_opt.minimize(_rosenbrock, x0, jac=_rosenbrock_grad, method="L-BFGS-B")
    solver = LBFGS(
        _rosenbrock,
        grad_fun=_rosenbrock_grad,
        history_size=15,
        options=SolverOptions(max_iter=1500, tol=1e-7, gtol=1e-7),
    )
    res = solver.run(x0)
    assert res.converged
    assert res.value < 1e-10
    assert np.allclose(res.params, np.ones(dim), atol=1e-4)
    assert np.allclose(res.params, ref.x, atol=1e-4)


def test_unconstrained_pytree_params_all_solvers() -> None:
    def f_tree(p: dict[str, object]) -> float:
        a = np.asarray(p["head"])
        b_pair = p["tail"]
        assert isinstance(b_pair, tuple)
        vec = np.concatenate(
            [a.reshape(-1), np.asarray(b_pair[0]).reshape(-1), np.asarray(b_pair[1]).reshape(-1)]
        )
        return _rosenbrock(vec)

    init = {
        "head": np.array([0.2, 0.5]),
        "tail": (np.array([0.3]), np.array([0.4])),
    }
    opts = SolverOptions(max_iter=300, tol=1e-6, gtol=1e-6, backend="python")
    for solver in (
        LBFGS(f_tree, options=opts),
        BFGS(f_tree, options=opts),
        DenseNewton(f_tree, options=opts),
        NewtonCG(f_tree, options=opts),
        TrustRegionNewtonCG(f_tree, options=opts),
    ):
        res = solver.run(init)
        assert res.converged
        assert isinstance(res.params, dict)
        assert isinstance(res.params["tail"], tuple)
        assert np.allclose(res.params["head"], np.ones(2), atol=1e-3)
        assert np.allclose(res.params["tail"][0], np.ones(1), atol=1e-3)
        assert np.allclose(res.params["tail"][1], np.ones(1), atol=1e-3)


def test_lbfgsb_active_box_bounds_matches_scipy() -> None:
    dim = 12
    x0 = np.zeros(dim, dtype=np.float64)
    lb = np.full(dim, -0.5, dtype=np.float64)
    ub = np.full(dim, 0.7, dtype=np.float64)
    lb[0] = 0.2
    ub[1] = 0.4
    ub[5] = np.inf
    lb[6] = -np.inf

    scipy_bounds = [(float(l), float(u)) for l, u in zip(lb, ub)]
    ref = sp_opt.minimize(
        _rosenbrock, x0, jac=_rosenbrock_grad, method="L-BFGS-B", bounds=scipy_bounds
    )

    solver = LBFGSB(
        _rosenbrock,
        grad_fun=_rosenbrock_grad,
        bounds=(lb, ub),
        options=SolverOptions(max_iter=500, tol=1e-7, gtol=1e-7),
    )
    res = solver.run(x0)
    assert res.converged
    assert np.all(res.params >= lb - 1e-12) and np.all(res.params <= ub + 1e-12)
    assert np.allclose(res.params, ref.x, atol=1e-4)
    assert abs(res.value - float(ref.fun)) < 1e-7

    res_via_lbfgs = LBFGS(
        _rosenbrock,
        grad_fun=_rosenbrock_grad,
        bounds=(lb, ub),
        options=SolverOptions(max_iter=500, tol=1e-7, gtol=1e-7),
    ).run(x0)
    assert res_via_lbfgs.converged
    assert np.allclose(res_via_lbfgs.params, ref.x, atol=1e-4)


def test_newton_variants_saddle_escape_and_analytic_oracles() -> None:
    def f_nc(x: np.ndarray) -> float:
        return float((x[0] ** 2 - 1.0) ** 2 + (x[1] - 0.5) ** 2)

    def g_nc(x: np.ndarray) -> np.ndarray:
        return np.array([4.0 * x[0] * (x[0] ** 2 - 1.0), 2.0 * (x[1] - 0.5)])

    def h_nc(x: np.ndarray) -> np.ndarray:
        return np.array([[12.0 * x[0] ** 2 - 4.0, 0.0], [0.0, 2.0]])

    x0 = np.array([0.05, -2.0])
    opts = SolverOptions(max_iter=100, tol=1e-8, gtol=1e-8)

    dn = DenseNewton(f_nc, grad_fun=g_nc, hess_fun=h_nc, options=opts).run(x0)
    assert dn.converged and dn.value < 1e-12
    assert np.isclose(abs(dn.params[0]), 1.0, atol=1e-5)

    tr = TrustRegionNewtonCG(
        f_nc, grad_fun=g_nc, hvp_fun=lambda x, v: h_nc(x) @ v, options=opts
    ).run(x0)
    assert tr.converged and tr.value < 1e-12
    assert np.isclose(abs(tr.params[0]), 1.0, atol=1e-5)

    ncg = NewtonCG(
        _rosenbrock,
        grad_fun=_rosenbrock_grad,
        hvp_fun=_rosenbrock_hvp,
        options=SolverOptions(max_iter=200, tol=1e-7, gtol=1e-7),
    ).run(np.array([-1.2, 1.0, -1.2, 1.0]))
    assert ncg.converged and np.allclose(ncg.params, np.ones(4), atol=1e-4)


def test_batched_bfgs_and_newton_b_0_1_64_and_poly_cache() -> None:
    def f_batch(x: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
        diff = x - targets
        return 0.5 * np.sum(weights * diff * diff, axis=1) + 0.1 * np.sum(diff**4, axis=1)

    def g_batch(x: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
        diff = x - targets
        return weights * diff + 0.4 * diff**3

    def h_batch(x: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
        diff = x - targets
        diag = weights + 1.2 * diff * diff
        b, n = x.shape
        out = np.zeros((b, n, n), dtype=x.dtype)
        idx = np.arange(n)
        out[:, idx, idx] = diag
        return out

    dyn = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    opts = SolverOptions(max_iter=150, tol=1e-7, gtol=1e-7)
    bfgs = BatchedBFGS(f_batch, grad_fun=g_batch, dynamic_axes=dyn, options=opts)
    newton = BatchedNewton(
        f_batch, grad_fun=g_batch, hess_fun=h_batch, dynamic_axes=dyn, options=opts
    )

    rng = np.random.default_rng(123)
    for b_size in (1, 64, 0):
        x0 = rng.normal(size=(b_size, 4))
        tgt = rng.uniform(-2.0, 2.0, size=(b_size, 4))
        w = rng.uniform(0.5, 3.0, size=(b_size, 4))

        r_bfgs = bfgs.run(x0, tgt, w)
        assert r_bfgs.converged
        assert r_bfgs.params.shape == (b_size, 4)
        assert r_bfgs.compile_count == 1
        if b_size > 0:
            assert np.allclose(r_bfgs.params, tgt, atol=1e-5)

        r_newton = newton.run(x0, tgt, w)
        assert r_newton.converged
        assert r_newton.params.shape == (b_size, 4)
        assert r_newton.compile_count == 1
        if b_size > 0:
            assert np.allclose(r_newton.params, tgt, atol=1e-6)

    assert bfgs.cache.stats.compiles == 1
    assert bfgs.cache.stats.hits == 2
    assert newton.cache.stats.compiles == 1
    assert newton.cache.stats.hits == 2


def test_batched_solvers_pytree_fd_and_bounds() -> None:
    def f_tree(p: dict[str, np.ndarray]) -> np.ndarray:
        return 0.5 * np.sum((p["u"] - 1.0) ** 2, axis=1) + 0.5 * np.sum((p["v"] + 1.0) ** 2, axis=1)

    init = {"u": np.zeros((8, 2)), "v": np.zeros((8, 2))}
    bounds = ({"u": -0.5, "v": -0.4}, {"u": 0.6, "v": 0.5})
    res = BatchedBFGS(
        f_tree, bounds=bounds, options=SolverOptions(max_iter=80, tol=1e-6, gtol=1e-6)
    ).run(init)
    assert res.converged
    assert np.allclose(res.params["u"], 0.6, atol=1e-4)
    assert np.allclose(res.params["v"], -0.4, atol=1e-4)


def test_oracle_compiler_native_runner_and_compiled_kernel_hooks() -> None:
    compile_requests: list[OracleCompileRequest] = []

    def native_compiler(req: OracleCompileRequest) -> CompiledOracle:
        compile_requests.append(req)
        bundle = OracleBundle(
            flat_layout=req.flat_layout,
            sym_dims=req.sym_dims,
            param_specs=req.param_specs,
            backend="llvm",
        )

        def runner(
            x0_flat: np.ndarray,
            extra_args: tuple[np.ndarray, ...],
            dim_values: dict[SymDim, int],
            bounds_flat: tuple[np.ndarray, np.ndarray] | None,
            options: SolverOptions,
        ) -> NativeSolveOutput:
            target = extra_args[0].reshape(-1)
            sol = target.copy()
            if bounds_flat is not None:
                sol = np.minimum(np.maximum(sol, bounds_flat[0]), bounds_flat[1])
            return NativeSolveOutput(
                x_flat=sol,
                value=0.0,
                grad_norm=0.0,
                constraint_violation=0.0,
                num_iters=1,
                num_fev=1,
                status=SolverStatus.CONVERGED,
                converged=True,
                python_callbacks=0,
            )

        return CompiledOracle(bundle=bundle, native_runner=runner)

    def obj(x: np.ndarray, target: np.ndarray) -> float:
        return float(0.5 * np.sum((x - target) ** 2))

    solver = LBFGS(
        obj,
        dynamic_axes={0: {0: "N"}, 1: {0: "N"}},
        oracle_compiler=native_compiler,
        options=SolverOptions(backend="llvm"),
    )
    solver.compile(np.zeros((4, 2)), np.ones((4, 2)))
    r1 = solver.run(np.zeros((4, 2)), np.full((4, 2), 3.0))
    r2 = solver.run(np.zeros((9, 2)), np.full((9, 2), -2.0))
    assert r1.converged and r1.python_callbacks == 0 and r1.compile_count == 1
    assert np.allclose(r1.params, 3.0)
    assert r2.converged and r2.python_callbacks == 0 and r2.compile_count == 1
    assert np.allclose(r2.params, -2.0)
    assert len(compile_requests) == 1

    r3 = solver.run(np.zeros((4, 3)), np.full((4, 3), 1.5))
    assert r3.compile_count == 2
    assert len(compile_requests) == 2

    class MockFGKernel:
        def __init__(self, sym_n: SymDim) -> None:
            f64 = np.dtype(np.float64)
            self.name = "mock_fg"
            self.fn_address = 0
            self.llvm_ir = None
            self.kernel_ir = KernelIR(
                name="mock_fg",
                sym_dims=(sym_n,),
                inputs=(
                    BufferSpec("x", HybridShape((sym_n, 2)), f64),
                    BufferSpec("t", HybridShape((sym_n, 2)), f64),
                ),
                outputs=(
                    BufferSpec("f", HybridShape(()), f64),
                    BufferSpec("g", HybridShape((sym_n, 2)), f64),
                ),
            )

        def call(
            self,
            inputs: Sequence[np.ndarray],
            dim_values: dict[SymDim, int],
            outputs: Sequence[np.ndarray] | None = None,
        ) -> tuple[np.ndarray, ...]:
            diff = inputs[0] - inputs[1]
            return (np.array(0.5 * np.sum(diff * diff)), diff.copy())

    def kernel_compiler(req: OracleCompileRequest) -> OracleBundle:
        return OracleBundle(
            flat_layout=req.flat_layout,
            sym_dims=req.sym_dims,
            param_specs=req.param_specs,
            backend="interpreter",
            fg_kernel=MockFGKernel(req.sym_dims[0]),
        )

    k_solver = LBFGS(
        obj,
        dynamic_axes={0: {0: "N"}, 1: {0: "N"}},
        oracle_compiler=kernel_compiler,
        options=SolverOptions(backend="interpreter", tol=1e-8, gtol=1e-8),
    )
    kr = k_solver.run(np.zeros((5, 2)), np.full((5, 2), 2.5))
    assert kr.converged
    assert kr.python_callbacks == 0
    assert np.allclose(kr.params, 2.5, atol=1e-6)
