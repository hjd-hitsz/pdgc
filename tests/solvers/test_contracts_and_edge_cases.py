from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from vectro.compiler.ir.kernel_ir import BufferSpec, KernelIR
from vectro.compiler.runtime.abi import OracleBundle
from vectro.exceptions import VectroBoundsError, VectroShapeError, VectroTypeError
from vectro.solvers.base import SolverOptions, SolverStatus
from vectro.solvers.constrained import SQP, AugmentedLagrangian
from vectro.solvers.least_squares import GaussNewton, LevenbergMarquardt
from vectro.solvers.unconstrained import (
    LBFGS,
    BatchedBFGS,
    CompiledOracle,
    NativeSolveOutput,
    OracleCompileRequest,
)
from vectro.typing.shapes import HybridShape, SymDim


def test_float32_solvers_preserve_dtype() -> None:
    def quad(x: np.ndarray) -> np.float32:
        return np.float32(0.5 * np.sum((x - np.float32(1.5)) ** 2))

    x0 = np.zeros(4, dtype=np.float32)
    r_lbfgs = LBFGS(
        quad, options=SolverOptions(tol=1e-4, gtol=1e-4, backend="python")
    ).run(x0)
    assert r_lbfgs.converged
    assert r_lbfgs.params.dtype == np.float32
    assert np.allclose(r_lbfgs.params, 1.5, atol=1e-3)

    def quad_batch(x: np.ndarray) -> np.ndarray:
        return 0.5 * np.sum((x - np.float32(2.0)) ** 2, axis=1)

    r_batch = BatchedBFGS(quad_batch, options=SolverOptions(tol=1e-4, gtol=1e-4)).run(
        np.zeros((8, 3), dtype=np.float32)
    )
    assert r_batch.converged
    assert r_batch.params.dtype == np.float32
    assert np.allclose(r_batch.params, 2.0, atol=1e-3)

    def lin_res(x: np.ndarray) -> np.ndarray:
        return x - np.array([1.0, -2.0], dtype=np.float32)

    r_lm = LevenbergMarquardt(lin_res, options=SolverOptions(tol=1e-4, gtol=1e-4)).run(
        np.zeros(2, dtype=np.float32)
    )
    assert r_lm.converged
    assert r_lm.params.dtype == np.float32
    assert np.allclose(r_lm.params, [1.0, -2.0], atol=1e-3)


def test_static_argnums_recompilation_and_fail_fast_contracts() -> None:
    def scaled(x: np.ndarray, scale: float) -> float:
        return float(0.5 * scale * np.sum((x - 1.0) ** 2))

    solver = LBFGS(
        scaled, static_argnums=(1,), options=SolverOptions(tol=1e-7, gtol=1e-7, backend="python")
    )
    r1 = solver.run(np.zeros(3), 2.0)
    r2 = solver.run(np.zeros(3), 2.0)
    assert r1.converged and r2.converged
    assert r1.compile_count == 1 and r2.compile_count == 1
    assert solver.cache.stats.hits == 1

    r3 = solver.run(np.zeros(3), 5.0)
    assert r3.converged and r3.compile_count == 2

    opts_py = SolverOptions(backend="python")
    with pytest.raises(VectroBoundsError):
        LBFGS(lambda x: float(np.sum(x**2)), bounds=(2.0, 1.0), options=opts_py).run(np.zeros(2))

    with pytest.raises(VectroShapeError):
        LBFGS(
            lambda p: float(np.sum(p["a"] ** 2)), bounds=({"b": -1.0}, {"b": 1.0}), options=opts_py
        ).run({"a": np.zeros(2)})

    with pytest.raises(VectroTypeError):
        LBFGS(lambda x: float(np.sum(x**2)), options=opts_py).run(np.zeros(2, dtype=np.int64))

    with pytest.raises(ValueError):
        GaussNewton(lambda x: x, linear_solver="bad_mode")

    with pytest.raises(ValueError):
        AugmentedLagrangian(lambda x: float(np.sum(x**2)), inner_solver="bad_inner")


def test_wave2_gn_kernel_and_alm_kernel_and_native_hooks() -> None:
    class MockGNKernel:
        def __init__(self) -> None:
            f64 = np.dtype(np.float64)
            self.name = "mock_gn"
            self.fn_address = 0
            self.llvm_ir = None
            self.kernel_ir = KernelIR(
                name="mock_gn",
                sym_dims=(),
                inputs=(BufferSpec("x", HybridShape((2,)), f64),),
                outputs=(
                    BufferSpec("r", HybridShape((2,)), f64),
                    BufferSpec("g", HybridShape((2,)), f64),
                    BufferSpec("H", HybridShape((2, 2)), f64),
                ),
            )

        def call(
            self,
            inputs: Sequence[np.ndarray],
            dim_values: dict[SymDim, int],
            outputs: Sequence[np.ndarray] | None = None,
        ) -> tuple[np.ndarray, ...]:
            x = inputs[0]
            r = x - np.array([3.0, -1.0])
            return (r, r.copy(), np.eye(2))

    class MockRKernel:
        def __init__(self) -> None:
            f64 = np.dtype(np.float64)
            self.name = "mock_r"
            self.fn_address = 0
            self.llvm_ir = None
            self.kernel_ir = KernelIR(
                name="mock_r",
                sym_dims=(),
                inputs=(BufferSpec("x", HybridShape((2,)), f64),),
                outputs=(BufferSpec("r", HybridShape((2,)), f64),),
            )

        def call(
            self,
            inputs: Sequence[np.ndarray],
            dim_values: dict[SymDim, int],
            outputs: Sequence[np.ndarray] | None = None,
        ) -> tuple[np.ndarray, ...]:
            return (inputs[0] - np.array([3.0, -1.0]),)

    def ls_compiler(req: OracleCompileRequest) -> OracleBundle:
        return OracleBundle(
            flat_layout=req.flat_layout,
            sym_dims=req.sym_dims,
            param_specs=req.param_specs,
            backend="interpreter",
            r_kernel=MockRKernel(),
            gn_kernel=MockGNKernel(),
        )

    lm = LevenbergMarquardt(
        lambda x: x,
        oracle_compiler=ls_compiler,
        options=SolverOptions(backend="interpreter", tol=1e-8, gtol=1e-8),
    )
    res_lm = lm.run(np.zeros(2))
    assert res_lm.converged
    assert res_lm.python_callbacks == 0
    assert np.allclose(res_lm.params, [3.0, -1.0], atol=1e-6)

    def native_sqp_compiler(req: OracleCompileRequest) -> CompiledOracle:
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
            return NativeSolveOutput(
                x_flat=np.array([0.6, 0.8], dtype=x0_flat.dtype),
                value=0.0,
                grad_norm=0.0,
                constraint_violation=0.0,
                num_iters=2,
                num_fev=3,
                status=SolverStatus.CONVERGED,
                converged=True,
                python_callbacks=0,
            )

        return CompiledOracle(bundle=bundle, native_runner=runner)

    sqp_native = SQP(
        lambda x: float(np.sum(x**2)),
        eq_fun=lambda x: np.array([float(x[0] ** 2 + x[1] ** 2 - 1.0)]),
        oracle_compiler=native_sqp_compiler,
        options=SolverOptions(backend="llvm"),
    )
    res_sqp = sqp_native.run(np.array([0.1, 0.9]))
    assert res_sqp.converged
    assert res_sqp.python_callbacks == 0
    assert res_sqp.compile_count == 1
    assert np.allclose(res_sqp.params, [0.6, 0.8])
