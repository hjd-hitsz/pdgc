from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest

import vectro as vt
from vectro.exceptions import VectroTypeError
from vectro.frontend._api_compiled import CompiledFunction
from vectro.testing import assert_allclose_tree


def test_jit_decorator_forms_and_metadata() -> None:
    @vt.jit
    def bare(x: np.ndarray) -> Any:
        return np.sum(x * x, axis=-1)

    @vt.jit()
    def empty_parens(x: np.ndarray) -> Any:
        return np.sum(x * x, axis=-1)

    @vt.jit(dynamic_axes={0: {0: "B"}}, static_argnames=("scale",))
    def configured(x: np.ndarray, scale: float = 2.0) -> Any:
        return scale * np.sum(x * x, axis=-1)

    assert isinstance(bare, CompiledFunction)
    assert isinstance(empty_parens, CompiledFunction)
    assert isinstance(configured, CompiledFunction)
    assert bare.__name__ == "bare"
    assert configured.__name__ == "configured"
    assert configured.__wrapped__ is configured.fn
    assert list(inspect.signature(configured).parameters.keys()) == ["x", "scale"]

    rng = np.random.default_rng(7)
    for b in (3, 11, 0):
        x = rng.standard_normal((b, 4))
        expected = np.sum(x * x, axis=-1)
        assert_allclose_tree(bare(x), expected, rtol=1e-12, atol=1e-12)
        assert_allclose_tree(empty_parens(x), expected, rtol=1e-12, atol=1e-12)
        assert_allclose_tree(configured(x), 2.0 * expected, rtol=1e-12, atol=1e-12)
        assert_allclose_tree(configured(x, scale=3.5), 3.5 * expected, rtol=1e-12, atol=1e-12)

    assert bare.compile_count == 1
    assert empty_parens.compile_count == 1
    assert configured.compile_count == 2


def test_jit_decorated_function_interop_with_explicit_ad_and_solvers() -> None:
    @vt.jit(dynamic_axes={0: {0: "B"}}, static_argnames=("c",))
    def energy(x: np.ndarray, c: float = 2.0) -> Any:
        return 0.5 * c * np.sum(x * x)

    @vt.jit(dynamic_axes={0: {0: "B"}})
    def solver_obj(pts: np.ndarray, target: np.ndarray) -> Any:
        diff = pts - target
        return 0.5 * np.sum(diff * diff)

    x = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float64)
    v = np.array([[0.2, 0.3], [-0.4, 0.5]], dtype=np.float64)

    grad_fn = vt.grad(energy, argnums=0)
    vg_fn = vt.value_and_grad(energy, argnums=0)
    jitted_vg = vt.jit(vg_fn, backend="llvm")
    hvp_fn = vt.hvp(energy, argnums=0)

    val, g = vg_fn(x, c=4.0)
    val2, g2 = jitted_vg(x, c=4.0)
    assert_allclose_tree(val, 2.0 * np.sum(x * x), rtol=1e-12, atol=1e-12)
    assert_allclose_tree(g, 4.0 * x, rtol=1e-12, atol=1e-12)
    assert_allclose_tree(grad_fn(x, c=4.0), g, rtol=1e-12, atol=1e-12)
    assert_allclose_tree((val2, g2), (val, g), rtol=1e-12, atol=1e-12)
    assert_allclose_tree(hvp_fn(x, v, c=4.0), 4.0 * v, rtol=1e-12, atol=1e-12)

    target = np.array([[2.0, 1.0], [-1.0, 3.0]], dtype=np.float64)
    solver = vt.LBFGS(
        solver_obj,
        dynamic_axes={"pts": {0: "B"}, "target": {0: "B"}},
        options=vt.SolverOptions(max_iter=50, tol=1e-8, gtol=1e-8),
    )
    res = solver.run(np.zeros_like(target), target)
    assert res.converged
    assert res.execution_mode == "native_fused"
    assert_allclose_tree(res.params, target, rtol=1e-6, atol=1e-6)


def test_jit_method_decorator_with_static_self() -> None:
    class QuadModel:
        def __init__(self, scale: float) -> None:
            self.scale = scale

        @vt.jit(static_argnums=0, dynamic_axes={1: {0: "B"}})
        def energy(self, x: np.ndarray) -> Any:
            return 0.5 * self.scale * np.sum(x * x)

        @vt.jit(static_argnames=("self",), dynamic_axes={1: {0: "B"}})
        def scaled_energy(self, x: np.ndarray) -> Any:
            return self.scale * np.sum(x * x)

        @vt.jit
        def missing_static_self(self, x: np.ndarray) -> Any:
            return self.scale * np.sum(x * x)

    assert isinstance(QuadModel.energy, CompiledFunction)
    m1 = QuadModel(2.0)
    m2 = QuadModel(5.0)
    x_small = np.array([[1.0, 2.0]], dtype=np.float64)
    x_large = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]], dtype=np.float64)

    assert_allclose_tree(m1.energy(x_small), np.sum(x_small * x_small), rtol=1e-12, atol=1e-12)
    assert_allclose_tree(m1.energy(x_large), np.sum(x_large * x_large), rtol=1e-12, atol=1e-12)
    assert_allclose_tree(
        m2.energy(x_small), 2.5 * np.sum(x_small * x_small), rtol=1e-12, atol=1e-12
    )
    assert_allclose_tree(
        m2.scaled_energy(x_large), 5.0 * np.sum(x_large * x_large), rtol=1e-12, atol=1e-12
    )
    assert QuadModel.energy.compile_count == 2

    vg_method = vt.value_and_grad(m2.energy, argnums=0)
    val, g = vg_method(x_large)
    assert_allclose_tree(val, 2.5 * np.sum(x_large * x_large), rtol=1e-12, atol=1e-12)
    assert_allclose_tree(g, 5.0 * x_large, rtol=1e-12, atol=1e-12)

    with pytest.raises(VectroTypeError):
        m1.missing_static_self(x_small)


def test_decorator_fail_fast_and_explicit_ad_only() -> None:
    with pytest.raises(ValueError):
        vt.jit(backend="unknown")

    with pytest.raises(VectroTypeError):
        vt.jit(123)  # type: ignore[arg-type]

    with pytest.raises(VectroTypeError):
        vt.grad(1)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        vt.grad(argnums=0)  # type: ignore[call-arg]

    with pytest.raises(TypeError):
        vt.value_and_grad(argnums=0)  # type: ignore[call-arg]

    with pytest.raises(TypeError):
        vt.hvp(argnums=0)  # type: ignore[call-arg]

    with pytest.raises(TypeError):
        vt.jacrev(argnums=0)  # type: ignore[call-arg]

    with pytest.raises(TypeError):
        vt.jacfwd(argnums=0)  # type: ignore[call-arg]
