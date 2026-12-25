from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import pytest

import vectro as vt
from vectro.exceptions import (
    VectroCompileError,
    VectroShapeError,
    VectroUnsupportedOpError,
)


def _assert_close(actual: Any, expected: Any, *, rtol: float = 1e-10, atol: float = 1e-10) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def test_stop_gradient_eager_jit_and_ad_transforms() -> None:
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])

    def loss(x: Any, weight: Any) -> Any:
        gated = vt.stop_gradient(weight) * x
        return np.sum(gated * x)

    assert vt.stop_gradient(arr) is arr
    x = np.array([[1.0, -2.0], [3.0, 0.5]])
    w = np.array([[2.0, 4.0], [-1.0, 0.5]])
    expected_val = np.sum(w * x * x)
    expected_grad = 2.0 * w * x
    _assert_close(loss(x, w), expected_val)

    rt = vt.jit(loss, dynamic_axes={0: {0: "B"}, 1: {0: "B"}}, backend="llvm")
    _assert_close(rt(x, w), expected_val)
    empty = np.empty((0, 2), dtype=np.float64)
    _assert_close(rt(empty, empty), 0.0)
    _assert_close(rt(np.ones((5, 2)), np.ones((5, 2))), 10.0)
    assert rt.compile_count == 1

    g = vt.grad(loss, argnums=0)
    _assert_close(g(x, w), expected_grad)
    val, grad = vt.value_and_grad(loss, argnums=0)(x, w)
    _assert_close(val, expected_val)
    _assert_close(grad, expected_grad)

    tx = np.ones_like(x)
    pval, ptan = vt.jvp(loss, (x, w), (tx, np.zeros_like(w)))
    _assert_close(pval, expected_val)
    _assert_close(ptan, np.sum(2.0 * w * x * tx))
    vval, pull = vt.vjp(loss, x, w)
    _assert_close(vval, expected_val)
    vgrad, _wgrad = pull(1.0)
    _assert_close(vgrad, expected_grad)
    hv = vt.hvp(lambda z: loss(z, w))(x, tx)
    _assert_close(hv, 2.0 * w * tx)


def test_stop_gradient_pytree_and_cond() -> None:
    def fn(tree: Any) -> Any:
        a, b = tree
        stopped = vt.stop_gradient({"a": a, "b": [b]})
        return np.sum(stopped["a"] * a) + np.sum(stopped["b"][0] * b)

    a = np.array([1.0, 2.0])
    b = np.array([3.0, -1.0])
    val, grad = vt.value_and_grad(fn)((a, b))
    _assert_close(val, np.sum(a * a) + np.sum(b * b))
    _assert_close(grad[0], a)
    _assert_close(grad[1], b)

    def branchy(z: Any) -> Any:
        return vt.cond(z > 0, lambda q: vt.stop_gradient(q) * q, lambda q: q * 2.0, z)

    z = np.array([1.0, -2.0, 3.0])
    _assert_close(vt.grad(lambda q: np.sum(branchy(q)))(z), np.array([1.0, 2.0, 3.0]))


def test_custom_vjp_safe_norm_hvp_polymorphism_and_jvp_error() -> None:
    @vt.custom_vjp
    def safe_norm(x: Any) -> Any:
        return np.sqrt(np.sum(x * x, axis=-1) + 1e-8)

    def fwd(x: Any) -> Any:
        return safe_norm(x), x

    def bwd(x: Any, g: Any) -> Any:
        den = np.sqrt(np.sum(x * x, axis=-1) + 1e-8)
        return (g[..., None] * x / den[..., None],)

    safe_norm.defvjp(fwd, bwd)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 3))
    expected = np.sqrt(np.sum(x * x, axis=-1) + 1e-8)
    _assert_close(safe_norm(x), expected)

    gfn = vt.grad(lambda z: np.sum(safe_norm(z)))
    den = np.sqrt(np.sum(x * x, axis=-1) + 1e-8)
    _assert_close(gfn(x), x / den[:, None])
    hv = vt.hvp(lambda z: np.sum(safe_norm(z)))(x, np.ones_like(x))
    sum_x = np.sum(x, axis=-1)
    expected_hv = 1.0 / den[:, None] - (x * sum_x[:, None]) / (den[:, None] ** 3)
    _assert_close(hv, expected_hv)

    jit_fn: Any = vt.jit(safe_norm, dynamic_axes={0: {0: "B"}})
    for batch in (4, 9, 0):
        arr = rng.standard_normal((batch, 3))
        _assert_close(jit_fn(arr), np.sqrt(np.sum(arr * arr, axis=-1) + 1e-8))
    assert jit_fn.compile_count == 1

    jit_grad = vt.jit(
        vt.grad(lambda z: np.sum(safe_norm(z)), dynamic_axes={0: {0: "B"}})
    )
    for batch in (4, 0, 7):
        arr = rng.standard_normal((batch, 3))
        _assert_close(jit_grad(arr), arr / np.sqrt(np.sum(arr * arr, axis=-1) + 1e-8)[:, None])
    assert jit_grad.compile_count == 1

    with pytest.raises(VectroUnsupportedOpError):
        vt.jvp(safe_norm, (x,), (np.ones_like(x),))

    @vt.custom_jvp
    def outer_jvp(z: Any) -> Any:
        return 2.0 * z

    @outer_jvp.defjvp
    def outer_jvp_rule(primals: Any, tangents: Any) -> Any:
        (z,), (tz,) = primals, tangents
        return 2.0 * z, 2.0 * tz

    with pytest.raises(VectroUnsupportedOpError):
        vt.jvp(lambda z: outer_jvp(safe_norm(z)), (x,), (np.ones_like(x),))


def test_custom_vjp_multitree_reentrant_nondiff_and_none_grad() -> None:
    @vt.custom_vjp
    def bilinear(x: Any, y: Any) -> Any:
        return np.sum(x * y, axis=-1)

    def fwd(x: Any, y: Any) -> Any:
        out = bilinear(x, y)
        return out, (x, {"y": y})

    def bwd(res: Any, ct: Any) -> Any:
        x, d = res
        assert d["y"] is not None
        return (ct[..., None] * d["y"], ct[..., None] * x)

    bilinear.defvjp(fwd, bwd)
    x = np.array([[1.0, 2.0], [3.0, -1.0]])
    y = np.array([[2.0, -1.0], [0.5, 4.0]])
    val, (gx, gy) = vt.value_and_grad(
        lambda a, b: np.sum(bilinear(a, b)), argnums=(0, 1)
    )(x, y)
    _assert_close(val, np.sum(np.sum(x * y, axis=-1)))
    _assert_close(gx, y)
    _assert_close(gy, x)

    @vt.custom_vjp(nondiff_argnums=(0,))
    def scaled_sq(scale: Any, z: Any) -> Any:
        return scale * z * z

    def s_fwd(scale: Any, z: Any) -> Any:
        return scaled_sq(scale, z), z

    def s_bwd(scale: Any, z: Any, g: Any) -> Any:
        return (2.0 * scale * z * g,)

    scaled_sq.defvjp(s_fwd, s_bwd)
    z = np.array([1.0, 2.0, -3.0])
    _assert_close(vt.grad(lambda q: np.sum(scaled_sq(4.0, q)))(z), 8.0 * z)
    scale_arr = np.array(3.0)
    _assert_close(
        vt.grad(lambda s, q: np.sum(scaled_sq(s, q)), argnums=1)(scale_arr, z), 6.0 * z
    )
    h = vt.hvp(lambda q: np.sum(scaled_sq(2.0, q)))(z, np.ones_like(z))
    _assert_close(h, np.full_like(z, 4.0))

    @vt.custom_vjp
    def mix_float_int(x: Any, idx: Any) -> Any:
        return np.sum(x * x, axis=-1)

    def mix_fwd(x: Any, idx: Any) -> Any:
        return np.sum(x * x, axis=-1), x

    def mix_bwd(x: Any, g: Any) -> Any:
        return (2.0 * x * g, None)

    mix_float_int.defvjp(mix_fwd, mix_bwd)
    idx = np.array([1, 2, 3], dtype=np.int32)
    jfn = vt.jit(
        lambda xv, iv: np.sum(mix_float_int(xv, iv)),
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
    )
    _assert_close(jfn(z, idx), np.sum(z * z))
    _assert_close(vt.grad(lambda q: np.sum(mix_float_int(q, idx)))(z), 2.0 * z)


def test_custom_vjp_cond_nested_and_missing_rules() -> None:
    @vt.custom_vjp
    def sq(x: Any) -> Any:
        return x * x

    def fwd(x: Any) -> Any:
        return sq(x), x

    def bwd(x: Any, g: Any) -> Any:
        return (2.0 * x * g,)

    sq.defvjp(fwd, bwd)
    def branchy(z: Any) -> Any:
        return vt.cond(z > 0, lambda q: sq(q), lambda q: 3.0 * q, z)

    z = np.array([2.0, -4.0, -1.0])
    _assert_close(vt.grad(lambda q: np.sum(branchy(q)))(z), np.array([4.0, 3.0, 3.0]))
    _assert_close(
        vt.hvp(lambda q: np.sum(branchy(q)))(z, np.ones_like(z)),
        np.array([2.0, 0.0, 0.0]),
    )

    @vt.custom_vjp
    def missing(x: Any) -> Any:
        return np.sum(x * x)

    with pytest.raises(VectroCompileError):
        vt.grad(missing)(np.ones(2))

    @vt.custom_vjp
    def bad_rule(x: Any) -> Any:
        return x

    bad_rule.defvjp(lambda x: (bad_rule(x), x), lambda res, g: (np.zeros(3),))
    with pytest.raises(VectroShapeError):
        vt.grad(lambda q: np.sum(bad_rule(q)))(np.ones(2))


def test_custom_jvp_forward_reverse_hvp_and_multi_output() -> None:
    @vt.custom_jvp
    def cube(x: Any) -> Any:
        return x * x * x

    @cube.defjvp
    def cube_jvp(primals: Any, tangents: Any) -> Any:
        (x,), (tx,) = primals, tangents
        y = cube(x)
        return y, 3.0 * x * x * tx

    x = np.array([[1.0, -2.0], [3.0, 0.5]])
    tx = np.ones_like(x)
    _assert_close(vt.jvp(cube, (x,), (tx,))[0], x**3)
    _assert_close(vt.jvp(cube, (x,), (tx,))[1], 3.0 * x * x)
    _assert_close(vt.grad(lambda z: np.sum(cube(z)))(x), 3.0 * x * x)
    expected_jac = (3.0 * x * x)[:, :, None] * np.eye(2)[None, :, :]
    _assert_close(vt.jacfwd(cube)(x), expected_jac)
    _assert_close(vt.jacrev(cube)(x), expected_jac)
    v, pull = vt.vjp(cube, x)
    _assert_close(v, x**3)
    (gx,) = pull(np.ones_like(x))
    _assert_close(gx, 3.0 * x * x)
    _assert_close(vt.hvp(lambda z: np.sum(cube(z)))(x, tx), 6.0 * x)

    @vt.custom_jvp
    def multi(x: Any) -> Any:
        return x * x, np.sin(x)

    @multi.defjvp
    def multi_jvp(primals: Any, tangents: Any) -> Any:
        (x,), (tx,) = primals, tangents
        p0, p1 = multi(x)
        return (p0, p1), (2.0 * x * tx, np.cos(x) * tx)

    y = np.array([0.5, -1.0, 2.0])
    ty = np.array([1.0, 0.5, -1.5])
    p_out, t_out = vt.jvp(multi, (y,), (ty,))
    _assert_close(p_out[0], y * y)
    _assert_close(t_out[1], np.cos(y) * ty)
    vgrad = vt.grad(lambda z: np.sum(multi(z)[0]) + np.sum(multi(z)[1]))(y)
    _assert_close(vgrad, 2.0 * y + np.cos(y))
    (vjp_grad,) = vt.vjp(multi, y)[1]((np.ones_like(y), np.full_like(y, 2.0)))
    _assert_close(vjp_grad, 2.0 * y + 2.0 * np.cos(y))


def test_custom_jvp_nondiff_reentrant_and_polymorphism() -> None:
    @vt.custom_jvp(nondiff_argnums=(0,))
    def scaled_cube(scale: Any, x: Any) -> Any:
        return scale * x * x * x

    @scaled_cube.defjvp
    def scaled_jvp(scale: Any, primals: Any, tangents: Any) -> Any:
        (x,), (tx,) = primals, tangents
        y = scaled_cube(scale, x)
        return y, 3.0 * scale * x * x * tx

    x = np.array([1.0, -2.0, 0.5])
    _assert_close(vt.grad(lambda z: np.sum(scaled_cube(2.0, z)))(x), 6.0 * x * x)
    _assert_close(vt.jvp(scaled_cube, (2.0, x), (0.0, np.ones_like(x)))[1], 6.0 * x * x)
    _assert_close(
        vt.hvp(lambda z: np.sum(scaled_cube(2.0, z)))(x, np.ones_like(x)), 12.0 * x
    )

    @vt.custom_jvp
    def reentrant(x: Any) -> Any:
        return np.exp(x)

    @reentrant.defjvp
    def reentrant_jvp(primals: Any, tangents: Any) -> Any:
        (x,), (tx,) = primals, tangents
        y = reentrant(x)
        return y, y * tx

    jf: Any = vt.jit(reentrant, dynamic_axes={0: {0: "B"}})
    for batch in (3, 0, 6):
        arr = np.linspace(-1.0, 1.0, batch * 2).reshape(batch, 2)
        _assert_close(jf(arr), np.exp(arr))
    assert jf.compile_count == 1
    jg = vt.jit(
        vt.grad(lambda z: np.sum(reentrant(z)), dynamic_axes={0: {0: "B"}})
    )
    for batch in (3, 0, 4):
        arr = np.linspace(-1.0, 1.0, batch * 2).reshape(batch, 2)
        _assert_close(jg(arr), np.exp(arr))
    assert jg.compile_count == 1


def test_custom_vjp_c_backed_op_native_fusion_across_batches() -> None:
    @ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
    def sq_c(ins: Any, outs: Any) -> None:
        p = ctypes.cast(ins[0], ctypes.POINTER(ctypes.c_double))
        o = ctypes.cast(outs[0], ctypes.POINTER(ctypes.c_double))
        o[0] = p[0] * p[0]
        o[1] = p[1] * p[1]

    b = vt.SymDim("B")
    f64 = np.dtype(np.float64)

    @vt.custom_op(
        name="custom_ad_sq_c",
        in_shapes=[(b, 2)],
        in_dtypes=[f64],
        out_shapes=[(b, 2)],
        out_dtypes=[f64],
        c_fwd_addr=int(ctypes.cast(sq_c, ctypes.c_void_p).value or 0),
    )
    def sq_c_op(x: Any) -> Any:
        return x * x

    @vt.custom_vjp
    def sq_wrap(x: Any) -> Any:
        return sq_c_op(x)

    def fwd(x: Any) -> Any:
        return sq_wrap(x), x

    def bwd(x: Any, g: Any) -> Any:
        return (2.0 * x * g,)

    sq_wrap.defvjp(fwd, bwd)

    def loss(pts: Any, target: Any) -> Any:
        return 0.5 * np.sum(sq_wrap(pts - target))

    solver = vt.LBFGS(
        loss,
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
        options=vt.SolverOptions(max_iter=60, tol=1e-8, gtol=1e-8, backend="llvm"),
    )
    target = np.array([[1.0, 2.0], [3.0, -1.0], [0.0, 0.5]])
    res = solver.run(np.zeros_like(target), target)
    assert res.converged
    assert res.execution_mode == "native_fused"
    assert res.ffi_calls == 1
    assert res.python_callbacks == 0
    assert res.compile_count == 1
    _assert_close(res.params, target, rtol=1e-6, atol=1e-6)

    target2 = np.arange(10.0, dtype=np.float64).reshape(5, 2)
    res2 = solver.run(np.zeros_like(target2), target2)
    assert res2.converged
    assert res2.execution_mode == "native_fused"
    assert res2.ffi_calls == 1
    assert res2.python_callbacks == 0
    assert res2.compile_count == 1
    _assert_close(res2.params, target2, rtol=1e-6, atol=1e-6)

