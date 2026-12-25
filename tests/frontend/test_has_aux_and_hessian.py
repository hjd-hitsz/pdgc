from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vectro as vt
from vectro.exceptions import VectroShapeError, VectroTypeError


def _assert_close(actual: Any, expected: Any, *, rtol: float = 1e-10, atol: float = 1e-10) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def test_has_aux_grad_and_value_and_grad_pytrees_and_zero_batch() -> None:
    def loss_aux(x: Any) -> Any:
        sq = x * x
        loss = np.sum(sq)
        aux = {
            "norm2": np.sum(sq),
            "counts": np.sum((x > 0).astype(np.int32)),
            "flag": np.sum(x, axis=-1) > 0.0,
            "rows": np.sum(x, axis=-1),
        }
        return loss, aux

    x = np.array([[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]])
    g_fn = vt.grad(loss_aux, has_aux=True)
    vg_fn = vt.value_and_grad(loss_aux, has_aux=True)
    grads, aux = g_fn(x)
    _assert_close(grads, 2.0 * x)
    _assert_close(aux["norm2"], np.sum(x * x))
    assert aux["rows"].shape == (3,)
    assert aux["flag"].dtype == np.dtype(np.bool_)
    assert aux["counts"].dtype == np.dtype(np.int32)

    (value, aux2), grads2 = vg_fn(x)
    _assert_close(value, np.sum(x * x))
    _assert_close(grads2, 2.0 * x)
    _assert_close(aux2["norm2"], aux["norm2"])
    assert g_fn.compile_count == 1
    assert vg_fn.compile_count == 1

    g_batch = vt.grad(loss_aux, dynamic_axes={0: {0: "B"}}, has_aux=True)
    vg_batch = vt.value_and_grad(
        loss_aux, dynamic_axes={0: {0: "B"}}, has_aux=True
    )
    for batch in (3, 0, 7):
        arr = np.arange(float(batch * 2)).reshape(batch, 2) - 0.5
        gr, ax = g_batch(arr)
        assert gr.shape == (batch, 2)
        assert ax["rows"].shape == (batch,)
        (val, ax2), gr2 = vg_batch(arr)
        _assert_close(val, np.sum(arr * arr))
        _assert_close(gr, 2.0 * arr)
        _assert_close(gr2, gr)
        assert ax2["rows"].shape == (batch,)
    assert g_batch.compile_count == 1
    assert vg_batch.compile_count == 1

    jitted = vt.jit(vg_batch)
    for batch in (2, 0):
        arr = np.arange(float(batch * 2)).reshape(batch, 2)
        (val, ax), gr = jitted(arr)
        _assert_close(val, np.sum(arr * arr))
        _assert_close(gr, 2.0 * arr)
        assert ax["norm2"].shape == ()
    assert jitted.compile_count == 1


def test_has_aux_none_empty_and_fail_fast() -> None:
    def loss_none(x: Any) -> Any:
        return np.sum(x * x), None

    def loss_empty(x: Any) -> Any:
        return np.sum(x * x), ()

    x = np.array([1.0, -2.0])
    grads, aux = vt.grad(loss_none, has_aux=True)(x)
    _assert_close(grads, 2.0 * x)
    assert aux is None
    (val, aux2), grads2 = vt.value_and_grad(loss_empty, has_aux=True)(x)
    _assert_close(val, np.sum(x * x))
    _assert_close(grads2, 2.0 * x)
    assert aux2 == ()

    def bad_scalar(x: Any) -> Any:
        return np.sum(x * x)

    def bad_loss_tree(x: Any) -> Any:
        return (np.sum(x * x), np.sum(x)), x

    with pytest.raises(VectroShapeError):
        vt.grad(bad_scalar, has_aux=True)(x)
    with pytest.raises(VectroShapeError):
        vt.value_and_grad(bad_scalar, has_aux=True)(x)
    with pytest.raises(VectroShapeError):
        vt.grad(bad_loss_tree, has_aux=True)(x)


def test_hessian_static_vector_pytree_multi_arg_and_finite_difference() -> None:
    def f(x: Any) -> Any:
        return np.sum(np.sin(x) * x * x) + 0.1 * np.sum(x) * np.sum(x)

    x = np.array([0.4, -0.7, 1.2, 0.3])
    h_fn = vt.hessian(f)
    H = h_fn(x)
    assert H.shape == (4, 4)
    _assert_close(H, H.T)
    g_fn = vt.grad(f, dynamic_axes={0: {}})
    eps = 1e-6
    H_fd = np.zeros_like(H)
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = eps
        H_fd[:, j] = (g_fn(x + e) - g_fn(x - e)) / (2.0 * eps)
    _assert_close(H, H_fd, rtol=1e-5, atol=1e-5)
    assert h_fn.compile_count == 1
    _assert_close(H, h_fn(x))
    assert h_fn.compile_count == 1

    def pytree_loss(tree: Any) -> Any:
        a, b = tree
        return np.sum(a * a * b) + np.sum(a * b * b)

    ha = np.array([1.0, -2.0])
    hb = np.array([0.5, 3.0])
    hp = vt.hessian(pytree_loss)
    out = hp((ha, hb))
    assert isinstance(out, tuple) and len(out) == 2
    assert isinstance(out[0], tuple) and len(out[0]) == 2
    assert out[0][0].shape == (2, 2) and out[0][1].shape == (2, 2)
    _assert_close(out[0][1], out[1][0].T)

    def multi_loss(xv: Any, yv: Any) -> Any:
        return np.sum(xv * xv * yv) + np.sum(xv * yv * yv)

    hm = vt.hessian(multi_loss, argnums=(0, 1))
    mx = np.array([1.0, 2.0, -1.0])
    my = np.array([0.5, -1.5, 2.0])
    hm_out = hm(mx, my)
    assert isinstance(hm_out, tuple) and len(hm_out) == 2
    for p in range(2):
        assert isinstance(hm_out[p], tuple) and len(hm_out[p]) == 2
        for q in range(2):
            assert hm_out[p][q].shape == (3, 3)
    _assert_close(hm_out[0][0], hm_out[0][0].T)
    _assert_close(hm_out[1][1], hm_out[1][1].T)
    _assert_close(hm_out[0][1], hm_out[1][0].T)


def test_hessian_batched_polymorphism_zero_batch_and_fail_fast() -> None:
    def loss(x: Any) -> Any:
        return np.sum(x * x * x)

    hb = vt.hessian(loss, dynamic_axes={0: {0: "B"}})
    for batch in (3, 0, 6):
        arr = np.arange(float(batch * 2)).reshape(batch, 2) * 0.3
        H = hb(arr)
        assert H.shape == (batch, 2, 2)
        if batch > 0:
            expected = np.zeros((batch, 2, 2))
            for d in range(2):
                expected[:, d, d] = 6.0 * arr[:, d]
            _assert_close(H, expected)
    assert hb.compile_count == 1

    with pytest.raises(VectroTypeError):
        vt.hessian(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        vt.hessian()  # type: ignore[call-arg]
