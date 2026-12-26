from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import pdgc as pg
from pdgc.exceptions import PDGCShapeError, PDGCUnsupportedOpError


def _assert_close(actual: Any, expected: Any, *, rtol: float = 1e-10, atol: float = 1e-10) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def test_vmap_basic_polymorphism_zero_batch_and_nonzero_axes() -> None:
    def pair_energy(q: Any, target: Any) -> Any:
        x = np.cos(q[0]) + np.cos(q[0] + q[1])
        y = np.sin(q[0]) + np.sin(q[0] + q[1])
        dx = x - target[0]
        dy = y - target[1]
        return 0.5 * (dx * dx + dy * dy)

    batched = pg.vmap(pair_energy, in_axes=(0, 0))
    rng = np.random.default_rng(11)
    for b in (4, 32, 0, 1):
        q = rng.standard_normal((b, 2))
        tgt = rng.standard_normal((b, 2))
        out = batched(q, tgt)
        assert out.shape == (b,)
        if b > 0:
            exp = np.array([pair_energy(q[i], tgt[i]) for i in range(b)])
            _assert_close(out, exp)
    assert batched.compile_count == 1

    batched_ax1 = pg.vmap(pair_energy, in_axes=(1, 1), out_axes=0)
    for b in (5, 12, 0):
        q = rng.standard_normal((2, b))
        tgt = rng.standard_normal((2, b))
        out = batched_ax1(q, tgt)
        assert out.shape == (b,)
        if b > 0:
            exp = np.array([pair_energy(q[:, i], tgt[:, i]) for i in range(b)])
            _assert_close(out, exp)
    assert batched_ax1.compile_count == 1

    def vec_fn(v: Any) -> Any:
        return np.stack([v[0] + 2.0 * v[1], v[0] - v[1]], axis=0)

    batched_out1 = pg.vmap(vec_fn, in_axes=0, out_axes=1)
    for b in (3, 7, 0):
        arr = rng.standard_normal((b, 2))
        out = batched_out1(arr)
        assert out.shape == (2, b)
        if b > 0:
            exp = np.stack([arr[:, 0] + 2.0 * arr[:, 1], arr[:, 0] - arr[:, 1]], axis=0)
            _assert_close(out, exp)
    assert batched_out1.compile_count == 1


def test_vmap_unmapped_dynamic_obs_gather_linalg_and_out_axes_none() -> None:
    def point_to_all_obs(pt: Any, obs_xy: Any) -> Any:
        diff = obs_xy - pt
        return np.sum(diff * diff)

    batched_obs = pg.vmap(point_to_all_obs, in_axes=(0, None))
    rng = np.random.default_rng(19)
    for b, m in ((4, 5), (10, 3), (0, 6), (5, 0)):
        pts = rng.standard_normal((b, 2))
        obs = rng.standard_normal((m, 2))
        out = batched_obs(pts, obs)
        assert out.shape == (b,)
        if b > 0:
            exp = np.sum((obs[None, :, :] - pts[:, None, :]) ** 2, axis=(1, 2))
            _assert_close(out, exp)
    assert batched_obs.compile_count == 1

    def gather_sample(cp: Any, idx: Any) -> Any:
        p = cp[idx]
        return np.sum(p * p)

    batched_gather = pg.vmap(gather_sample, in_axes=(None, 0))
    cp = rng.standard_normal((8, 3))
    idx = np.array([0, 3, 7, 2], dtype=np.int32)
    _assert_close(batched_gather(cp, idx), np.sum(cp[idx] ** 2, axis=-1))

    def mat_vec_and_const(a_mat: Any, v_vec: Any) -> Any:
        return a_mat @ v_vec, np.sum(a_mat)

    batched_mv = pg.vmap(mat_vec_and_const, in_axes=(None, 0), out_axes=(0, None))
    a_mat = rng.standard_normal((3, 3))
    vecs = rng.standard_normal((6, 3))
    mv_out, scalar_out = batched_mv(a_mat, vecs)
    _assert_close(mv_out, vecs @ a_mat.T)
    _assert_close(scalar_out, np.sum(a_mat))
    mv_empty, scalar_empty = batched_mv(a_mat, np.empty((0, 3), dtype=np.float64))
    assert mv_empty.shape == (0, 3)
    _assert_close(scalar_empty, np.sum(a_mat))


def test_vmap_with_cond_custom_vjp_nested_vmap_and_ad() -> None:
    @pg.custom_vjp
    def safe_norm(x: Any) -> Any:
        return np.sqrt(np.sum(x * x) + 1e-8)

    def sn_fwd(x: Any) -> Any:
        y = safe_norm(x)
        return y, (x, y)

    def sn_bwd(res: Any, g: Any) -> Any:
        x, y = res
        return (g * x / y,)

    safe_norm.defvjp(sn_fwd, sn_bwd)

    def huber_norm(x: Any, delta: Any) -> Any:
        r = safe_norm(x)
        return pg.cond(
            r <= delta,
            lambda z, d: 0.5 * z * z,
            lambda z, d: d * (z - 0.5 * d),
            r,
            delta,
        )

    batched_huber = pg.vmap(huber_norm, in_axes=(0, None))
    rng = np.random.default_rng(23)
    xs = rng.standard_normal((8, 3))
    delta = np.array(1.0)
    vals = batched_huber(xs, delta)
    norms = np.sqrt(np.sum(xs * xs, axis=-1) + 1e-8)
    expected = np.where(norms <= 1.0, 0.5 * norms**2, norms - 0.5)
    _assert_close(vals, expected)

    vg = pg.value_and_grad(
        lambda pts, d: np.sum(batched_huber(pts, d)),
        argnums=0,
        dynamic_axes={0: {0: "B"}},
    )
    val, grad = vg(xs, delta)
    _assert_close(val, np.sum(expected))
    expected_g = np.where((norms <= 1.0)[:, None], xs, xs / norms[:, None])
    _assert_close(grad, expected_g)

    def pair_dot(a: Any, b: Any) -> Any:
        return np.sum(a * b)

    gram = pg.vmap(pg.vmap(pair_dot, in_axes=(None, 0)), in_axes=(0, None))
    a_pts = rng.standard_normal((4, 3))
    b_pts = rng.standard_normal((5, 3))
    _assert_close(gram(a_pts, b_pts), a_pts @ b_pts.T)


def test_vmap_inside_batched_newton_and_lbfgs_native_fused() -> None:
    def single_ik_cost(q: Any, target: Any) -> Any:
        x = np.cos(q[0]) + np.cos(q[0] + q[1])
        y = np.sin(q[0]) + np.sin(q[0] + q[1])
        return 0.5 * ((x - target[0]) ** 2 + (y - target[1]) ** 2) + 1e-3 * np.sum(q * q)

    batched_ik_cost = pg.vmap(single_ik_cost, in_axes=(0, 0))
    solver = pg.BatchedNewton(
        batched_ik_cost,
        max_iter=40,
        tol=1e-7,
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
    )
    rng = np.random.default_rng(42)
    q0 = np.full((16, 2), 0.4, dtype=np.float64)
    angles = rng.uniform(0.2, 1.2, size=(16, 2))
    targets = np.stack(
        [
            np.cos(angles[:, 0]) + np.cos(angles[:, 0] + angles[:, 1]),
            np.sin(angles[:, 0]) + np.sin(angles[:, 0] + angles[:, 1]),
        ],
        axis=-1,
    )
    res = solver.run(q0, targets)
    assert res.converged
    assert res.execution_mode == "native_fused"
    assert res.ffi_calls == 1
    assert res.python_callbacks == 0
    assert res.compile_count == 1

    res_empty = solver.run(np.empty((0, 2)), np.empty((0, 2)))
    assert res_empty.converged
    assert res_empty.compile_count == 1


def test_vmap_fail_fast_errors() -> None:
    with pytest.raises(PDGCShapeError):
        pg.vmap(lambda x: x, in_axes=None)(np.ones((3, 2)))

    with pytest.raises(PDGCShapeError):
        pg.vmap(lambda x, y: x + y, in_axes=(0, 0))(np.ones((3, 2)), np.ones((4, 2)))

    with pytest.raises(PDGCShapeError):
        pg.vmap(lambda x: x * 2.0, in_axes=0, out_axes=None)(np.ones((3, 2)))

    with pytest.raises(PDGCUnsupportedOpError):
        pg.vmap(lambda tbl, i: tbl[i], in_axes=(0, 0))(
            np.ones((3, 4, 2)), np.array([0, 1, 2], dtype=np.int32)
        )


def test_grad_nested_vmap_unifies_provisional_dims() -> None:
    def leaf_loss(q: Any, bias: Any) -> Any:
        diff = q - bias
        return 0.5 * np.sum(diff * diff)

    def total_loss(tree: dict[str, Any]) -> Any:
        return np.sum(pg.vmap(leaf_loss, in_axes=(0, 0))(tree["q"], tree["bias"]))

    grad_fn = pg.grad(total_loss)
    rng = np.random.default_rng(7)
    for b in (4, 17, 0):
        q = rng.normal(size=(b, 3))
        bias = rng.normal(size=(b, 3))
        out = grad_fn({"q": q, "bias": bias})
        np.testing.assert_allclose(out["q"], q - bias, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out["bias"], bias - q, rtol=1e-12, atol=1e-12)
    assert grad_fn.compile_count == 1
