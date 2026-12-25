from __future__ import annotations

import numpy as np
import pytest

import vectro as vt
from vectro.testing import (
    assert_allclose_tree,
    check_grad,
    check_hvp,
    check_jacobian,
    check_jvp,
    check_vjp,
    check_zero_batch_safety,
)


@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_e2e_jit_grad_vg_hvp_jac_vjp_jvp_parity(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)
    tol = 1e-12 if dt == np.dtype(np.float64) else 1e-5
    rng = np.random.default_rng(2026)

    def energy(p: dict[str, np.ndarray], w: np.ndarray) -> np.ndarray:
        diff = p["q"] - p["ref"]
        return 0.5 * np.sum(w * diff * diff) + np.sum(np.sin(p["q"])) + vt.logsumexp(
            p["q"], axis=-1
        ).sum()

    p0 = {
        "q": rng.standard_normal((8, 3)).astype(dt),
        "ref": rng.standard_normal((8, 3)).astype(dt),
    }
    w0 = rng.uniform(0.5, 2.0, size=(8, 3)).astype(dt)
    v0 = {
        "q": rng.standard_normal((8, 3)).astype(dt),
        "ref": rng.standard_normal((8, 3)).astype(dt),
    }

    jit_llvm = vt.jit(energy, backend="llvm")
    jit_interp = vt.jit(energy, backend="interpreter")
    assert_allclose_tree(jit_llvm(p0, w0), jit_interp(p0, w0), rtol=tol, atol=tol)

    g_llvm = vt.grad(energy, argnums=0, backend="llvm")
    g_interp = vt.grad(energy, argnums=0, backend="interpreter")
    assert_allclose_tree(g_llvm(p0, w0), g_interp(p0, w0), rtol=tol, atol=tol)

    vg_llvm = vt.value_and_grad(energy, argnums=(0, 1), backend="llvm")
    vg_interp = vt.value_and_grad(energy, argnums=(0, 1), backend="interpreter")
    assert_allclose_tree(vg_llvm(p0, w0), vg_interp(p0, w0), rtol=tol, atol=tol)

    nested_vg = vt.jit(vt.value_and_grad(energy, argnums=0), backend="llvm")
    assert_allclose_tree(nested_vg(p0, w0), (jit_llvm(p0, w0), g_llvm(p0, w0)), rtol=tol, atol=tol)

    hvp_llvm = vt.hvp(energy, argnums=0, backend="llvm")
    hvp_interp = vt.hvp(energy, argnums=0, backend="interpreter")
    assert_allclose_tree(hvp_llvm(p0, v0, w0), hvp_interp(p0, v0, w0), rtol=tol, atol=tol)

    if dt == np.dtype(np.float64):
        check_grad(lambda p: energy(p, w0), lambda p: g_llvm(p, w0), p0)
        check_hvp(lambda p: energy(p, w0), lambda p, v: hvp_llvm(p, v, w0), p0, v0)

    def vec_fn(x: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                np.sin(x[:, 0]) + x[:, 1] * x[:, 2],
                np.exp(0.2 * x[:, 1]) - x[:, 0] * x[:, 2],
            ],
            axis=-1,
        )

    xv = rng.standard_normal((5, 3)).astype(dt)
    tv = rng.standard_normal((5, 3)).astype(dt)
    ct = rng.standard_normal((5, 2)).astype(dt)

    jr_llvm = vt.jacrev(vec_fn, backend="llvm")
    jf_llvm = vt.jacfwd(vec_fn, backend="llvm")
    jr_interp = vt.jacrev(vec_fn, backend="interpreter")
    jf_interp = vt.jacfwd(vec_fn, backend="interpreter")
    assert_allclose_tree(jr_llvm(xv), jr_interp(xv), rtol=tol, atol=tol)
    assert_allclose_tree(jf_llvm(xv), jf_interp(xv), rtol=tol, atol=tol)
    assert_allclose_tree(jr_llvm(xv), jf_llvm(xv), rtol=tol, atol=tol)

    y_jvp_l, dy_jvp_l = vt.jvp(vec_fn, (xv,), (tv,), backend="llvm")
    y_jvp_i, dy_jvp_i = vt.jvp(vec_fn, (xv,), (tv,), backend="interpreter")
    assert_allclose_tree((y_jvp_l, dy_jvp_l), (y_jvp_i, dy_jvp_i), rtol=tol, atol=tol)

    y_vjp_l, pull_l = vt.vjp(vec_fn, xv, backend="llvm")
    y_vjp_i, pull_i = vt.vjp(vec_fn, xv, backend="interpreter")
    assert_allclose_tree(y_vjp_l, y_vjp_i, rtol=tol, atol=tol)
    assert_allclose_tree(pull_l(ct), pull_i(ct), rtol=tol, atol=tol)

    if dt == np.dtype(np.float64):
        check_jvp(vec_fn, lambda z, dz: vt.jvp(vec_fn, (z,), (dz,), backend="llvm")[1], xv, tv)
        check_vjp(vec_fn, lambda z, c: vt.vjp(vec_fn, z, backend="llvm")[1](c)[0], xv, ct)
        def static_vec(z: np.ndarray) -> np.ndarray:
            return np.stack([z[0] ** 2 + np.sin(z[1]), z[1] * z[2] - z[0]])

        z0 = rng.standard_normal((3,))
        check_jacobian(static_vec, vt.jacrev(static_vec, backend="llvm"), z0)
        check_jacobian(static_vec, vt.jacfwd(static_vec, backend="llvm"), z0)


def test_e2e_short_circuit_cond_windows_and_zero_recompilation() -> None:
    rng = np.random.default_rng(77)

    def safe_cond_loss(x: np.ndarray) -> np.ndarray:
        safe = vt.cond(
            x[:, 0] > 0.0,
            lambda a: np.log(a[:, 0]) / a[:, 0] + np.sum(a[:, 1:] ** 2, axis=-1),
            lambda a: a[:, 0] * a[:, 0] + np.sum(a[:, 1:], axis=-1),
            x,
        )
        return np.sum(safe)

    vg_cond_l = vt.value_and_grad(safe_cond_loss, backend="llvm")
    vg_cond_i = vt.value_and_grad(safe_cond_loss, backend="interpreter")
    hvp_cond_l = vt.hvp(safe_cond_loss, backend="llvm")
    hvp_cond_i = vt.hvp(safe_cond_loss, backend="interpreter")

    vg_cond_l.compile(np.ones((4, 3), dtype=np.float64))
    singular_x = np.array([[0.0, 1.0, 2.0], [-2.0, 0.5, 1.0], [2.5, -1.0, 0.3]], dtype=np.float64)
    sing_l = check_zero_batch_safety(vg_cond_l, singular_x)
    sing_i = vg_cond_i(singular_x)
    assert_allclose_tree(sing_l, sing_i, rtol=1e-12, atol=1e-12)
    assert np.isfinite(sing_l[0]) and np.all(np.isfinite(sing_l[1]))

    for batch in (0, 1, 16, 128):
        xb = rng.standard_normal((batch, 3))
        if batch > 0:
            xb[:, 0] = np.where(np.abs(xb[:, 0]) < 0.25, 0.5, xb[:, 0])
        vb = rng.standard_normal((batch, 3))
        res_l = check_zero_batch_safety(
            vg_cond_l,
            xb,
            expected_shapes=[(), (batch, 3)],
            expected_dtypes=[np.float64, np.float64],
        )
        res_i = vg_cond_i(xb)
        assert_allclose_tree(res_l, res_i, rtol=1e-12, atol=1e-12)
        assert_allclose_tree(hvp_cond_l(xb, vb), hvp_cond_i(xb, vb), rtol=1e-12, atol=1e-12)
        if batch == 16:
            assert np.all(np.isfinite(res_l[1]))
            check_grad(safe_cond_loss, lambda z: vg_cond_l(z)[1], xb)

    assert vg_cond_l.cache.stats.compiles == 1
    assert vg_cond_l.cache.stats.hits >= 4
    assert hvp_cond_l.cache.stats.compiles == 1

    def window_spline_loss(cp: np.ndarray, base: np.ndarray) -> np.ndarray:
        win = cp[base[:, None] + np.arange(4, dtype=np.int32)]
        weights = np.array([0.1, 0.4, 0.4, 0.1], dtype=np.float64)
        pts = np.sum(win * weights[None, :, None], axis=1)
        acc = vt.scatter_add(np.zeros_like(cp), base, pts)
        return 0.5 * np.sum(pts * pts) + 0.1 * np.sum(acc * acc)

    dyn = {0: {0: "N"}, 1: {0: "E"}}
    vg_win_l = vt.value_and_grad(window_spline_loss, argnums=0, dynamic_axes=dyn, backend="llvm")
    vg_win_i = vt.value_and_grad(
        window_spline_loss, argnums=0, dynamic_axes=dyn, backend="interpreter"
    )
    for n_pts, n_edges in ((6, 3), (12, 8), (6, 0), (32, 24)):
        cp = rng.standard_normal((n_pts, 3))
        base = np.arange(n_edges, dtype=np.int32)
        out_l = vg_win_l(cp, base)
        out_i = vg_win_i(cp, base)
        assert_allclose_tree(out_l, out_i, rtol=1e-12, atol=1e-12)
        if n_edges == 3:
            check_grad(lambda c: window_spline_loss(c, base), lambda c: vg_win_l(c, base)[1], cp)
    assert vg_win_l.cache.stats.compiles == 1
    assert vg_win_l.cache.stats.hits == 4


@pytest.mark.parametrize("n_mat", [4, 6])
def test_e2e_batched_linalg_4x4_6x6_and_static_args(n_mat: int) -> None:
    rng = np.random.default_rng(400 + n_mat)

    def linalg_energy(a_raw: np.ndarray, rhs: np.ndarray, reg: float = 2.0) -> np.ndarray:
        spd = np.matmul(a_raw, np.swapaxes(a_raw, -1, -2)) + reg * np.eye(n_mat, dtype=np.float64)
        chol = np.linalg.cholesky(spd)
        y = vt.trsm(chol, rhs, lower=True, trans=False)
        x_sol = vt.trsm(chol, y, lower=True, trans=True)
        z_sol = np.linalg.solve(spd, rhs)
        return 0.5 * np.sum(x_sol * x_sol) + 0.25 * np.sum(z_sol * rhs)

    vg_l = vt.value_and_grad(
        linalg_energy, argnums=(0, 1), static_argnames=("reg",), backend="llvm"
    )
    vg_i = vt.value_and_grad(
        linalg_energy, argnums=(0, 1), static_argnames=("reg",), backend="interpreter"
    )

    for batch in (0, 1, 16, 128):
        a_v = rng.standard_normal((batch, n_mat, n_mat)) * 0.3
        b_v = rng.standard_normal((batch, n_mat, 2))
        out_l = vg_l(a_v, b_v, reg=2.0)
        out_i = vg_i(a_v, b_v, reg=2.0)
        assert_allclose_tree(out_l, out_i, rtol=1e-10, atol=1e-10)
        if batch == 1:
            check_grad(
                lambda pair: linalg_energy(pair[0], pair[1], reg=2.0),
                lambda pair: vg_l(pair[0], pair[1], reg=2.0)[1],
                (a_v, b_v),
                rtol=1e-4,
                atol=1e-5,
            )

    assert vg_l.cache.stats.compiles == 1
    assert vg_l.cache.stats.hits == 4

    a_small = rng.standard_normal((2, n_mat, n_mat)) * 0.3
    b_small = rng.standard_normal((2, n_mat, 2))
    out_r5_l = vg_l(a_small, b_small, reg=5.0)
    out_r5_i = vg_i(a_small, b_small, reg=5.0)
    assert_allclose_tree(out_r5_l, out_r5_i, rtol=1e-10, atol=1e-10)
    assert vg_l.cache.stats.compiles == 2
