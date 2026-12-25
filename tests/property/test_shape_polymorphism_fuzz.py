from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import vectro as vt
from vectro.testing import assert_allclose_tree, check_grad, check_zero_batch_safety


def _make_random_dag(
    seed: int,
    variant: int,
    dtype: np.dtype,
) -> Callable[[Any, Any], Any]:
    rng = np.random.default_rng(seed + 101 * variant)
    weights = rng.uniform(0.3, 1.1, size=6).astype(dtype)
    shifts = rng.uniform(-0.4, 0.4, size=3).astype(dtype)
    unary_ops = (np.sin, np.cos, np.exp, np.log, np.sqrt)
    binary_ops = (np.add, np.subtract, np.multiply, np.maximum, np.minimum)
    u0 = unary_ops[int(rng.integers(0, len(unary_ops)))]
    u1 = unary_ops[int(rng.integers(0, len(unary_ops)))]
    u2 = unary_ops[int(rng.integers(0, len(unary_ops)))]
    b0 = binary_ops[int(rng.integers(0, len(binary_ops)))]
    b1 = binary_ops[int(rng.integers(0, len(binary_ops)))]
    floor_v = dtype.type(1.5)
    scale_v = dtype.type(0.25)
    bias_v = dtype.type(0.6)

    def dag(x: Any, y: Any) -> Any:
        pos_x = np.sqrt(x * x + floor_v)
        pos_y = np.sqrt(y * y + floor_v)
        t0 = u0(scale_v * pos_x + bias_v) if u0 in (np.exp, np.log, np.sqrt) else u0(x + shifts[0])
        t1 = u1(scale_v * pos_y + bias_v) if u1 in (np.exp, np.log, np.sqrt) else u1(y + shifts[1])
        m0 = b0(weights[0] * t0 + weights[1] * x, weights[2] * t1 - weights[3] * y)
        safe_m0 = np.sqrt(m0 * m0 + floor_v)
        if u2 in (np.exp, np.log, np.sqrt):
            t2 = u2(scale_v * safe_m0 + bias_v)
        else:
            t2 = u2(m0 + shifts[2])
        return b1(weights[4] * t2 + m0, weights[5] * (t0 - t1))

    return dag


def _tols(dtype: np.dtype) -> tuple[float, float, float, float, float]:
    if dtype == np.dtype(np.float64):
        return 1e-11, 1e-12, 1e-6, 1e-5, 1e-6
    return 2e-5, 2e-5, 2e-3, 1e-2, 1e-2


@pytest.mark.parametrize("dtype_cls", [np.float64, np.float32])
@pytest.mark.parametrize("variant", [0, 1, 2])
def test_fuzz_1d_dynamic_batch_dag_parity_and_grad(
    dtype_cls: type[np.floating[Any]],
    variant: int,
) -> None:
    dtype = np.dtype(dtype_cls)
    rtol, atol, fd_eps, fd_rtol, fd_atol = _tols(dtype)
    rng = np.random.default_rng(202604 + variant)
    dag = _make_random_dag(202604, variant, dtype)

    def loss(x: Any, y: Any) -> Any:
        out = dag(x, y)
        return np.sum(out * out * dtype.type(0.5))

    dyn = {0: {0: "B"}, 1: {0: "B"}}
    jit_llvm = vt.jit(dag, dynamic_axes=dyn, backend="llvm")
    jit_interp = vt.jit(dag, dynamic_axes=dyn, backend="interpreter")
    grad_llvm = vt.grad(loss, argnums=0, dynamic_axes=dyn, backend="llvm")
    grad_interp = vt.grad(loss, argnums=0, dynamic_axes=dyn, backend="interpreter")

    for batch in [0, 1, 2, 3, 7, 16, 33, 129]:
        x = rng.uniform(-0.8, 0.8, size=(batch, 4)).astype(dtype)
        y = rng.uniform(-0.8, 0.8, size=(batch, 4)).astype(dtype)
        if batch == 0:
            out_llvm = check_zero_batch_safety(
                jit_llvm, x, y, expected_shapes=[(0, 4)], expected_dtypes=[dtype]
            )
            g_llvm = check_zero_batch_safety(
                grad_llvm, x, y, expected_shapes=[(0, 4)], expected_dtypes=[dtype]
            )
        else:
            out_llvm = jit_llvm(x, y)
            g_llvm = grad_llvm(x, y)
        out_interp = jit_interp(x, y)
        g_interp = grad_interp(x, y)
        assert_allclose_tree(out_llvm, out_interp, rtol=rtol, atol=atol)
        assert_allclose_tree(g_llvm, g_interp, rtol=rtol, atol=atol)

    assert jit_llvm.cache.stats.compiles == 1
    assert jit_interp.cache.stats.compiles == 1
    assert grad_llvm.cache.stats.compiles == 1
    assert grad_interp.cache.stats.compiles == 1

    x_fd = rng.uniform(-0.6, 0.6, size=(5, 4)).astype(dtype)
    y_fd = rng.uniform(-0.6, 0.6, size=(5, 4)).astype(dtype)
    if variant != 2:
        check_grad(
            lambda a: float(np.sum(dag(a, y_fd) ** 2 * dtype.type(0.5))),
            lambda a: grad_llvm(a, y_fd),
            x_fd,
            eps=fd_eps,
            rtol=fd_rtol,
            atol=fd_atol,
        )
    else:
        g_ref = np.asarray(grad_interp(x_fd, y_fd))
        assert_allclose_tree(grad_llvm(x_fd, y_fd), g_ref, rtol=rtol, atol=atol)
    assert grad_llvm.cache.stats.compiles == 1


@pytest.mark.parametrize("dtype_cls", [np.float64, np.float32])
def test_fuzz_2d_dynamic_batch_broadcast_parity_and_grad(
    dtype_cls: type[np.floating[Any]],
) -> None:
    dtype = np.dtype(dtype_cls)
    rtol, atol, fd_eps, fd_rtol, fd_atol = _tols(dtype)
    rng = np.random.default_rng(202611)

    def expr(a: Any, b: Any, c: Any) -> Any:
        z = a * b + np.sin(c)
        return np.exp(dtype.type(0.2) * np.tanh(z)) + np.sqrt(z * z + dtype.type(1.0))

    def loss(a: Any, b: Any, c: Any) -> Any:
        return np.sum(expr(a, b, c) ** 2 * dtype.type(0.5))

    dyn = {0: {0: "P", 1: "T"}, 1: {0: "P"}, 2: {1: "T"}}
    jit_llvm = vt.jit(expr, dynamic_axes=dyn, backend="llvm")
    jit_interp = vt.jit(expr, dynamic_axes=dyn, backend="interpreter")
    grad_llvm = vt.grad(loss, argnums=0, dynamic_axes=dyn, backend="llvm")
    grad_interp = vt.grad(loss, argnums=0, dynamic_axes=dyn, backend="interpreter")

    for p_len, t_len in [(0, 4), (4, 0), (1, 1), (3, 5), (11, 7)]:
        a = rng.uniform(-0.7, 0.7, size=(p_len, t_len, 3)).astype(dtype)
        b = rng.uniform(0.2, 1.2, size=(p_len, 1, 3)).astype(dtype)
        c = rng.uniform(-1.0, 1.0, size=(1, t_len, 3)).astype(dtype)
        if p_len == 0 or t_len == 0:
            out_llvm = check_zero_batch_safety(
                jit_llvm, a, b, c, expected_shapes=[(p_len, t_len, 3)], expected_dtypes=[dtype]
            )
            g_llvm = check_zero_batch_safety(
                grad_llvm, a, b, c, expected_shapes=[(p_len, t_len, 3)], expected_dtypes=[dtype]
            )
        else:
            out_llvm = jit_llvm(a, b, c)
            g_llvm = grad_llvm(a, b, c)
        assert_allclose_tree(out_llvm, jit_interp(a, b, c), rtol=rtol, atol=atol)
        assert_allclose_tree(g_llvm, grad_interp(a, b, c), rtol=rtol, atol=atol)

    assert jit_llvm.cache.stats.compiles == 1
    assert grad_llvm.cache.stats.compiles == 1

    a_fd = rng.uniform(-0.5, 0.5, size=(3, 5, 3)).astype(dtype)
    b_fd = rng.uniform(0.3, 1.0, size=(3, 1, 3)).astype(dtype)
    c_fd = rng.uniform(-0.8, 0.8, size=(1, 5, 3)).astype(dtype)
    check_grad(
        lambda x: float(np.sum(expr(x, b_fd, c_fd) ** 2 * dtype.type(0.5))),
        lambda x: grad_llvm(x, b_fd, c_fd),
        a_fd,
        eps=fd_eps,
        rtol=fd_rtol,
        atol=fd_atol,
    )
    assert grad_llvm.cache.stats.compiles == 1


@pytest.mark.parametrize("dtype_cls", [np.float64, np.float32])
def test_fuzz_cond_branch_polymorphism_and_mixed_preds(
    dtype_cls: type[np.floating[Any]],
) -> None:
    dtype = np.dtype(dtype_cls)
    rtol, atol, fd_eps, fd_rtol, fd_atol = _tols(dtype)
    rng = np.random.default_rng(202619)

    def branched(pred: Any, x: Any, y: Any) -> Any:
        def true_fn(a: Any, b: Any) -> Any:
            return np.sin(a) * b + a * a * dtype.type(0.5)

        def false_fn(a: Any, b: Any) -> Any:
            return np.cos(b) * a - np.log(a * a + dtype.type(1.5))

        return vt.cond(pred, true_fn, false_fn, x, y)

    def loss(pred: Any, x: Any, y: Any) -> Any:
        out = branched(pred, x, y)
        return np.sum(out * out * dtype.type(0.5))

    dyn = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    jit_llvm = vt.jit(branched, dynamic_axes=dyn, backend="llvm")
    jit_interp = vt.jit(branched, dynamic_axes=dyn, backend="interpreter")
    grad_llvm = vt.grad(loss, argnums=1, dynamic_axes=dyn, backend="llvm")
    grad_interp = vt.grad(loss, argnums=1, dynamic_axes=dyn, backend="interpreter")

    for batch in [0, 1, 2, 3, 7, 16, 33, 129]:
        x = rng.uniform(-0.8, 0.8, size=(batch, 3)).astype(dtype)
        y = rng.uniform(-0.8, 0.8, size=(batch, 3)).astype(dtype)
        preds = [
            np.ones((batch,), dtype=np.bool_),
            np.zeros((batch,), dtype=np.bool_),
            rng.integers(0, 2, size=(batch,), dtype=np.int8).astype(np.bool_),
        ]
        for pred in preds:
            if batch == 0:
                out_llvm = check_zero_batch_safety(
                    jit_llvm, pred, x, y, expected_shapes=[(0, 3)], expected_dtypes=[dtype]
                )
                g_llvm = check_zero_batch_safety(
                    grad_llvm, pred, x, y, expected_shapes=[(0, 3)], expected_dtypes=[dtype]
                )
            else:
                out_llvm = jit_llvm(pred, x, y)
                g_llvm = grad_llvm(pred, x, y)
            assert_allclose_tree(out_llvm, jit_interp(pred, x, y), rtol=rtol, atol=atol)
            assert_allclose_tree(g_llvm, grad_interp(pred, x, y), rtol=rtol, atol=atol)

    assert jit_llvm.cache.stats.compiles == 1
    assert grad_llvm.cache.stats.compiles == 1

    pred_fd = np.array([True, False, True, False, True, False, True], dtype=np.bool_)
    x_fd = rng.uniform(-0.7, 0.7, size=(7, 3)).astype(dtype)
    y_fd = rng.uniform(-0.7, 0.7, size=(7, 3)).astype(dtype)
    check_grad(
        lambda a: float(np.sum(branched(pred_fd, a, y_fd) ** 2 * dtype.type(0.5))),
        lambda a: grad_llvm(pred_fd, a, y_fd),
        x_fd,
        eps=fd_eps,
        rtol=fd_rtol,
        atol=fd_atol,
    )
    assert grad_llvm.cache.stats.compiles == 1


@pytest.mark.parametrize("dtype_cls", [np.float64, np.float32])
def test_fuzz_gather_scatter_index_graphs(
    dtype_cls: type[np.floating[Any]],
) -> None:
    dtype = np.dtype(dtype_cls)
    rtol, atol, fd_eps, fd_rtol, fd_atol = _tols(dtype)
    rng = np.random.default_rng(202627)

    def graph_step(x: Any, src: Any, dst: Any, w: Any) -> Any:
        xs = x[src]
        xd = x[dst]
        diff = xs - xd
        msg = (w * np.tanh(diff)) + dtype.type(0.1) * diff
        out = vt.scatter_add(x, src, msg)
        return vt.scatter_add(out, dst, -msg)

    def loss(x: Any, src: Any, dst: Any, w: Any) -> Any:
        out = graph_step(x, src, dst, w)
        return np.sum(out * out * dtype.type(0.5))

    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}}
    jit_llvm = vt.jit(graph_step, dynamic_axes=dyn, backend="llvm")
    jit_interp = vt.jit(graph_step, dynamic_axes=dyn, backend="interpreter")
    grad_llvm = vt.grad(loss, argnums=0, dynamic_axes=dyn, backend="llvm")
    grad_interp = vt.grad(loss, argnums=0, dynamic_axes=dyn, backend="interpreter")

    for n_verts, n_edges in [(1, 0), (5, 0), (1, 1), (3, 7), (8, 19), (17, 41), (0, 0)]:
        x = rng.uniform(-0.8, 0.8, size=(n_verts, 3)).astype(dtype)
        if n_edges == 0:
            src = np.empty((0,), dtype=np.int32)
            dst = np.empty((0,), dtype=np.int32)
            w = np.empty((0, 1), dtype=dtype)
        else:
            src = rng.integers(0, n_verts, size=(n_edges,), dtype=np.int32)
            dst = rng.integers(0, n_verts, size=(n_edges,), dtype=np.int32)
            if n_edges >= 2:
                src[1] = src[0]
                dst[1] = dst[0]
            w = rng.uniform(0.2, 1.0, size=(n_edges, 1)).astype(dtype)
        if n_verts == 0 or n_edges == 0:
            out_llvm = check_zero_batch_safety(
                jit_llvm, x, src, dst, w, expected_shapes=[(n_verts, 3)], expected_dtypes=[dtype]
            )
            g_llvm = check_zero_batch_safety(
                grad_llvm, x, src, dst, w, expected_shapes=[(n_verts, 3)], expected_dtypes=[dtype]
            )
        else:
            out_llvm = jit_llvm(x, src, dst, w)
            g_llvm = grad_llvm(x, src, dst, w)
        assert_allclose_tree(out_llvm, jit_interp(x, src, dst, w), rtol=rtol, atol=atol)
        assert_allclose_tree(g_llvm, grad_interp(x, src, dst, w), rtol=rtol, atol=atol)

    assert jit_llvm.cache.stats.compiles == 1
    assert jit_interp.cache.stats.compiles == 1
    assert grad_llvm.cache.stats.compiles == 1
    assert grad_interp.cache.stats.compiles == 1

    x_fd = rng.uniform(-0.7, 0.7, size=(6, 3)).astype(dtype)
    src_fd = np.array([0, 0, 1, 2, 3, 4, 5, 2, 1, 0], dtype=np.int32)
    dst_fd = np.array([1, 1, 2, 3, 4, 5, 0, 5, 4, 3], dtype=np.int32)
    w_fd = rng.uniform(0.2, 0.9, size=(10, 1)).astype(dtype)
    check_grad(
        lambda a: float(np.sum(graph_step(a, src_fd, dst_fd, w_fd) ** 2 * dtype.type(0.5))),
        lambda a: grad_llvm(a, src_fd, dst_fd, w_fd),
        x_fd,
        eps=fd_eps,
        rtol=fd_rtol,
        atol=fd_atol,
    )
    assert grad_llvm.cache.stats.compiles == 1


@pytest.mark.parametrize("backend", ["llvm", "interpreter"])
@pytest.mark.parametrize("bad_idx", [-1, 5, 100])
def test_fuzz_gather_out_of_bounds_raises(backend: str, bad_idx: int) -> None:
    def gather_sum(table: Any, idx: Any) -> Any:
        return np.sum(table[idx], axis=-1)

    fn = vt.jit(gather_sum, dynamic_axes={0: {0: "V"}, 1: {0: "E"}}, backend=backend)
    table = np.arange(15, dtype=np.float64).reshape(5, 3)
    ok_idx = np.array([0, 2, 4, 1], dtype=np.int32)
    out = fn(table, ok_idx)
    assert out.shape == (4,)

    oom_idx = np.array([0, bad_idx, 2], dtype=np.int32)
    with pytest.raises(vt.VectroBoundsError):
        fn(table, oom_idx)

    small_table = np.arange(9, dtype=np.float64).reshape(3, 3)
    shrunk_oob = np.array([0, 3], dtype=np.int32)
    with pytest.raises(vt.VectroBoundsError):
        fn(small_table, shrunk_oob)

    assert fn.cache.stats.compiles == 1
