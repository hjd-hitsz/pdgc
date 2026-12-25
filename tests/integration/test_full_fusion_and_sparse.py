from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

import pdgc as pg
from pdgc.compiler.autodiff._graph_ops import GraphEmitter
from pdgc.compiler.ir.tensor_ir import ScalarOp, TensorGraph
from pdgc.solvers.constrained import DefaultQPSubsolver


def _rosenbrock(x: Any) -> Any:
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def _se2_residuals(
    poses: Any, edge_i: Any, edge_j: Any, meas: Any, anchor: Any
) -> tuple[Any, Any]:
    r_anc = 4.0 * (poses[0] - anchor)
    pi, pj = poses[edge_i], poses[edge_j]
    c, s = np.cos(pi[:, 2]), np.sin(pi[:, 2])
    dx, dy = pj[:, 0] - pi[:, 0], pj[:, 1] - pi[:, 1]
    ex, ey = c * dx + s * dy - meas[:, 0], -s * dx + c * dy - meas[:, 1]
    dth = pj[:, 2] - pi[:, 2] - meas[:, 2]
    eth = np.arctan2(np.sin(dth), np.cos(dth))
    err = np.stack([ex, ey, eth], axis=1)
    sq = np.sum(err * err, axis=1)
    scale = pg.cond(
        sq <= 0.25, lambda a: np.ones_like(a), lambda a: np.sqrt(0.5 / np.sqrt(a)), sq
    )
    return r_anc, err * scale[:, None]


def _make_se2_graph(
    v_cnt: int, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 2.0 * np.pi, v_cnt, endpoint=False)
    truth = np.stack([4.0 * np.cos(t), 4.0 * np.sin(t), t + 0.5 * np.pi], axis=1)
    truth[:, 2] = np.arctan2(np.sin(truth[:, 2]), np.cos(truth[:, 2]))
    rng = np.random.default_rng(seed + v_cnt)
    init = truth + rng.normal(scale=np.array([0.08, 0.08, 0.04]), size=truth.shape)
    init[0] = truth[0]
    pairs = [(i, (i + 1) % v_cnt) for i in range(v_cnt)]
    pairs.extend((i, (i + 5) % v_cnt) for i in range(0, v_cnt, 3))
    ei = np.array([p[0] for p in pairs], dtype=np.int32)
    ej = np.array([p[1] for p in pairs], dtype=np.int32)
    dx, dy = truth[ej, 0] - truth[ei, 0], truth[ej, 1] - truth[ei, 1]
    c, s = np.cos(truth[ei, 2]), np.sin(truth[ei, 2])
    dth = truth[ej, 2] - truth[ei, 2]
    meas = np.stack(
        [c * dx + s * dy, -s * dx + c * dy, np.arctan2(np.sin(dth), np.cos(dth))], axis=1
    )
    return truth, init, ei, ej, meas, truth[0].copy()


def test_all_11_primary_solvers_native_fused_single_ffi() -> None:
    x0 = np.array([-1.2, 1.0, -1.2, 1.0], dtype=np.float64)
    opts = pg.SolverOptions(max_iter=400, tol=1e-8, gtol=1e-8, backend="llvm")
    lb = np.array([-0.5, -0.5, 0.2, -0.5], dtype=np.float64)
    ub = np.array([0.8, 0.7, 0.9, 0.6], dtype=np.float64)

    for res in (
        pg.LBFGS(_rosenbrock, history_size=12, options=opts).run(x0),
        pg.BFGS(_rosenbrock, options=opts).run(x0),
        pg.DenseNewton(_rosenbrock, options=opts).run(x0),
        pg.NewtonCG(_rosenbrock, options=opts).run(x0),
    ):
        assert res.converged and res.execution_mode == "native_fused"
        assert res.ffi_calls == 1 and res.python_callbacks == 0
        assert np.allclose(res.params, np.ones(4), atol=1e-5)

    for res in (
        pg.LBFGSB(_rosenbrock, bounds=(lb, ub), options=opts).run(x0),
        pg.BFGS(_rosenbrock, bounds=(lb, ub), options=opts).run(x0),
    ):
        assert res.converged and res.execution_mode == "native_fused"
        assert res.ffi_calls == 1 and res.python_callbacks == 0
        assert np.all(res.params >= lb - 1e-12) and np.all(res.params <= ub + 1e-12)

    def saddle_obj(x: Any) -> Any:
        return (x[0] ** 2 - 1.0) ** 2 + (x[1] - 0.5) ** 2

    r_tr = pg.TrustRegionNewtonCG(saddle_obj, options=opts).run(np.array([0.05, -2.0]))
    assert r_tr.converged and r_tr.execution_mode == "native_fused"
    assert r_tr.ffi_calls == 1 and r_tr.python_callbacks == 0
    assert np.isclose(abs(r_tr.params[0]), 1.0, atol=1e-6) and np.isclose(r_tr.params[1], 0.5)

    def batch_obj(x: Any, tgt: Any) -> Any:
        diff = x - tgt
        return 0.5 * np.sum(diff * diff, axis=1) + 0.1 * np.sum(diff**4, axis=1)

    rng = np.random.default_rng(17)
    xb0, tgt = rng.normal(size=(16, 3)), rng.uniform(-1.5, 1.5, size=(16, 3))
    with pg.thread_limits(1):
        r_bb = pg.BatchedBFGS(batch_obj, options=opts).run(xb0, tgt)
        r_bn = pg.BatchedNewton(batch_obj, options=opts).run(xb0, tgt)
    for res in (r_bb, r_bn):
        assert res.converged and res.execution_mode == "native_fused"
        assert res.ffi_calls == 1 and res.python_callbacks == 0
        assert np.allclose(res.params, tgt, atol=1e-6)

    def ros_res(x: Any) -> Any:
        return np.stack([1.0 - x[0], 10.0 * (x[1] - x[0] * x[0])])

    for cls in (pg.GaussNewton, pg.LevenbergMarquardt):
        r_d = cls(ros_res, linear_solver="dense", options=opts).run(np.array([-1.2, 1.0]))
        assert r_d.converged and r_d.execution_mode == "native_fused"
        assert r_d.ffi_calls == 1 and r_d.python_callbacks == 0
        assert np.allclose(r_d.params, [1.0, 1.0], atol=1e-7)

    truth, init, ei, ej, meas, anchor = _make_se2_graph(20)
    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}}
    ls_opts = pg.SolverOptions(max_iter=80, tol=1e-9, gtol=1e-9, backend="llvm")
    for cls, lmode in (
        (pg.GaussNewton, "sparse"),
        (pg.LevenbergMarquardt, "sparse"),
        (pg.LevenbergMarquardt, "cg"),
    ):
        r_sp = cls(_se2_residuals, linear_solver=lmode, dynamic_axes=dyn, options=ls_opts).run(
            init, ei, ej, meas, anchor
        )
        assert r_sp.converged and r_sp.execution_mode == "native_fused"
        assert r_sp.ffi_calls == 1 and r_sp.python_callbacks == 0
        assert np.max(np.abs(r_sp.params[:, :2] - truth[:, :2])) < 1e-5

    alm_opts = pg.SolverOptions(max_iter=35, tol=1e-7, gtol=1e-7, backend="llvm")
    for inner in ("lbfgs", "lbfgsb", "newton_cg"):
        bnds = (np.array([-5.0, -5.0]), np.array([5.0, 5.0])) if inner == "lbfgsb" else None
        r_alm = pg.AugmentedLagrangian(
            lambda x: 0.5 * (x[0] ** 2 + x[1] ** 2),
            eq_fun=lambda x: np.stack([x[0] + x[1] - 1.0]),
            ineq_fun=lambda x: np.stack([0.7 - x[0]]),
            bounds=bnds,
            inner_solver=inner,
            init_rho=2.0,
            options=alm_opts,
        ).run(np.array([0.0, 0.0]))
        assert r_alm.converged and r_alm.execution_mode == "native_fused"
        assert r_alm.ffi_calls == 1 and r_alm.python_callbacks == 0
        assert r_alm.constraint_violation < 1e-6
        assert np.allclose(r_alm.params, [0.7, 0.3], atol=1e-5)


def test_honest_telemetry_for_non_fused_paths() -> None:
    r_sqp_fused = pg.SQP(
        lambda x: (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2,
        eq_fun=lambda x: np.stack([x[0] + x[1] - 1.5]),
        options=pg.SolverOptions(max_iter=60, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(np.array([0.0, 0.0]))
    assert r_sqp_fused.converged and r_sqp_fused.execution_mode == "native_fused"
    assert r_sqp_fused.ffi_calls == 1 and r_sqp_fused.python_callbacks == 0

    r_sqp = pg.SQP(
        lambda x: (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2,
        eq_fun=lambda x: np.stack([x[0] + x[1] - 1.5]),
        qp_subsolver=DefaultQPSubsolver(),
        options=pg.SolverOptions(max_iter=60, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(np.array([0.0, 0.0]))
    assert r_sqp.converged and r_sqp.execution_mode == "compiled_oracle"
    assert r_sqp.ffi_calls > 1 and r_sqp.python_callbacks == 0

    r_interp = pg.LBFGS(
        _rosenbrock,
        options=pg.SolverOptions(max_iter=200, tol=1e-6, gtol=1e-6, backend="interpreter"),
    ).run(np.array([-1.2, 1.0]))
    assert r_interp.converged and r_interp.execution_mode == "compiled_oracle"
    assert r_interp.ffi_calls > 1 and r_interp.python_callbacks == 0

    f64 = np.dtype(np.float64)

    @pg.custom_op(
        name="py_square_telemetry",
        in_shapes=[(2,)],
        in_dtypes=[f64],
        out_shapes=[(2,)],
        out_dtypes=[f64],
    )
    def py_sq(x: np.ndarray) -> np.ndarray:
        return x * x

    @py_sq.vjp
    def py_sq_vjp(
        graph: TensorGraph,
        in_ids: tuple[int, ...],
        out_ids: tuple[int, ...],
        cot_ids: tuple[int, ...],
    ) -> tuple[int]:
        em = GraphEmitter(graph)
        x_id = in_ids[0]
        two = em.const_fill(2.0, em.node(x_id).shape, f64)
        return (em.elem(ScalarOp.MUL, (cot_ids[0], em.elem(ScalarOp.MUL, (two, x_id)))),)

    r_py = pg.LBFGS(
        lambda x: np.sum(py_sq(x - np.array([1.0, -2.0]))),
        options=pg.SolverOptions(max_iter=60, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(np.array([0.0, 0.0]))
    assert r_py.converged and r_py.execution_mode == "python_fallback"
    assert r_py.python_callbacks > 0 and np.allclose(r_py.params, [1.0, -2.0], atol=1e-5)


@pytest.mark.parametrize(
    ("cls", "linear_solver", "cg_max_iter"),
    [
        (pg.LevenbergMarquardt, "sparse", None),
        (pg.LevenbergMarquardt, "cg", 800),
        (pg.GaussNewton, "sparse", None),
    ],
)
def test_large_scale_se2_public_solvers_zero_recomp(
    cls: type[pg.LevenbergMarquardt] | type[pg.GaussNewton],
    linear_solver: str,
    cg_max_iter: int | None,
) -> None:
    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}}
    opts = pg.SolverOptions(max_iter=80, tol=1e-10, gtol=1e-10, xtol=0.0, ftol=0.0, backend="llvm")
    kwargs: dict[str, Any] = {
        "linear_solver": linear_solver,
        "dynamic_axes": dyn,
        "options": opts,
        "cg_tol": 1e-6,
    }
    if cg_max_iter is not None:
        kwargs["cg_max_iter"] = cg_max_iter
    solver = cls(_se2_residuals, **kwargs)

    for v_cnt in (25, 200, 1000):
        truth, init, ei, ej, meas, anchor = _make_se2_graph(v_cnt)
        t0 = time.perf_counter()
        res = solver.run(init, ei, ej, meas, anchor)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        assert res.converged and res.value < 1e-9 and res.compile_count == 1
        assert res.execution_mode == "native_fused" and res.ffi_calls == 1
        assert res.python_callbacks == 0
        assert np.max(np.abs(res.params[:, :2] - truth[:, :2])) < 1e-4
        if v_cnt == 1000:
            print(
                f"[PUBLIC BENCH] {cls.__name__}({linear_solver}) V=1000: "
                f"{elapsed_ms:.2f} ms, iters={res.num_iters}, val={res.value:.2e}"
            )
    assert solver.cache.stats.compiles == 1


def test_multithreaded_batched_newton_and_bfgs_parity() -> None:
    def batch_obj(x: Any, tgt: Any, w: Any) -> Any:
        diff = x - tgt
        return 0.5 * np.sum(w * diff * diff, axis=1) + 0.1 * np.sum(diff**4, axis=1)

    dyn = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    opts = pg.SolverOptions(max_iter=100, tol=1e-10, gtol=1e-10, backend="llvm")
    rng = np.random.default_rng(2026)
    x0 = rng.normal(size=(512, 4))
    tgt = rng.uniform(-1.5, 1.5, size=(512, 4))
    w = rng.uniform(0.5, 3.0, size=(512, 4))

    for cls in (pg.BatchedNewton, pg.BatchedBFGS):
        solver = cls(batch_obj, dynamic_axes=dyn, options=opts)
        with pg.thread_limits(1):
            r1 = solver.run(x0, tgt, w)
        with pg.thread_limits(4):
            r4 = solver.run(x0, tgt, w)
        assert r1.converged and r4.converged
        assert r1.execution_mode == "native_fused" and r4.execution_mode == "native_fused"
        assert r1.ffi_calls == 1 and r4.ffi_calls > 1
        assert r1.python_callbacks == 0 and r4.python_callbacks == 0
        assert np.max(np.abs(r1.params - r4.params)) < 1e-12
        assert abs(r1.value - r4.value) < 1e-12
        assert np.allclose(r4.params, tgt, atol=1e-8)

        r0 = solver.run(np.empty((0, 4)), np.empty((0, 4)), np.empty((0, 4)))
        assert r0.converged and r0.execution_mode == "native_fused" and r0.value == 0.0
        assert solver.cache.stats.compiles == 1


def test_8_thread_concurrent_shared_solvers_barrier_stress() -> None:
    def quad_obj(x: Any, tgt: Any) -> Any:
        diff = x - tgt
        return 0.5 * np.sum(diff * diff) + 0.05 * np.sum(diff**4)

    def batch_obj(x: Any, tgt: Any) -> Any:
        diff = x - tgt
        return 0.5 * np.sum(diff * diff, axis=1) + 0.05 * np.sum(diff**4, axis=1)

    opts = pg.SolverOptions(max_iter=120, tol=1e-9, gtol=1e-9, backend="llvm")
    lbfgs = pg.LBFGS(quad_obj, dynamic_axes={0: {0: "N"}, 1: {0: "N"}}, options=opts)
    lm = pg.LevenbergMarquardt(
        _se2_residuals,
        linear_solver="sparse",
        dynamic_axes={0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}},
        options=pg.SolverOptions(max_iter=60, tol=1e-9, gtol=1e-9, backend="llvm"),
    )
    bbfgs = pg.BatchedBFGS(batch_obj, dynamic_axes={0: {0: "B"}, 1: {0: "B"}}, options=opts)
    n_threads = 8
    barrier = threading.Barrier(n_threads)

    def worker(tid: int) -> None:
        rng = np.random.default_rng(500 + tid)
        n_len = 6 + tid * 3
        tgt_q, x0_q = rng.uniform(-2.0, 2.0, size=(n_len, 2)), np.zeros((n_len, 2))
        truth, init, ei, ej, meas, anchor = _make_se2_graph(10 + tid * 4, seed=100 + tid)
        b_len = 4 + tid * 2
        tgt_b, x0_b = rng.uniform(-1.5, 1.5, size=(b_len, 3)), rng.normal(size=(b_len, 3))

        barrier.wait()
        r_lb = lbfgs.run(x0_q, tgt_q)
        r_lm = lm.run(init, ei, ej, meas, anchor)
        with pg.thread_limits(1):
            r_bb = bbfgs.run(x0_b, tgt_b)

        assert r_lb.converged and r_lb.execution_mode == "native_fused"
        assert r_lb.python_callbacks == 0 and np.allclose(r_lb.params, tgt_q, atol=1e-6)
        assert r_lm.converged and r_lm.execution_mode == "native_fused"
        assert r_lm.python_callbacks == 0
        assert np.max(np.abs(r_lm.params[:, :2] - truth[:, :2])) < 1e-4
        assert r_bb.converged and r_bb.execution_mode == "native_fused"
        assert r_bb.python_callbacks == 0 and np.allclose(r_bb.params, tgt_b, atol=1e-6)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for fut in [pool.submit(worker, tid) for tid in range(n_threads)]:
            fut.result()

    assert lbfgs.cache.stats.compiles == 1
    assert lm.cache.stats.compiles == 1
    assert bbfgs.cache.stats.compiles == 1


def test_interpreter_llvm_parity_1d_to_2d_singleton_broadcast() -> None:
    def weighted_gather(x: Any, idx: Any, w: Any) -> Any:
        return np.sum((x[idx] * w[:, None]) ** 2)

    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}}
    f_interp = pg.jit(weighted_gather, dynamic_axes=dyn, backend="interpreter")
    f_llvm = pg.jit(weighted_gather, dynamic_axes=dyn, backend="llvm")
    g_interp = pg.grad(weighted_gather, dynamic_axes=dyn, backend="interpreter")
    g_llvm = pg.grad(weighted_gather, dynamic_axes=dyn, backend="llvm")

    rng = np.random.default_rng(33)
    for v_cnt, e_cnt in ((5, 12), (8, 0), (15, 30)):
        x = rng.standard_normal((v_cnt, 3))
        idx = rng.integers(0, v_cnt, size=(e_cnt,), dtype=np.int32)
        w = rng.uniform(0.5, 2.5, size=(e_cnt,))
        np.testing.assert_allclose(f_interp(x, idx, w), f_llvm(x, idx, w), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g_interp(x, idx, w), g_llvm(x, idx, w), rtol=1e-12, atol=1e-12)
