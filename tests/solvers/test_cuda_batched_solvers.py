from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pdgc as pg
from examples.batched_local_ik import (
    batched_ik_objective,
    build_batched_ik_scenario,
    make_batched_bfgs_ik_solver,
    make_batched_newton_ik_solver,
    solve_batched_ik_scenario,
)
from examples.qp_batched_filter import build_batched_cbf_scenario
from pdgc.compiler.autodiff import jacfwd_graph, value_and_grad_graph
from pdgc.compiler.autodiff._graph_ops import GraphEmitter
from pdgc.compiler.autodiff._shape_ops import clone_tensor_graph
from pdgc.compiler.ir.kernel_ir import KernelIR
from pdgc.compiler.ir.tensor_ir import TensorOp
from pdgc.compiler.passes import optimize_and_lower
from pdgc.compiler.runtime.cuda.device_array import DeviceArray, is_device_array, to_device
from pdgc.compiler.runtime.cuda.driver import cuda_available
from pdgc.compiler.runtime.cuda.engine import CUDAJITEngine
from pdgc.compiler.runtime.cuda.solver_emit import (
    emit_cuda_batched_bfgs_module,
    emit_cuda_batched_newton_module,
    emit_cuda_batched_qp_module,
)
from pdgc.frontend.tracer.trace import trace_function
from pdgc.solvers._cuda_runners import (
    build_cuda_batched_bfgs_runner,
    build_cuda_batched_newton_runner,
)
from pdgc.solvers.base import SolverOptions, SolverStatus
from pdgc.solvers.qp._cuda_qp_runner import _CUDAQPRegistry, run_cuda_batched_qp
from pdgc.solvers.qp.types import QPOptions, QPStatus, QPWarmStart
from pdgc.typing.pytree import FlatLayout, PyTreeDef
from pdgc.typing.shapes import HybridShape, SymDim


class _ExternalCUDAView:
    def __init__(self, arr: DeviceArray) -> None:
        self._arr = arr

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return self._arr.__cuda_array_interface__


def _compile_batched_irs(
    fun: Callable[..., Any],
    sample_args: tuple[Any, ...],
    dyn_axes: Mapping[Any, Any],
    *,
    with_hess: bool,
    with_obj: bool = True,
    name: str,
) -> tuple[KernelIR, SymDim, int, FlatLayout]:
    prog = trace_function(fun, sample_args, argnums=0, dynamic_axes=dict(dyn_axes))
    f_id = prog.output_ids[0]
    x_id = prog.inputs[0].node_id
    x_node = prog.graph.nodes[x_id]
    b_dim = x_node.shape.batch_dims[0]
    assert isinstance(b_dim, SymDim)
    n = x_node.shape.inner_size
    dt = x_node.dtype
    cloned = clone_tensor_graph(prog.graph)
    em = GraphEmitter(cloned)
    loss_id = em.reduce(TensorOp.BATCH_REDUCE_SUM, f_id, (0,), keepdims=False)
    vg = value_and_grad_graph(cloned, loss_id, (x_id,))
    layout = FlatLayout.from_specs(PyTreeDef("leaf"), [HybridShape((b_dim, n))], [dt])
    if not with_hess:
        return optimize_and_lower(vg.graph, (f_id, *vg.grad_ids), name=name), b_dim, n, layout
    jf = jacfwd_graph(vg.graph, vg.grad_ids[0], (x_id,))
    jem = GraphEmitter(jf.graph)
    g_flat = jem.reshape_inner(vg.grad_ids[0], HybridShape((b_dim, n)))
    h_flat = jem.reshape_inner(jf.jac_ids[0], HybridShape((b_dim, n, n)))
    outs = (f_id, g_flat, h_flat) if with_obj else (g_flat, h_flat)
    return optimize_and_lower(jf.graph, outs, name=name), b_dim, n, layout


def _quad_obj(x: Any, center: Any, weights: Any) -> Any:
    diff = x - center
    return 0.5 * np.sum(weights * diff * diff, axis=1)


def _quad_no_extra_obj(x: Any) -> Any:
    diff = x - 1.25
    return 0.5 * np.sum(diff * diff, axis=1)


def _make_box_qp(batch_size: int, n: int, dtype: np.dtype, seed: int = 77) -> tuple[Any, ...]:
    dt = np.dtype(dtype)
    if batch_size == 0:
        return (
            np.empty((0, n, n), dtype=dt), np.empty((0, n), dtype=dt),
            np.empty((0, 0, n), dtype=dt), np.empty((0, 0), dtype=dt), np.empty((0, 0), dtype=dt),
            np.empty((0, n), dtype=dt), np.empty((0, n), dtype=dt),
        )
    rng = np.random.default_rng(seed + batch_size)
    fac = rng.normal(scale=0.3, size=(batch_size, n, n))
    p = np.einsum("bik,bjk->bij", fac, fac) + 0.5 * np.eye(n)[None, :, :]
    q = rng.normal(scale=1.5, size=(batch_size, n))
    lx = rng.uniform(-1.0, -0.1, size=(batch_size, n))
    ux = rng.uniform(0.1, 1.0, size=(batch_size, n))
    return (
        np.ascontiguousarray(p, dtype=dt), np.ascontiguousarray(q, dtype=dt),
        np.empty((batch_size, 0, n), dtype=dt), np.empty((batch_size, 0), dtype=dt),
        np.empty((batch_size, 0), dtype=dt),
        np.ascontiguousarray(lx, dtype=dt), np.ascontiguousarray(ux, dtype=dt),
    )


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
def test_cuda_solver_ptx_has_no_extern_symbols() -> None:
    engine = CUDAJITEngine.default()
    qp_mod = emit_cuda_batched_qp_module(4, 6, np.dtype(np.float64), entry_name="chk_qp")
    _, _, ptx_qp = engine.compile_module(qp_mod, ("chk_qp",), opt_level=3)
    assert ".visible .entry chk_qp" in ptx_qp
    assert ".extern" not in ptx_qp

    sc = build_batched_ik_scenario(4)
    dyn = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    fg_ir, b_dim, n, _ = _compile_batched_irs(
        batched_ik_objective,
        (sc.q_init, sc.target_pose, sc.q_nom, sc.link_lengths),
        dyn, with_hess=False, name="chk_ik_fg",
    )
    bfgs_mod = emit_cuda_batched_bfgs_module(fg_ir, b_dim, n, entry_name="chk_bfgs")
    _, _, ptx_bfgs = engine.compile_module(bfgs_mod, ("chk_bfgs",), opt_level=3)
    assert ".visible .entry chk_bfgs" in ptx_bfgs
    assert ".extern" not in ptx_bfgs

    fgh_ir, b_dim2, n2, _ = _compile_batched_irs(
        batched_ik_objective,
        (sc.q_init, sc.target_pose, sc.q_nom, sc.link_lengths),
        dyn, with_hess=True, name="chk_ik_fgh",
    )
    newt_mod = emit_cuda_batched_newton_module(fgh_ir, b_dim2, n2, entry_name="chk_newton")
    _, _, ptx_newt = engine.compile_module(newt_mod, ("chk_newton",), opt_level=3)
    assert ".visible .entry chk_newton" in ptx_newt
    assert ".extern" not in ptx_newt


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cuda_batched_qp_cbf_parity_and_cache(dtype: Any) -> None:
    dt = np.dtype(dtype)
    tol = 1e-8 if dt == np.float64 else 1e-4
    atol = 1e-6 if dt == np.float64 else 2e-3
    opts = QPOptions(eps_abs=tol, eps_rel=tol, max_outer=60, max_inner=40)
    cpu_solver = pg.BatchedQP(4, 6, dtype=dt, options=opts)
    _CUDAQPRegistry._batched_cache.clear()
    total_compiled = 0

    for b in (0, 1, 17, 256, 2048):
        sc = build_batched_cbf_scenario(b)
        P, q, A = sc.P.astype(dt), sc.q.astype(dt), sc.A.astype(dt)
        l, u, lx, ux = sc.l.astype(dt), sc.u.astype(dt), sc.lx.astype(dt), sc.ux.astype(dt)
        res_gpu, compiled = run_cuda_batched_qp(4, 6, P, q, A, l, u, lx, ux, opts)
        res_cpu = cpu_solver.solve(P, q, A, l, u, lx, ux)
        total_compiled += compiled

        assert res_gpu.execution_mode == "cuda_fused"
        assert res_gpu.python_callbacks == 0
        assert res_gpu.ffi_calls == (0 if b == 0 else 1)
        assert res_gpu.compile_count == (0 if b == 0 else 1)
        assert res_gpu.x.dtype == dt and res_gpu.x.shape == (b, 4)
        assert res_gpu.y.dtype == dt and res_gpu.y.shape == (b, 6)
        assert res_gpu.z.dtype == dt and res_gpu.z.shape == (b, 4)
        if b > 0:
            assert np.all(res_gpu.converged)
            assert res_gpu.statuses == res_cpu.statuses
            np.testing.assert_allclose(res_gpu.x, res_cpu.x, rtol=atol, atol=atol)
            np.testing.assert_allclose(res_gpu.values, res_cpu.values, rtol=atol, atol=atol)
            np.testing.assert_allclose(res_gpu.y, res_cpu.y, rtol=atol, atol=atol)
            np.testing.assert_allclose(res_gpu.z, res_cpu.z, rtol=atol, atol=atol)

    assert total_compiled == 1
    assert _CUDAQPRegistry._batched_cache.stats.compiles == 1


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cuda_batched_qp_box_only_warm_start_and_device_zero_copy(dtype: Any) -> None:
    dt = np.dtype(dtype)
    tol = 1e-8 if dt == np.float64 else 1e-4
    atol = 1e-6 if dt == np.float64 else 2e-3
    opts = QPOptions(eps_abs=tol, eps_rel=tol, max_outer=60, max_inner=40)
    cpu_box = pg.BatchedQP(5, 0, dtype=dt, options=opts)

    for b in (0, 1, 17, 256, 2048):
        P, q, A, l, u, lx, ux = _make_box_qp(b, 5, dt)
        res_gpu, _ = run_cuda_batched_qp(5, 0, P, q, A, l, u, lx, ux, opts)
        res_cpu = cpu_box.solve(P, q, A, l, u, lx, ux)
        assert res_gpu.execution_mode == "cuda_fused"
        assert res_gpu.ffi_calls == (0 if b == 0 else 1)
        if b > 0:
            assert np.all(res_gpu.converged)
            np.testing.assert_allclose(res_gpu.x, res_cpu.x, rtol=atol, atol=atol)
            np.testing.assert_allclose(res_gpu.z, res_cpu.z, rtol=atol, atol=atol)

    sc = build_batched_cbf_scenario(64)
    p_h, q_h, a_h = sc.P.astype(dt), sc.q.astype(dt), sc.A.astype(dt)
    l_h, u_h, lx_h, ux_h = sc.l.astype(dt), sc.u.astype(dt), sc.lx.astype(dt), sc.ux.astype(dt)
    p_d, q_d, a_d, l_d, u_d, lx_d, ux_d = to_device((p_h, q_h, a_h, l_h, u_h, lx_h, ux_h))
    res_host, _ = run_cuda_batched_qp(4, 6, p_h, q_h, a_h, l_h, u_h, lx_h, ux_h, opts)
    res_dev, _ = run_cuda_batched_qp(
        4, 6, _ExternalCUDAView(p_d), _ExternalCUDAView(q_d), _ExternalCUDAView(a_d),
        _ExternalCUDAView(l_d), _ExternalCUDAView(u_d),
        _ExternalCUDAView(lx_d), _ExternalCUDAView(ux_d), opts,
    )
    assert is_device_array(res_dev.x) and is_device_array(res_dev.y) and is_device_array(res_dev.z)
    assert res_dev.ffi_calls == 1 and res_dev.execution_mode == "cuda_fused"
    x_dev_out: Any = res_dev.x
    y_dev_out: Any = res_dev.y
    z_dev_out: Any = res_dev.z
    np.testing.assert_allclose(x_dev_out.to_numpy(), res_host.x, rtol=atol, atol=atol)
    np.testing.assert_allclose(y_dev_out.to_numpy(), res_host.y, rtol=atol, atol=atol)
    np.testing.assert_allclose(z_dev_out.to_numpy(), res_host.z, rtol=atol, atol=atol)

    x_before = x_dev_out.to_numpy().copy()
    ws = QPWarmStart(x=res_dev.x, y=res_dev.y, z=res_dev.z)
    res_warm, _ = run_cuda_batched_qp(
        4, 6, p_d, q_d, a_d, l_d, u_d, lx_d, ux_d, opts, warm_start=ws
    )
    assert is_device_array(res_warm.x) and np.all(res_warm.converged)
    assert np.all(res_warm.num_outer_iters <= res_dev.num_outer_iters)
    assert np.max(res_warm.num_outer_iters) == 0
    x_warm_out: Any = res_warm.x
    np.testing.assert_array_equal(x_dev_out.to_numpy(), x_before)
    np.testing.assert_allclose(x_warm_out.to_numpy(), res_host.x, rtol=atol, atol=atol)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cuda_batched_qp_n0_host_and_device(dtype: Any) -> None:
    dt = np.dtype(dtype)
    opts = QPOptions(eps_abs=1e-6, eps_rel=1e-6)
    P = np.empty((3, 0, 0), dtype=dt)
    q = np.empty((3, 0), dtype=dt)
    A = np.empty((3, 2, 0), dtype=dt)
    l = np.array([[-1.0, -0.5], [1.0, -1.0], [2.0, -1.0]], dtype=dt)
    u = np.array([[1.0, 0.5], [2.0, 1.0], [1.0, 1.0]], dtype=dt)
    lx = np.empty((3, 0), dtype=dt)
    ux = np.empty((3, 0), dtype=dt)

    res_h, c_h = run_cuda_batched_qp(0, 2, P, q, A, l, u, lx, ux, opts)
    assert c_h == 0 and res_h.ffi_calls == 0 and res_h.execution_mode == "cuda_fused"
    assert res_h.statuses == (
        QPStatus.CONVERGED, QPStatus.PRIMAL_INFEASIBLE, QPStatus.BOUNDS_ERROR,
    )
    assert np.array_equal(res_h.converged, np.array([True, False, False]))

    p_d, q_d, a_d, l_d, u_d, lx_d, ux_d = to_device((P, q, A, l, u, lx, ux))
    res_d, c_d = run_cuda_batched_qp(0, 2, p_d, q_d, a_d, l_d, u_d, lx_d, ux_d, opts)
    assert c_d == 0 and res_d.ffi_calls == 0 and res_d.execution_mode == "cuda_fused"
    assert is_device_array(res_d.x) and is_device_array(res_d.y) and is_device_array(res_d.z)
    assert res_d.statuses == res_h.statuses
    np.testing.assert_allclose(res_d.primal_residuals, res_h.primal_residuals)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cuda_batched_bfgs_ik_and_quadratic(dtype: Any) -> None:
    dt = np.dtype(dtype)
    tol = 1e-6 if dt == np.float64 else 1e-3
    atol = 1e-5 if dt == np.float64 else 5e-3
    opts = SolverOptions(max_iter=120, tol=tol, gtol=tol)

    sc0 = build_batched_ik_scenario(4)
    dyn_ik = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    fg_ik, b_ik, n_ik, layout_ik = _compile_batched_irs(
        batched_ik_objective,
        (
            sc0.q_init.astype(dt), sc0.target_pose.astype(dt),
            sc0.q_nom.astype(dt), sc0.link_lengths.astype(dt),
        ),
        dyn_ik, with_hess=False, name=f"ik_bfgs_{dt.name}",
    )
    gpu_ik = build_cuda_batched_bfgs_runner(fg_ik, b_ik, n_ik, layout_ik)
    cpu_ik = make_batched_bfgs_ik_solver(max_iter=120, tol=tol)

    for b in (0, 1, 17, 256, 2048):
        sc = build_batched_ik_scenario(b)
        q0 = sc.q_init.astype(dt)
        tp, qn, ll = sc.target_pose.astype(dt), sc.q_nom.astype(dt), sc.link_lengths.astype(dt)
        out = gpu_ik(q0.reshape(-1), (tp, qn, ll), {b_ik: b}, None, opts)
        assert out.execution_mode == "cuda_fused"
        assert out.python_callbacks == 0
        assert out.ffi_calls == (0 if b == 0 else 1)
        assert out.converged and out.status == SolverStatus.CONVERGED
        if b > 0:
            cpu_res = (
                solve_batched_ik_scenario(cpu_ik, sc)
                if dt == np.float64 else cpu_ik.run(q0, tp, qn, ll)
            )
            assert cpu_res.converged and out.grad_norm <= tol
            x_gpu = out.x_flat.reshape(b, 4)
            f_gpu = batched_ik_objective(x_gpu, tp, qn, ll)
            f_cpu = batched_ik_objective(cpu_res.params, tp, qn, ll)
            if dt == np.float64:
                np.testing.assert_allclose(x_gpu, cpu_res.params, rtol=1e-7, atol=1e-7)
                np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-10, atol=1e-10)
            else:
                np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-3, atol=5e-4)
                assert float(np.median(np.abs(x_gpu - cpu_res.params))) < 1e-4
            np.testing.assert_allclose(out.value, cpu_res.value, rtol=atol, atol=atol * max(b, 1))

    rng = np.random.default_rng(19)
    w_q = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=dt)
    fg_q, b_q, n_q, layout_q = _compile_batched_irs(
        _quad_obj,
        (np.zeros((4, 5), dtype=dt), np.zeros((4, 5), dtype=dt), w_q),
        {0: {0: "B"}, 1: {0: "B"}}, with_hess=False, name=f"quad_bfgs_{dt.name}",
    )
    gpu_q = build_cuda_batched_bfgs_runner(fg_q, b_q, n_q, layout_q)
    for b in (0, 1, 17, 256, 2048):
        x0 = rng.normal(size=(b, 5)).astype(dt)
        c = rng.uniform(-2.0, 2.0, size=(b, 5)).astype(dt)
        out_q = gpu_q(x0.reshape(-1), (c, w_q), {b_q: b}, None, opts)
        assert out_q.converged and out_q.ffi_calls == (0 if b == 0 else 1)
        if b > 0:
            np.testing.assert_allclose(out_q.x_flat.reshape(b, 5), c, rtol=atol, atol=atol)

    fg_ne, b_ne, n_ne, layout_ne = _compile_batched_irs(
        _quad_no_extra_obj, (np.zeros((4, 3), dtype=dt),),
        {0: {0: "B"}}, with_hess=False, name=f"quad_ne_bfgs_{dt.name}",
    )
    gpu_ne = build_cuda_batched_bfgs_runner(fg_ne, b_ne, n_ne, layout_ne)
    out_ne = gpu_ne(rng.normal(size=(32, 3)).astype(dt).reshape(-1), (), {b_ne: 32}, None, opts)
    assert out_ne.converged and out_ne.ffi_calls == 1
    np.testing.assert_allclose(out_ne.x_flat.reshape(32, 3), 1.25, rtol=atol, atol=atol)


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cuda_batched_newton_ik_and_quadratic(dtype: Any) -> None:
    dt = np.dtype(dtype)
    tol = 1e-6 if dt == np.float64 else 1e-3
    atol = 1e-5 if dt == np.float64 else 5e-3
    opts = SolverOptions(max_iter=80, tol=tol, gtol=tol)

    sc0 = build_batched_ik_scenario(4)
    dyn_ik = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    fgh_ik, b_ik, n_ik, layout_ik = _compile_batched_irs(
        batched_ik_objective,
        (
            sc0.q_init.astype(dt), sc0.target_pose.astype(dt),
            sc0.q_nom.astype(dt), sc0.link_lengths.astype(dt),
        ),
        dyn_ik, with_hess=True, name=f"ik_newt_{dt.name}",
    )
    gpu_ik = build_cuda_batched_newton_runner(fgh_ik, b_ik, n_ik, layout_ik)
    cpu_ik = make_batched_newton_ik_solver(max_iter=80, tol=tol)

    for b in (0, 1, 17, 256, 2048):
        sc = build_batched_ik_scenario(b)
        q0 = sc.q_init.astype(dt)
        tp, qn, ll = sc.target_pose.astype(dt), sc.q_nom.astype(dt), sc.link_lengths.astype(dt)
        out = gpu_ik(q0.reshape(-1), (tp, qn, ll), {b_ik: b}, None, opts)
        assert out.execution_mode == "cuda_fused"
        assert out.python_callbacks == 0
        assert out.ffi_calls == (0 if b == 0 else 1)
        assert out.converged and out.status == SolverStatus.CONVERGED
        if b > 0:
            cpu_res = (
                solve_batched_ik_scenario(cpu_ik, sc)
                if dt == np.float64 else cpu_ik.run(q0, tp, qn, ll)
            )
            assert cpu_res.converged and out.grad_norm <= tol
            x_gpu = out.x_flat.reshape(b, 4)
            f_gpu = batched_ik_objective(x_gpu, tp, qn, ll)
            f_cpu = batched_ik_objective(cpu_res.params, tp, qn, ll)
            if dt == np.float64:
                np.testing.assert_allclose(x_gpu, cpu_res.params, rtol=1e-7, atol=1e-7)
                np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-10, atol=1e-10)
            else:
                np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-3, atol=5e-4)
                assert float(np.median(np.abs(x_gpu - cpu_res.params))) < 1e-4
            np.testing.assert_allclose(out.value, cpu_res.value, rtol=atol, atol=atol * max(b, 1))

    rng = np.random.default_rng(29)
    w_q = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=dt)
    fgh_q, b_q, n_q, layout_q = _compile_batched_irs(
        _quad_obj,
        (np.zeros((4, 5), dtype=dt), np.zeros((4, 5), dtype=dt), w_q),
        {0: {0: "B"}, 1: {0: "B"}}, with_hess=True, name=f"quad_newt_{dt.name}",
    )
    gpu_q = build_cuda_batched_newton_runner(fgh_q, b_q, n_q, layout_q)
    for b in (0, 1, 17, 256, 2048):
        x0 = rng.normal(size=(b, 5)).astype(dt)
        c = rng.uniform(-2.0, 2.0, size=(b, 5)).astype(dt)
        out_q = gpu_q(x0.reshape(-1), (c, w_q), {b_q: b}, None, opts)
        assert out_q.converged and out_q.ffi_calls == (0 if b == 0 else 1)
        if b > 0:
            np.testing.assert_allclose(out_q.x_flat.reshape(b, 5), c, rtol=atol, atol=atol)

    gh_q, b_gh, n_gh, layout_gh = _compile_batched_irs(
        _quad_obj,
        (np.zeros((4, 5), dtype=dt), np.zeros((4, 5), dtype=dt), w_q),
        {0: {0: "B"}, 1: {0: "B"}}, with_hess=True, with_obj=False, name=f"quad_gh_{dt.name}",
    )
    gpu_gh = build_cuda_batched_newton_runner(gh_q, b_gh, n_gh, layout_gh)
    c_gh = rng.uniform(-2.0, 2.0, size=(64, 5)).astype(dt)
    x0_gh = rng.normal(size=(64, 5)).astype(dt).reshape(-1)
    out_gh = gpu_gh(x0_gh, (c_gh, w_q), {b_gh: 64}, None, opts)
    assert out_gh.converged and out_gh.ffi_calls == 1 and out_gh.value == 0.0
    np.testing.assert_allclose(out_gh.x_flat.reshape(64, 5), c_gh, rtol=atol, atol=atol)
