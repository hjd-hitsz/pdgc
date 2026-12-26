from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pdgc as pg
from examples.batched_local_ik import (
    batched_ik_objective,
    build_batched_ik_scenario,
)
from examples.qp_batched_filter import build_batched_cbf_scenario
from pdgc.solvers.qp._cuda_qp_runner import _CUDAQPRegistry
from pdgc.testing import assert_allclose_tree


@pytest.mark.skipif(not pg.cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_cuda_public_ad_transforms_and_math_parity(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)
    tol = 1e-11 if dt == np.dtype(np.float64) else 1e-4
    rng = np.random.default_rng(2026)

    def scalar_energy(p: dict[str, Any], w: Any) -> Any:
        q = p["q"]
        ref = p["ref"]
        diff = q - ref
        trig = np.sin(q) + np.cos(ref) + np.tanh(q - 0.3 * ref)
        ang = np.arctan2(q, ref + 2.5)
        smooth = np.exp(0.15 * q) + np.log(q * q + 1.2)
        branch = pg.cond(
            q[:, 0] > 0.0,
            lambda a: np.log(a[:, 0] + 1.0) + np.sin(a[:, 1]),
            lambda a: np.exp(0.1 * a[:, 0]) + np.tanh(a[:, 2]),
            q,
        )
        return (
            0.5 * np.sum(w * diff * diff)
            + np.sum(trig + ang + smooth)
            + np.sum(branch)
        )

    def scalar_energy_aux(p: dict[str, Any], w: Any) -> tuple[Any, dict[str, Any]]:
        val = scalar_energy(p, w)
        aux = {"mean_q": np.mean(p["q"]), "norm_sq": np.sum(p["q"] * p["q"])}
        return val, aux

    p0 = {
        "q": rng.uniform(-0.8, 0.8, size=(6, 3)).astype(dt),
        "ref": rng.uniform(-0.6, 0.6, size=(6, 3)).astype(dt),
    }
    w0 = rng.uniform(0.5, 2.0, size=(6, 3)).astype(dt)
    v0 = {
        "q": rng.standard_normal((6, 3)).astype(dt),
        "ref": rng.standard_normal((6, 3)).astype(dt),
    }

    assert_allclose_tree(
        pg.jit(scalar_energy, backend="cuda")(p0, w0),
        pg.jit(scalar_energy, backend="llvm")(p0, w0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.grad(scalar_energy, argnums=0, backend="cuda")(p0, w0),
        pg.grad(scalar_energy, argnums=0, backend="llvm")(p0, w0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.value_and_grad(scalar_energy, argnums=(0, 1), backend="cuda")(p0, w0),
        pg.value_and_grad(scalar_energy, argnums=(0, 1), backend="llvm")(p0, w0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.value_and_grad(scalar_energy_aux, argnums=0, has_aux=True, backend="cuda")(p0, w0),
        pg.value_and_grad(scalar_energy_aux, argnums=0, has_aux=True, backend="llvm")(p0, w0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.hvp(scalar_energy, argnums=0, backend="cuda")(p0, v0, w0),
        pg.hvp(scalar_energy, argnums=0, backend="llvm")(p0, v0, w0),
        rtol=tol,
        atol=tol,
    )

    def vec_fn(x: Any) -> Any:
        return np.stack(
            [
                np.sin(x[:, 0]) + np.arctan2(x[:, 1], x[:, 2] + 2.5),
                np.exp(0.2 * x[:, 1]) + np.log(x[:, 0] * x[:, 0] + 1.5) + np.tanh(x[:, 2]),
            ],
            axis=-1,
        )

    xv = rng.uniform(-0.8, 0.8, size=(5, 3)).astype(dt)
    tv = rng.standard_normal((5, 3)).astype(dt)
    ct = rng.standard_normal((5, 2)).astype(dt)

    assert_allclose_tree(
        pg.jacrev(vec_fn, backend="cuda")(xv),
        pg.jacrev(vec_fn, backend="llvm")(xv),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.jacfwd(vec_fn, backend="cuda")(xv),
        pg.jacfwd(vec_fn, backend="llvm")(xv),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.jvp(vec_fn, (xv,), (tv,), backend="cuda"),
        pg.jvp(vec_fn, (xv,), (tv,), backend="llvm"),
        rtol=tol,
        atol=tol,
    )
    y_cuda, pull_cuda = pg.vjp(vec_fn, xv, backend="cuda")
    y_llvm, pull_llvm = pg.vjp(vec_fn, xv, backend="llvm")
    assert_allclose_tree(y_cuda, y_llvm, rtol=tol, atol=tol)
    assert_allclose_tree(pull_cuda(ct), pull_llvm(ct), rtol=tol, atol=tol)

    def hess_fn(z: Any) -> Any:
        return (
            np.sin(z[0]) * np.cos(z[1])
            + np.exp(0.25 * z[2])
            + np.log(z[0] * z[0] + z[1] * z[1] + 1.5)
            + np.tanh(z[1] - z[2])
            + np.arctan2(z[0], z[2] + 2.5)
        )

    z0 = rng.uniform(-0.7, 0.7, size=(3,)).astype(dt)
    assert_allclose_tree(
        pg.hessian(hess_fn, backend="cuda")(z0),
        pg.hessian(hess_fn, backend="llvm")(z0),
        rtol=tol,
        atol=tol,
    )


@pytest.mark.skipif(not pg.cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_cuda_custom_vjp_and_custom_jvp_parity(np_dt: type[np.floating]) -> None:
    dt = np.dtype(np_dt)
    tol = 1e-11 if dt == np.dtype(np.float64) else 1e-4
    eps = np.array(1e-4, dtype=dt)
    rng = np.random.default_rng(303)

    @pg.custom_vjp
    def smooth_norm(x: Any) -> Any:
        return np.sqrt(np.sum(x * x, axis=-1) + eps)

    def smooth_norm_fwd(x: Any) -> tuple[Any, Any]:
        val = smooth_norm(x)
        return val, (x, val)

    def smooth_norm_bwd(res: tuple[Any, Any], cot: Any) -> tuple[Any]:
        x, val = res
        return (cot[..., None] * x / val[..., None],)

    smooth_norm.defvjp(smooth_norm_fwd, smooth_norm_bwd)

    def vjp_loss(x: Any) -> Any:
        return np.sum(smooth_norm(x) + np.sin(x[:, 0]))

    def vjp_vec(x: Any) -> Any:
        return smooth_norm(x)

    x0 = rng.standard_normal((5, 3)).astype(dt)
    v0 = rng.standard_normal((5, 3)).astype(dt)
    c0 = rng.standard_normal((5,)).astype(dt)

    assert_allclose_tree(
        pg.jit(vjp_loss, backend="cuda")(x0),
        pg.jit(vjp_loss, backend="llvm")(x0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.value_and_grad(vjp_loss, backend="cuda")(x0),
        pg.value_and_grad(vjp_loss, backend="llvm")(x0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.hvp(vjp_loss, backend="cuda")(x0, v0),
        pg.hvp(vjp_loss, backend="llvm")(x0, v0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.jacrev(vjp_vec, backend="cuda")(x0),
        pg.jacrev(vjp_vec, backend="llvm")(x0),
        rtol=tol,
        atol=tol,
    )
    yc, pull_c = pg.vjp(vjp_vec, x0, backend="cuda")
    yl, pull_l = pg.vjp(vjp_vec, x0, backend="llvm")
    assert_allclose_tree(yc, yl, rtol=tol, atol=tol)
    assert_allclose_tree(pull_c(c0), pull_l(c0), rtol=tol, atol=tol)

    @pg.custom_jvp
    def wave_map(x: Any) -> Any:
        return np.sin(x) + np.tanh(x)

    @wave_map.defjvp
    def wave_map_jvp(primals: tuple[Any], tangents: tuple[Any]) -> tuple[Any, Any]:
        (x,) = primals
        (dx,) = tangents
        th = np.tanh(x)
        return wave_map(x), (np.cos(x) + (1.0 - th * th)) * dx

    def jvp_vec(x: Any) -> Any:
        return wave_map(x) + 0.25 * np.exp(0.1 * x)

    assert_allclose_tree(
        pg.jit(jvp_vec, backend="cuda")(x0),
        pg.jit(jvp_vec, backend="llvm")(x0),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.jvp(jvp_vec, (x0,), (v0,), backend="cuda"),
        pg.jvp(jvp_vec, (x0,), (v0,), backend="llvm"),
        rtol=tol,
        atol=tol,
    )
    assert_allclose_tree(
        pg.jacfwd(jvp_vec, backend="cuda")(x0),
        pg.jacfwd(jvp_vec, backend="llvm")(x0),
        rtol=tol,
        atol=tol,
    )


@pytest.mark.skipif(not pg.cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_cuda_vmap_scan_rk4_rollout_value_and_grad_zero_recompile(
    np_dt: type[np.floating],
) -> None:
    dt = np.dtype(np_dt)
    tol = 1e-11 if dt == np.dtype(np.float64) else 1e-4
    h = np.array(0.05, dtype=dt)
    sixth = np.array(1.0 / 6.0, dtype=dt)
    half = np.array(0.5, dtype=dt)
    two = np.array(2.0, dtype=dt)
    rng = np.random.default_rng(808)

    def dynamics(s: Any, u: Any) -> Any:
        theta = s[2]
        v = s[3]
        return np.stack([v * np.cos(theta), v * np.sin(theta), u[1], u[0]])

    def rk4_step(s: Any, u: Any) -> tuple[Any, Any]:
        k1 = dynamics(s, u)
        k2 = dynamics(s + half * h * k1, u)
        k3 = dynamics(s + half * h * k2, u)
        k4 = dynamics(s + h * k3, u)
        s_next = s + sixth * h * (k1 + two * k2 + two * k3 + k4)
        return s_next, s_next

    def single_rollout(s0: Any, u_seq: Any, target: Any) -> Any:
        s_final, traj = pg.scan(rk4_step, s0, u_seq)
        err = s_final - target
        return (
            0.5 * np.sum(err * err)
            + 0.05 * np.sum(u_seq * u_seq)
            + 0.01 * np.sum(traj * traj)
        )

    def make_loss(backend: str) -> Any:
        batched = pg.vmap(single_rollout, in_axes=(0, 0, 0), out_axes=0, backend=backend)

        def total_loss(s0_b: Any, u_b: Any, tgt_b: Any) -> Any:
            return np.sum(batched(s0_b, u_b, tgt_b))

        return total_loss

    dyn = {0: {0: "B"}, 1: {0: "B", 1: "T"}, 2: {0: "B"}}
    vg_cuda = pg.value_and_grad(
        make_loss("cuda"), argnums=(0, 1), dynamic_axes=dyn, backend="cuda"
    )
    vg_llvm = pg.value_and_grad(
        make_loss("llvm"), argnums=(0, 1), dynamic_axes=dyn, backend="llvm"
    )

    for b, t in ((0, 5), (1, 10), (17, 15), (512, 20), (2048, 25)):
        s0 = rng.uniform(-0.5, 0.5, size=(b, 4)).astype(dt)
        u_seq = rng.uniform(-0.4, 0.4, size=(b, t, 2)).astype(dt)
        tgt = rng.uniform(-0.5, 0.5, size=(b, 4)).astype(dt)
        out_cuda = vg_cuda(s0, u_seq, tgt)
        out_llvm = vg_llvm(s0, u_seq, tgt)
        assert_allclose_tree(out_cuda, out_llvm, rtol=tol, atol=tol)

    assert vg_cuda.compile_count == 1
    assert vg_llvm.compile_count == 1


@pytest.mark.skipif(not pg.cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
def test_cuda_public_batched_qp_solver_parity_and_device_arrays(
    np_dt: type[np.floating],
) -> None:
    dt = np.dtype(np_dt)
    eps = 1e-8 if dt == np.dtype(np.float64) else 1e-4
    atol = 1e-6 if dt == np.dtype(np.float64) else 2e-3
    _CUDAQPRegistry._batched_cache.clear()

    gpu_solver = pg.BatchedQP(
        4, 6, dtype=dt, eps_abs=eps, eps_rel=eps, max_outer=60, max_inner=40, backend="cuda"
    )
    cpu_solver = pg.BatchedQP(
        4, 6, dtype=dt, eps_abs=eps, eps_rel=eps, max_outer=60, max_inner=40, backend="llvm"
    )

    for b in (0, 1, 17, 256, 2048):
        sc = build_batched_cbf_scenario(b)
        p_h, q_h, a_h = sc.P.astype(dt), sc.q.astype(dt), sc.A.astype(dt)
        l_h, u_h = sc.l.astype(dt), sc.u.astype(dt)
        lx_h, ux_h = sc.lx.astype(dt), sc.ux.astype(dt)
        p_d, q_d, a_d, l_d, u_d, lx_d, ux_d = pg.to_device(
            (p_h, q_h, a_h, l_h, u_h, lx_h, ux_h)
        )

        res_gpu = gpu_solver.solve(p_d, q_d, a_d, l_d, u_d, lx_d, ux_d)
        res_cpu = cpu_solver.solve(p_h, q_h, a_h, l_h, u_h, lx_h, ux_h)

        assert res_gpu.execution_mode == "cuda_fused"
        assert res_gpu.python_callbacks == 0
        assert res_gpu.ffi_calls == (0 if b == 0 else 1)
        assert res_gpu.compile_count == (0 if b == 0 else 1)
        assert isinstance(res_gpu.x, pg.DeviceArray)
        assert isinstance(res_gpu.y, pg.DeviceArray)
        assert isinstance(res_gpu.z, pg.DeviceArray)
        assert res_gpu.x.shape == (b, 4) and res_gpu.x.dtype == dt
        if b > 0:
            assert np.all(res_gpu.converged)
            assert res_gpu.statuses == res_cpu.statuses
            np.testing.assert_allclose(pg.to_host(res_gpu.x), res_cpu.x, rtol=atol, atol=atol)
            np.testing.assert_allclose(pg.to_host(res_gpu.y), res_cpu.y, rtol=atol, atol=atol)
            np.testing.assert_allclose(pg.to_host(res_gpu.z), res_cpu.z, rtol=atol, atol=atol)
            np.testing.assert_allclose(res_gpu.values, res_cpu.values, rtol=atol, atol=atol)

    assert _CUDAQPRegistry._batched_cache.stats.compiles == 1


@pytest.mark.skipif(not pg.cuda_available(), reason="CUDA GPU unavailable")
@pytest.mark.parametrize("np_dt", [np.float64, np.float32])
@pytest.mark.parametrize("solver_cls,max_iter", [(pg.BatchedNewton, 80), (pg.BatchedBFGS, 120)])
def test_cuda_public_batched_newton_and_bfgs_ik_parity(
    np_dt: type[np.floating],
    solver_cls: type[pg.BatchedNewton] | type[pg.BatchedBFGS],
    max_iter: int,
) -> None:
    dt = np.dtype(np_dt)
    tol = 1e-6 if dt == np.dtype(np.float64) else 1e-3
    atol = 1e-5 if dt == np.dtype(np.float64) else 5e-3
    dyn = {0: {0: "B"}, 1: {0: "B"}, 2: {0: "B"}}
    gpu_solver = solver_cls(
        batched_ik_objective,
        dynamic_axes=dyn,
        max_iter=max_iter,
        tol=tol,
        gtol=tol,
        backend="cuda",
    )
    cpu_solver = solver_cls(
        batched_ik_objective,
        dynamic_axes=dyn,
        max_iter=max_iter,
        tol=tol,
        gtol=tol,
        backend="llvm",
    )

    for b in (0, 1, 17, 256, 2048):
        sc = build_batched_ik_scenario(b)
        q0 = sc.q_init.astype(dt)
        tp = sc.target_pose.astype(dt)
        qn = sc.q_nom.astype(dt)
        ll = sc.link_lengths.astype(dt)

        res_gpu = gpu_solver.run(q0, tp, qn, ll)
        res_cpu = cpu_solver.run(q0, tp, qn, ll)

        assert res_gpu.execution_mode == "cuda_fused"
        assert res_gpu.python_callbacks == 0
        assert res_gpu.ffi_calls == (0 if b == 0 else 1)
        assert res_gpu.compile_count == 1
        assert res_gpu.converged and res_gpu.status == pg.SolverStatus.CONVERGED
        if b > 0:
            assert res_cpu.converged and res_gpu.grad_norm <= tol
            f_gpu = batched_ik_objective(res_gpu.params, tp, qn, ll)
            f_cpu = batched_ik_objective(res_cpu.params, tp, qn, ll)
            if dt == np.dtype(np.float64):
                np.testing.assert_allclose(res_gpu.params, res_cpu.params, rtol=1e-7, atol=1e-7)
                np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-10, atol=1e-10)
            else:
                np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-3, atol=5e-4)
                assert float(np.median(np.abs(res_gpu.params - res_cpu.params))) < 1e-4
            np.testing.assert_allclose(
                res_gpu.value, res_cpu.value, rtol=atol, atol=atol * max(b, 1)
            )

    assert gpu_solver.cache.stats.compiles == 1


@pytest.mark.skipif(not pg.cuda_available(), reason="CUDA GPU unavailable")
def test_cuda_device_array_zero_copy_pipeline_and_config() -> None:
    info = pg.cuda_device_info()
    assert isinstance(info["device_id"], int)
    assert isinstance(info["name"], str) and len(info["name"]) > 0
    assert isinstance(info["compute_cap"], tuple) and len(info["compute_cap"]) == 2
    assert info["multiprocessor_count"] > 0
    assert info["max_threads_per_block"] > 0
    assert info["total_mem_bytes"] > 0

    rng = np.random.default_rng(909)
    tree_h = {
        "q": rng.uniform(-0.8, 0.8, size=(32, 4)).astype(np.float64),
        "bias": rng.uniform(-0.3, 0.3, size=(32, 4)).astype(np.float64),
    }

    def shift_tree(t: dict[str, Any]) -> dict[str, Any]:
        return {"q": np.sin(t["q"]) + t["bias"], "bias": np.cos(t["bias"])}

    def leaf_energy(q: Any, bias: Any) -> Any:
        return 0.5 * np.sum((q - bias) * (q - bias)) + 0.1 * np.sum(np.tanh(q))

    def total_energy(t: dict[str, Any]) -> Any:
        return np.sum(
            pg.vmap(leaf_energy, in_axes=(0, 0), out_axes=0, backend="cuda")(t["q"], t["bias"])
        )

    def total_energy_cpu(t: dict[str, Any]) -> Any:
        return np.sum(
            pg.vmap(leaf_energy, in_axes=(0, 0), out_axes=0, backend="llvm")(t["q"], t["bias"])
        )

    def scale_step(q: Any) -> Any:
        return q * 1.25 - np.tanh(q)

    prev_bs = pg.get_config()["cuda_block_size"]
    try:
        pg.update_config("cuda_block_size", 64)
        assert pg.get_config()["cuda_block_size"] == 64

        tree_d = pg.to_device(tree_h)
        shifted_d = pg.jit(shift_tree, backend="cuda")(tree_d)
        assert all(isinstance(leaf, pg.DeviceArray) for leaf in pg.tree_flatten(shifted_d)[0])

        dyn = {0: {"q": {0: "B"}, "bias": {0: "B"}}}
        grads_d = pg.grad(total_energy, dynamic_axes=dyn, backend="cuda")(shifted_d)
        assert all(isinstance(leaf, pg.DeviceArray) for leaf in pg.tree_flatten(grads_d)[0])

        out_d = pg.vmap(scale_step, backend="cuda")(grads_d["q"])
        assert isinstance(out_d, pg.DeviceArray)

        shifted_h = pg.jit(shift_tree, backend="llvm")(tree_h)
        grads_h = pg.grad(total_energy_cpu, dynamic_axes=dyn, backend="llvm")(shifted_h)
        out_h = pg.vmap(scale_step, backend="llvm")(grads_h["q"])

        assert_allclose_tree(pg.to_host(shifted_d), shifted_h, rtol=1e-12, atol=1e-12)
        assert_allclose_tree(pg.to_host(grads_d), grads_h, rtol=1e-12, atol=1e-12)
        assert_allclose_tree(pg.to_host(out_d), out_h, rtol=1e-12, atol=1e-12)
    finally:
        pg.update_config("cuda_block_size", prev_bs)


@pytest.mark.skipif(not pg.cuda_available(), reason="CUDA GPU unavailable")
def test_cuda_fail_fast_contracts() -> None:
    def quad(x: Any) -> Any:
        return 0.5 * np.sum(x * x)

    def resid(x: Any) -> Any:
        return x - 1.0

    def b_quad(x: Any) -> Any:
        return 0.5 * np.sum(x * x, axis=1)

    x0 = np.array([1.0, 2.0], dtype=np.float64)
    bx0 = np.ones((4, 2), dtype=np.float64)
    lb = -np.ones((4, 2), dtype=np.float64)
    ub = np.ones((4, 2), dtype=np.float64)
    p_qp = np.eye(2, dtype=np.float64)
    q_qp = np.array([-1.0, 0.5], dtype=np.float64)

    with pytest.raises(pg.PDGCCompileError):
        pg.LBFGS(quad, backend="cuda").run(x0)
    with pytest.raises(pg.PDGCCompileError):
        pg.BFGS(quad, backend="cuda").run(x0)
    with pytest.raises(pg.PDGCCompileError):
        pg.DenseNewton(quad, backend="cuda").run(x0)
    with pytest.raises(pg.PDGCCompileError):
        pg.LevenbergMarquardt(resid, backend="cuda").run(x0)
    with pytest.raises(pg.PDGCCompileError):
        pg.SQP(quad, backend="cuda").run(x0)
    with pytest.raises(pg.PDGCCompileError):
        pg.QP(p_qp, q_qp, backend="cuda").solve()
    with pytest.raises(pg.PDGCCompileError):
        pg.BatchedBFGS(b_quad, bounds=(lb, ub), backend="cuda").run(bx0)
    with pytest.raises(pg.PDGCCompileError):
        pg.BatchedNewton(b_quad, bounds=(lb, ub), backend="cuda").run(bx0)

    b_sym = pg.SymDim("B")
    f64 = np.dtype(np.float64)

    @pg.custom_op(
        name="py_only_cuda_reject",
        in_shapes=[(b_sym, 2)],
        in_dtypes=[f64],
        out_shapes=[(b_sym, 2)],
        out_dtypes=[f64],
    )
    def py_only_op(x: np.ndarray) -> np.ndarray:
        return x * 2.0

    @pg.jit(backend="cuda", dynamic_axes={0: {0: "B"}})
    def call_py_only(x: Any) -> Any:
        return py_only_op(x)

    with pytest.raises(pg.PDGCCompileError):
        call_py_only(bx0)
