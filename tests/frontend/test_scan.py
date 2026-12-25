from __future__ import annotations

import numpy as np
import pytest

import vectro as vt
from vectro.exceptions import VectroShapeError, VectroTypeError


def _finite_diff_grad(fn, args, arg_idx, eps=1e-6):
    base = np.asarray(args[arg_idx], dtype=np.float64)
    grad = np.zeros_like(base)
    if base.size == 0:
        return grad
    it = np.nditer(base, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        p = base.copy()
        m = base.copy()
        p[idx] += eps
        m[idx] -= eps
        args_p = list(args)
        args_m = list(args)
        args_p[arg_idx] = p
        args_m[arg_idx] = m
        grad[idx] = (float(fn(*args_p)) - float(fn(*args_m))) / (2.0 * eps)
        it.iternext()
    return grad


def test_scan_eager_and_reverse_and_errors() -> None:
    xs = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    def cumsum_step(c, x):
        nxt = c + x
        return nxt, nxt

    final_c, ys = vt.scan(cumsum_step, np.array(0.0), xs)
    np.testing.assert_allclose(final_c, 10.0)
    np.testing.assert_allclose(ys, np.array([1.0, 3.0, 6.0, 10.0]))

    rev_c, rev_ys = vt.scan(cumsum_step, np.array(0.0), xs, reverse=True)
    np.testing.assert_allclose(rev_c, 10.0)
    np.testing.assert_allclose(rev_ys, np.array([10.0, 9.0, 7.0, 4.0]))

    no_xs_c, no_xs_ys = vt.scan(lambda c, _: (c * 2.0 + 1.0, c), np.array(1.0), None, length=4)
    np.testing.assert_allclose(no_xs_c, 31.0)
    np.testing.assert_allclose(no_xs_ys, np.array([1.0, 3.0, 7.0, 15.0]))

    none_c, none_ys = vt.scan(lambda c, x: (c + x, None), np.array(0.0), xs)
    np.testing.assert_allclose(none_c, 10.0)
    assert none_ys is None

    z_c, z_ys = vt.scan(cumsum_step, np.array(5.0), np.empty((0,), dtype=np.float64))
    np.testing.assert_allclose(z_c, 5.0)
    assert z_ys.shape == (0,)

    with pytest.raises(VectroShapeError):
        vt.scan(lambda c, x: (np.zeros(2), x), np.array(0.0), xs)
    with pytest.raises(VectroTypeError):
        vt.scan(lambda c, x: (np.float32(c + x), x), np.float64(0.0), xs)
    with pytest.raises(VectroTypeError):
        vt.scan(lambda c, x: c + x, np.array(0.0), xs)  # type: ignore[arg-type,return-value]
    with pytest.raises(VectroShapeError):
        vt.scan(cumsum_step, np.array(0.0), None)
    with pytest.raises(VectroShapeError):
        vt.scan(cumsum_step, np.array(0.0), np.array(1.0))
    with pytest.raises(VectroShapeError):
        vt.scan(cumsum_step, np.array(0.0), xs, length=-1)


@pytest.mark.parametrize("backend", ["interpreter", "llvm"])
def test_scan_jit_dynamic_horizon_zero_recompile(backend: str) -> None:
    @vt.jit(backend=backend)
    def rollout(x0, U):
        def step(carry, u):
            x, k = carry
            x_next = 0.9 * x + 0.2 * u
            cost = np.sum(x_next * x_next)
            return (x_next, k + 1), (x_next, cost)

        return vt.scan(step, (x0, np.int64(0)), U)

    rng = np.random.default_rng(7)
    x0 = np.array([1.0, -0.5, 0.25], dtype=np.float64)

    for t_len in (10, 25, 1, 0):
        u_arr = rng.normal(size=(t_len, 3))
        (xf, kf), (xs_out, costs_out) = rollout(x0, u_arr)
        assert rollout.compile_count == 1
        assert int(kf) == t_len
        assert xs_out.shape == (t_len, 3)
        assert costs_out.shape == (t_len,)

        ref_x = x0.copy()
        ref_xs = np.empty((t_len, 3), dtype=np.float64)
        ref_costs = np.empty((t_len,), dtype=np.float64)
        for t in range(t_len):
            ref_x = 0.9 * ref_x + 0.2 * u_arr[t]
            ref_xs[t] = ref_x
            ref_costs[t] = np.sum(ref_x * ref_x)
        np.testing.assert_allclose(xf, ref_x, atol=1e-12)
        np.testing.assert_allclose(xs_out, ref_xs, atol=1e-12)
        np.testing.assert_allclose(costs_out, ref_costs, atol=1e-12)


@pytest.mark.parametrize("backend", ["interpreter", "llvm"])
def test_scan_reverse_xs_none_and_carry_none(backend: str) -> None:
    @vt.jit(backend=backend)
    def rev_scan(x0, xs):
        return vt.scan(lambda c, x: (0.5 * c + x, c + x), x0, xs, reverse=True)

    x0 = np.array([1.0, 2.0], dtype=np.float64)
    for t_len in (6, 12, 0):
        xs = np.arange(t_len * 2, dtype=np.float64).reshape(t_len, 2) * 0.1
        fc, ys = rev_scan(x0, xs)
        ref_fc, ref_ys = vt.scan(lambda c, x: (0.5 * c + x, c + x), x0, xs, reverse=True)
        np.testing.assert_allclose(fc, ref_fc, atol=1e-12)
        np.testing.assert_allclose(ys, ref_ys, atol=1e-12)
    assert rev_scan.compile_count == 1

    @vt.jit(backend=backend)
    def fixed_len_no_xs(x0):
        return vt.scan(lambda c, _: (c * 1.1 + 0.3, c * c), x0, None, length=5)

    fc2, ys2 = fixed_len_no_xs(np.array(0.5))
    ref_fc2, ref_ys2 = vt.scan(lambda c, _: (c * 1.1 + 0.3, c * c), np.array(0.5), None, length=5)
    np.testing.assert_allclose(fc2, ref_fc2, atol=1e-12)
    np.testing.assert_allclose(ys2, ref_ys2, atol=1e-12)

    @vt.jit(backend=backend)
    def pure_map(xs):
        return vt.scan(lambda _, x: (None, np.sin(x) + 1.0), None, xs)

    xs_m = np.linspace(-1.0, 1.0, 9)
    c_none, y_map = pure_map(xs_m)
    assert c_none is None
    np.testing.assert_allclose(y_map, np.sin(xs_m) + 1.0, atol=1e-12)


@pytest.mark.parametrize("backend", ["interpreter", "llvm"])
def test_scan_bptt_jvp_hvp_and_closure_capture(backend: str) -> None:
    def loss_fn(x0, U, dt, A, x_goal):
        def step(carry, u):
            x, count = carry
            x_next = x + dt * (A @ np.tanh(x) + u)
            stage_cost = 0.5 * np.sum((x_next - x_goal) ** 2) + 0.1 * np.sum(u * u)
            return (x_next, count + 1), stage_cost

        (x_final, _), stage_costs = vt.scan(step, (x0, np.int64(0)), U)
        return np.sum(stage_costs) + 2.0 * np.sum((x_final - x_goal) ** 2)

    rng = np.random.default_rng(19)
    x0 = np.array([0.4, -0.3, 0.2], dtype=np.float64)
    dt = np.array(0.15, dtype=np.float64)
    A = rng.normal(scale=0.3, size=(3, 3))
    x_goal = np.array([1.0, 0.5, -0.5], dtype=np.float64)

    vg = vt.value_and_grad(
        loss_fn,
        argnums=(0, 1, 2, 3, 4),
        dynamic_axes={0: {}, 1: {0: "T"}, 2: {}, 3: {}, 4: {}},
        backend=backend,
    )
    for t_len in (6, 11, 0):
        U = rng.normal(scale=0.4, size=(t_len, 3))
        val, grads = vg(x0, U, dt, A, x_goal)
        assert vg.compile_count == 1
        ref_val = loss_fn(x0, U, dt, A, x_goal)
        np.testing.assert_allclose(val, ref_val, atol=1e-11)
        for idx, g in enumerate(grads):
            fd = _finite_diff_grad(loss_fn, (x0, U, dt, A, x_goal), idx)
            np.testing.assert_allclose(g, fd, atol=1e-5, rtol=1e-5)

    U_j = rng.normal(scale=0.4, size=(7, 3))
    vx0 = rng.normal(size=(3,))
    vU = rng.normal(size=(7, 3))
    vdt = np.array(0.7, dtype=np.float64)
    vA = rng.normal(size=(3, 3))
    vg_goal = rng.normal(size=(3,))
    p_val, t_val = vt.jvp(
        loss_fn,
        (x0, U_j, dt, A, x_goal),
        (vx0, vU, vdt, vA, vg_goal),
        dynamic_axes={0: {}, 1: {0: "T"}, 2: {}, 3: {}, 4: {}},
        backend=backend,
    )
    v_check, g_check = vg(x0, U_j, dt, A, x_goal)
    np.testing.assert_allclose(p_val, v_check, atol=1e-11)
    dot_ref = (
        np.sum(g_check[0] * vx0)
        + np.sum(g_check[1] * vU)
        + np.sum(g_check[2] * vdt)
        + np.sum(g_check[3] * vA)
        + np.sum(g_check[4] * vg_goal)
    )
    np.testing.assert_allclose(t_val, dot_ref, atol=1e-10)

    def u_only_loss(U_arg):
        return loss_fn(x0, U_arg, dt, A, x_goal)

    hvp_fn = vt.hvp(u_only_loss, dynamic_axes={0: {0: "T"}}, backend=backend)
    grad_u = vt.grad(u_only_loss, dynamic_axes={0: {0: "T"}}, backend=backend)
    hv = hvp_fn(U_j, vU)
    eps = 1e-6
    hv_fd = (grad_u(U_j + eps * vU) - grad_u(U_j - eps * vU)) / (2.0 * eps)
    np.testing.assert_allclose(hv, hv_fd, atol=1e-5, rtol=1e-5)

    def rev_loss(x0_a, U_a):
        fc, ys = vt.scan(
            lambda c, u: (0.8 * c + np.sin(u), c * c + u), x0_a, U_a, reverse=True
        )
        return np.sum(fc * fc) + np.sum(ys)

    rev_vg = vt.value_and_grad(
        rev_loss, argnums=(0, 1), dynamic_axes={0: {}, 1: {0: "T"}}, backend=backend
    )
    r_val, (gx0, gU) = rev_vg(x0, U_j)
    np.testing.assert_allclose(r_val, rev_loss(x0, U_j), atol=1e-11)
    np.testing.assert_allclose(gx0, _finite_diff_grad(rev_loss, (x0, U_j), 0), atol=1e-5)
    np.testing.assert_allclose(gU, _finite_diff_grad(rev_loss, (x0, U_j), 1), atol=1e-5)


@pytest.mark.parametrize("backend", ["interpreter", "llvm"])
def test_scan_with_cond_custom_vjp_nested_and_vmap(backend: str) -> None:
    @vt.custom_vjp
    def soft_act(z):
        return np.tanh(z)

    def soft_act_fwd(z):
        t = np.tanh(z)
        return t, t

    def soft_act_bwd(t, g):
        return (g * (1.0 - t * t),)

    soft_act.defvjp(soft_act_fwd, soft_act_bwd)

    def cond_custom_loss(x0, U):
        def step(x, u):
            x_next = vt.cond(
                np.sum(x) > 0.0,
                lambda a, b: 0.9 * a + soft_act(b),
                lambda a, b: 0.7 * a + 0.5 * soft_act(b),
                x,
                u,
            )
            return x_next, np.sum(x_next * x_next)

        xf, cs = vt.scan(step, x0, U)
        return np.sum(xf * xf) + 0.5 * np.sum(cs)

    rng = np.random.default_rng(31)
    x0 = np.array([0.6, 0.2], dtype=np.float64)
    U = rng.normal(scale=0.3, size=(6, 2))
    g_cc = vt.grad(
        cond_custom_loss, argnums=(0, 1), dynamic_axes={0: {}, 1: {0: "T"}}, backend=backend
    )
    gx, gu = g_cc(x0, U)
    np.testing.assert_allclose(gx, _finite_diff_grad(cond_custom_loss, (x0, U), 0), atol=1e-5)
    np.testing.assert_allclose(gu, _finite_diff_grad(cond_custom_loss, (x0, U), 1), atol=1e-5)

    def nested_loss(x0_a, U_a, alpha):
        def outer_step(c, u_seq):
            def inner_step(ci, ui):
                nxt = ci + alpha * ui
                return nxt, np.sum(nxt * nxt)

            c_end, sub_costs = vt.scan(inner_step, c, u_seq)
            return c_end, np.sum(sub_costs)

        xf, outer_costs = vt.scan(outer_step, x0_a, U_a)
        return np.sum(xf * xf) + np.sum(outer_costs)

    U_nested = rng.normal(scale=0.2, size=(4, 3, 2))
    alpha = np.array(0.25, dtype=np.float64)
    g_nest = vt.grad(
        nested_loss,
        argnums=(0, 1, 2),
        dynamic_axes={0: {}, 1: {0: "T1", 1: "T2"}, 2: {}},
        backend=backend,
    )
    gn_x, gn_u, gn_a = g_nest(x0, U_nested, alpha)
    np.testing.assert_allclose(
        gn_x, _finite_diff_grad(nested_loss, (x0, U_nested, alpha), 0), atol=1e-5
    )
    np.testing.assert_allclose(
        gn_u, _finite_diff_grad(nested_loss, (x0, U_nested, alpha), 1), atol=1e-5
    )
    np.testing.assert_allclose(
        gn_a, _finite_diff_grad(nested_loss, (x0, U_nested, alpha), 2), atol=1e-5
    )

    def single_rollout(x0_i, U_i, gain):
        return vt.scan(lambda c, u: (0.85 * c + gain * u, c + u), x0_i, U_i)

    batched_rollout = vt.jit(
        lambda X0, Ub, g: vt.vmap(lambda xi, ui: single_rollout(xi, ui, g))(X0, Ub),
        dynamic_axes={0: {0: "B"}, 1: {0: "B", 1: "T"}, 2: {}},
        backend=backend,
    )
    gain = np.array(0.3, dtype=np.float64)
    for b_sz, t_sz in ((5, 8), (11, 14), (0, 8), (5, 0)):
        X0_b = rng.normal(size=(b_sz, 2))
        U_b = rng.normal(size=(b_sz, t_sz, 2))
        fc_b, ys_b = batched_rollout(X0_b, U_b, gain)
        assert batched_rollout.compile_count == 1
        assert fc_b.shape == (b_sz, 2)
        assert ys_b.shape == (b_sz, t_sz, 2)
        for bi in range(b_sz):
            rfc, rys = single_rollout(X0_b[bi], U_b[bi], gain)
            np.testing.assert_allclose(fc_b[bi], rfc, atol=1e-12)
            np.testing.assert_allclose(ys_b[bi], rys, atol=1e-12)

    def vmap_scan_loss(X0, Ub, g):
        fc_b, ys_b = vt.vmap(lambda xi, ui: single_rollout(xi, ui, g))(X0, Ub)
        return np.sum(fc_b * fc_b) + 0.25 * np.sum(ys_b * ys_b)

    X0_s = rng.normal(size=(4, 2))
    U_s = rng.normal(size=(4, 5, 2))
    g_vs = vt.grad(
        vmap_scan_loss,
        argnums=(0, 1, 2),
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}, 2: {}},
        backend=backend,
    )
    gvs_x, gvs_u, gvs_g = g_vs(X0_s, U_s, gain)
    np.testing.assert_allclose(
        gvs_x, _finite_diff_grad(vmap_scan_loss, (X0_s, U_s, gain), 0), atol=1e-5
    )
    np.testing.assert_allclose(
        gvs_u, _finite_diff_grad(vmap_scan_loss, (X0_s, U_s, gain), 1), atol=1e-5
    )
    np.testing.assert_allclose(
        gvs_g, _finite_diff_grad(vmap_scan_loss, (X0_s, U_s, gain), 2), atol=1e-5
    )


def test_scan_rk4_mpc_solvers_native_fused_dynamic_horizon() -> None:
    dt = 0.1
    x0 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x_goal = np.array([1.2, 0.8, 0.0, 0.0], dtype=np.float64)

    def dyn(x, u):
        vx, vy = x[2], x[3]
        ax = u[0] - 0.15 * vx * np.sqrt(vx * vx + vy * vy + 1e-4)
        ay = u[1] - 0.15 * vy * np.sqrt(vx * vx + vy * vy + 1e-4)
        return np.stack([vx, vy, ax, ay])

    def rk4_rollout(U):
        def step(x, u):
            k1 = dyn(x, u)
            k2 = dyn(x + 0.5 * dt * k1, u)
            k3 = dyn(x + 0.5 * dt * k2, u)
            k4 = dyn(x + dt * k3, u)
            x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return x_next, x_next

        return vt.scan(step, x0, U)

    def mpc_obj(U):
        x_final, traj = rk4_rollout(U)
        stage = 0.01 * np.sum(U * U) + 0.05 * np.sum((traj - x_goal) ** 2)
        terminal = 200.0 * np.sum((x_final - x_goal) ** 2)
        return stage + terminal

    solver = vt.LBFGS(mpc_obj, max_iter=250, gtol=1e-7)
    for t_len in (12, 24):
        u_init = np.zeros((t_len, 2), dtype=np.float64)
        res = solver.run(u_init)
        assert res.status == vt.SolverStatus.CONVERGED
        assert res.compile_count == 1
        assert res.execution_mode == "native_fused"
        assert res.ffi_calls == 1
        assert res.python_callbacks == 0
        assert res.grad_norm < 1e-6
        xf, _ = rk4_rollout(res.params)
        np.testing.assert_allclose(xf[:2], x_goal[:2], atol=0.05)

    def mpc_effort(U):
        return 0.5 * np.sum(U * U)

    def terminal_eq(U):
        x_final, _ = rk4_rollout(U)
        return x_final - x_goal

    al_solver = vt.AugmentedLagrangian(mpc_effort, eq_fun=terminal_eq, max_iter=40, tol=1e-5)
    for t_len in (15, 22):
        al_res = al_solver.run(np.zeros((t_len, 2), dtype=np.float64))
        assert al_res.status == vt.SolverStatus.CONVERGED
        assert al_res.execution_mode == "native_fused"
        assert al_res.python_callbacks == 0
        xf_al, _ = rk4_rollout(al_res.params)
        np.testing.assert_allclose(xf_al, x_goal, atol=1e-4)
