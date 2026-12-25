from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import optimize as sp_opt

import pdgc as pg
from pdgc.compiler.autodiff._graph_ops import GraphEmitter
from pdgc.compiler.ir.tensor_ir import ScalarOp, TensorGraph
from pdgc.solvers.base import SolverOptions, SolverStatus
from pdgc.solvers.constrained import SQP, DefaultQPSubsolver, QPResult, QPSubproblem


def test_dense_sqp_native_fused_nonconvex_nlp_rosenbrock_and_modes() -> None:
    def obj(x: Any) -> Any:
        return (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2 + 0.5 * (x[2] + 1.0) ** 2

    def eq_c(x: Any) -> Any:
        return np.stack([x[0] ** 2 + x[1] ** 2 - 1.0])

    def ineq_c(x: Any) -> Any:
        return np.stack([x[0] + x[1] + x[2] - 1.0, -x[0] - 0.5])

    x0 = np.array([0.5, 0.5, 0.0], dtype=np.float64)
    lb, ub = np.array([-2.0, -2.0, -0.4]), np.array([2.0, 2.0, 2.0])
    ref = sp_opt.minimize(
        lambda v: float(obj(v)), x0, method="SLSQP", bounds=list(zip(lb, ub)),
        constraints=[{"type": "eq", "fun": eq_c}, {"type": "ineq", "fun": lambda v: -ineq_c(v)}],
        options={"ftol": 1e-11, "maxiter": 200},
    )
    assert ref.success

    res = SQP(
        obj, eq_fun=eq_c, ineq_fun=ineq_c, bounds=(lb, ub),
        options=SolverOptions(max_iter=80, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(x0)
    assert res.converged and res.status == SolverStatus.CONVERGED
    assert res.execution_mode == "native_fused"
    assert res.ffi_calls == 1 and res.python_callbacks == 0 and res.compile_count == 1
    assert res.constraint_violation < 1e-6
    assert np.allclose(res.params, ref.x, atol=1e-4)
    assert abs(res.value - float(ref.fun)) < 1e-5

    res_f32 = SQP(
        obj, eq_fun=eq_c, ineq_fun=ineq_c, bounds=(lb.astype(np.float32), ub.astype(np.float32)),
        options=SolverOptions(max_iter=80, tol=1e-4, gtol=1e-4, backend="llvm"),
    ).run(x0.astype(np.float32))
    assert res_f32.converged and res_f32.execution_mode == "native_fused"
    assert res_f32.ffi_calls == 1 and res_f32.python_callbacks == 0
    assert res_f32.params.dtype == np.float32 and np.allclose(res_f32.params, ref.x, atol=5e-3)

    def rosen(x: Any) -> Any:
        return (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2

    def disk(x: Any) -> Any:
        return np.stack([x[0] ** 2 + x[1] ** 2 - 1.0])

    r_ref = sp_opt.minimize(
        lambda v: float(rosen(v)), np.array([-0.5, 0.5]), method="SLSQP",
        constraints=[{"type": "ineq", "fun": lambda v: -disk(v)}],
        options={"ftol": 1e-11, "maxiter": 200},
    )
    assert r_ref.success
    r_disk = SQP(
        rosen, ineq_fun=disk,
        options=SolverOptions(max_iter=100, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(np.array([-0.5, 0.5]))
    assert r_disk.converged and r_disk.execution_mode == "native_fused"
    assert r_disk.ffi_calls == 1 and r_disk.python_callbacks == 0
    assert np.allclose(r_disk.params, r_ref.x, atol=1e-4)

    r_eq = SQP(
        lambda x: 0.5 * ((x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2),
        eq_fun=lambda x: np.stack([x[0] + x[1] - 1.5]),
        options=SolverOptions(max_iter=50, tol=1e-8, gtol=1e-8, backend="llvm"),
    ).run(np.array([0.0, 0.0]))
    assert r_eq.converged and r_eq.execution_mode == "native_fused"
    assert r_eq.ffi_calls == 1 and r_eq.python_callbacks == 0
    assert np.allclose(r_eq.params, [1.25, 0.25], atol=1e-6)

    r_unc = SQP(
        lambda x: 0.5 * np.sum((x - np.array([3.0, -2.0])) ** 2),
        options=SolverOptions(max_iter=40, tol=1e-8, gtol=1e-8, backend="llvm"),
    ).run(np.zeros(2))
    assert r_unc.converged and r_unc.execution_mode == "native_fused"
    assert r_unc.ffi_calls == 1 and r_unc.python_callbacks == 0
    assert np.allclose(r_unc.params, [3.0, -2.0], atol=1e-6)


def test_dense_sqp_native_fused_dynamic_constraints_pytree_and_n0() -> None:
    def obj(p: dict[str, Any], ae: Any, be: Any, ai: Any, bi: Any) -> Any:
        return (
            0.5 * np.sum((p["u"] - np.array([2.0, 1.5])) ** 2)
            + 0.5 * np.sum((p["v"] + 1.0) ** 2)
        )

    def eq_dyn(p: dict[str, Any], ae: Any, be: Any, ai: Any, bi: Any) -> Any:
        return np.matmul(ae, np.concatenate([p["u"], p["v"]], axis=0)) - be

    def ineq_dyn(p: dict[str, Any], ae: Any, be: Any, ai: Any, bi: Any) -> Any:
        return np.matmul(ai, np.concatenate([p["u"], p["v"]], axis=0)) - bi

    b_lo = {"u": np.array([-3.0, -3.0]), "v": np.array([-2.0])}
    b_hi = {"u": np.array([3.0, 3.0]), "v": np.array([2.0])}
    sqp = SQP(
        obj, eq_fun=eq_dyn, ineq_fun=ineq_dyn, bounds=(b_lo, b_hi),
        dynamic_axes={1: {0: "Me"}, 2: {0: "Me"}, 3: {0: "Mi"}, 4: {0: "Mi"}},
        options=SolverOptions(max_iter=60, tol=1e-7, gtol=1e-7, backend="llvm"),
    )
    init = {"u": np.array([0.0, 0.0]), "v": np.array([0.0])}
    ae0, be0 = np.empty((0, 3)), np.empty(0)
    ai0, bi0 = np.empty((0, 3)), np.empty(0)
    ae1, be1 = np.array([[1.0, 1.0, 0.0]]), np.array([2.0])
    ai2, bi2 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), np.array([1.2, 0.5])
    ai4 = np.vstack([ai2, np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])])
    bi4 = np.array([1.2, 0.5, 1.5, 2.0])

    for ae, be, ai, bi in (
        (ae0, be0, ai0, bi0), (ae1, be1, ai0, bi0), (ae0, be0, ai2, bi2), (ae1, be1, ai4, bi4),
    ):
        res = sqp.run(init, ae, be, ai, bi)
        assert res.converged and res.execution_mode == "native_fused"
        assert res.compile_count == 1 and res.ffi_calls == 1 and res.python_callbacks == 0
        assert res.constraint_violation < 1e-6
        z_sol = np.concatenate([res.params["u"], res.params["v"]])
        cons = []
        if ae.shape[0] > 0:
            cons.append({"type": "eq", "fun": lambda z, a=ae, b=be: a @ z - b})
        if ai.shape[0] > 0:
            cons.append({"type": "ineq", "fun": lambda z, a=ai, b=bi: b - a @ z})
        ref = sp_opt.minimize(
            lambda z: 0.5 * np.sum((z - np.array([2.0, 1.5, -1.0])) ** 2),
            np.zeros(3), method="SLSQP", bounds=[(-3, 3), (-3, 3), (-2, 2)], constraints=cons,
            options={"ftol": 1e-11},
        )
        assert ref.success and np.allclose(z_sol, ref.x, atol=1e-4)

    r_n0_ok = SQP(
        lambda x, val: 0.0 * val[0], eq_fun=lambda x, val: val,
        options=SolverOptions(max_iter=10, tol=1e-6, backend="llvm"),
    ).run((), np.array([0.0]))
    assert r_n0_ok.converged and r_n0_ok.execution_mode == "native_fused"
    assert r_n0_ok.ffi_calls == 1 and r_n0_ok.python_callbacks == 0

    r_n0_bad = SQP(
        lambda x, val: 0.0 * val[0], eq_fun=lambda x, val: val,
        options=SolverOptions(max_iter=10, tol=1e-6, backend="llvm"),
    ).run((), np.array([1.0]))
    assert not r_n0_bad.converged and r_n0_bad.status == SolverStatus.INFEASIBLE
    assert r_n0_bad.execution_mode == "native_fused" and r_n0_bad.ffi_calls == 1


def test_dense_sqp_elastic_feasibility_restoration_and_infeasible_nlp() -> None:
    def obj(x: Any) -> Any:
        return (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2

    def circle_eq(x: Any) -> Any:
        return np.stack([x[0] ** 2 + x[1] ** 2 - 1.0])

    def cut_ineq(x: Any) -> Any:
        return np.stack([x[0] + x[1] - 1.2])

    lb, ub = np.array([-1.5, -1.5]), np.array([1.5, 1.5])
    ref = sp_opt.minimize(
        lambda v: float(obj(v)), np.array([0.8, 0.4]), method="SLSQP", bounds=list(zip(lb, ub)),
        constraints=[
            {"type": "eq", "fun": circle_eq},
            {"type": "ineq", "fun": lambda v: -cut_ineq(v)},
        ],
        options={"ftol": 1e-11},
    )
    assert ref.success

    res_incons = SQP(
        obj, eq_fun=circle_eq, ineq_fun=cut_ineq, bounds=(lb, ub),
        options=SolverOptions(max_iter=80, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(np.array([0.01, 0.01]))
    assert res_incons.converged and res_incons.execution_mode == "native_fused"
    assert res_incons.ffi_calls == 1 and res_incons.python_callbacks == 0
    assert res_incons.constraint_violation < 1e-6
    assert np.allclose(res_incons.params, ref.x, atol=1e-4)

    res_sing = SQP(
        obj, eq_fun=circle_eq,
        options=SolverOptions(max_iter=80, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(np.array([0.0, 0.0]))
    assert res_sing.converged and res_sing.execution_mode == "native_fused"
    assert res_sing.ffi_calls == 1 and res_sing.python_callbacks == 0
    assert res_sing.constraint_violation < 1e-6
    assert np.allclose(res_sing.params, np.array([2.0, 1.0]) / np.sqrt(5.0), atol=1e-4)

    r_in = SQP(
        obj, eq_fun=circle_eq, ineq_fun=lambda x: np.stack([2.0 - x[0]]),
        bounds=(np.array([-2.0, -2.0]), np.array([2.0, 2.0])),
        options=SolverOptions(max_iter=50, tol=1e-6, gtol=1e-6, backend="llvm"),
    ).run(np.array([0.5, 0.0]))
    assert not r_in.converged and r_in.status == SolverStatus.INFEASIBLE
    assert r_in.execution_mode == "native_fused" and r_in.ffi_calls == 1
    assert r_in.python_callbacks == 0 and np.all(np.isfinite(r_in.params))

    res_inf_lin = SQP(
        obj, eq_fun=lambda x: np.stack([x[0] + x[1]]),
        ineq_fun=lambda x: np.stack([1.0 - x[0] - x[1]]),
        options=SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6, backend="llvm"),
    ).run(np.array([0.2, 0.3]))
    assert not res_inf_lin.converged and res_inf_lin.status == SolverStatus.INFEASIBLE
    assert res_inf_lin.execution_mode == "native_fused" and res_inf_lin.ffi_calls == 1


def test_sparse_sqp_native_fused_residual_fun_dynamic_v_and_e() -> None:
    def res_fn(
        x: Any, tgt: Any, ei: Any, ej: Any, anc: Any, goal: Any,
        eq_i: Any, eq_j: Any, eq_d2: Any, in_i: Any, in_j: Any, rmax2: Any, dmin2: Any,
    ) -> tuple[Any, Any]:
        return x - tgt, 1.5 * (x[ej] - x[ei])

    def eq_fn(
        x: Any, tgt: Any, ei: Any, ej: Any, anc: Any, goal: Any,
        eq_i: Any, eq_j: Any, eq_d2: Any, in_i: Any, in_j: Any, rmax2: Any, dmin2: Any,
    ) -> tuple[Any, Any, Any]:
        diff = x[eq_j] - x[eq_i]
        return x[0] - anc, x[-1] - goal, np.sum(diff * diff, axis=1) - eq_d2

    def ineq_fn(
        x: Any, tgt: Any, ei: Any, ej: Any, anc: Any, goal: Any,
        eq_i: Any, eq_j: Any, eq_d2: Any, in_i: Any, in_j: Any, rmax2: Any, dmin2: Any,
    ) -> tuple[Any, Any]:
        diff = x[in_j] - x[in_i]
        return np.sum(x * x, axis=1) - rmax2[0], dmin2[0] - np.sum(diff * diff, axis=1)

    dyn = {
        0: {0: "V"}, 1: {0: "V"}, 2: {0: "E"}, 3: {0: "E"},
        6: {0: "Me"}, 7: {0: "Me"}, 8: {0: "Me"}, 9: {0: "Mi"}, 10: {0: "Mi"},
    }
    sqp = SQP(
        residual_fun=res_fn, eq_fun=eq_fn, ineq_fun=ineq_fn, bounds=(-5.0, 5.0),
        dynamic_axes=dyn, options=SolverOptions(max_iter=60, tol=1e-6, gtol=1e-6, backend="llvm"),
    )

    def make_case(v_n: int, n_in_edges: int) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        t = np.linspace(0.0, 1.0, v_n)
        x0 = np.stack([2.0 * t, 0.3 * np.sin(np.pi * t)], axis=1)
        tgt = np.stack([2.0 * t, 0.8 * np.sin(np.pi * t)], axis=1)
        ei, ej = np.arange(v_n - 1, dtype=np.int32), np.arange(1, v_n, dtype=np.int32)
        anc, goal = np.array([0.0, 0.0]), np.array([2.0, 0.0])
        eq_i, eq_j = np.array([1, v_n - 3], dtype=np.int32), np.array([2, v_n - 2], dtype=np.int32)
        seg = 2.0 / (v_n - 1)
        eq_d2 = np.full(2, (1.15 * seg) ** 2, dtype=np.float64)
        in_i = np.arange(n_in_edges, dtype=np.int32)
        in_j = np.arange(1, n_in_edges + 1, dtype=np.int32)
        rmax2, dmin2 = np.array([4.5]), np.array([(0.5 * seg) ** 2])
        return x0, (tgt, ei, ej, anc, goal, eq_i, eq_j, eq_d2, in_i, in_j, rmax2, dmin2)

    x6, args6 = make_case(6, 2)
    res6 = sqp.run(x6, *args6)
    assert res6.converged and res6.execution_mode == "native_fused"
    assert res6.compile_count == 1 and res6.ffi_calls == 1 and res6.python_callbacks == 0
    assert res6.constraint_violation < 1e-6

    ref6 = sp_opt.minimize(
        lambda z: 0.5 * float(sum(np.sum(r * r) for r in res_fn(z.reshape(6, 2), *args6))),
        x6.reshape(-1), method="SLSQP", bounds=[(-5.0, 5.0)] * 12,
        constraints=[
            {"type": "eq", "fun": lambda z: np.concatenate(eq_fn(z.reshape(6, 2), *args6))},
            {"type": "ineq", "fun": lambda z: -np.concatenate(ineq_fn(z.reshape(6, 2), *args6))},
        ],
        options={"ftol": 1e-11, "maxiter": 200},
    )
    assert ref6.success and np.allclose(res6.params, ref6.x.reshape(6, 2), atol=1e-3)
    assert abs(res6.value - float(ref6.fun)) < 1e-5

    for v_n, n_in in ((15, 0), (35, 5)):
        xv, argsv = make_case(v_n, n_in)
        rv = sqp.run(xv, *argsv)
        assert rv.converged and rv.execution_mode == "native_fused"
        assert rv.compile_count == 1 and rv.ffi_calls == 1 and rv.python_callbacks == 0
        assert rv.constraint_violation < 1e-6 and rv.params.shape == (v_n, 2)


def test_sparse_sqp_gather_window_scalar_sos_and_elastic_restoration() -> None:
    def win_res(x: Any, base: Any, tgt: Any, anc: Any, goal: Any) -> tuple[Any, Any]:
        w = x[base[:, None] + np.arange(3, dtype=np.int32)]
        return w[:, 0] - 2.0 * w[:, 1] + w[:, 2], x - tgt

    def win_ineq(x: Any, base: Any, tgt: Any, anc: Any, goal: Any) -> Any:
        w = x[base[:, None] + np.arange(2, dtype=np.int32)]
        diff = w[:, 1] - w[:, 0]
        return np.sum(diff * diff, axis=1) - 0.5

    sqp_win = SQP(
        residual_fun=win_res,
        eq_fun=lambda x, base, tgt, anc, goal: (x[0] - anc, x[-1] - goal),
        ineq_fun=win_ineq,
        dynamic_axes={0: {0: "V"}, 1: {0: "S"}, 2: {0: "V"}},
        options=SolverOptions(max_iter=50, tol=1e-6, gtol=1e-6, backend="llvm"),
    )
    for v_n in (8, 16):
        base = np.arange(v_n - 2, dtype=np.int32)
        tgt = np.stack([np.linspace(0.0, 3.0, v_n), np.sin(np.linspace(0.0, 3.0, v_n))], axis=1)
        r_w = sqp_win.run(tgt.copy(), base, tgt, tgt[0].copy(), tgt[-1].copy())
        assert r_w.converged and r_w.execution_mode == "native_fused"
        assert r_w.compile_count == 1 and r_w.ffi_calls == 1 and r_w.python_callbacks == 0
        assert r_w.constraint_violation < 1e-6

    sqp_sos = SQP(
        lambda x, tgt: 0.5 * np.sum((x - tgt) ** 2),
        ineq_fun=lambda x, tgt: np.sum(x * x, axis=1) - 1.0,
        dynamic_axes={0: {0: "V"}, 1: {0: "V"}},
        options=SolverOptions(max_iter=50, tol=1e-7, gtol=1e-7, backend="llvm"),
    )
    for v_n in (6, 14):
        tgt = np.stack([np.full(v_n, 2.0), np.linspace(-1.0, 1.0, v_n)], axis=1)
        r_s = sqp_sos.run(np.full((v_n, 2), 0.5), tgt)
        assert r_s.converged and r_s.execution_mode == "native_fused"
        assert r_s.compile_count == 1 and r_s.ffi_calls == 1 and r_s.python_callbacks == 0
        assert r_s.constraint_violation < 1e-6
        assert np.allclose(r_s.params, tgt / np.linalg.norm(tgt, axis=1, keepdims=True), atol=1e-4)

    sqp_el = SQP(
        residual_fun=lambda x, tgt, ei, ej: (x - tgt, 0.3 * (x[ej] - x[ei])),
        eq_fun=lambda x, tgt, ei, ej: np.sum(x * x, axis=1) - 1.0,
        bounds=(-1.5, 1.5),
        dynamic_axes={0: {0: "V"}, 1: {0: "V"}, 2: {0: "E"}, 3: {0: "E"}},
        options=SolverOptions(max_iter=80, tol=1e-6, gtol=1e-6, backend="llvm"),
    )
    for v_n in (6, 14):
        x0 = np.full((v_n, 2), 0.01, dtype=np.float64)
        tgt = np.stack([np.full(v_n, 2.0), np.full(v_n, 1.0)], axis=1)
        ei, ej = np.arange(v_n - 1, dtype=np.int32), np.arange(1, v_n, dtype=np.int32)
        r_e = sqp_el.run(x0, tgt, ei, ej)
        assert r_e.converged and r_e.execution_mode == "native_fused"
        assert r_e.compile_count == 1 and r_e.ffi_calls == 1 and r_e.python_callbacks == 0
        assert r_e.constraint_violation < 1e-6
        assert np.allclose(np.sum(r_e.params ** 2, axis=1), 1.0, atol=1e-5)

    r_box = SQP(
        residual_fun=lambda x, tgt: x - tgt, bounds=(-0.5, 0.5),
        dynamic_axes={0: {0: "V"}, 1: {0: "V"}},
        options=SolverOptions(max_iter=30, tol=1e-7, gtol=1e-7, backend="llvm"),
    ).run(np.zeros((8, 2)), np.full((8, 2), 1.5))
    assert r_box.converged and r_box.execution_mode == "native_fused"
    assert r_box.ffi_calls == 1 and r_box.python_callbacks == 0
    assert np.allclose(r_box.params, 0.5, atol=1e-6)


def test_sqp_fallback_paths_preserved() -> None:
    calls: list[int] = []
    inner = DefaultQPSubsolver()

    class CustomQP:
        def solve(self, problem: QPSubproblem) -> QPResult:
            calls.append(problem.g.size)
            return inner.solve(problem)

    r_custom_qp = SQP(
        lambda x: (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2,
        eq_fun=lambda x: np.stack([x[0] + x[1] - 1.5]), qp_subsolver=CustomQP(),
        options=SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6, backend="llvm"),
    ).run(np.array([0.0, 0.0]))
    assert r_custom_qp.converged and r_custom_qp.execution_mode == "compiled_oracle"
    assert len(calls) > 0 and r_custom_qp.ffi_calls > 1

    r_interp = SQP(
        lambda x: (x[0] - 2.0) ** 2 + (x[1] - 1.0) ** 2,
        eq_fun=lambda x: np.stack([x[0] + x[1] - 1.5]),
        options=SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6, backend="interpreter"),
    ).run(np.array([0.0, 0.0]))
    assert r_interp.converged and r_interp.execution_mode == "compiled_oracle"

    f64 = np.dtype(np.float64)

    @pg.custom_op(
        name="py_sq_sqp_test", in_shapes=[(2,)], in_dtypes=[f64],
        out_shapes=[(2,)], out_dtypes=[f64],
    )
    def py_sq(x: np.ndarray) -> np.ndarray:
        return x * x

    @py_sq.vjp
    def py_sq_vjp(
        graph: TensorGraph, in_ids: tuple[int, ...], out_ids: tuple[int, ...],
        cot_ids: tuple[int, ...],
    ) -> tuple[int]:
        em = GraphEmitter(graph)
        x_id = in_ids[0]
        two = em.const_fill(2.0, em.node(x_id).shape, f64)
        return (em.elem(ScalarOp.MUL, (cot_ids[0], em.elem(ScalarOp.MUL, (two, x_id)))),)

    r_pyop = SQP(
        lambda x: np.sum(py_sq(x - np.array([2.0, 1.0]))),
        eq_fun=lambda x: np.stack([x[0] + x[1] - 1.5]),
        options=SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6, backend="llvm"),
    ).run(np.array([0.0, 0.0]))
    assert r_pyop.converged and r_pyop.execution_mode == "python_fallback"
    assert np.allclose(r_pyop.params, [1.25, 0.25], atol=1e-4)

    with pytest.raises(ValueError):
        SQP()
