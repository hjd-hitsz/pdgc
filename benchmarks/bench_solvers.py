from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import optimize as sp_opt

import vectro as vt
from examples.quintic_bspline_avoidance import (
    bspline_clearance_ineq,
    bspline_penalty_objective,
    bspline_smooth_objective,
    build_bspline_scenario,
    make_bspline_alm_solver,
    make_bspline_lbfgsb_solver,
    solve_bspline_scenario,
)
from examples.se2_factor_graph import (
    build_se2_scenario,
    make_se2_lbfgs_solver,
    make_se2_lm_solver,
    make_se2_newton_cg_solver,
    se2_cost_fn,
    se2_residual_fn,
    solve_se2_scenario,
)

from ._bench_mpc_ik import bench_batched_ik, bench_mpc
from ._stats import BenchStat, checksum_tree, fmt_stat, measure_callable, stat_to_dict


def _make_se2_gn_sparse_solver(
    *,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> vt.GaussNewton:
    dyn = {0: {0: "V"}, 1: {0: "E"}, 2: {0: "E"}, 3: {0: "E"}, 4: {0: "E"}}
    opts = vt.SolverOptions(max_iter=max_iter, tol=tol, gtol=tol, backend="llvm")
    return vt.GaussNewton(
        se2_residual_fn,
        linear_solver="sparse",
        dynamic_axes=dyn,
        static_argnames=("huber_delta",),
        options=opts,
    )


def _solver_chk(res: vt.SolverResult) -> float:
    return checksum_tree(res.params) + float(res.value)


def _bench_bspline(repeats: int) -> tuple[list[dict[str, Any]], float]:
    print("\n[1] Quintic B-Spline Obstacle Avoidance (B = 32 -> 128 -> 0)")
    s32 = build_bspline_scenario(32)
    s128 = build_bspline_scenario(128)
    s0 = build_bspline_scenario(0)
    records: list[dict[str, Any]] = []
    total_chk = 0.0

    for kind, maker in (
        ("ALM(lbfgsb)", make_bspline_alm_solver),
        ("LBFGSB", make_bspline_lbfgsb_solver),
    ):
        solver = maker(s32)
        t0 = time.perf_counter()
        solver.compile(
            s32.cp_init,
            s32.span_base,
            s32.basis_weights,
            s32.obs_center,
            s32.obs_cos_sin,
            s32.obs_half,
            s32.start_pos,
            s32.goal_pos,
        )
        compile_ms = (time.perf_counter() - t0) * 1000.0
        base_compiles = solver.cache.stats.compiles
        print(f"  {kind:12s} cold compile: {compile_ms:8.2f} ms (compiles={base_compiles})")

        for label, sc in (("B=32", s32), ("B=128", s128), ("B=0", s0)):
            st = measure_callable(
                f"bspline_{kind}_{label}",
                lambda s=solver, sc_=sc: solve_bspline_scenario(s, sc_),
                repeats=repeats,
                cold_compile_ms=compile_ms,
                checksum_fn=_solver_chk,
            )
            recomp = solver.cache.stats.compiles - base_compiles
            total_chk += st.checksum
            rec = stat_to_dict(st)
            rec["recompiles"] = recomp
            rec["value"] = float(st.value.value)
            rec["constraint_violation"] = float(st.value.constraint_violation)

            if label == "B=0":
                print(
                    f"  {kind:12s} {label:5s}: {fmt_stat(st)} mode={st.execution_mode} "
                    f"ffi={st.ffi_calls} cb={st.python_callbacks} recomp={recomp}"
                )
                records.append(rec)
                continue

            cp_shape = sc.cp_init.shape
            x0 = sc.cp_init.reshape(-1)
            bounds = list(zip(sc.cp_lb.reshape(-1), sc.cp_ub.reshape(-1)))
            if kind == "ALM(lbfgsb)":
                sp_st = measure_callable(
                    f"bspline_scipy_slsqp_{label}",
                    lambda s=sc, sh=cp_shape, z0=x0, bnd=bounds: sp_opt.minimize(
                        lambda z: float(
                            bspline_smooth_objective(
                                z.reshape(sh),
                                s.span_base,
                                s.basis_weights,
                                s.obs_center,
                                s.obs_cos_sin,
                                s.obs_half,
                                s.start_pos,
                                s.goal_pos,
                                smooth_weight=s.smooth_weight,
                                anchor_weight=s.anchor_weight,
                            )
                        ),
                        z0,
                        method="SLSQP",
                        bounds=bnd,
                        constraints=[
                            {
                                "type": "ineq",
                                "fun": lambda z: -np.asarray(
                                    bspline_clearance_ineq(
                                        z.reshape(sh),
                                        s.span_base,
                                        s.basis_weights,
                                        s.obs_center,
                                        s.obs_cos_sin,
                                        s.obs_half,
                                        s.start_pos,
                                        s.goal_pos,
                                        clearance=s.clearance,
                                    ),
                                    dtype=np.float64,
                                ),
                            }
                        ],
                        options={"ftol": 1e-8, "maxiter": 300},
                    ),
                    warmup=1,
                    repeats=3,
                    checksum_fn=lambda r: float(np.sum(np.abs(r.x)) + r.fun),
                    iters_fn=lambda r: int(r.nit),
                )
                sp_lbl = "SLSQP"
            else:
                sp_st = measure_callable(
                    f"bspline_scipy_lbfgsb_{label}",
                    lambda s=sc, sh=cp_shape, z0=x0, bnd=bounds: sp_opt.minimize(
                        lambda z: float(
                            bspline_penalty_objective(
                                z.reshape(sh),
                                s.span_base,
                                s.basis_weights,
                                s.obs_center,
                                s.obs_cos_sin,
                                s.obs_half,
                                s.start_pos,
                                s.goal_pos,
                                smooth_weight=s.smooth_weight,
                                anchor_weight=s.anchor_weight,
                                clearance=s.clearance,
                                penalty_weight=s.penalty_weight,
                            )
                        ),
                        z0,
                        method="L-BFGS-B",
                        bounds=bnd,
                        options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 350},
                    ),
                    warmup=1,
                    repeats=3,
                    checksum_fn=lambda r: float(np.sum(np.abs(r.x)) + r.fun),
                    iters_fn=lambda r: int(r.nit),
                )
                sp_lbl = "SciPy-LB"
            total_chk += sp_st.checksum
            speedup = sp_st.median_ms / st.median_ms
            rec["scipy"] = stat_to_dict(sp_st)
            rec["speedup_vs_scipy"] = speedup
            records.append(rec)
            print(
                f"  {kind:12s} {label:5s}: {fmt_stat(st)} it={st.iters:3d} "
                f"mode={st.execution_mode} ffi={st.ffi_calls} cb={st.python_callbacks} "
                f"recomp={recomp} | {sp_lbl}={fmt_stat(sp_st)} "
                f"speedup={speedup:6.2f}x chk={st.checksum:.3f}/{sp_st.checksum:.3f}"
            )
    return records, total_chk


def _bench_se2(repeats: int) -> tuple[list[dict[str, Any]], float]:
    print("\n[2] SE(2) Pose-Graph SLAM (V=12,E=18 -> V=25,E=40 -> E=0)")
    g1 = build_se2_scenario(12, 18)
    g2 = build_se2_scenario(25, 40)
    g0 = build_se2_scenario(12, 0)
    records: list[dict[str, Any]] = []
    total_chk = 0.0
    sh = g2.init_poses.shape

    def sp_res_fn(z: np.ndarray) -> np.ndarray:
        a, e = se2_residual_fn(
            z.reshape(sh),
            g2.edge_i,
            g2.edge_j,
            g2.meas,
            g2.edge_weight,
            g2.anchor_pose,
            g2.anchor_weight,
            huber_delta=g2.huber_delta,
        )
        return np.concatenate([np.asarray(a).ravel(), np.asarray(e).ravel()])

    sp_ls = measure_callable(
        "se2_scipy_trf_25_40",
        lambda: sp_opt.least_squares(sp_res_fn, g2.init_poses.ravel(), method="trf"),
        warmup=1,
        repeats=3,
        checksum_fn=lambda r: float(np.sum(np.abs(r.x)) + r.cost),
        iters_fn=lambda r: int(r.nfev),
    )
    sp_lb = measure_callable(
        "se2_scipy_lbfgsb_25_40",
        lambda: sp_opt.minimize(
            lambda z: float(
                se2_cost_fn(
                    z.reshape(sh),
                    g2.edge_i,
                    g2.edge_j,
                    g2.meas,
                    g2.edge_weight,
                    g2.anchor_pose,
                    g2.anchor_weight,
                    huber_delta=g2.huber_delta,
                )
            ),
            g2.init_poses.ravel(),
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 400, "maxfun": 40000},
        ),
        warmup=1,
        repeats=3,
        checksum_fn=lambda r: float(np.sum(np.abs(r.x)) + r.fun),
        iters_fn=lambda r: int(r.nit),
    )
    total_chk += sp_ls.checksum + sp_lb.checksum

    solvers: list[tuple[str, Any, BenchStat, str]] = [
        ("LM(sparse)", make_se2_lm_solver(linear_solver="sparse"), sp_ls, "SciPy-LS"),
        ("LM(cg)", make_se2_lm_solver(linear_solver="cg"), sp_ls, "SciPy-LS"),
        ("GN(sparse)", _make_se2_gn_sparse_solver(), sp_ls, "SciPy-LS"),
        ("LBFGS", make_se2_lbfgs_solver(), sp_lb, "SciPy-LB"),
        ("NewtonCG", make_se2_newton_cg_solver(), sp_lb, "SciPy-LB"),
    ]
    for name, solver, sp_ref, sp_lbl in solvers:
        t0 = time.perf_counter()
        solver.compile(
            g1.init_poses,
            g1.edge_i,
            g1.edge_j,
            g1.meas,
            g1.edge_weight,
            g1.anchor_pose,
            g1.anchor_weight,
        )
        c_ms = (time.perf_counter() - t0) * 1000.0
        base = solver.cache.stats.compiles
        st2 = measure_callable(
            f"se2_{name}_25_40",
            lambda s=solver: solve_se2_scenario(s, g2),
            repeats=repeats,
            cold_compile_ms=c_ms,
            checksum_fn=_solver_chk,
        )
        st0 = measure_callable(
            f"se2_{name}_12_0",
            lambda s=solver: solve_se2_scenario(s, g0),
            repeats=repeats,
            cold_compile_ms=c_ms,
            checksum_fn=_solver_chk,
        )
        recomp = solver.cache.stats.compiles - base
        total_chk += st2.checksum + st0.checksum
        speedup = sp_ref.median_ms / st2.median_ms
        rec = stat_to_dict(st2)
        rec["recompiles"] = recomp
        rec["value"] = float(st2.value.value)
        rec["zero_edge_ms"] = st0.median_ms
        rec["scipy"] = stat_to_dict(sp_ref)
        rec["speedup_vs_scipy"] = speedup
        records.append(rec)
        print(
            f"  {name:10s} 25,40: compile={c_ms:7.2f}ms {fmt_stat(st2)} it={st2.iters:3d} "
            f"mode={st2.execution_mode} ffi={st2.ffi_calls} cb={st2.python_callbacks} "
            f"re={recomp} | {sp_lbl}={fmt_stat(sp_ref)} speedup={speedup:6.2f}x "
            f"val={st2.value.value:.2e} chk={st2.checksum:.3f}/{sp_ref.checksum:.3f}"
        )
    return records, total_chk


def run_solvers_suite(repeats: int = 7) -> tuple[dict[str, Any], float]:
    bspline_rec, c1 = _bench_bspline(repeats)
    se2_rec, c2 = _bench_se2(repeats)
    mpc_rec, c3 = bench_mpc(repeats)
    ik_rec, c4 = bench_batched_ik(repeats)
    return {
        "bspline": bspline_rec,
        "se2": se2_rec,
        "mpc": mpc_rec,
        "batched_ik": ik_rec,
    }, c1 + c2 + c3 + c4


__all__ = ["run_solvers_suite"]
