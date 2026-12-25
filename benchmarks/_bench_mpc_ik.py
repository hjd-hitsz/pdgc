from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import optimize as sp_opt

import vectro as vt
from examples.batched_local_ik import (
    batched_ik_objective,
    build_batched_ik_scenario,
    make_batched_bfgs_ik_solver,
    make_batched_newton_ik_solver,
    solve_batched_ik_scenario,
)
from examples.rk4_nonlinear_mpc import (
    build_mpc_scenario,
    make_mpc_alm_solver,
    mpc_eq_constraints,
    mpc_objective,
    solve_mpc_scenario,
)

from ._stats import checksum_tree, fmt_stat, measure_callable, stat_to_dict


def _solver_chk(res: vt.SolverResult) -> float:
    return checksum_tree(res.params) + float(res.value)


def bench_mpc(repeats: int) -> tuple[list[dict[str, Any]], float]:
    print("\n[3] RK4 Kinematic Bicycle Nonlinear MPC (T = 10 -> T = 25)")
    m10 = build_mpc_scenario(10)
    m25 = build_mpc_scenario(25)
    records: list[dict[str, Any]] = []
    total_chk = 0.0

    solver = make_mpc_alm_solver(m10, inner_solver="lbfgsb")
    t0 = time.perf_counter()
    solver.compile(m10.init_vars, m10.idx_curr, m10.idx_next, m10.x_init, m10.x_goal)
    c_ms = (time.perf_counter() - t0) * 1000.0
    base = solver.cache.stats.compiles
    print(f"  ALM(lbfgsb)  cold compile: {c_ms:8.2f} ms (compiles={base})")

    for horizon, m in ((10, m10), (25, m25)):
        st = measure_callable(
            f"mpc_alm_T{horizon}",
            lambda sc=m: solve_mpc_scenario(solver, sc),
            repeats=repeats,
            cold_compile_ms=c_ms,
            checksum_fn=_solver_chk,
        )
        recomp = solver.cache.stats.compiles - base
        total_chk += st.checksum
        n_x = horizon * 4
        z0 = np.concatenate([m.init_vars["X"].ravel(), m.init_vars["U"].ravel()])
        lb = np.concatenate(
            [
                np.tile(m.lb_vars["X"], (horizon, 1)).ravel(),
                np.tile(m.lb_vars["U"], (horizon - 1, 1)).ravel(),
            ]
        )
        ub = np.concatenate(
            [
                np.tile(m.ub_vars["X"], (horizon, 1)).ravel(),
                np.tile(m.ub_vars["U"], (horizon - 1, 1)).ravel(),
            ]
        )
        sp_st = measure_callable(
            f"mpc_scipy_slsqp_T{horizon}",
            lambda sc=m, h=horizon, nx=n_x, zz=z0, bnd=list(zip(lb, ub)): sp_opt.minimize(
                lambda z: float(
                    mpc_objective(
                        {"X": z[:nx].reshape(h, 4), "U": z[nx:].reshape(h - 1, 2)},
                        sc.idx_curr,
                        sc.idx_next,
                        sc.x_init,
                        sc.x_goal,
                        sc.dt,
                        sc.wheelbase,
                    )
                ),
                zz,
                method="SLSQP",
                bounds=bnd,
                constraints=[
                    {
                        "type": "eq",
                        "fun": lambda z: np.asarray(
                            mpc_eq_constraints(
                                {"X": z[:nx].reshape(h, 4), "U": z[nx:].reshape(h - 1, 2)},
                                sc.idx_curr,
                                sc.idx_next,
                                sc.x_init,
                                sc.x_goal,
                                sc.dt,
                                sc.wheelbase,
                            ),
                            dtype=np.float64,
                        ).ravel(),
                    }
                ],
                options={"ftol": 1e-8, "maxiter": 250},
            ),
            warmup=1,
            repeats=3,
            checksum_fn=lambda r: float(np.sum(np.abs(r.x)) + r.fun),
            iters_fn=lambda r: int(r.nit),
        )
        total_chk += sp_st.checksum
        speedup = sp_st.median_ms / st.median_ms
        rec = stat_to_dict(st)
        rec["recompiles"] = recomp
        rec["value"] = float(st.value.value)
        rec["constraint_violation"] = float(st.value.constraint_violation)
        rec["scipy"] = stat_to_dict(sp_st)
        rec["speedup_vs_scipy"] = speedup
        records.append(rec)
        print(
            f"  ALM T={horizon:2d}: {fmt_stat(st)} it={st.iters:3d} mode={st.execution_mode} "
            f"ffi={st.ffi_calls} cb={st.python_callbacks} re={recomp} "
            f"viol={st.value.constraint_violation:.1e} | SLSQP={fmt_stat(sp_st)} "
            f"speedup={speedup:6.2f}x chk={st.checksum:.3f}/{sp_st.checksum:.3f}"
        )
    return records, total_chk


def bench_batched_ik(repeats: int) -> tuple[list[dict[str, Any]], float]:
    print("\n[4] Batched 4-DOF Planar Arm IK (B = 0, 1, 64, 512)")
    s64 = build_batched_ik_scenario(64)
    bn = make_batched_newton_ik_solver()
    bb = make_batched_bfgs_ik_solver()
    records: list[dict[str, Any]] = []
    total_chk = 0.0

    t0 = time.perf_counter()
    bn.compile(s64.q_init, s64.target_pose, s64.q_nom, s64.link_lengths)
    bn_c = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    bb.compile(s64.q_init, s64.target_pose, s64.q_nom, s64.link_lengths)
    bb_c = (time.perf_counter() - t0) * 1000.0
    print(f"  BatchedNewton compile: {bn_c:7.2f} ms | BatchedBFGS compile: {bb_c:7.2f} ms")

    for batch in (0, 1, 64, 512):
        sc = build_batched_ik_scenario(batch)
        with vt.thread_limits(1):
            rn = measure_callable(
                f"ik_BatchedNewton_B{batch}",
                lambda s=sc: solve_batched_ik_scenario(bn, s),
                repeats=repeats,
                cold_compile_ms=bn_c,
                checksum_fn=_solver_chk,
            )
            rb = measure_callable(
                f"ik_BatchedBFGS_B{batch}",
                lambda s=sc: solve_batched_ik_scenario(bb, s),
                repeats=repeats,
                cold_compile_ms=bb_c,
                checksum_fn=_solver_chk,
            )
        total_chk += rn.checksum + rb.checksum
        rec_n = stat_to_dict(rn)
        rec_b = stat_to_dict(rb)
        rec_n["value"] = float(rn.value.value)
        rec_b["value"] = float(rb.value.value)
        records.extend([rec_n, rec_b])

        if batch in (64, 512):

            def sp_loop(s: Any = sc) -> tuple[float, float]:
                chk = 0.0
                val_sum = 0.0
                for idx in range(s.q_init.shape[0]):
                    tgt_i = s.target_pose[idx : idx + 1]
                    qn_i = s.q_nom[idx : idx + 1]
                    res = sp_opt.minimize(
                        lambda q, t=tgt_i, qn=qn_i, ll=s.link_lengths: float(
                            batched_ik_objective(q[None, :], t, qn, ll)[0]
                        ),
                        s.q_init[idx],
                        method="L-BFGS-B",
                        options={"gtol": 1e-6, "ftol": 1e-12, "maxiter": 120},
                    )
                    chk += float(np.sum(np.abs(res.x)) + res.fun)
                    val_sum += float(res.fun)
                return chk, val_sum

            sp_st = measure_callable(
                f"ik_scipy_loop_B{batch}",
                sp_loop,
                warmup=0,
                repeats=1 if batch == 512 else 2,
                checksum_fn=lambda pair: pair[0],
            )
            total_chk += sp_st.checksum
            rec_n["speedup_vs_scipy"] = sp_st.median_ms / rn.median_ms
            rec_b["speedup_vs_scipy"] = sp_st.median_ms / rb.median_ms
            rec_n["scipy"] = stat_to_dict(sp_st)
            print(
                f"  B={batch:3d}: BN={fmt_stat(rn)} it={rn.iters:2d} ffi={rn.ffi_calls} "
                f"cb={rn.python_callbacks} | BB={fmt_stat(rb)} it={rb.iters:2d} "
                f"ffi={rb.ffi_calls} cb={rb.python_callbacks} | SciPy={fmt_stat(sp_st)} "
                f"speedup(BN/BB)={sp_st.median_ms / rn.median_ms:6.1f}x/"
                f"{sp_st.median_ms / rb.median_ms:6.1f}x"
            )
        else:
            print(
                f"  B={batch:3d}: BN={fmt_stat(rn)} it={rn.iters:2d} mode={rn.execution_mode} "
                f"ffi={rn.ffi_calls} | BB={fmt_stat(rb)} it={rb.iters:2d} "
                f"mode={rb.execution_mode} ffi={rb.ffi_calls}"
            )
    return records, total_chk


__all__ = ["bench_mpc", "bench_batched_ik"]
