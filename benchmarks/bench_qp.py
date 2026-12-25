from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize as sp_opt
from scipy import sparse as sp_sparse

import pdgc as pg
from benchmarks._stats import (
    checksum_tree,
    collect_env_info,
    fmt_stat,
    measure_callable,
    stat_to_dict,
    write_json_report,
)
from examples.qp_batched_filter import (
    build_batched_cbf_scenario,
    make_batched_cbf_solver,
    solve_batched_cbf_scenario,
)
from examples.qp_bspline_corridor import (
    assemble_corridor_dense_qp,
    bspline_corridor_ineq,
    bspline_corridor_objective,
    build_bspline_corridor_scenario,
    make_bspline_corridor_qp,
    solve_bspline_corridor_qp,
)
from examples.qp_chain_mpc import (
    assemble_chain_mpc_sparse_qp,
    build_chain_mpc_scenario,
    make_chain_mpc_qp,
    solve_chain_mpc_qp,
)
from examples.quintic_bspline_avoidance import (
    bspline_clearance_ineq,
    bspline_smooth_objective,
    build_bspline_scenario,
    make_bspline_alm_solver,
    solve_bspline_scenario,
)


def _qp_chk(res: pg.QPResult) -> float:
    return checksum_tree(res.x) + float(res.value)


def _bqp_chk(res: pg.BatchedQPResult) -> float:
    return float(np.sum(np.abs(res.x)) + np.sum(np.abs(res.values)))


def _solver_chk(res: pg.SolverResult) -> float:
    return checksum_tree(res.params) + float(res.value)


def detect_optional_qp_solvers() -> list[str]:
    return [n for n in ("osqp", "proxqp", "daqp") if importlib.util.find_spec(n) is not None]


def bench_matrix_qp(repeats: int, quick: bool = False) -> tuple[dict[str, Any], float]:
    print("\n[1] Matrix Dense & Sparse QP (cold, hot, ADMM->SSN warm-start)")
    rng = np.random.default_rng(7)
    n_d, m_d = (20, 12) if quick else (48, 32)
    raw = rng.standard_normal((n_d, n_d))
    p_d = raw.T @ raw / n_d + 0.5 * np.eye(n_d)
    q_d, a_d = rng.standard_normal(n_d), rng.standard_normal((m_d, n_d))
    xf = rng.uniform(-0.3, 0.3, size=n_d)
    l_d, u_d = np.full(m_d, -np.inf), a_d @ xf + 0.35
    l_d[:2] = u_d[:2] = (a_d @ xf)[:2]
    lx_d, ux_d = np.full(n_d, -1.5), np.full(n_d, 1.5)

    t0 = time.perf_counter()
    dqp = pg.QP(p_d, q_d, a_d, l_d, u_d, lx_d, ux_d, eps_abs=1e-8, eps_rel=1e-8)
    rd = dqp.solve()
    cd = (time.perf_counter() - t0) * 1000.0
    st_dh = measure_callable("dense_hot", dqp.solve, repeats=repeats,
                             cold_compile_ms=cd, checksum_fn=_qp_chk)
    dqp.update(q=q_d + 0.02 * rng.standard_normal(n_d))
    ws_d = pg.QPWarmStart(x=rd.x, y=rd.y, z=rd.z)
    st_dw = measure_callable("dense_ws", lambda: dqp.solve(warm_start=ws_d),
                             repeats=repeats, checksum_fn=_qp_chk)
    sp_d = st_dh.median_ms / st_dw.median_ms
    print(f"  Dense  ({n_d:2d},{m_d:2d}): cold={cd:6.1f}ms hot={fmt_stat(st_dh)} "
          f"ws={fmt_stat(st_dw)} sp={sp_d:4.2f}x")

    sc_m = build_chain_mpc_scenario(18 if quick else 40)
    p_s, q_s, a_s, l_s, u_s, lx_s, ux_s = assemble_chain_mpc_sparse_qp(sc_m)
    t0 = time.perf_counter()
    sp_ssn = pg.QP(p_s, q_s, a_s, l_s, u_s, lx_s, ux_s,
                   solve_mode="ssn", eps_abs=1e-8, eps_rel=1e-8)
    sp_ssn.solve()
    cs = (time.perf_counter() - t0) * 1000.0
    st_ss = measure_callable("sparse_ssn", sp_ssn.solve, repeats=repeats,
                             cold_compile_ms=cs, checksum_fn=_qp_chk)
    sp_ad = pg.QP(p_s, q_s, a_s, l_s, u_s, lx_s, ux_s,
                  solve_mode="admm_polish", eps_abs=1e-8, eps_rel=1e-8)
    r_ad = sp_ad.solve()
    q_s2 = q_s + 0.02 * rng.standard_normal(q_s.size)
    sp_ad.update(q=q_s2)
    st_au = measure_callable("sparse_admm_upd", sp_ad.solve, repeats=repeats, checksum_fn=_qp_chk)
    sp_ssn.update(q=q_s2)
    ws_ad = pg.QPWarmStart(x=r_ad.x, y=r_ad.y, z=r_ad.z)
    st_ws = measure_callable("sparse_admm_to_ssn", lambda: sp_ssn.solve(warm_start=ws_ad),
                             repeats=repeats, checksum_fn=_qp_chk)
    sp_s = st_ss.median_ms / st_ws.median_ms
    print(f"  Sparse ({q_s.size:3d},{a_s.shape[0]:3d}): cold={cs:6.1f}ms ssn={fmt_stat(st_ss)} "
          f"admm={fmt_stat(st_au)} ws={fmt_stat(st_ws)} sp={sp_s:4.2f}x")

    opt_refs: list[dict[str, Any]] = []
    if importlib.util.find_spec("osqp") is not None:
        a_all = sp_sparse.vstack([a_s, sp_sparse.eye(q_s.size, format="csc")], format="csc")
        m_o = importlib.import_module("osqp").OSQP()
        m_o.setup(p_s, q_s, a_all, np.concatenate([l_s, lx_s]), np.concatenate([u_s, ux_s]),
                  verbose=False, eps_abs=1e-8, eps_rel=1e-8)
        st_o = measure_callable("sparse_osqp", m_o.solve, warmup=1, repeats=repeats,
                                checksum_fn=lambda r: float(np.sum(np.abs(r.x))))
        opt_refs.append(stat_to_dict(st_o))
        print(f"  Optional OSQP: {fmt_stat(st_o)}")
    for name in ("proxqp", "daqp"):
        if importlib.util.find_spec(name) is not None:
            opt_refs.append({"name": name, "status": "detected_skipped"})
    chk = st_dh.checksum + st_dw.checksum + st_ss.checksum + st_au.checksum + st_ws.checksum
    return {
        "dense_hot": stat_to_dict(st_dh),
        "dense_ws": stat_to_dict(st_dw),
        "sparse_ssn": stat_to_dict(st_ss),
        "sparse_admm_update": stat_to_dict(st_au),
        "sparse_admm_to_ssn_ws": stat_to_dict(st_ws),
        "optional_detected": detect_optional_qp_solvers(),
        "optional_refs": opt_refs,
    }, chk


def bench_parametric_bspline(
    repeats: int, quick: bool = False
) -> tuple[list[dict[str, Any]], float]:
    print("\n[2] ParametricQP B-Spline Corridor (banded_fused, M = 32 -> 256 -> 1024 -> 0)")
    ms = (32, 128, 0) if quick else (32, 256, 1024, 0)
    num_cp = 16
    s0 = build_bspline_corridor_scenario(ms[0], num_cp=num_cp)
    solver = make_bspline_corridor_qp()
    t0 = time.perf_counter()
    plan = solver.compile(
        s0.cp_init, s0.span_base, s0.cp_ref, s0.corridor_idx, s0.corridor_weights,
        s0.corridor_normal, s0.corridor_offset, s0.start_pos, s0.goal_pos,
    )
    c_ms = (time.perf_counter() - t0) * 1000.0
    base_comp = solver.cache.stats.compiles
    print(f"  structure={plan.structure_kind} half_bw={plan.half_bandwidth} compile={c_ms:6.1f}ms")
    records: list[dict[str, Any]] = []
    total_chk = 0.0
    for m_n in ms:
        sc = build_bspline_corridor_scenario(m_n, num_cp=num_cp)
        st = measure_callable(f"bspline_M{m_n}", lambda s=sc: solve_bspline_corridor_qp(solver, s),
                              repeats=repeats, cold_compile_ms=c_ms, checksum_fn=_qp_chk)
        recomp = solver.cache.stats.compiles - base_comp
        kkt_d = plan.kkt_dim({"V": num_cp, "M": m_n})
        dqp = pg.QP(*assemble_corridor_dense_qp(sc), linear_solver="dense")
        st_d = measure_callable(f"bspline_dense_M{m_n}", dqp.solve, warmup=1,
                                repeats=max(2, repeats // 2), checksum_fn=_qp_chk)
        slsqp_ms: float | None = None
        if m_n in (32, 256) and not quick:
            sh = sc.cp_init.shape
            c_args = (sc.span_base, sc.cp_ref, sc.corridor_idx, sc.corridor_weights,
                      sc.corridor_normal, sc.corridor_offset, sc.start_pos, sc.goal_pos)
            kw = {"smooth_weight": sc.smooth_weight, "anchor_weight": sc.anchor_weight,
                  "reg_weight": sc.reg_weight}
            sp_st = measure_callable(
                f"bspline_slsqp_M{m_n}",
                lambda s=sc, sp=sh, ca=c_args, k=kw: sp_opt.minimize(
                    lambda z: float(bspline_corridor_objective(z.reshape(sp), *ca, **k)),
                    s.cp_init.ravel(), method="SLSQP",
                    bounds=list(zip(s.cp_lb.ravel(), s.cp_ub.ravel())),
                    constraints=[{"type": "ineq",
                                  "fun": lambda z: -np.asarray(
                                      bspline_corridor_ineq(z.reshape(sp), *ca)
                                  )}],
                    options={"ftol": 1e-8, "maxiter": 200},
                ),
                warmup=0, repeats=1, checksum_fn=lambda r: float(np.sum(np.abs(r.x))),
            )
            slsqp_ms = sp_st.median_ms
            total_chk += sp_st.checksum
        rec = stat_to_dict(st)
        rec.update({
            "structure_kind": plan.structure_kind, "kkt_dim": kkt_d, "recompiles": recomp,
            "dense_qp_ms": st_d.median_ms, "speedup_vs_dense_qp": st_d.median_ms / st.median_ms,
            "slsqp_ms": slsqp_ms,
        })
        records.append(rec)
        total_chk += st.checksum + st_d.checksum
        sl_txt = f" | SLSQP={slsqp_ms:7.2f}ms" if slsqp_ms is not None else ""
        print(f"  M={m_n:4d} kkt={kkt_d:2d}: {fmt_stat(st)} ffi={st.value.ffi_calls} "
              f"cb={st.value.python_callbacks} re={recomp} | denseQP={fmt_stat(st_d)} "
              f"sp={st_d.median_ms / st.median_ms:5.2f}x{sl_txt}")
    return records, total_chk


def bench_parametric_chain(
    repeats: int, quick: bool = False
) -> tuple[list[dict[str, Any]], float]:
    print("\n[3] ParametricQP Chain MPC (chain_fused, T = 15 -> 40 -> 80)")
    horizons = (15, 30) if quick else (15, 40, 80)
    s0 = build_chain_mpc_scenario(horizons[0])
    solver = make_chain_mpc_qp()
    t0 = time.perf_counter()
    plan = solver.compile(
        s0.init_vars, s0.idx_t, s0.f_mat, s0.g_mat, s0.c_vec,
        s0.x_init, s0.x_ref, s0.stage_c, s0.stage_d, s0.stage_b,
    )
    c_ms = (time.perf_counter() - t0) * 1000.0
    base_comp = solver.cache.stats.compiles
    print(f"  structure={plan.structure_kind} compile={c_ms:6.1f}ms")
    records: list[dict[str, Any]] = []
    total_chk = 0.0
    for h_n in horizons:
        sc = build_chain_mpc_scenario(h_n)
        st = measure_callable(f"chain_T{h_n}", lambda s=sc: solve_chain_mpc_qp(solver, s),
                              repeats=repeats, cold_compile_ms=c_ms, checksum_fn=_qp_chk)
        recomp = solver.cache.stats.compiles - base_comp
        kkt_d = plan.kkt_dim({"T": h_n})
        qd = pg.QP(*assemble_chain_mpc_sparse_qp(sc), linear_solver="qdldl")
        st_q = measure_callable(f"chain_qdldl_T{h_n}", qd.solve, warmup=1,
                                repeats=max(2, repeats // 2), checksum_fn=_qp_chk)
        rec = stat_to_dict(st)
        rec.update({
            "structure_kind": plan.structure_kind, "kkt_dim": kkt_d, "recompiles": recomp,
            "qdldl_ms": st_q.median_ms, "speedup_vs_qdldl": st_q.median_ms / st.median_ms,
        })
        records.append(rec)
        total_chk += st.checksum + st_q.checksum
        print(f"  T={h_n:2d} kkt={kkt_d:3d}: {fmt_stat(st)} ffi={st.value.ffi_calls} "
              f"cb={st.value.python_callbacks} re={recomp} | QDLDL={fmt_stat(st_q)} "
              f"sp={st_q.median_ms / st.median_ms:5.2f}x")
    return records, total_chk


def bench_batched_cbf(repeats: int, quick: bool = False) -> tuple[list[dict[str, Any]], float]:
    print("\n[4] BatchedQP CBF Safety Filter (B = 256, 1024: 1T vs default threads)")
    batches = (256,) if quick else (256, 1024)
    solver = make_batched_cbf_solver()
    n_t = pg.get_num_threads()
    records: list[dict[str, Any]] = []
    total_chk = 0.0
    for b_n in batches:
        sc = build_batched_cbf_scenario(b_n)
        with pg.thread_limits(1):
            st_1 = measure_callable(f"cbf_B{b_n}_1T",
                                    lambda s=sc: solve_batched_cbf_scenario(solver, s),
                                    repeats=repeats, checksum_fn=_bqp_chk)
        st_m = measure_callable(f"cbf_B{b_n}_{n_t}T",
                                lambda s=sc: solve_batched_cbf_scenario(solver, s),
                                repeats=repeats, checksum_fn=_bqp_chk)
        scaling = st_1.median_ms / st_m.median_ms
        records.append({
            "batch_size": b_n, "num_threads": n_t,
            "single_thread": stat_to_dict(st_1), "multi_thread": stat_to_dict(st_m),
            "scaling": scaling, "compile_count": st_m.value.compile_count,
        })
        total_chk += st_1.checksum + st_m.checksum
        print(f"  B={b_n:4d}: 1T={fmt_stat(st_1)} | {n_t}T={fmt_stat(st_m)} "
              f"scaling={scaling:4.2f}x cc={st_m.value.compile_count}")
    return records, total_chk


def bench_sqp_vs_alm_slsqp(repeats: int, quick: bool = False) -> tuple[dict[str, Any], float]:
    print("\n[5] native_fused SQP vs ALM(lbfgsb) vs SciPy SLSQP")
    sc = build_bspline_scenario(16 if quick else 32, num_cp=12)
    alm = make_bspline_alm_solver(sc, tol=1e-4)
    st_alm = measure_callable("bspline_alm", lambda: solve_bspline_scenario(alm, sc),
                              warmup=1, repeats=repeats, checksum_fn=_solver_chk)

    def obj(x: Any) -> Any:
        return (
            (x[0] - 2.0) ** 2 + (x[1] - 1.5) ** 2
            + 0.5 * (x[2] + 1.0) ** 2 + 0.25 * (x[3] - 0.5) ** 2
        )

    def eq_c(x: Any) -> Any:
        return np.stack([x[0] ** 2 + x[1] ** 2 - 1.0, x[2] - x[3] * x[0]])

    def in_c(x: Any) -> Any:
        return np.stack([x[0] + x[1] + x[2] - 1.2, -x[0] - 0.6])

    x0 = np.array([0.5, 0.5, 0.1, 0.2], dtype=np.float64)
    lb, ub = np.array([-2.0, -2.0, -1.5, -2.0]), np.array([2.0, 2.0, 2.0, 2.0])
    sqp_d = pg.SQP(obj, eq_fun=eq_c, ineq_fun=in_c, bounds=(lb, ub),
                   options=pg.SolverOptions(max_iter=80, tol=1e-7, gtol=1e-7, backend="llvm"))
    alm_d = pg.AugmentedLagrangian(
        obj, eq_fun=eq_c, ineq_fun=in_c, bounds=(lb, ub), inner_solver="lbfgsb",
        options=pg.SolverOptions(max_iter=40, tol=1e-6, gtol=1e-6, backend="llvm"),
    )
    st_sqp = measure_callable("dense_sqp", lambda: sqp_d.run(x0),
                              warmup=1, repeats=repeats, checksum_fn=_solver_chk)
    st_almd = measure_callable("dense_alm", lambda: alm_d.run(x0),
                               warmup=1, repeats=repeats, checksum_fn=_solver_chk)
    st_slsqp = measure_callable(
        "dense_slsqp",
        lambda: sp_opt.minimize(
            lambda z: float(obj(z)), x0, method="SLSQP", bounds=list(zip(lb, ub)),
            constraints=[{"type": "eq", "fun": eq_c}, {"type": "ineq", "fun": lambda z: -in_c(z)}],
            options={"ftol": 1e-10, "maxiter": 200},
        ),
        warmup=1, repeats=repeats,
        checksum_fn=lambda r: float(np.sum(np.abs(r.x)) + r.fun), iters_fn=lambda r: int(r.nit),
    )
    sh = sc.cp_init.shape
    b_args = (sc.span_base, sc.basis_weights, sc.obs_center, sc.obs_cos_sin,
              sc.obs_half, sc.start_pos, sc.goal_pos)
    st_bsl = measure_callable(
        "bspline_slsqp",
        lambda: sp_opt.minimize(
            lambda z: float(bspline_smooth_objective(
                z.reshape(sh), *b_args,
                smooth_weight=sc.smooth_weight, anchor_weight=sc.anchor_weight,
            )),
            sc.cp_init.ravel(), method="SLSQP",
            bounds=list(zip(sc.cp_lb.ravel(), sc.cp_ub.ravel())),
            constraints=[{"type": "ineq",
                          "fun": lambda z: -np.asarray(
                              bspline_clearance_ineq(z.reshape(sh), *b_args, clearance=sc.clearance)
                          )}],
            options={"ftol": 1e-8, "maxiter": 200},
        ),
        warmup=0, repeats=max(1, min(2, repeats)),
        checksum_fn=lambda r: float(np.sum(np.abs(r.x))), iters_fn=lambda r: int(r.nit),
    )
    print(f"  Dense NLP : SQP={fmt_stat(st_sqp)} mode={st_sqp.execution_mode} "
          f"ffi={st_sqp.ffi_calls} | ALM={fmt_stat(st_almd)} | SLSQP={fmt_stat(st_slsqp)} "
          f"sp={st_slsqp.median_ms / st_sqp.median_ms:5.2f}x")
    print(f"  B-Spline  : ALM={fmt_stat(st_alm)} mode={st_alm.execution_mode} | "
          f"SLSQP={fmt_stat(st_bsl)} sp={st_bsl.median_ms / st_alm.median_ms:5.2f}x")
    chk = st_sqp.checksum + st_almd.checksum + st_slsqp.checksum + st_alm.checksum + st_bsl.checksum
    return {
        "dense_sqp": stat_to_dict(st_sqp), "dense_alm": stat_to_dict(st_almd),
        "dense_slsqp": stat_to_dict(st_slsqp), "bspline_alm": stat_to_dict(st_alm),
        "bspline_slsqp": stat_to_dict(st_bsl),
    }, chk


def run_qp_suite(repeats: int = 5, quick: bool = False) -> tuple[dict[str, Any], float]:
    m_r, c1 = bench_matrix_qp(repeats, quick=quick)
    b_r, c2 = bench_parametric_bspline(repeats, quick=quick)
    c_r, c3 = bench_parametric_chain(repeats, quick=quick)
    f_r, c4 = bench_batched_cbf(repeats, quick=quick)
    s_r, c5 = bench_sqp_vs_alm_slsqp(repeats, quick=quick)
    return {
        "matrix_qp": m_r, "parametric_bspline": b_r, "parametric_chain": c_r,
        "batched_cbf": f_r, "sqp_vs_alm_slsqp": s_r,
    }, c1 + c2 + c3 + c4 + c5


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="pdgc QP/SQP benchmark suite")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json", dest="json_path", type=Path, default=None)
    args = parser.parse_args(argv)
    reps = 2 if args.quick else args.repeats
    env = collect_env_info()
    print(f"pdgc QP/SQP Benchmark | Python {env['python']} | threads={env['num_threads_default']}")
    data, total_chk = run_qp_suite(repeats=reps, quick=args.quick)
    print(f"\nAnti-DCE total checksum: {total_chk:.8f}")
    if args.json_path is not None:
        write_json_report(
            args.json_path,
            {"env": env, "repeats": reps, "quick": args.quick,
             "suites": data, "total_checksum": total_chk},
        )


__all__ = [
    "detect_optional_qp_solvers",
    "bench_matrix_qp",
    "bench_parametric_bspline",
    "bench_parametric_chain",
    "bench_batched_cbf",
    "bench_sqp_vs_alm_slsqp",
    "run_qp_suite",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
