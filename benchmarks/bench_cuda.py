from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pdgc as pg
from benchmarks._stats import (
    BenchStat,
    checksum_tree,
    collect_env_info,
    measure_callable,
    stat_to_dict,
    write_json_report,
)
from examples.batched_local_ik import (
    build_batched_ik_scenario,
    make_batched_bfgs_ik_solver,
    make_batched_newton_ik_solver,
)
from examples.qp_batched_filter import build_batched_cbf_scenario
from pdgc.compiler.runtime.cuda.driver import get_cuda_context
from pdgc.frontend.api import CompiledFunction
from pdgc.solvers.qp._cuda_qp_runner import _CUDAQPRegistry


def _parse_dtypes(raw: str) -> list[np.dtype]:
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("dtypes must be non-empty")
    dtypes: list[np.dtype] = []
    for name in names:
        dt = np.dtype(name)
        if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"Unsupported dtype: {name!r}")
        dtypes.append(dt)
    return dtypes


def _parse_batches(raw: str) -> list[int]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("batches must be non-empty")
    batches = [int(part) for part in parts]
    if any(b <= 0 for b in batches):
        raise ValueError(f"All batch sizes must be > 0, got {batches}")
    return batches


def _rk4_checksum(result: Any) -> float:
    return checksum_tree(pg.to_host(result))


def _solver_checksum(result: pg.SolverResult) -> float:
    return checksum_tree(result.params) + float(result.value)


def _bqp_checksum(result: pg.BatchedQPResult) -> float:
    x_h = np.asarray(pg.to_host(result.x), dtype=np.float64)
    return float(np.sum(np.abs(x_h)) + np.sum(np.abs(result.values)))


def _build_rk4_value_and_grad(dtype: np.dtype, backend: str) -> CompiledFunction:
    np_dt = dtype.type
    step_dt = np_dt(0.05)
    half = np_dt(0.5)
    two = np_dt(2.0)
    sixth = np_dt(1.0 / 6.0)
    traj_weight = np_dt(0.1)

    def unicycle_rhs(x: Any, u: Any) -> Any:
        return np.stack([x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), u[1], u[0]])

    def rollout_single(x0: Any, u_seq: Any) -> Any:
        def rk4_step(x: Any, u: Any) -> tuple[Any, Any]:
            k1 = unicycle_rhs(x, u)
            k2 = unicycle_rhs(x + half * step_dt * k1, u)
            k3 = unicycle_rhs(x + half * step_dt * k2, u)
            k4 = unicycle_rhs(x + step_dt * k3, u)
            x_next = x + (step_dt * sixth) * (k1 + two * k2 + two * k3 + k4)
            return x_next, x_next

        return pg.scan(rk4_step, x0, u_seq)

    def batched_loss(x0_b: Any, u_b: Any) -> Any:
        xf, traj = pg.vmap(rollout_single)(x0_b, u_b)
        return np.sum(xf * xf) + traj_weight * np.sum(traj * traj)

    return pg.value_and_grad(
        batched_loss,
        argnums=(0, 1),
        dynamic_axes={0: {0: "B"}, 1: {0: "B"}},
        backend=backend,
    )


def _make_rk4_inputs(batch: int, dtype: np.dtype, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + batch)
    horizon = 20
    x0 = rng.standard_normal((batch, 4)).astype(dtype)
    u = rng.standard_normal((batch, horizon, 2)).astype(dtype)
    return x0, u


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "      -"
    return f"{value:7.3f}"


def _fmt_ratio(base_ms: float, ref_ms: float | None) -> str:
    if ref_ms is None or ref_ms <= 0.0:
        return "     -"
    return f"{base_ms / ref_ms:5.2f}x"


def _stat_record(stat: BenchStat, batch: int) -> dict[str, Any]:
    rec = stat_to_dict(stat)
    rec["throughput_per_s"] = (batch / (stat.median_ms / 1000.0)) if stat.median_ms > 0.0 else 0.0
    return rec


def _print_header(title: str, show_resident: bool) -> None:
    print(f"\n[{title}]")
    res_col = " CUDA_res(ms)" if show_resident else ""
    print(
        f"  {'dtype':7s} {'B':>6s} {'cmp(ms)':>8s} {'cc':>2s} "
        f"{'CPU1T(ms)':>9s} {'CPU8T(ms)':>9s} {'CUDA_h2d':>9s}{res_col} "
        f"{'vs1T':>7s} {'vs8T':>7s} {'qps/s':>11s} {'ok':>6s}"
    )


def _bench_rk4_dtype(
    dtype: np.dtype, batches: list[int], repeats: int
) -> tuple[list[dict[str, Any]], float, float]:
    ctx = get_cuda_context(0)
    b_compile = min(batches)
    x0_c, u_c = _make_rk4_inputs(b_compile, dtype)
    vg_cpu = _build_rk4_value_and_grad(dtype, "llvm")
    vg_gpu = _build_rk4_value_and_grad(dtype, "cuda")

    t0 = time.perf_counter()
    vg_cpu.compile(x0_c, u_c)
    cpu_compile_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    vg_gpu.compile(x0_c, u_c)
    gpu_compile_ms = (time.perf_counter() - t0) * 1000.0

    x0_p, u_p = _make_rk4_inputs(256, dtype)
    val_c, (gx_c, gu_c) = vg_cpu(x0_p, u_p)
    val_g, (gx_g, gu_g) = vg_gpu(x0_p, u_p)
    parity_max_diff = max(
        float(np.max(np.abs(np.asarray(val_g, dtype=np.float64) - np.asarray(val_c, np.float64)))),
        float(np.max(np.abs(np.asarray(gx_g, dtype=np.float64) - np.asarray(gx_c, np.float64)))),
        float(np.max(np.abs(np.asarray(gu_g, dtype=np.float64) - np.asarray(gu_c, np.float64)))),
    )

    records: list[dict[str, Any]] = []
    total_chk = 0.0
    for batch in batches:
        x0, u = _make_rk4_inputs(batch, dtype)
        x0_d, u_d = pg.to_device((x0, u))

        with pg.thread_limits(1):
            st_1t = measure_callable(
                f"rk4_{dtype.name}_B{batch}_cpu1t",
                lambda a=x0, b=u: vg_cpu(a, b),
                repeats=repeats,
                cold_compile_ms=cpu_compile_ms,
                compile_count=vg_cpu.compile_count,
                checksum_fn=_rk4_checksum,
            )
        with pg.thread_limits(8):
            st_8t = measure_callable(
                f"rk4_{dtype.name}_B{batch}_cpu8t",
                lambda a=x0, b=u: vg_cpu(a, b),
                repeats=repeats,
                cold_compile_ms=cpu_compile_ms,
                compile_count=vg_cpu.compile_count,
                checksum_fn=_rk4_checksum,
            )
        st_h2d = measure_callable(
            f"rk4_{dtype.name}_B{batch}_cuda_h2d",
            lambda a=x0, b=u: vg_gpu(a, b),
            repeats=repeats,
            cold_compile_ms=gpu_compile_ms,
            compile_count=vg_gpu.compile_count,
            checksum_fn=_rk4_checksum,
        )

        def _run_resident(a: Any = x0_d, b: Any = u_d) -> Any:
            out = vg_gpu(a, b)
            ctx.synchronize()
            return out

        st_res = measure_callable(
            f"rk4_{dtype.name}_B{batch}_cuda_res",
            _run_resident,
            repeats=repeats,
            cold_compile_ms=gpu_compile_ms,
            compile_count=vg_gpu.compile_count,
            checksum_fn=_rk4_checksum,
        )
        assert vg_cpu.compile_count == 1
        assert vg_gpu.compile_count == 1

        total_chk += st_1t.checksum + st_8t.checksum + st_h2d.checksum + st_res.checksum
        rec_res = _stat_record(st_res, batch)
        speed_1t = st_1t.median_ms / st_res.median_ms
        speed_8t = st_8t.median_ms / st_res.median_ms
        print(
            f"  {dtype.name:7s} {batch:6d} {gpu_compile_ms:8.2f} {vg_gpu.compile_count:2d} "
            f"{_fmt_ms(st_1t.median_ms):>9s} {_fmt_ms(st_8t.median_ms):>9s} "
            f"{_fmt_ms(st_h2d.median_ms):>9s} {_fmt_ms(st_res.median_ms):>12s} "
            f"{_fmt_ratio(st_1t.median_ms, st_res.median_ms):>7s} "
            f"{_fmt_ratio(st_8t.median_ms, st_res.median_ms):>7s} "
            f"{rec_res['throughput_per_s']:11.0f} {'100%':>6s}"
        )
        records.append({
            "workload": "rk4",
            "dtype": dtype.name,
            "batch_size": batch,
            "compile_ms": gpu_compile_ms,
            "cpu_compile_ms": cpu_compile_ms,
            "compile_count": vg_gpu.compile_count,
            "parity_max_diff_b256": parity_max_diff,
            "cpu_1t": _stat_record(st_1t, batch),
            "cpu_8t": _stat_record(st_8t, batch),
            "cuda_h2d": _stat_record(st_h2d, batch),
            "cuda_resident": rec_res,
            "speedup_vs_1t_h2d": st_1t.median_ms / st_h2d.median_ms,
            "speedup_vs_8t_h2d": st_8t.median_ms / st_h2d.median_ms,
            "speedup_vs_1t": speed_1t,
            "speedup_vs_8t": speed_8t,
            "converged": True,
        })
    print(f"    parity B=256 ({dtype.name}): max_abs_diff={parity_max_diff:.3e}")
    return records, parity_max_diff, total_chk


def _bench_ik_dtype(
    workload: str,
    maker: Callable[..., pg.BatchedNewton | pg.BatchedBFGS],
    dtype: np.dtype,
    batches: list[int],
    repeats: int,
) -> tuple[list[dict[str, Any]], float, float]:
    tol = 1e-4 if dtype == np.dtype(np.float32) else 1e-6
    cpu_solver = maker(tol=tol, backend="llvm")
    gpu_solver = maker(tol=tol, backend="cuda")

    b_compile = min(batches)
    sc_c = build_batched_ik_scenario(b_compile)
    q0_c = sc_c.q_init.astype(dtype)
    tp_c = sc_c.target_pose.astype(dtype)
    qn_c = sc_c.q_nom.astype(dtype)
    ll_c = sc_c.link_lengths.astype(dtype)

    t0 = time.perf_counter()
    cpu_solver.compile(q0_c, tp_c, qn_c, ll_c)
    cpu_compile_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    gpu_solver.compile(q0_c, tp_c, qn_c, ll_c)
    gpu_compile_ms = (time.perf_counter() - t0) * 1000.0

    sc_p = build_batched_ik_scenario(256)
    res_pc = cpu_solver.run(
        sc_p.q_init.astype(dtype), sc_p.target_pose.astype(dtype),
        sc_p.q_nom.astype(dtype), sc_p.link_lengths.astype(dtype),
    )
    res_pg = gpu_solver.run(
        sc_p.q_init.astype(dtype), sc_p.target_pose.astype(dtype),
        sc_p.q_nom.astype(dtype), sc_p.link_lengths.astype(dtype),
    )
    diff = np.asarray(res_pg.params, dtype=np.float64) - np.asarray(res_pc.params, dtype=np.float64)
    parity_max_diff = float(np.max(np.abs(diff)))

    records: list[dict[str, Any]] = []
    total_chk = 0.0
    for batch in batches:
        sc = build_batched_ik_scenario(batch)
        q0 = sc.q_init.astype(dtype)
        tp = sc.target_pose.astype(dtype)
        qn = sc.q_nom.astype(dtype)
        ll = sc.link_lengths.astype(dtype)

        with pg.thread_limits(1):
            st_1t = measure_callable(
                f"{workload}_{dtype.name}_B{batch}_cpu1t",
                lambda s=cpu_solver, a=q0, b=tp, c=qn, d=ll: s.run(a, b, c, d),
                repeats=repeats,
                cold_compile_ms=cpu_compile_ms,
                checksum_fn=_solver_checksum,
            )
        with pg.thread_limits(8):
            st_8t = measure_callable(
                f"{workload}_{dtype.name}_B{batch}_cpu8t",
                lambda s=cpu_solver, a=q0, b=tp, c=qn, d=ll: s.run(a, b, c, d),
                repeats=repeats,
                cold_compile_ms=cpu_compile_ms,
                checksum_fn=_solver_checksum,
            )
        st_h2d = measure_callable(
            f"{workload}_{dtype.name}_B{batch}_cuda_h2d",
            lambda s=gpu_solver, a=q0, b=tp, c=qn, d=ll: s.run(a, b, c, d),
            repeats=repeats,
            cold_compile_ms=gpu_compile_ms,
            checksum_fn=_solver_checksum,
        )

        cpu_cc = cpu_solver.cache.stats.compiles
        gpu_cc = gpu_solver.cache.stats.compiles
        assert cpu_cc == 1
        assert gpu_cc == 1
        assert st_h2d.value.compile_count == 1

        total_chk += st_1t.checksum + st_8t.checksum + st_h2d.checksum
        rec_h2d = _stat_record(st_h2d, batch)
        conv = bool(st_h2d.value.converged)
        print(
            f"  {dtype.name:7s} {batch:6d} {gpu_compile_ms:8.2f} {gpu_cc:2d} "
            f"{_fmt_ms(st_1t.median_ms):>9s} {_fmt_ms(st_8t.median_ms):>9s} "
            f"{_fmt_ms(st_h2d.median_ms):>9s} "
            f"{_fmt_ratio(st_1t.median_ms, st_h2d.median_ms):>7s} "
            f"{_fmt_ratio(st_8t.median_ms, st_h2d.median_ms):>7s} "
            f"{rec_h2d['throughput_per_s']:11.0f} {'ok' if conv else 'FAIL':>6s}"
        )
        records.append({
            "workload": workload,
            "dtype": dtype.name,
            "batch_size": batch,
            "tol": tol,
            "compile_ms": gpu_compile_ms,
            "cpu_compile_ms": cpu_compile_ms,
            "compile_count": gpu_cc,
            "parity_max_diff_b256": parity_max_diff,
            "cpu_1t": _stat_record(st_1t, batch),
            "cpu_8t": _stat_record(st_8t, batch),
            "cuda_h2d": rec_h2d,
            "speedup_vs_1t": st_1t.median_ms / st_h2d.median_ms,
            "speedup_vs_8t": st_8t.median_ms / st_h2d.median_ms,
            "converged": conv,
            "cpu_converged": bool(st_1t.value.converged),
            "status": st_h2d.value.status.name,
            "iters": int(st_h2d.value.num_iters),
        })
    print(f"    parity B=256 ({dtype.name}): max_abs_diff={parity_max_diff:.3e}")
    return records, parity_max_diff, total_chk


def _bench_cbf_qp_dtype(
    dtype: np.dtype, batches: list[int], repeats: int
) -> tuple[list[dict[str, Any]], float, float]:
    ctx = get_cuda_context(0)
    tol = 1e-4 if dtype == np.dtype(np.float32) else 1e-8
    cpu_solver = pg.BatchedQP(
        4, 6, dtype=dtype, eps_abs=tol, eps_rel=tol, max_outer=60, max_inner=40, backend="llvm"
    )
    gpu_solver = pg.BatchedQP(
        4, 6, dtype=dtype, eps_abs=tol, eps_rel=tol, max_outer=60, max_inner=40, backend="cuda"
    )

    _CUDAQPRegistry._batched_cache.clear()
    base_compiles = _CUDAQPRegistry._batched_cache.stats.compiles
    b_compile = min(batches)
    sc_c = build_batched_cbf_scenario(b_compile)
    args_c = (
        sc_c.P.astype(dtype), sc_c.q.astype(dtype), sc_c.A.astype(dtype),
        sc_c.l.astype(dtype), sc_c.u.astype(dtype),
        sc_c.lx.astype(dtype), sc_c.ux.astype(dtype),
    )
    t0 = time.perf_counter()
    cpu_solver.solve(*args_c)
    cpu_compile_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    gpu_solver.solve(*args_c)
    gpu_compile_ms = (time.perf_counter() - t0) * 1000.0
    gpu_cc = _CUDAQPRegistry._batched_cache.stats.compiles - base_compiles
    assert gpu_cc == 1

    sc_p = build_batched_cbf_scenario(256)
    args_p = (
        sc_p.P.astype(dtype), sc_p.q.astype(dtype), sc_p.A.astype(dtype),
        sc_p.l.astype(dtype), sc_p.u.astype(dtype),
        sc_p.lx.astype(dtype), sc_p.ux.astype(dtype),
    )
    res_pc = cpu_solver.solve(*args_p)
    res_pg = gpu_solver.solve(*args_p)
    parity_max_diff = float(
        np.max(np.abs(np.asarray(res_pg.x, np.float64) - np.asarray(res_pc.x, np.float64)))
    )

    records: list[dict[str, Any]] = []
    total_chk = 0.0
    for batch in batches:
        sc = build_batched_cbf_scenario(batch)
        p_h = sc.P.astype(dtype)
        q_h = sc.q.astype(dtype)
        a_h = sc.A.astype(dtype)
        l_h = sc.l.astype(dtype)
        u_h = sc.u.astype(dtype)
        lx_h = sc.lx.astype(dtype)
        ux_h = sc.ux.astype(dtype)
        p_d, q_d, a_d, l_d, u_d, lx_d, ux_d = pg.to_device((p_h, q_h, a_h, l_h, u_h, lx_h, ux_h))

        with pg.thread_limits(1):
            st_1t = measure_callable(
                f"cbf_qp_{dtype.name}_B{batch}_cpu1t",
                lambda: cpu_solver.solve(p_h, q_h, a_h, l_h, u_h, lx_h, ux_h),
                repeats=repeats,
                cold_compile_ms=cpu_compile_ms,
                compile_count=1,
                checksum_fn=_bqp_checksum,
            )
        with pg.thread_limits(8):
            st_8t = measure_callable(
                f"cbf_qp_{dtype.name}_B{batch}_cpu8t",
                lambda: cpu_solver.solve(p_h, q_h, a_h, l_h, u_h, lx_h, ux_h),
                repeats=repeats,
                cold_compile_ms=cpu_compile_ms,
                compile_count=1,
                checksum_fn=_bqp_checksum,
            )
        st_h2d = measure_callable(
            f"cbf_qp_{dtype.name}_B{batch}_cuda_h2d",
            lambda: gpu_solver.solve(p_h, q_h, a_h, l_h, u_h, lx_h, ux_h),
            repeats=repeats,
            cold_compile_ms=gpu_compile_ms,
            compile_count=gpu_cc,
            checksum_fn=_bqp_checksum,
        )

        def _run_resident() -> pg.BatchedQPResult:
            out = gpu_solver.solve(p_d, q_d, a_d, l_d, u_d, lx_d, ux_d)
            ctx.synchronize()
            return out

        st_res = measure_callable(
            f"cbf_qp_{dtype.name}_B{batch}_cuda_res",
            _run_resident,
            repeats=repeats,
            cold_compile_ms=gpu_compile_ms,
            compile_count=gpu_cc,
            checksum_fn=_bqp_checksum,
        )

        gpu_cc = _CUDAQPRegistry._batched_cache.stats.compiles - base_compiles
        assert gpu_cc == 1
        assert st_h2d.value.compile_count == 1
        assert st_res.value.compile_count == 1

        total_chk += st_1t.checksum + st_8t.checksum + st_h2d.checksum + st_res.checksum
        rec_res = _stat_record(st_res, batch)
        conv_rate = float(np.mean(st_res.value.converged))
        cpu_conv_rate = float(np.mean(st_1t.value.converged))
        print(
            f"  {dtype.name:7s} {batch:6d} {gpu_compile_ms:8.2f} {gpu_cc:2d} "
            f"{_fmt_ms(st_1t.median_ms):>9s} {_fmt_ms(st_8t.median_ms):>9s} "
            f"{_fmt_ms(st_h2d.median_ms):>9s} {_fmt_ms(st_res.median_ms):>12s} "
            f"{_fmt_ratio(st_1t.median_ms, st_res.median_ms):>7s} "
            f"{_fmt_ratio(st_8t.median_ms, st_res.median_ms):>7s} "
            f"{rec_res['throughput_per_s']:11.0f} {conv_rate * 100.0:5.1f}%"
        )
        records.append({
            "workload": "cbf_qp",
            "dtype": dtype.name,
            "batch_size": batch,
            "eps": tol,
            "compile_ms": gpu_compile_ms,
            "cpu_compile_ms": cpu_compile_ms,
            "compile_count": gpu_cc,
            "parity_max_diff_b256": parity_max_diff,
            "cpu_1t": _stat_record(st_1t, batch),
            "cpu_8t": _stat_record(st_8t, batch),
            "cuda_h2d": _stat_record(st_h2d, batch),
            "cuda_resident": rec_res,
            "speedup_vs_1t_h2d": st_1t.median_ms / st_h2d.median_ms,
            "speedup_vs_8t_h2d": st_8t.median_ms / st_h2d.median_ms,
            "speedup_vs_1t": st_1t.median_ms / st_res.median_ms,
            "speedup_vs_8t": st_8t.median_ms / st_res.median_ms,
            "convergence_rate": conv_rate,
            "cpu_convergence_rate": cpu_conv_rate,
        })
    print(f"    parity B=256 ({dtype.name}): max_abs_diff={parity_max_diff:.3e}")
    return records, parity_max_diff, total_chk


def run_cuda_suite(
    case: str, dtypes: list[np.dtype], batches: list[int], repeats: int
) -> tuple[dict[str, Any], float]:
    suites: dict[str, Any] = {}
    total_chk = 0.0
    if case in ("all", "rk4"):
        _print_header("RK4 Unicycle Rollout + value_and_grad (T=20)", show_resident=True)
        rows: list[dict[str, Any]] = []
        parities: dict[str, float] = {}
        for dt in dtypes:
            dt_rows, diff, chk = _bench_rk4_dtype(dt, batches, repeats)
            rows.extend(dt_rows)
            parities[dt.name] = diff
            total_chk += chk
        suites["rk4"] = {"records": rows, "parity_b256": parities}
    if case in ("all", "ik_newton"):
        _print_header("Batched 4-DOF IK — BatchedNewton (H2D+D2H)", show_resident=False)
        rows = []
        parities = {}
        for dt in dtypes:
            dt_rows, diff, chk = _bench_ik_dtype(
                "ik_newton", make_batched_newton_ik_solver, dt, batches, repeats
            )
            rows.extend(dt_rows)
            parities[dt.name] = diff
            total_chk += chk
        suites["ik_newton"] = {"records": rows, "parity_b256": parities}
    if case in ("all", "ik_bfgs"):
        _print_header("Batched 4-DOF IK — BatchedBFGS (H2D+D2H)", show_resident=False)
        rows = []
        parities = {}
        for dt in dtypes:
            dt_rows, diff, chk = _bench_ik_dtype(
                "ik_bfgs", make_batched_bfgs_ik_solver, dt, batches, repeats
            )
            rows.extend(dt_rows)
            parities[dt.name] = diff
            total_chk += chk
        suites["ik_bfgs"] = {"records": rows, "parity_b256": parities}
    if case in ("all", "cbf_qp"):
        _print_header("Batched CBF-QP Safety Filter (n=4, m=6)", show_resident=True)
        rows = []
        parities = {}
        for dt in dtypes:
            dt_rows, diff, chk = _bench_cbf_qp_dtype(dt, batches, repeats)
            rows.extend(dt_rows)
            parities[dt.name] = diff
            total_chk += chk
        suites["cbf_qp"] = {"records": rows, "parity_b256": parities}
    return suites, total_chk


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="pdgc CPU vs CUDA scaling benchmark suite")
    parser.add_argument(
        "--case",
        choices=("all", "rk4", "ik_newton", "ik_bfgs", "cbf_qp"),
        default="all",
    )
    parser.add_argument("--dtypes", type=str, default="float32,float64")
    parser.add_argument("--batches", type=str, default="16,64,256,1024,4096,16384,65536")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--json", dest="json_path", type=Path, default=None)
    args = parser.parse_args(argv)

    if not pg.cuda_available():
        raise RuntimeError("CUDA GPU unavailable")
    dtypes = _parse_dtypes(args.dtypes)
    batches = _parse_batches(args.batches)
    env = collect_env_info()
    gpu = pg.cuda_device_info()
    print(
        f"pdgc CUDA Benchmark | {gpu['name']} sm_{gpu['compute_cap'][0]}{gpu['compute_cap'][1]} "
        f"({gpu['multiprocessor_count']} SMs, {gpu['total_mem_bytes'] / (1024 ** 3):.1f} GiB, "
        f"driver {gpu['driver_version']})"
    )
    print(
        f"CPU: {env['cpu_model']} ({env['cpu_count']} cores) | "
        f"Python {env['python']} | NumPy {env['numpy']} | llvmlite {env['llvmlite']} | "
        f"pdgc {env['pdgc']}"
    )
    suites, total_chk = run_cuda_suite(args.case, dtypes, batches, args.repeats)
    print(f"\nAnti-DCE total checksum: {total_chk:.8f}")
    if args.json_path is not None:
        write_json_report(
            args.json_path,
            {
                "env": env,
                "gpu": gpu,
                "case": args.case,
                "dtypes": [dt.name for dt in dtypes],
                "batches": batches,
                "repeats": args.repeats,
                "suites": suites,
                "total_checksum": total_chk,
            },
        )


__all__ = ["run_cuda_suite", "main"]

if __name__ == "__main__":
    sys.exit(main())
