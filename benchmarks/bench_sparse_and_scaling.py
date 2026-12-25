from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import pdgc as pg
from examples.batched_local_ik import (
    build_batched_ik_scenario,
    make_batched_bfgs_ik_solver,
    make_batched_newton_ik_solver,
    solve_batched_ik_scenario,
)
from examples.large_scale_se2_slam import (
    build_large_se2_pose_graph,
    make_large_se2_solver,
    solve_large_se2_scenario,
    solve_large_se2_scipy_gn,
    solve_large_se2_scipy_trf,
)
from pdgc.compiler.runtime.llvm.engine import LLVMJITEngine

from ._stats import checksum_tree, fmt_stat, fmt_time, measure_callable, stat_to_dict


def _solver_chk(res: pg.SolverResult) -> float:
    return checksum_tree(res.params) + float(res.value)


def _simd_heavy_kernel(x: Any, y: Any, z: Any) -> Any:
    a = x * y + z
    b = np.sqrt(a * a + 1.0)
    c = b * x + y
    d = np.sqrt(c * c + 0.5)
    return d + a * 0.25 - np.abs(b - c)


def _batched_matmul_kernel(a: Any, b: Any) -> Any:
    return a @ b


def _bench_sparse_scaling(repeats: int) -> tuple[list[dict[str, Any]], float]:
    print("\n[5] Large-Scale Sparse SE(2) Scalability (V = 25, 200, 500, 1000)")
    sizes = (25, 200, 500, 1000)
    graphs = {v: build_large_se2_pose_graph(v, loop_stride=25, seed=2026) for v in sizes}
    records: list[dict[str, Any]] = []
    total_chk = 0.0

    for kind in ("lm_sparse", "gn_sparse", "lm_cg"):
        solver = make_large_se2_solver(
            kind,
            max_iter=80,
            tol=1e-9,
            cg_tol=1e-6,
            cg_max_iter=800 if kind == "lm_cg" else None,
        )
        g_init = graphs[25]
        t0 = time.perf_counter()
        solver.compile(
            g_init.init_poses,
            g_init.edge_i,
            g_init.edge_j,
            g_init.meas,
            g_init.edge_weight,
            g_init.anchor_pose,
            g_init.anchor_weight,
        )
        compile_ms = (time.perf_counter() - t0) * 1000.0
        base_compiles = solver.cache.stats.compiles
        print(f"  {kind:10s} cold compile: {compile_ms:7.2f} ms (compiles={base_compiles})")

        for v in sizes:
            g = graphs[v]
            st = measure_callable(
                f"large_se2_{kind}_V{v}",
                lambda s=solver, sc=g: solve_large_se2_scenario(s, sc),
                warmup=1 if v >= 500 else 2,
                repeats=repeats,
                cold_compile_ms=compile_ms,
                checksum_fn=_solver_chk,
                extra={
                    "num_poses": v,
                    "num_vars": 3 * v,
                    "num_edges": int(g.edge_i.size),
                },
            )
            recomp = solver.cache.stats.compiles - base_compiles
            total_chk += st.checksum
            rec = stat_to_dict(st)
            rec["recompiles"] = recomp
            rec["converged"] = bool(st.value.converged)
            rec["value"] = float(st.value.value)
            records.append(rec)
            print(
                f"    V={v:4d} (N={3 * v:4d}, E={g.edge_i.size:4d}): {fmt_stat(st)} "
                f"it={st.iters:2d} mode={st.execution_mode} ffi={st.ffi_calls} "
                f"cb={st.python_callbacks} compiles={st.compile_count} re={recomp} "
                f"val={st.value.value:.2e}"
            )

    print("  SciPy sparse spsolve GN reference:")
    for v in sizes:
        g = graphs[v]
        sp_gn = measure_callable(
            f"large_se2_scipy_spsolve_gn_V{v}",
            lambda sc=g: solve_large_se2_scipy_gn(sc, max_iter=50, tol=1e-8),
            warmup=1,
            repeats=max(3, min(repeats, 5)),
            checksum_fn=lambda tup: float(np.sum(np.abs(tup[0])) + tup[1]),
            iters_fn=lambda tup: int(tup[2]),
            extra={"num_poses": v, "num_vars": 3 * v, "num_edges": int(g.edge_i.size)},
        )
        total_chk += sp_gn.checksum
        rec = stat_to_dict(sp_gn)
        rec["converged"] = bool(sp_gn.value[3])
        rec["value"] = float(sp_gn.value[1])
        trf_note = ""
        if v <= 200:
            t0 = time.perf_counter()
            trf = solve_large_se2_scipy_trf(g)
            trf_ms = (time.perf_counter() - t0) * 1000.0
            trf_chk = float(np.sum(np.abs(trf.x)) + trf.cost)
            total_chk += trf_chk
            rec["scipy_trf_ms"] = trf_ms
            trf_note = f" | trf={fmt_time(trf_ms)} nfev={trf.nfev}"
        records.append(rec)
        print(
            f"    V={v:4d} (N={3 * v:4d}, E={g.edge_i.size:4d}): {fmt_stat(sp_gn)} "
            f"it={sp_gn.iters:2d} val={sp_gn.value[1]:.2e}{trf_note}"
        )
    return records, total_chk


def _bench_simd_ablation(repeats: int) -> tuple[list[dict[str, Any]], float]:
    print("\n[6] Explicit SIMD Ablation (enable_simd=True vs False)")
    rng = np.random.default_rng(77)
    n_elem = 262144
    x = rng.uniform(0.5, 2.0, size=(n_elem,)).astype(np.float64)
    y = rng.uniform(0.5, 2.0, size=(n_elem,)).astype(np.float64)
    z = rng.uniform(0.1, 1.0, size=(n_elem,)).astype(np.float64)

    b_mm = 16384
    a_mm = rng.normal(size=(b_mm, 4, 4)).astype(np.float64)
    b_m = rng.normal(size=(b_mm, 4, 4)).astype(np.float64)

    records: list[dict[str, Any]] = []
    total_chk = 0.0

    for label, fn, inputs in (
        (f"elem_fma_sqrt_N{n_elem}", _simd_heavy_kernel, (x, y, z)),
        (f"batched_matmul_4x4_B{b_mm}", _batched_matmul_kernel, (a_mm, b_m)),
    ):
        stats_by_flag: dict[bool, Any] = {}
        outputs_by_flag: dict[bool, np.ndarray] = {}
        for enabled in (False, True):
            try:
                pg.reset_config()
                pg.update_config("enable_simd", enabled)
                pg.update_config("num_threads", 1)
                jit_fn = pg.jit(fn, dynamic_axes={0: {0: "B"}}, backend="llvm")
                t0 = time.perf_counter()
                out0 = np.asarray(jit_fn(*inputs))
                c_ms = (time.perf_counter() - t0) * 1000.0
                st = measure_callable(
                    f"simd_{label}_{enabled}",
                    lambda f=jit_fn, args=inputs: f(*args),
                    warmup=3,
                    repeats=max(repeats, 9),
                    cold_compile_ms=c_ms,
                    execution_mode="llvm_kernel",
                    ffi_calls=1,
                    checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                    extra={"enable_simd": enabled},
                )
                stats_by_flag[enabled] = st
                outputs_by_flag[enabled] = out0
                total_chk += st.checksum
            finally:
                pg.reset_config()
        diff = float(np.max(np.abs(outputs_by_flag[True] - outputs_by_flag[False])))
        s_off = stats_by_flag[False]
        s_on = stats_by_flag[True]
        ratio = s_off.median_ms / s_on.median_ms
        rec = {
            "workload": label,
            "simd_off": stat_to_dict(s_off),
            "simd_on": stat_to_dict(s_on),
            "speedup": ratio,
            "max_abs_diff": diff,
        }
        records.append(rec)
        print(
            f"  {label:24s}: off={fmt_stat(s_off)} | on={fmt_stat(s_on)} "
            f"speedup={ratio:5.2f}x max_diff={diff:.2e}"
        )
    return records, total_chk


def _bench_thread_scaling(repeats: int) -> tuple[list[dict[str, Any]], float]:
    print("\n[7] Cross-Platform GIL-Free Multithreading Scaling (1, 2, 4, 8 threads)")
    threads = (1, 2, 4, 8)
    records: list[dict[str, Any]] = []
    total_chk = 0.0

    for batch in (512, 2048):
        sc = build_batched_ik_scenario(batch, seed=123)
        for name, maker in (
            ("BatchedNewton", make_batched_newton_ik_solver),
            ("BatchedBFGS", make_batched_bfgs_ik_solver),
        ):
            solver = maker()
            solver.compile(sc.q_init, sc.target_pose, sc.q_nom, sc.link_lengths)
            base_ms = 0.0
            base_params: np.ndarray | None = None
            row_stats: dict[str, Any] = {}
            parts: list[str] = []
            max_diff = 0.0
            for t in threads:
                with pg.thread_limits(t):
                    st = measure_callable(
                        f"mt_{name}_B{batch}_T{t}",
                        lambda s=solver, sc_=sc: solve_batched_ik_scenario(s, sc_),
                        warmup=2,
                        repeats=repeats,
                        checksum_fn=_solver_chk,
                        extra={"threads": t, "batch": batch},
                    )
                total_chk += st.checksum
                if t == 1:
                    base_ms = st.median_ms
                    base_params = np.asarray(st.value.params, dtype=np.float64)
                else:
                    assert base_params is not None
                    diff = float(
                        np.max(np.abs(np.asarray(st.value.params) - base_params))
                    )
                    max_diff = max(max_diff, diff)
                ratio = base_ms / st.median_ms
                row_stats[str(t)] = {**stat_to_dict(st), "scaling_vs_1t": ratio}
                parts.append(f"{t}T={fmt_time(st.median_ms)} ({ratio:.2f}x)")
            records.append(
                {
                    "workload": f"{name}_B{batch}",
                    "max_abs_diff": max_diff,
                    "threads": row_stats,
                }
            )
            print(f"  {name:14s} B={batch:4d}: " + " | ".join(parts) + f" | diff={max_diff:.1e}")

    rng = np.random.default_rng(91)
    jit_fn = pg.jit(_simd_heavy_kernel, dynamic_axes={0: {0: "B"}}, backend="llvm")
    for b_jit in (16384, 524288):
        x = rng.uniform(0.5, 2.0, size=(b_jit,)).astype(np.float64)
        y = rng.uniform(0.5, 2.0, size=(b_jit,)).astype(np.float64)
        z = rng.uniform(0.1, 1.0, size=(b_jit,)).astype(np.float64)
        jit_fn(x, y, z)
        base_ms = 0.0
        base_out: np.ndarray | None = None
        row_stats = {}
        parts = []
        max_diff = 0.0
        for t in threads:
            with pg.thread_limits(t):
                st = measure_callable(
                    f"mt_jit_elem_B{b_jit}_T{t}",
                    lambda xx=x, yy=y, zz=z: jit_fn(xx, yy, zz),
                    warmup=2,
                    repeats=max(repeats, 9),
                    execution_mode="llvm_kernel",
                    checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                    extra={"threads": t, "batch": b_jit},
                )
            total_chk += st.checksum
            if t == 1:
                base_ms = st.median_ms
                base_out = np.asarray(st.value, dtype=np.float64)
            else:
                assert base_out is not None
                max_diff = max(max_diff, float(np.max(np.abs(np.asarray(st.value) - base_out))))
            ratio = base_ms / st.median_ms
            row_stats[str(t)] = {**stat_to_dict(st), "scaling_vs_1t": ratio}
            parts.append(f"{t}T={fmt_time(st.median_ms)} ({ratio:.2f}x)")
        records.append(
            {"workload": f"jit_elem_B{b_jit}", "max_abs_diff": max_diff, "threads": row_stats}
        )
        print(f"  {'jit_elem':14s} B={b_jit:6d}: " + " | ".join(parts) + f" | diff={max_diff:.1e}")
    return records, total_chk


def _bench_disk_cache() -> tuple[dict[str, Any], float]:
    print("\n[8] Persistent Disk .o Cache (Cold Compile vs Fresh-Engine Warm Load)")
    g = build_large_se2_pose_graph(25, loop_stride=25, seed=2026)
    engine = LLVMJITEngine.default()
    with tempfile.TemporaryDirectory(prefix="pdgc_disk_cache_bench_") as tmp_dir:
        try:
            pg.reset_config()
            pg.update_config("compilation_cache_dir", tmp_dir)
            pg.update_config("persistent_cache_min_compile_time_secs", 0.0)
            engine.disk_cache.reset_stats()

            solver_cold = make_large_se2_solver("lm_sparse")
            t0 = time.perf_counter()
            solver_cold.compile(
                g.init_poses,
                g.edge_i,
                g.edge_j,
                g.meas,
                g.edge_weight,
                g.anchor_pose,
                g.anchor_weight,
            )
            cold_ms = (time.perf_counter() - t0) * 1000.0
            cold_stats = engine.disk_cache.stats
            obj_files = list(Path(tmp_dir).glob("*.o"))
            total_bytes = sum(p.stat().st_size for p in obj_files)

            solver_warm = make_large_se2_solver("lm_sparse")
            t0 = time.perf_counter()
            solver_warm.compile(
                g.init_poses,
                g.edge_i,
                g.edge_j,
                g.meas,
                g.edge_weight,
                g.anchor_pose,
                g.anchor_weight,
            )
            warm_ms = (time.perf_counter() - t0) * 1000.0
            warm_stats = engine.disk_cache.stats
            res_warm = solve_large_se2_scenario(solver_warm, g)
            chk = _solver_chk(res_warm)
        finally:
            pg.reset_config()

    speedup = cold_ms / max(warm_ms, 1e-6)
    print(
        f"  SE(2) LM(sparse): cold={cold_ms:7.2f} ms (writes={cold_stats.writes}, "
        f"objs={len(obj_files)}, bytes={total_bytes}) | disk_load={warm_ms:7.2f} ms "
        f"(hits={warm_stats.hits - cold_stats.hits}) | speedup={speedup:5.2f}x"
    )
    return {
        "workload": "se2_lm_sparse",
        "cold_compile_ms": cold_ms,
        "disk_load_ms": warm_ms,
        "speedup": speedup,
        "object_files": len(obj_files),
        "object_bytes": total_bytes,
        "disk_writes": cold_stats.writes,
        "disk_hits": warm_stats.hits - cold_stats.hits,
    }, chk


def _bench_adaptive_linalg(repeats: int) -> tuple[dict[str, Any], float]:
    print("\n[9] Adaptive Linear Algebra & Large Static Axis Scaling")
    rng = np.random.default_rng(2027)
    total_chk = 0.0
    square_mm: list[dict[str, Any]] = []
    skinny_mm: list[dict[str, Any]] = []
    factor_ops: list[dict[str, Any]] = []
    static_axis: list[dict[str, Any]] = []

    print("  Square MATMUL (pdgc default vs forced pure LLVM vs NumPy):")
    for n in (4, 16, 32, 64, 128, 256):
        a = np.ascontiguousarray(rng.standard_normal((n, n)))
        b = np.ascontiguousarray(rng.standard_normal((n, n)))
        reps = max(3, min(repeats, 5)) if n >= 128 else max(repeats, 9)
        warm = 1 if n >= 128 else 3
        ref = a @ b

        def _mm_def(x: Any, y: Any) -> Any:
            return x @ y

        def _mm_ll(x: Any, y: Any) -> Any:
            return x @ y

        try:
            pg.reset_config()
            j_def = pg.jit(_mm_def, dynamic_axes={0: {}, 1: {}}, backend="llvm")
            t0 = time.perf_counter()
            out_def = np.asarray(j_def(a, b))
            c_def = (time.perf_counter() - t0) * 1000.0
            s_def = measure_callable(
                f"adaptive_mm_{n}_default",
                lambda f=j_def, x=a, y=b: f(x, y),
                warmup=warm,
                repeats=reps,
                cold_compile_ms=c_def,
                checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                extra={"n": n, "mode": "default"},
            )
            pg.update_config("blas_min_dim", 10**6)
            j_ll = pg.jit(_mm_ll, dynamic_axes={0: {}, 1: {}}, backend="llvm")
            t0 = time.perf_counter()
            out_ll = np.asarray(j_ll(a, b))
            c_ll = (time.perf_counter() - t0) * 1000.0
            s_ll = measure_callable(
                f"adaptive_mm_{n}_llvm",
                lambda f=j_ll, x=a, y=b: f(x, y),
                warmup=warm,
                repeats=reps,
                cold_compile_ms=c_ll,
                checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                extra={"n": n, "mode": "pure_llvm"},
            )
        finally:
            pg.reset_config()

        s_np = measure_callable(
            f"adaptive_mm_{n}_numpy",
            lambda x=a, y=b: x @ y,
            warmup=warm,
            repeats=reps,
            checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
            extra={"n": n, "mode": "numpy"},
        )
        diff = float(
            max(np.max(np.abs(out_def - ref)), np.max(np.abs(out_ll - ref)))
        )
        total_chk += s_def.checksum + s_ll.checksum + s_np.checksum
        sp_vs_np = s_np.median_ms / max(s_def.median_ms, 1e-9)
        sp_vs_ll = s_ll.median_ms / max(s_def.median_ms, 1e-9)
        square_mm.append(
            {
                "n": n,
                "default": stat_to_dict(s_def),
                "pure_llvm": stat_to_dict(s_ll),
                "numpy": stat_to_dict(s_np),
                "speedup_vs_numpy": sp_vs_np,
                "speedup_vs_llvm": sp_vs_ll,
                "max_abs_diff": diff,
            }
        )
        print(
            f"    {n:3d}x{n:<3d}: def={fmt_time(s_def.median_ms)} | "
            f"llvm={fmt_time(s_ll.median_ms)} | np={fmt_time(s_np.median_ms)} | "
            f"def/np={sp_vs_np:5.2f}x def/llvm={sp_vs_ll:5.2f}x diff={diff:.1e}"
        )

    print("  Skinny/Wide/GEMV MATMUL (pdgc pure LLVM micro-kernel vs NumPy):")
    for m, k, n in (
        (10000, 4, 4),
        (4, 10000, 4),
        (4, 512, 512),
        (512, 512, 1),
        (1, 512, 512),
    ):
        a = np.ascontiguousarray(rng.standard_normal((m, k)))
        b = np.ascontiguousarray(rng.standard_normal((k, n)))
        ref = a @ b

        def _sk_fn(x: Any, y: Any) -> Any:
            return x @ y

        j_sk = pg.jit(_sk_fn, dynamic_axes={0: {}, 1: {}}, backend="llvm")
        t0 = time.perf_counter()
        out_sk = np.asarray(j_sk(a, b))
        c_sk = (time.perf_counter() - t0) * 1000.0
        s_sk = measure_callable(
            f"adaptive_skinny_{m}x{k}x{n}_pdgc",
            lambda f=j_sk, x=a, y=b: f(x, y),
            warmup=3,
            repeats=max(repeats, 9),
            cold_compile_ms=c_sk,
            checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
            extra={"m": m, "k": k, "n": n},
        )
        s_np = measure_callable(
            f"adaptive_skinny_{m}x{k}x{n}_numpy",
            lambda x=a, y=b: x @ y,
            warmup=3,
            repeats=max(repeats, 9),
            checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
            extra={"m": m, "k": k, "n": n},
        )
        diff = float(np.max(np.abs(out_sk - ref)))
        total_chk += s_sk.checksum + s_np.checksum
        ratio = s_np.median_ms / max(s_sk.median_ms, 1e-9)
        label = f"({m},{k})@({k},{n})"
        skinny_mm.append(
            {
                "shape": label,
                "pdgc": stat_to_dict(s_sk),
                "numpy": stat_to_dict(s_np),
                "speedup_vs_numpy": ratio,
                "max_abs_diff": diff,
            }
        )
        print(
            f"    {label:20s}: pdgc={fmt_time(s_sk.median_ms)} | "
            f"np={fmt_time(s_np.median_ms)} | speedup={ratio:5.2f}x diff={diff:.1e}"
        )

    print("  Factorizations (CHOLESKY / LU_SOLVE: default vs forced pure LLVM vs NumPy):")
    for op_name in ("cholesky", "lu_solve"):
        for n in (16, 64, 128):
            raw = rng.standard_normal((n, n))
            spd = np.ascontiguousarray((raw.T @ raw) / n + np.eye(n) * 4.0)
            rhs = np.ascontiguousarray(rng.standard_normal((n, 2)))
            reps = max(3, min(repeats, 5)) if n >= 128 else max(repeats, 9)
            warm = 1 if n >= 128 else 3
            if op_name == "cholesky":
                inputs: tuple[np.ndarray, ...] = (spd,)
                dyn: dict[int, dict[Any, Any]] = {0: {}}
                ref = np.linalg.cholesky(spd)

                def _op_def(x: Any) -> Any:
                    return np.linalg.cholesky(x)

                def _op_ll(x: Any) -> Any:
                    return np.linalg.cholesky(x)

                def _op_np(x: Any) -> Any:
                    return np.linalg.cholesky(x)
            else:
                inputs = (spd, rhs)
                dyn = {0: {}, 1: {}}
                ref = np.linalg.solve(spd, rhs)

                def _op_def(x: Any, y: Any) -> Any:
                    return np.linalg.solve(x, y)

                def _op_ll(x: Any, y: Any) -> Any:
                    return np.linalg.solve(x, y)

                def _op_np(x: Any, y: Any) -> Any:
                    return np.linalg.solve(x, y)

            try:
                pg.reset_config()
                j_def = pg.jit(_op_def, dynamic_axes=dyn, backend="llvm")
                t0 = time.perf_counter()
                out_def = np.asarray(j_def(*inputs))
                c_def = (time.perf_counter() - t0) * 1000.0
                s_def = measure_callable(
                    f"adaptive_{op_name}_{n}_default",
                    lambda f=j_def, xs=inputs: f(*xs),
                    warmup=warm,
                    repeats=reps,
                    cold_compile_ms=c_def,
                    checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                    extra={"op": op_name, "n": n, "mode": "default"},
                )
                pg.update_config("lapack_min_n", 10**6)
                j_ll = pg.jit(_op_ll, dynamic_axes=dyn, backend="llvm")
                t0 = time.perf_counter()
                out_ll = np.asarray(j_ll(*inputs))
                c_ll = (time.perf_counter() - t0) * 1000.0
                s_ll = measure_callable(
                    f"adaptive_{op_name}_{n}_llvm",
                    lambda f=j_ll, xs=inputs: f(*xs),
                    warmup=warm,
                    repeats=reps,
                    cold_compile_ms=c_ll,
                    checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                    extra={"op": op_name, "n": n, "mode": "pure_llvm"},
                )
            finally:
                pg.reset_config()

            s_np = measure_callable(
                f"adaptive_{op_name}_{n}_numpy",
                lambda f=_op_np, xs=inputs: f(*xs),
                warmup=warm,
                repeats=reps,
                checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                extra={"op": op_name, "n": n, "mode": "numpy"},
            )
            diff = float(
                max(np.max(np.abs(out_def - ref)), np.max(np.abs(out_ll - ref)))
            )
            total_chk += s_def.checksum + s_ll.checksum + s_np.checksum
            sp_vs_np = s_np.median_ms / max(s_def.median_ms, 1e-9)
            sp_vs_ll = s_ll.median_ms / max(s_def.median_ms, 1e-9)
            factor_ops.append(
                {
                    "op": op_name,
                    "n": n,
                    "default": stat_to_dict(s_def),
                    "pure_llvm": stat_to_dict(s_ll),
                    "numpy": stat_to_dict(s_np),
                    "speedup_vs_numpy": sp_vs_np,
                    "speedup_vs_llvm": sp_vs_ll,
                    "max_abs_diff": diff,
                }
            )
            print(
                f"    {op_name:8s} n={n:3d}: def={fmt_time(s_def.median_ms)} | "
                f"llvm={fmt_time(s_ll.median_ms)} | np={fmt_time(s_np.median_ms)} | "
                f"def/np={sp_vs_np:5.2f}x def/llvm={sp_vs_ll:5.2f}x diff={diff:.1e}"
            )

    print("  Large static axis-split + SIMD (elementwise fusion & reduction):")
    for shape, red_axis in (((10000, 4), 0), ((4, 10000), 1)):
        x = np.ascontiguousarray(rng.standard_normal(shape))
        for kind, fn, np_fn in (
            (
                "ew_fuse",
                lambda a: a * a + 2.5 * a - 1.0,
                lambda a: a * a + 2.5 * a - 1.0,
            ),
            (
                f"ew_red_ax{red_axis}",
                lambda a, _ax=red_axis: np.sum(a * a + 1.0, axis=_ax),
                lambda a, _ax=red_axis: np.sum(a * a + 1.0, axis=_ax),
            ),
        ):
            j_fn = pg.jit(fn, dynamic_axes={0: {}}, backend="llvm")
            t0 = time.perf_counter()
            out_j = np.asarray(j_fn(x))
            c_ms = (time.perf_counter() - t0) * 1000.0
            ref = np.asarray(np_fn(x))
            s_pdgc = measure_callable(
                f"adaptive_static_{shape[0]}x{shape[1]}_{kind}_pdgc",
                lambda f=j_fn, a=x: f(a),
                warmup=3,
                repeats=max(repeats, 9),
                cold_compile_ms=c_ms,
                checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                extra={"shape": list(shape), "kind": kind},
            )
            s_np = measure_callable(
                f"adaptive_static_{shape[0]}x{shape[1]}_{kind}_numpy",
                lambda f=np_fn, a=x: f(a),
                warmup=3,
                repeats=max(repeats, 9),
                checksum_fn=lambda arr: float(np.sum(np.abs(np.asarray(arr)))),
                extra={"shape": list(shape), "kind": kind},
            )
            diff = float(np.max(np.abs(out_j - ref)))
            total_chk += s_pdgc.checksum + s_np.checksum
            ratio = s_np.median_ms / max(s_pdgc.median_ms, 1e-9)
            label = f"{shape[0]}x{shape[1]}_{kind}"
            static_axis.append(
                {
                    "workload": label,
                    "pdgc": stat_to_dict(s_pdgc),
                    "numpy": stat_to_dict(s_np),
                    "speedup_vs_numpy": ratio,
                    "max_abs_diff": diff,
                }
            )
            print(
                f"    {label:22s}: pdgc={fmt_time(s_pdgc.median_ms)} | "
                f"np={fmt_time(s_np.median_ms)} | speedup={ratio:5.2f}x diff={diff:.1e}"
            )

    return {
        "square_matmul": square_mm,
        "skinny_matmul": skinny_mm,
        "factorizations": factor_ops,
        "static_axis_simd": static_axis,
    }, total_chk


def run_adaptive_linalg_suite(repeats: int = 7) -> tuple[dict[str, Any], float]:
    return _bench_adaptive_linalg(repeats)


def run_scaling_suite(repeats: int = 7) -> tuple[dict[str, Any], float]:
    sparse_rec, c1 = _bench_sparse_scaling(repeats)
    simd_rec, c2 = _bench_simd_ablation(repeats)
    mt_rec, c3 = _bench_thread_scaling(repeats)
    cache_rec, c4 = _bench_disk_cache()
    adaptive_rec, c5 = _bench_adaptive_linalg(repeats)
    return {
        "sparse_se2_scaling": sparse_rec,
        "simd_ablation": simd_rec,
        "thread_scaling": mt_rec,
        "disk_cache": cache_rec,
        "adaptive_linalg": adaptive_rec,
    }, c1 + c2 + c3 + c4 + c5


__all__ = ["run_scaling_suite", "run_adaptive_linalg_suite"]
