from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import vectro as vt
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
)
from vectro.compiler.runtime.llvm.engine import LLVMJITEngine


def _simd_kernel(x: Any, y: Any, z: Any) -> Any:
    a = x * y + z
    b = np.sqrt(a * a + 1.0)
    return b * x + y - np.abs(a)


def test_large_scale_se2_slam_zero_recomp_and_scipy_parity() -> None:
    g25 = build_large_se2_pose_graph(25, loop_stride=25, seed=2026)
    g200 = build_large_se2_pose_graph(200, loop_stride=25, seed=2026)

    for kind in ("lm_sparse", "gn_sparse", "lm_cg"):
        solver = make_large_se2_solver(
            kind,
            max_iter=80,
            tol=1e-9,
            cg_tol=1e-6,
            cg_max_iter=800 if kind == "lm_cg" else None,
        )
        for sc in (g25, g200):
            res = solve_large_se2_scenario(solver, sc)
            assert res.converged
            assert res.execution_mode == "native_fused"
            assert res.ffi_calls == 1
            assert res.python_callbacks == 0
            assert res.compile_count == 1
            assert res.value < 1e-8
            assert np.max(np.abs(res.params[:, :2] - sc.truth_poses[:, :2])) < 1e-4
        assert solver.cache.stats.compiles == 1

    sp_poses, sp_cost, _, sp_ok = solve_large_se2_scipy_gn(g200, max_iter=50, tol=1e-8)
    assert sp_ok
    assert sp_cost < 1e-8
    assert np.max(np.abs(sp_poses[:, :2] - g200.truth_poses[:, :2])) < 1e-4


def test_simd_ablation_parity() -> None:
    rng = np.random.default_rng(19)
    x = rng.uniform(0.5, 2.0, size=(2048,)).astype(np.float64)
    y = rng.uniform(0.5, 2.0, size=(2048,)).astype(np.float64)
    z = rng.uniform(0.1, 1.0, size=(2048,)).astype(np.float64)
    outputs: dict[bool, np.ndarray] = {}
    for flag in (False, True):
        try:
            vt.reset_config()
            vt.update_config("enable_simd", flag)
            vt.update_config("num_threads", 1)
            fn = vt.jit(_simd_kernel, dynamic_axes={0: {0: "B"}}, backend="llvm")
            outputs[flag] = np.asarray(fn(x, y, z), dtype=np.float64)
        finally:
            vt.reset_config()
    assert np.max(np.abs(outputs[True] - outputs[False])) < 1e-12


def test_multithreaded_batched_ik_parity() -> None:
    sc = build_batched_ik_scenario(512, seed=123)
    for maker in (make_batched_newton_ik_solver, make_batched_bfgs_ik_solver):
        solver = maker()
        with vt.thread_limits(1):
            r1 = solve_batched_ik_scenario(solver, sc)
        with vt.thread_limits(4):
            r4 = solve_batched_ik_scenario(solver, sc)
        assert r1.converged and r4.converged
        assert r1.execution_mode == "native_fused"
        assert r4.execution_mode == "native_fused"
        assert r1.ffi_calls == 1
        assert r1.python_callbacks == 0
        assert r4.python_callbacks == 0
        assert np.max(np.abs(np.asarray(r1.params) - np.asarray(r4.params))) < 1e-12
        assert abs(r1.value - r4.value) < 1e-12
        assert solver.cache.stats.compiles == 1


def test_persistent_disk_object_cache_roundtrip(tmp_path: Path) -> None:
    g = build_large_se2_pose_graph(25, loop_stride=25, seed=2026)
    engine = LLVMJITEngine.default()
    try:
        vt.reset_config()
        vt.update_config("compilation_cache_dir", str(tmp_path))
        vt.update_config("persistent_cache_min_compile_time_secs", 0.0)
        engine.disk_cache.reset_stats()

        s_cold = make_large_se2_solver("lm_sparse")
        r_cold = solve_large_se2_scenario(s_cold, g)
        writes_after_cold = engine.disk_cache.stats.writes
        assert r_cold.converged
        assert writes_after_cold >= 1
        assert len(list(tmp_path.glob("*.o"))) >= 1

        hits_before_warm = engine.disk_cache.stats.hits
        s_warm = make_large_se2_solver("lm_sparse")
        r_warm = solve_large_se2_scenario(s_warm, g)
        assert r_warm.converged
        assert engine.disk_cache.stats.hits > hits_before_warm
        assert np.max(np.abs(r_cold.params - r_warm.params)) < 1e-12
    finally:
        vt.reset_config()


def test_stats_summarize_samples() -> None:
    stats_path = Path(__file__).resolve().parents[2] / "benchmarks" / "_stats.py"
    spec = importlib.util.spec_from_file_location("vectro_bench_stats", stats_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    stats = mod.summarize_samples([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert stats["median_ms"] == 4.0
    assert stats["p25_ms"] == 2.5
    assert stats["p75_ms"] == 5.5
    assert stats["iqr_ms"] == 3.0
    assert stats["min_ms"] == 1.0
    assert stats["max_ms"] == 7.0
