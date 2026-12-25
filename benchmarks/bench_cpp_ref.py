from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import vectro as vt
from examples.batched_local_ik import (
    build_batched_ik_scenario,
    make_batched_newton_ik_solver,
    solve_batched_ik_scenario,
)

from ._cpp_sources import cpp_ik_source, cpp_rosenbrock_lbfgs_source
from ._stats import checksum_tree, fmt_stat, fmt_time, measure_callable, stat_to_dict


def _rosenbrock_obj(x: Any) -> Any:
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def run_cpp_ref_suite(repeats: int = 7) -> tuple[dict[str, Any], float]:
    print("\n[9] Native C++17 Reference Comparison (-O3 -march=native)")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        print("  Skipped: no g++/clang++ compiler found on PATH")
        return {"skipped": True, "reason": "no_cxx_compiler"}, 0.0

    total_chk = 0.0
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="vectro_cpp_ref_") as tmp_dir:
        tmp = Path(tmp_dir)
        sc = build_batched_ik_scenario(512, seed=123)
        sc.q_init.astype(np.float64).tofile(tmp / "q0.bin")
        sc.target_pose.astype(np.float64).tofile(tmp / "tgt.bin")
        sc.q_nom.astype(np.float64).tofile(tmp / "qn.bin")
        sc.link_lengths.astype(np.float64).tofile(tmp / "ll.bin")

        ik_src = tmp / "ik_ref.cpp"
        ik_bin = tmp / "ik_ref"
        ik_src.write_text(cpp_ik_source(), encoding="utf-8")
        subprocess.run(
            [cxx, "-O3", "-march=native", "-std=c++17", str(ik_src), "-o", str(ik_bin)],
            check=True,
        )
        ik_cpp_out = json.loads(
            subprocess.check_output([str(ik_bin), "512", str(repeats), str(tmp)], text=True)
        )
        ik_arr = np.asarray(ik_cpp_out["samples_ms"], dtype=np.float64)
        p25, med, p75 = np.percentile(ik_arr, [25.0, 50.0, 75.0])

        bn = make_batched_newton_ik_solver(max_iter=80, tol=1e-6)
        t0 = time.perf_counter()
        bn.compile(sc.q_init, sc.target_pose, sc.q_nom, sc.link_lengths)
        bn_compile_ms = (time.perf_counter() - t0) * 1000.0
        with vt.thread_limits(1):
            vt_ik = measure_callable(
                "cpp_cmp_vt_ik_B512",
                lambda: solve_batched_ik_scenario(bn, sc),
                warmup=2,
                repeats=repeats,
                cold_compile_ms=bn_compile_ms,
                checksum_fn=lambda r: checksum_tree(r.params) + float(r.value),
            )
        ratio_ik = vt_ik.median_ms / float(med)
        total_chk += vt_ik.checksum + float(ik_cpp_out["checksum"])
        results.append(
            {
                "workload": "batched_4dof_ik_newton_B512",
                "vectro": stat_to_dict(vt_ik),
                "cpp_median_ms": float(med),
                "cpp_iqr_ms": float(p75 - p25),
                "cpp_iters": int(ik_cpp_out["iters"]),
                "cpp_value": float(ik_cpp_out["value"]),
                "cpp_checksum": float(ik_cpp_out["checksum"]),
                "ratio_vectro_over_cpp": ratio_ik,
            }
        )
        print(
            f"  IK Newton B=512 (1T): vectro={fmt_stat(vt_ik)} mode={vt_ik.execution_mode} "
            f"ffi={vt_ik.ffi_calls} | C++={fmt_time(float(med))} "
            f"(IQR {fmt_time(float(p75 - p25)).strip()}) | vt/cpp={ratio_ik:.2f}x | "
            f"chk={vt_ik.checksum:.4f}/{ik_cpp_out['checksum']:.4f}"
        )

        n_ros = 500
        x0 = np.tile(np.array([-1.2, 1.0], dtype=np.float64), n_ros // 2)
        x0_path = tmp / "ros_x0.bin"
        x0.tofile(x0_path)
        ros_src = tmp / "ros_lbfgs.cpp"
        ros_bin = tmp / "ros_lbfgs"
        ros_src.write_text(cpp_rosenbrock_lbfgs_source(), encoding="utf-8")
        subprocess.run(
            [cxx, "-O3", "-march=native", "-std=c++17", str(ros_src), "-o", str(ros_bin)],
            check=True,
        )
        ros_cpp_out = json.loads(
            subprocess.check_output(
                [str(ros_bin), str(n_ros), str(repeats), str(x0_path)], text=True
            )
        )
        ros_arr = np.asarray(ros_cpp_out["samples_ms"], dtype=np.float64)
        p25r, medr, p75r = np.percentile(ros_arr, [25.0, 50.0, 75.0])

        opts = vt.SolverOptions(max_iter=4000, tol=1e-6, gtol=1e-6, backend="llvm")
        lbfgs = vt.LBFGS(
            _rosenbrock_obj, history_size=10, line_search="backtracking", options=opts
        )
        t0 = time.perf_counter()
        lbfgs.compile(x0)
        lb_compile_ms = (time.perf_counter() - t0) * 1000.0
        vt_ros = measure_callable(
            "cpp_cmp_vt_rosenbrock_N500",
            lambda: lbfgs.run(x0),
            warmup=2,
            repeats=repeats,
            cold_compile_ms=lb_compile_ms,
            checksum_fn=lambda r: checksum_tree(r.params) + float(r.value),
        )
        ratio_ros = vt_ros.median_ms / float(medr)
        total_chk += vt_ros.checksum + float(ros_cpp_out["checksum"])
        results.append(
            {
                "workload": "rosenbrock_lbfgs_N500",
                "vectro": stat_to_dict(vt_ros),
                "cpp_median_ms": float(medr),
                "cpp_iqr_ms": float(p75r - p25r),
                "cpp_iters": int(ros_cpp_out["iters"]),
                "cpp_value": float(ros_cpp_out["value"]),
                "cpp_checksum": float(ros_cpp_out["checksum"]),
                "ratio_vectro_over_cpp": ratio_ros,
            }
        )
        print(
            f"  Rosenbrock N=500 LBFGS: vectro={fmt_stat(vt_ros)} it={vt_ros.iters:4d} "
            f"mode={vt_ros.execution_mode} ffi={vt_ros.ffi_calls} | "
            f"C++={fmt_time(float(medr))} (IQR {fmt_time(float(p75r - p25r)).strip()}) "
            f"it={ros_cpp_out['iters']:4d} | vt/cpp={ratio_ros:.2f}x | "
            f"chk={vt_ros.checksum:.4f}/{ros_cpp_out['checksum']:.4f}"
        )

    return {"skipped": False, "compiler": cxx, "comparisons": results}, total_chk


__all__ = ["run_cpp_ref_suite"]
