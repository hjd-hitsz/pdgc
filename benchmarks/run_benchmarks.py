from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._stats import collect_env_info, write_json_report
from benchmarks.bench_cpp_ref import run_cpp_ref_suite
from benchmarks.bench_solvers import run_solvers_suite
from benchmarks.bench_sparse_and_scaling import run_adaptive_linalg_suite, run_scaling_suite


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="pdgc statistical benchmark suite")
    parser.add_argument(
        "--suite",
        choices=("all", "solvers", "scaling", "adaptive_linalg", "cpp"),
        default="all",
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--json", dest="json_path", type=Path, default=None)
    args = parser.parse_args(argv)

    env = collect_env_info()
    print("pdgc Statistical Anti-DCE Benchmark Suite")
    print("=" * 96)
    print(
        f"pdgc {env['pdgc']} | Python {env['python']} | NumPy {env['numpy']} | "
        f"SciPy {env['scipy']} | llvmlite {env['llvmlite']}"
    )
    print(
        f"CPU: {env['cpu_model']} ({env['cpu_count']} logical) | "
        f"C++: {env['cxx']} | repeats={args.repeats}"
    )
    print("=" * 96)

    report: dict[str, Any] = {"env": env, "repeats": args.repeats, "suites": {}}
    total_chk = 0.0

    if args.suite in ("all", "solvers"):
        data, chk = run_solvers_suite(repeats=args.repeats)
        report["suites"]["solvers"] = data
        total_chk += chk

    if args.suite in ("all", "scaling"):
        data, chk = run_scaling_suite(repeats=args.repeats)
        report["suites"]["scaling"] = data
        total_chk += chk

    if args.suite == "adaptive_linalg":
        data, chk = run_adaptive_linalg_suite(repeats=args.repeats)
        report["suites"]["adaptive_linalg"] = data
        total_chk += chk

    if args.suite in ("all", "cpp"):
        data, chk = run_cpp_ref_suite(repeats=args.repeats)
        report["suites"]["cpp"] = data
        total_chk += chk

    report["total_checksum"] = total_chk
    print("\n" + "=" * 96)
    print(f"Anti-DCE total checksum: {total_chk:.8f}")
    if args.json_path is not None:
        write_json_report(args.json_path, report)
        print(f"JSON report written to: {args.json_path}")


if __name__ == "__main__":
    main()
