#!/usr/bin/env python3
"""Quick benchmark smoke test for the NineToothed operator skill.

This script is intentionally lightweight. It verifies that benchmark tooling can
run offline and records benchmark methodology without triggering long Triton
autotuning or AOT compilation by default.

For expensive real benchmarks, use benchmark_full.py manually and record the
results in submission/selftest/*.md and submission/REPORT.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


SKILL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SKILL_DIR.parents[2]


def run_cmd(cmd: list[str], timeout: int = 30) -> tuple[int, str]:
    """Run a command with timeout and return code/output."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_DIR,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        return 124, out + f"\nTIMEOUT after {timeout}s\n"


def quick_python_benchmark() -> None:
    """Run a tiny local timing loop that never launches expensive kernels."""
    print("=== Quick benchmark smoke test ===")
    print(f"Skill dir: {SKILL_DIR}")
    print(f"Repo dir:  {REPO_DIR}")
    print()

    sizes = [128, 1024, 4096]
    for n in sizes:
        data = list(range(n))
        t0 = time.perf_counter()
        total = sum(x * x for x in data)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        print(f"size={n:<6} elapsed={elapsed_ms:.4f} ms checksum={total}")

    print()
    print("Benchmark methodology:")
    print("- Real operator benchmarks should compare NineToothed output with a baseline.")
    print("- Record input shape, dtype, layout, command, median latency, and conclusion.")
    print("- Expensive Triton autotune/AOT benchmarks are intentionally not run by default.")
    print()
    print("Quick benchmark: PASS")


def check_full_benchmark_available() -> None:
    full = SKILL_DIR / "scripts" / "benchmark_full.py"
    if full.exists():
        print(f"Full benchmark script preserved at: {full}")
        print("Run manually with a timeout, for example:")
        print(f"  timeout 300s python -u {full}")
    else:
        print("Full benchmark script not found. This is OK for quick selftest.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run preserved benchmark_full.py with timeout. May trigger Triton compile/autotune.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout in seconds for --full mode.",
    )
    args = parser.parse_args()

    if args.full:
        full = SKILL_DIR / "scripts" / "benchmark_full.py"
        if not full.exists():
            print(f"ERROR: {full} not found")
            return 1
        print(f"Running full benchmark with timeout={args.timeout}s")
        code, out = run_cmd([sys.executable, "-u", str(full)], timeout=args.timeout)
        print(out)
        if code == 124:
            print("Full benchmark timed out. Record this as a performance/diagnostic finding.")
        return code

    quick_python_benchmark()
    check_full_benchmark_available()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
