#!/usr/bin/env python3
"""Diagnose redundant mask expressions in NineToothed generated Triton source.

Diagnosis goal: Identify and quantify redundant mask terms (e.g. `(0 >= 0)`)
that survive code generation due to the _BinOpSimplifier only handling
multiplication-by-1 but NOT bitwise-AND-by-True.

The mask is built in Tensor.offsets() as:
    mask = True & (index < size) & (index >= 0)
When index=0 (arange start) and size is symbolic, `(0 >= 0)` is always True
but remains in the generated source, adding unnecessary terms to every
tl.load() and tl.store() mask.

Usage:
    python diagnose_mask_redundancy.py              # full analysis
    python diagnose_mask_redundancy.py --benchmark   # include GPU benchmark
    python diagnose_mask_redundancy.py --source-only # just print generated source
"""

import argparse
import sys
import time

sys.path.insert(0, ".")

import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor


# ── Helpers ──────────────────────────────────────────────────────────────────


def count_mask_ops(source):
    """Count mask-related operators in generated Triton source."""
    return {
        "<": source.count("<"),
        ">=": source.count(">="),
        "&": source.count("&"),
    }


def find_redundant_exprs(source):
    """Find always-true expressions left in the source."""
    redundants = []
    if "(0 < 1)" in source:
        redundants.append("(0 < 1) — size-1 dim, always true")
    if "(0 >= 0)" in source:
        redundants.append("(0 >= 0) — non-negative index, always true")
    if "True &" in source:
        redundants.append("True & ... — identity, should be eliminated (BitAnd simplifier missing)")
    return redundants


def extract_mask_lines(source):
    """Extract lines containing mask= from the generated source."""
    return [line.strip() for line in source.split("\n") if "mask=" in line]


def read_source(handle):
    """Read generated source from a JIT handle."""
    with open(handle._source) as f:
        return f.read()


# ── Analysis ─────────────────────────────────────────────────────────────────


def analyze_1d_elementwise():
    """Analyze mask complexity for 1D elementwise kernel."""
    print("\n" + "=" * 70)
    print("1D Elementwise (ReLU) — Symbolic vs Concrete shape")
    print("=" * 70)

    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    # Symbolic 1D
    @ninetoothed.jit
    def relu_sym(
        input: Tensor(1).tile((BLOCK_SIZE,)),
        output: Tensor(1).tile((BLOCK_SIZE,)),
    ):
        output = ntl.where(input > 0, input, 0)  # noqa: F841

    source_sym = read_source(relu_sym)

    # Concrete 1D (size=1024)
    @ninetoothed.jit
    def relu_con(
        input: Tensor(1).tile((BLOCK_SIZE,)),
        output: Tensor(1).tile((BLOCK_SIZE,)),
    ):
        output = ntl.where(input > 0, input, 0)  # noqa: F841

    source_con = read_source(relu_con)

    print("\n--- Symbolic 1D source ---")
    ops_sym = count_mask_ops(source_sym)
    red_sym = find_redundant_exprs(source_sym)
    print(f"  Operators: {ops_sym}")
    print(f"  Redundant expressions: {red_sym}")
    print(f"  Mask lines:")
    for line in extract_mask_lines(source_sym):
        print(f"    {line}")

    print("\n--- Concrete 1D source ---")
    ops_con = count_mask_ops(source_con)
    red_con = find_redundant_exprs(source_con)
    print(f"  Operators: {ops_con}")
    print(f"  Redundant expressions: {red_con}")
    print(f"  Mask lines:")
    for line in extract_mask_lines(source_con):
        print(f"    {line}")

    print("\n--- Delta (symbolic - concrete) ---")
    delta = {k: ops_sym[k] - ops_con[k] for k in ops_sym}
    print(f"  Operator delta: {delta}")
    print(f"  Redundancy delta: {len(red_sym)} - {len(red_con)} = {len(red_sym) - len(red_con)}")

    return source_sym, source_con


def analyze_2d_reduction():
    """Analyze mask complexity for 2D row-wise reduction."""
    print("\n" + "=" * 70)
    print("2D Row-wise Max — Symbolic vs Concrete shape")
    print("=" * 70)

    BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)

    # Symbolic 2D
    @ninetoothed.jit
    def rowmax_sym(
        x: Tensor(2, other=float("-inf")).tile((1, BLOCK_SIZE)),
        y: Tensor(2).tile((1, BLOCK_SIZE)),
    ):
        row_max = ntl.max(x)
        y = row_max  # noqa: F841

    source_sym = read_source(rowmax_sym)

    # Concrete 2D (32, 768)
    @ninetoothed.jit
    def rowmax_con(
        x: Tensor(2, other=float("-inf")).tile((1, BLOCK_SIZE)),
        y: Tensor(2).tile((1, BLOCK_SIZE)),
    ):
        row_max = ntl.max(x)
        y = row_max  # noqa: F841

    source_con = read_source(rowmax_con)

    print("\n--- Symbolic 2D source ---")
    ops_sym = count_mask_ops(source_sym)
    red_sym = find_redundant_exprs(source_sym)
    print(f"  Operators: {ops_sym}")
    print(f"  Redundant expressions: {red_sym}")

    print("\n--- Concrete 2D source ---")
    ops_con = count_mask_ops(source_con)
    red_con = find_redundant_exprs(source_con)
    print(f"  Operators: {ops_con}")
    print(f"  Redundant expressions: {red_con}")

    return source_sym, source_con


def analyze_matmul():
    """Analyze mask complexity for tiled matmul."""
    print("\n" + "=" * 70)
    print("Tiled Matmul — Generated source analysis")
    print("=" * 70)

    BLOCK_SIZE_M = ninetoothed.block_size()
    BLOCK_SIZE_N = ninetoothed.block_size()
    BLOCK_SIZE_K = ninetoothed.block_size()

    def arrangement(lhs, rhs, output):
        output_tiled = output.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))
        lhs_tiled = (
            lhs.tile((BLOCK_SIZE_M, BLOCK_SIZE_K))
            .tile((1, -1))
            .expand((-1, output_tiled.shape[1]))
        )
        lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)
        rhs_tiled = (
            rhs.tile((BLOCK_SIZE_K, BLOCK_SIZE_N))
            .tile((-1, 1))
            .expand((output_tiled.shape[0], -1))
        )
        rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)
        return lhs_tiled, rhs_tiled, output_tiled

    def application(lhs, rhs, output):
        accumulator = ntl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=output.dtype.element_ty)
        for k in range(lhs.shape[0]):
            accumulator += ntl.dot(lhs[k], rhs[k])
        output = accumulator  # noqa: F841

    tensors = (Tensor(2), Tensor(2), Tensor(2))
    kernel = ninetoothed.make(arrangement, application, tensors, kernel_name="matmul_diag")

    with open(kernel._source) as f:
        source = f.read()

    ops = count_mask_ops(source)
    red = find_redundant_exprs(source)
    lines = source.split("\n")

    print(f"\n  Total lines: {len(lines)}")
    print(f"  Operators: {ops}")
    print(f"  Redundant expressions: {red}")
    print(f"  Mask lines ({len(extract_mask_lines(source))}):")
    for line in extract_mask_lines(source):
        print(f"    {line}")

    return source


# ── Benchmark ────────────────────────────────────────────────────────────────


def benchmark(fn, *args, warmup=10, rep=100):
    """Benchmark a function with CUDA synchronization, return median ms."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    times = []
    for _ in range(rep):
        torch.cuda.synchronize()
        start = time.time()
        fn(*args)
        torch.cuda.synchronize()
        times.append((time.time() - start) * 1000)

    times.sort()
    return times[len(times) // 2]


def run_benchmarks():
    """Benchmark 1D ReLU: contiguous vs non-contiguous."""
    print("\n" + "=" * 70)
    print("Benchmark: 1D ReLU — Contiguous vs Non-contiguous")
    print("=" * 70)

    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    @ninetoothed.jit
    def relu_kernel(
        input: Tensor(1).tile((BLOCK_SIZE,)),
        output: Tensor(1).tile((BLOCK_SIZE,)),
    ):
        output = ntl.where(input > 0, input, 0)  # noqa: F841

    results = []
    for size in [1024, 4096, 16384, 65536, 98432]:
        # Contiguous
        input_c = torch.randn(size, dtype=torch.float32, device="cuda")
        output_c = torch.empty_like(input_c)

        ms_c = benchmark(relu_kernel, input_c, output_c)
        ms_pt = benchmark(torch.relu, input_c)

        # Non-contiguous (stride=2)
        storage = torch.randn(size * 2, dtype=torch.float32, device="cuda")
        input_nc = torch.as_strided(storage, (size,), (2,))
        output_nc = torch.empty(size, dtype=torch.float32, device="cuda")

        ms_nc = benchmark(relu_kernel, input_nc, output_nc)

        results.append({
            "size": size,
            "contiguous_ms": ms_c,
            "noncontiguous_ms": ms_nc,
            "pytorch_ms": ms_pt,
            "nc_overhead_pct": (ms_nc - ms_c) / ms_c * 100,
        })

    print(f"\n  {'Size':>8}  {'Contiguous(ms)':>14}  {'NonContig(ms)':>14}  {'PyTorch(ms)':>12}  {'NC Overhead':>12}")
    print(f"  {'─' * 8}  {'─' * 14}  {'─' * 14}  {'─' * 12}  {'─' * 12}")
    for r in results:
        print(
            f"  {r['size']:>8}  {r['contiguous_ms']:>14.4f}  "
            f"{r['noncontiguous_ms']:>14.4f}  {r['pytorch_ms']:>12.4f}  "
            f"{r['nc_overhead_pct']:>+11.1f}%"
        )

    return results


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Diagnose mask redundancy in generated Triton source")
    parser.add_argument("--benchmark", action="store_true", help="Run GPU benchmarks")
    parser.add_argument("--source-only", action="store_true", help="Only print generated source")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available. Running source analysis only.")

    # ── Source analysis ──
    source_sym_1d, source_con_1d = analyze_1d_elementwise()
    source_sym_2d, source_con_2d = analyze_2d_reduction()
    source_matmul = analyze_matmul()

    if args.source_only:
        print("\n\n" + "=" * 70)
        print("Generated source (symbolic 1D ReLU):")
        print("=" * 70)
        print(source_sym_1d)
        return

    # ── Summary ──
    print("\n" + "=" * 70)
    print("SUMMARY: Redundant mask expressions across all kernels")
    print("=" * 70)

    all_sources = [
        ("1D ReLU (symbolic)", source_sym_1d),
        ("1D ReLU (concrete 1024)", source_con_1d),
        ("2D RowMax (symbolic)", source_sym_2d),
        ("2D RowMax (concrete 32x768)", source_con_2d),
        ("Tiled Matmul", source_matmul),
    ]

    total_redundant = 0
    for name, src in all_sources:
        red = find_redundant_exprs(src)
        ops = count_mask_ops(src)
        total_redundant += len(red)
        status = "⚠ HAS REDUNDANCY" if red else "✓ clean"
        print(f"\n  {name}:")
        print(f"    Operators: {ops}")
        print(f"    Status: {status}")
        for r in red:
            print(f"      - {r}")

    print(f"\n  Total redundant expressions found: {total_redundant}")

    true_and_count = sum(1 for _, src in all_sources if "True &" in src)
    if true_and_count > 0:
        print(f"\n  ⚠ {true_and_count} kernel(s) still have 'True &' — BitAnd simplifier NOT applied.")
        print("  FIX: Extend _BinOpSimplifier to handle BitAnd:")
        print("    - True & expr → expr")
        print("    - expr & True → expr")
    else:
        print("\n  ✓ 'True &' eliminated — BitAnd simplifier is active.")

    if total_redundant > 0:
        print(f"\n  Remaining redundancies ({total_redundant}):")
        print("    - (0 >= 0): from index >= 0 where index simplifies to 0 (comparison simplifier needed)")
        print("    - 0 + expr: from 0 * stride simplification (additive identity)")

    # ── Benchmark (optional) ──
    if args.benchmark and torch.cuda.is_available():
        run_benchmarks()


if __name__ == "__main__":
    main()
