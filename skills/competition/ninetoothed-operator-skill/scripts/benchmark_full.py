#!/usr/bin/env python3
"""Reusable benchmark utility for NineToothed operators.

Usage:
    python benchmark.py                    # Run all benchmarks
    python benchmark.py --op gelu          # Run specific operator
    python benchmark.py --compare          # Compare with PyTorch
"""

import argparse
import time

import torch


def benchmark(fn, *args, warmup=10, rep=100):
    """Benchmark a function with CUDA synchronization.

    Args:
        fn: Function to benchmark.
        *args: Arguments to pass to fn.
        warmup: Number of warmup iterations.
        rep: Number of measurement iterations.

    Returns:
        Median time in milliseconds.
    """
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
    return times[len(times) // 2]  # median


def benchmark_gelu():
    """Benchmark GELU operator."""
    import sys
    sys.path.insert(0, ".")
    from tests.test_gelu import gelu

    results = []
    for size in [1024, 98432]:
        input = torch.randn(size, dtype=torch.float32, device="cuda")

        ms_nt = benchmark(gelu, input)
        ms_pt = benchmark(torch.nn.functional.gelu, input)

        results.append({
            "op": "gelu",
            "size": size,
            "nt_ms": ms_nt,
            "pt_ms": ms_pt,
            "speedup": ms_pt / ms_nt,
        })

    return results


def benchmark_softmax():
    """Benchmark softmax operator."""
    import ninetoothed
    import ninetoothed.language as ntl
    from ninetoothed import Symbol, Tensor

    BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)

    def softmax(input):
        @ninetoothed.jit
        def softmax_kernel(
            x: Tensor(2, other=float("-inf")).tile((1, BLOCK_SIZE)),
            y: Tensor(2).tile((1, BLOCK_SIZE)),
        ):
            row_max = ntl.max(x)
            exp_x = ntl.exp(x - row_max)
            sum_exp = ntl.sum(exp_x)
            y = exp_x / sum_exp  # noqa: F841

        output = torch.empty_like(input)
        softmax_kernel(input, output, BLOCK_SIZE=input.shape[-1])
        return output

    results = []
    for batch, hidden in [(32, 768), (128, 4096)]:
        input = torch.randn((batch, hidden), dtype=torch.float32, device="cuda")

        ms_nt = benchmark(softmax, input)
        ms_pt = benchmark(torch.softmax, input, dim=-1)

        results.append({
            "op": "softmax",
            "shape": f"({batch}, {hidden})",
            "nt_ms": ms_nt,
            "pt_ms": ms_pt,
            "speedup": ms_pt / ms_nt,
        })

    return results


def benchmark_matmul():
    """Benchmark matrix multiplication."""
    import sys
    sys.path.insert(0, ".")
    from tests.test_matmul import matmul

    results = []
    for m, n, k in [(512, 512, 512), (2048, 2048, 2048)]:
        lhs = torch.randn((m, k), dtype=torch.float16, device="cuda")
        rhs = torch.randn((k, n), dtype=torch.float16, device="cuda")

        ms_nt = benchmark(matmul, lhs, rhs)
        ms_pt = benchmark(torch.matmul, lhs, rhs)

        results.append({
            "op": "matmul",
            "shape": f"({m}, {k}) x ({k}, {n})",
            "nt_ms": ms_nt,
            "pt_ms": ms_pt,
            "speedup": ms_pt / ms_nt,
        })

    return results


def print_results(results):
    """Print benchmark results in a table."""
    print(f"\n{'='*70}")
    print(f"{'Operator':<15} {'Shape/Size':<20} {'NineToothed (ms)':<18} {'PyTorch (ms)':<15} {'Speedup':<10}")
    print(f"{'='*70}")

    for r in results:
        shape = r.get("shape", str(r.get("size", "")))
        print(
            f"{r['op']:<15} {shape:<20} {r['nt_ms']:<18.4f} {r['pt_ms']:<15.4f} {r['speedup']:<10.3f}x"
        )

    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="NineToothed Benchmark Utility")
    parser.add_argument("--op", choices=["gelu", "softmax", "matmul", "all"], default="all")
    parser.add_argument("--compare", action="store_true", help="Compare with PyTorch")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available. Skipping benchmarks.")
        return

    benchmark_fns = {
        "gelu": benchmark_gelu,
        "softmax": benchmark_softmax,
        "matmul": benchmark_matmul,
    }

    all_results = []

    if args.op == "all":
        for name, fn in benchmark_fns.items():
            print(f"\nRunning {name} benchmark...")
            try:
                results = fn()
                all_results.extend(results)
            except Exception as e:
                print(f"  Error: {e}")
    else:
        print(f"\nRunning {args.op} benchmark...")
        try:
            results = benchmark_fns[args.op]()
            all_results.extend(results)
        except Exception as e:
            print(f"  Error: {e}")

    if all_results:
        print_results(all_results)


if __name__ == "__main__":
    main()
