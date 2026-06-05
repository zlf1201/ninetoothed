#!/usr/bin/env python3
"""Verify generated source quality for NineToothed operators.

Usage:
    python verify_generated_source.py
    python verify_generated_source.py --kernel my_kernel
"""

import argparse
import sys

sys.path.insert(0, ".")

import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor


def check_mask_complexity(source):
    """Check mask expression complexity in generated source."""
    lt_count = source.count("<")
    gte_count = source.count(">=")
    amp_count = source.count("&")

    print(f"  Mask complexity: {lt_count} '<', {gte_count} '>=', {amp_count} '&'")

    # Check for redundant expressions
    redundant = []
    if "(0 < 1)" in source:
        redundant.append("(0 < 1)")
    if "(0 >= 0)" in source:
        redundant.append("(0 >= 0)")

    if redundant:
        print(f"  WARNING: Redundant mask expressions found: {redundant}")
        return False

    print("  OK: No redundant mask expressions")
    return True


def check_stride_expressions(source):
    """Check stride expression complexity."""
    stride_mul = source.count("* stride")
    print(f"  Stride multiplications: {stride_mul}")
    return stride_mul


def check_pointer_complexity(source):
    """Check pointer expression complexity."""
    lines = source.split("\n")
    ptr_lines = [l.strip() for l in lines if "pointer" in l.lower() or "ptr" in l.lower()]
    print(f"  Pointer-related lines: {len(ptr_lines)}")
    return len(ptr_lines)


def verify_concrete_size_one():
    """Verify that concrete size-1 dimensions eliminate mask checks."""
    print("\n=== Test: Concrete size-1 mask elimination ===")

    BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)

    def arrangement(input, output):
        input_arranged = input.tile((1, BLOCK_SIZE)).squeeze(0)
        output_arranged = output.tile((1, BLOCK_SIZE)).squeeze(0)
        return input_arranged, output_arranged

    def application(input, output):
        output = input  # noqa: F841

    # Concrete case
    tensors_concrete = (Tensor(shape=(1, 256)), Tensor(shape=(1, 256)))
    kernel_concrete = ninetoothed.make(
        arrangement, application, tensors_concrete, kernel_name="verify_concrete"
    )

    with open(kernel_concrete._source) as f:
        source_concrete = f.read()

    print("Concrete size-1:")
    concrete_ok = check_mask_complexity(source_concrete)

    # Symbolic case for comparison
    tensors_symbolic = (Tensor(2), Tensor(2))
    kernel_symbolic = ninetoothed.make(
        arrangement, application, tensors_symbolic, kernel_name="verify_symbolic"
    )

    with open(kernel_symbolic._source) as f:
        source_symbolic = f.read()

    print("\nSymbolic size-1:")
    check_mask_complexity(source_symbolic)

    # Compare
    lt_concrete = source_concrete.count("<")
    lt_symbolic = source_symbolic.count("<")
    print(f"\nComparison: concrete has {lt_concrete} '<' vs symbolic has {lt_symbolic} '<'")

    if lt_concrete < lt_symbolic:
        print("OK: Concrete case has fewer mask checks")
    else:
        print("WARNING: Concrete case does not have fewer mask checks")

    return concrete_ok


def verify_standard_tile():
    """Verify that standard tiles still have proper masks."""
    print("\n=== Test: Standard tile mask generation ===")

    BLOCK_SIZE_M = ninetoothed.block_size()
    BLOCK_SIZE_N = ninetoothed.block_size()

    def arrangement(input, output):
        input_arranged = input.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))
        output_arranged = output.tile((BLOCK_SIZE_M, BLOCK_SIZE_N))
        return input_arranged, output_arranged

    def application(input, output):
        output = input  # noqa: F841

    tensors = (Tensor(2), Tensor(2))
    kernel = ninetoothed.make(arrangement, application, tensors, kernel_name="verify_standard")

    with open(kernel._source) as f:
        source = f.read()

    if "mask=" in source:
        print("OK: Masks generated for standard tile")
        return True
    else:
        print("WARNING: No masks found for standard tile")
        return False


def verify_correctness():
    """Verify that optimization doesn't break correctness."""
    print("\n=== Test: Correctness verification ===")

    BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)

    def arrangement(input, output):
        input_arranged = input.tile((1, BLOCK_SIZE)).squeeze(0)
        output_arranged = output.tile((1, BLOCK_SIZE)).squeeze(0)
        return input_arranged, output_arranged

    def application(input, output):
        output = input  # noqa: F841

    tensors = (Tensor(2), Tensor(2))
    kernel = ninetoothed.make(arrangement, application, tensors, kernel_name="verify_correctness")

    for size in [128, 256, 500]:
        input = torch.randn((1, size), dtype=torch.float32, device="cuda")
        output = torch.empty((1, size), dtype=torch.float32, device="cuda")
        kernel(input, output, BLOCK_SIZE=size)

        if torch.allclose(output, input):
            print(f"  size={size}: OK")
        else:
            print(f"  size={size}: FAILED")
            return False

    return True


def main():
    parser = argparse.ArgumentParser(description="Verify NineToothed generated source quality")
    parser.add_argument("--kernel", help="Specific kernel name to check")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available. Skipping verification.")
        return

    results = []
    results.append(("Concrete size-1 mask elimination", verify_concrete_size_one()))
    results.append(("Standard tile mask generation", verify_standard_tile()))
    results.append(("Correctness", verify_correctness()))

    print(f"\n{'='*50}")
    print("Summary:")
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {status}: {name}")

    all_ok = all(ok for _, ok in results)
    print(f"\nOverall: {'ALL PASSED' if all_ok else 'SOME FAILED'}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
