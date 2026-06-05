#!/usr/bin/env python3
"""Transposed matrix multiplication — complete example.

Demonstrates:
- Non-contiguous input handling (transposed tensor)
- Reusing matmul arrangement via functools.partial
- Stride changes from transpose operation
- Performance comparison: contiguous vs non-contiguous

Usage:
    python examples/transposed_matmul.py
    python -m pytest examples/transposed_matmul.py -v
"""

import functools
import time

import pytest
import torch

import tests.test_matmul as matmul
from ninetoothed import Tensor, make
from tests.utils import get_available_devices


def transposed_matmul_lhs(lhs_t, rhs):
    """Compute lhs_t.T @ rhs where lhs_t has shape (K, M)."""
    m = lhs_t.shape[1]
    n = rhs.shape[1]

    output = torch.empty((m, n), device=lhs_t.device, dtype=lhs_t.dtype)

    arrangement = functools.partial(
        matmul.arrangement,
        BLOCK_SIZE_M=64,
        BLOCK_SIZE_N=64,
        BLOCK_SIZE_K=64,
    )

    tensors = (Tensor(2), Tensor(2), Tensor(2))

    kernel = make(arrangement, matmul.application, tensors)

    kernel(lhs_t.t(), rhs, output)

    return output


def benchmark(fn, *args, warmup=10, rep=100):
    """Benchmark a function with CUDA synchronization."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(rep):
        fn(*args)
    torch.cuda.synchronize()
    return (time.time() - start) / rep * 1000


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype, atol", ((torch.float16, 0.075),))
@pytest.mark.parametrize("k", (512,))
@pytest.mark.parametrize("n", (512,))
@pytest.mark.parametrize("m", (512,))
def test_transposed_matmul(m, n, k, dtype, device, atol):
    """Test transposed matmul correctness."""
    lhs_t = torch.randn((k, m), dtype=dtype, device=device)
    rhs = torch.randn((k, n), dtype=dtype, device=device)

    output = transposed_matmul_lhs(lhs_t, rhs)
    expected = torch.matmul(lhs_t.t(), rhs)

    assert torch.allclose(output, expected, atol=atol)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA not available")
        exit(0)

    m, n, k = 512, 512, 512
    dtype = torch.float16

    lhs = torch.randn((m, k), dtype=dtype, device="cuda")
    rhs = torch.randn((k, n), dtype=dtype, device="cuda")
    lhs_t = lhs.t().contiguous().t()  # force non-contiguous with stride (1, m)

    # Contiguous case
    ms_contiguous = benchmark(matmul.matmul, lhs, rhs)

    # Transposed case
    ms_transposed = benchmark(transposed_matmul_lhs, lhs_t, rhs)

    print(f"Contiguous:  {ms_contiguous:.3f}ms")
    print(f"Transposed:  {ms_transposed:.3f}ms")
    print(f"Overhead:    {(ms_transposed / ms_contiguous - 1) * 100:.1f}%")
