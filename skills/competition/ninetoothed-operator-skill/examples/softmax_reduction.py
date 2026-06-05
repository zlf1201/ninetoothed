#!/usr/bin/env python3
"""Softmax reduction operator — complete example.

Demonstrates:
- @ninetoothed.jit with 2D tile (1, BLOCK_SIZE)
- constexpr BLOCK_SIZE passed at call time
- ntl.max and ntl.sum for reduction
- Tensor(ndim, other=float("-inf")) for out-of-bounds fill
- Row-wise reduction pattern

Usage:
    python examples/softmax_reduction.py
    python -m pytest examples/softmax_reduction.py -v
"""

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor
from tests.utils import get_available_devices

BLOCK_SIZE = Symbol("BLOCK_SIZE", constexpr=True)


def softmax(input):
    """Apply softmax along the last dimension."""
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


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32,))
@pytest.mark.parametrize(
    "batch,hidden",
    [(1, 64), (32, 768), (128, 4096)],
)
def test_softmax(batch, hidden, dtype, device):
    """Test softmax correctness against PyTorch reference."""
    input = torch.randn((batch, hidden), dtype=dtype, device=device)
    output = softmax(input)
    expected = torch.softmax(input, dim=-1)
    assert torch.allclose(output, expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    if torch.cuda.is_available():
        input = torch.randn((32, 768), dtype=torch.float32, device="cuda")
        output = softmax(input)
        expected = torch.softmax(input, dim=-1)
        print(f"Softmax test: {'PASS' if torch.allclose(output, expected, atol=1e-5) else 'FAIL'}")
    else:
        print("CUDA not available")
