#!/usr/bin/env python3
"""GELU elementwise operator — complete example.

Demonstrates:
- @ninetoothed.jit inline pattern
- Symbol("BLOCK_SIZE", meta=True) for auto-tuning
- ntl.exp for exponential
- 1D tile pattern for elementwise ops
- Correctness test with PyTorch reference

Usage:
    python examples/gelu_elementwise.py
    python -m pytest examples/gelu_elementwise.py -v
"""

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor
from tests.utils import get_available_devices

BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)


def gelu(input):
    """Apply GELU activation using sigmoid approximation."""
    @ninetoothed.jit
    def gelu_kernel(
        input: Tensor(1).tile((BLOCK_SIZE,)),
        output: Tensor(1).tile((BLOCK_SIZE,)),
    ):
        x = input
        # GELU sigmoid approximation: x * sigmoid(1.702 * x)
        output = x * (1.0 / (1.0 + ntl.exp(-1.702 * x)))

    output = torch.empty_like(input)
    gelu_kernel(input, output)
    return output


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32,))
@pytest.mark.parametrize("size", (1024, 98432))
def test_gelu(size, dtype, device):
    """Test GELU correctness against PyTorch reference."""
    input = torch.randn(size, dtype=dtype, device=device)
    output = gelu(input)
    expected = input * torch.sigmoid(1.702 * input)
    assert torch.allclose(output, expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    if torch.cuda.is_available():
        input = torch.randn(1024, dtype=torch.float32, device="cuda")
        output = gelu(input)
        expected = input * torch.sigmoid(1.702 * input)
        print(f"GELU test: {'PASS' if torch.allclose(output, expected, atol=1e-5) else 'FAIL'}")
    else:
        print("CUDA not available")
