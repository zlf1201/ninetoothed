# Diagnosis Plan: Redundant Mask Expressions in Generated Triton Source

## Diagnosis Goal

**Problem**: The `_BinOpSimplifier` in `generation.py` only simplifies multiplication by 1 (`1 * x → x`), but does NOT simplify bitwise AND by True (`True & expr → expr`). This causes every generated Triton kernel to contain redundant mask expressions like `(0 >= 0)` that are always True but still present in the compiled code.

**Impact**: Every `tl.load()` and `tl.store()` call gets a mask expression with unnecessary terms. For a 1D tiled tensor, the mask becomes:
```python
mask = True & (0 < size) & (0 >= 0)  # (0 >= 0) is always True
```
instead of the optimal:
```python
mask = (0 < size)
```

**Scope**: This affects ALL NineToothed kernels (elementwise, reduction, matmul, etc.) since mask generation is in the shared `CodeGenerator._generate_offsets_and_mask()` path.

## Root Cause

In `generation.py`, `_BinOpSimplifier.visit_BinOp()` (line 1117-1131) only handles `ast.Mult`:
```python
if isinstance(node.op, ast.Mult):
    if left == 1: return node.right
    if right == 1: return node.left
```

But masks are built using `Symbol.__and__` which creates `ast.BinOp(op=ast.BitAnd())`. The chain `True & (x < size) & (x >= 0)` is never simplified.

## Fix

Extend `_BinOpSimplifier` to handle `ast.BitAnd`:
- `True & expr → expr`
- `expr & True → expr`

This is a 6-line patch in `generation.py`.

## Deliverables

1. **Diagnostic script** (`diagnose_mask_redundancy.py`): Generates Triton source for multiple kernel types, analyzes mask complexity before/after the fix, and runs benchmarks.
2. **Minimal patch**: Add `BitAnd` simplification to `_BinOpSimplifier`.
3. **Verification**: Run existing tests to confirm no regressions.

## Verification

- `pytest tests/ -x` — all existing tests pass
- Diagnostic script shows reduced mask complexity in generated source
- Benchmark shows no performance regression
