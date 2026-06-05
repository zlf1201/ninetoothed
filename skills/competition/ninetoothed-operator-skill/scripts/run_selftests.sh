#!/usr/bin/env bash
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$SKILL_DIR/../../.." && pwd)"

cd "$REPO_DIR"

echo "=========================================="
echo "NineToothed Operator Skill Selftest"
echo "=========================================="
echo "Skill dir: $SKILL_DIR"
echo "Repo dir:  $REPO_DIR"
echo

echo "--- 1. Package integrity ---"
python -m pytest "$SKILL_DIR/tests/test_skill_validity.py" -v

echo
echo "--- 2. Python syntax check for examples/scripts ---"
python -m py_compile \
  "$SKILL_DIR/examples/gelu_elementwise.py" \
  "$SKILL_DIR/examples/softmax_reduction.py" \
  "$SKILL_DIR/examples/transposed_matmul.py" \
  "$SKILL_DIR/scripts/benchmark.py" \
  "$SKILL_DIR/scripts/verify_generated_source.py"

echo
echo "--- 3. Submission files exist and are non-empty ---"
test -s "$SKILL_DIR/submission/REPORT.md"
test -s "$SKILL_DIR/submission/selftest/task1_gelu_elementwise.md"
test -s "$SKILL_DIR/submission/selftest/task2_layernorm_reduction.md"
test -s "$SKILL_DIR/submission/selftest/task3_transposed_matmul.md"
test -s "$SKILL_DIR/submission/selftest/task4_mask_optimization_benchmark.md"

echo
echo "Selftest passed."
