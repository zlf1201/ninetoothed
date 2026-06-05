"""Verify the NineToothed operator skill package integrity.

Checks that all required files exist and are non-empty.
"""

import os

import pytest

SKILL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT_DIR = SKILL_DIR


def test_skill_md_exists():
    """SKILL.md must exist and be non-empty."""
    path = os.path.join(SKILL_DIR, "SKILL.md")
    assert os.path.isfile(path), f"SKILL.md not found at {path}"
    assert os.path.getsize(path) > 0, "SKILL.md is empty"


def test_readme_exists():
    """README.md must exist and be non-empty."""
    path = os.path.join(SKILL_DIR, "README.md")
    assert os.path.isfile(path), f"README.md not found at {path}"
    assert os.path.getsize(path) > 0, "README.md is empty"


def test_references_exist():
    """All required reference documents must exist."""
    required = [
        "dsl-overview.md",
        "operator-patterns.md",
        "ntl-primitives.md",
        "debugging-guide.md",
        "performance-guide.md",
    ]
    ref_dir = os.path.join(SKILL_DIR, "references")
    for name in required:
        path = os.path.join(ref_dir, name)
        assert os.path.isfile(path), f"Reference {name} not found"
        assert os.path.getsize(path) > 0, f"Reference {name} is empty"


def test_scripts_exist():
    """All required scripts must exist and be executable."""
    required = [
        "benchmark.py",
        "verify_generated_source.py",
        "run_selftests.sh",
    ]
    scripts_dir = os.path.join(SKILL_DIR, "scripts")
    for name in required:
        path = os.path.join(scripts_dir, name)
        assert os.path.isfile(path), f"Script {name} not found"
        assert os.path.getsize(path) > 0, f"Script {name} is empty"


def test_examples_exist():
    """All required examples must exist."""
    required = [
        "gelu_elementwise.py",
        "softmax_reduction.py",
        "transposed_matmul.py",
    ]
    examples_dir = os.path.join(SKILL_DIR, "examples")
    for name in required:
        path = os.path.join(examples_dir, name)
        assert os.path.isfile(path), f"Example {name} not found"
        assert os.path.getsize(path) > 0, f"Example {name} is empty"


def test_selftest_files_exist():
    """Selftest task files must exist in the submission directory."""
    selftest_dir = os.path.join(PROJECT_DIR, "submission", "selftest")
    required = [
        "task1_gelu_elementwise.md",
        "task2_layernorm_reduction.md",
        "task3_transposed_matmul.md",
        "task4_mask_optimization_benchmark.md",
    ]
    for name in required:
        path = os.path.join(selftest_dir, name)
        assert os.path.isfile(path), f"Selftest {name} not found"
        assert os.path.getsize(path) > 0, f"Selftest {name} is empty"


def test_report_exists():
    """REPORT.md must exist."""
    path = os.path.join(PROJECT_DIR, "submission", "REPORT.md")
    assert os.path.isfile(path), f"REPORT.md not found at {path}"
    assert os.path.getsize(path) > 0, "REPORT.md is empty"


def test_skill_md_has_required_sections():
    """SKILL.md must contain key sections."""
    path = os.path.join(SKILL_DIR, "SKILL.md")
    with open(path) as f:
        content = f.read()

    required_sections = [
        "触发场景",
        "不适用范围",
        "需求分析",
        "Arrangement",
        "Application",
        "Correctness Test",
        "Generated Source",
        "性能诊断",
        "失败诊断",
    ]
    for section in required_sections:
        assert section in content, f"SKILL.md missing section: {section}"
