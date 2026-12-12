"""Hard rule 2: no module under src/grn_agent/ may import or open anything in eval/."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "grn_agent"
FORBIDDEN_STRINGS = ("eval/", "eval\\", "ground_truth")


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [f"import {a.name}" for a in node.names if a.name.split(".")[0] == "eval"]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "eval":
                out.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if v == "eval" or any(s in v for s in FORBIDDEN_STRINGS):
                out.append(f"string {v[:60]!r} (line {node.lineno})")
    return out


def test_source_files_exist():
    assert len(list(SRC.rglob("*.py"))) > 10


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")), ids=lambda p: p.name)
def test_no_static_eval_reference(path: Path):
    assert _violations(path) == [], f"{path.relative_to(SRC.parent)} references eval/"


def test_scanner_detects_violation(tmp_path: Path):
    bad = tmp_path / "bad.py"
    bad.write_text("import eval.metrics\nopen('eval/ground_truth_pancreas.yaml')\n")
    assert len(_violations(bad)) == 2


def test_pipeline_opens_nothing_in_eval(pancreas_run, paul15_run, eval_opens):
    assert eval_opens == [], f"files opened under eval/: {eval_opens}"


def test_audit_guard_works(eval_opens, tmp_path):
    """The guard itself must catch an open() under eval/."""
    from tests import conftest

    conftest._guard_active = True
    try:
        with open(conftest.EVAL_DIR / "ground_truth_pancreas.yaml"):
            pass
    finally:
        conftest._guard_active = False
    assert eval_opens, "audit hook did not record the open"
    eval_opens.clear()
