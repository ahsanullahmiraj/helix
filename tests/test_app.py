"""Demo app: trace formatting and UI construction (no server, no LLM)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("demo_app", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rows_for_fault_retry_episode(app):
    update = {
        "history": [
            {"type": "execute", "step": "compute_pseudotime", "attempt": 1,
             "params": {"root": "Beta"}, "fault_injected": True, "error": None},
            {"type": "check", "step": "compute_pseudotime", "attempt": 1, "passed": False,
             "failures": ["trajectory looks reversed"], "notes": []},
            {"type": "verdict", "step": "compute_pseudotime", "attempt": 1, "action": "retry",
             "target_step": "compute_pseudotime", "new_params": {"root": "Ductal"},
             "diagnosis": "root <is> terminal"},
        ]
    }  # fmt: skip
    rows = app.rows_for("executor", update)
    assert [r[0] for r in rows] == ["fault", "fail", "decision"]
    assert "[fault injected]" in rows[0][4] and rows[2][3] == "RETRY"
    html = app.render_trace(rows)
    assert "&lt;is&gt;" in html  # LLM text is escaped
    assert html.count("<tr class=") == 3


def test_build_ui(app):
    demo = app.build()
    assert demo is not None


def test_agent_version_stable():
    from grn_agent.graph import agent_version

    assert agent_version() == agent_version() and len(agent_version()) == 10


def test_fault_labels_cover_all_faults(app):
    from grn_agent.faults import FAULTS

    assert set(app.FAULT_LABELS.values()) == {app.NO_FAULT, *FAULTS}
