"""Evaluator checks and reporter helpers (pure functions, no data, no LLM)."""

from __future__ import annotations

import pytest

from grn_agent.agents.reporter import PLACEHOLDER, driver_table, evaluator_log, uncited_lines
from grn_agent.checks import CheckContext, run_check

CX = CheckContext(
    roles={"Ductal": "progenitor", "EP": "intermediate", "Alpha": "terminal", "Beta": "terminal"},
    expected_terminal=["Alpha", "Beta"],
)


@pytest.mark.parametrize(
    ("summary", "passed"),
    [
        ({"frac_cells_kept": 0.95, "marker_populations_lost": []}, True),
        ({"frac_cells_kept": 0.30, "marker_populations_lost": []}, False),
        ({"frac_cells_kept": 0.90, "marker_populations_lost": ["Delta"]}, False),
    ],
)
def test_qc(summary, passed):
    assert run_check("qc_filter", summary, CX).passed is passed


@pytest.mark.parametrize(
    ("summary", "passed", "text"),
    [
        ({"n_clusters": 12, "silhouette_pca": 0.2, "min_cluster_size": 30}, True, ""),
        ({"n_clusters": 2, "silhouette_pca": 0.4, "min_cluster_size": 900}, False, "too low"),
        ({"n_clusters": 60, "silhouette_pca": 0.1, "min_cluster_size": 12}, False, "too high"),
        ({"n_clusters": 20, "silhouette_pca": 0.1, "min_cluster_size": 3}, True, ""),
        ({"n_clusters": 10, "silhouette_pca": 0.01, "min_cluster_size": 50}, False, "silhouette"),
    ],
)
def test_clusters(summary, passed, text):
    r = run_check("cluster_leiden", summary, CX)
    assert r.passed is passed and text in " ".join(r.failures)


def test_annotation():
    ok = {
        "types_not_assigned_common": [],
        "types_assigned": ["Alpha"],
        "marker_separation": {"Alpha": 2},
    }
    assert run_check("annotate_markers", ok, CX).passed
    miss = {**ok, "types_not_assigned_common": ["Beta"]}
    assert "resolution" in run_check("annotate_markers", miss, CX).failures[0]
    weak = {**ok, "marker_separation": {"Alpha": 0.2}}
    assert not run_check("annotate_markers", weak, CX).passed


def test_pseudotime_direction():
    good = {
        "spearman_pseudotime_vs_progenitor_score": -0.7,
        "spearman_pseudotime_vs_terminal_score": 0.5,
    }
    bad = {
        "spearman_pseudotime_vs_progenitor_score": 0.7,
        "spearman_pseudotime_vs_terminal_score": -0.5,
    }
    assert run_check("compute_pseudotime", good, CX).passed
    r = run_check("compute_pseudotime", bad, CX)
    assert not r.passed and "reversed" in r.failures[0] and len(r.failures) == 2


def test_fates():
    ok = {"terminal_states": ["Alpha", "Beta_1", "Beta_2"], "fate_entropy_mean_nonterminal": 0.3}
    r = run_check("compute_fates", ok, CX)
    assert r.passed and r.metrics["split"] == ["Beta"]  # split is a note, not a failure
    r = run_check(
        "compute_fates",
        {"terminal_states": ["Alpha", "Ductal_3"], "fate_entropy_mean_nonterminal": 0.3},
        CX,
    )
    assert (
        not r.passed
        and r.metrics["missing"] == ["Beta"]
        and r.metrics["nonterminal_role"] == ["Ductal"]
    )
    r = run_check(
        "compute_fates", {"terminal_states": ["Beta"], "fate_entropy_mean_nonterminal": 0.0}, CX
    )
    assert "at least 2" in r.failures[0]
    r = run_check(
        "compute_fates",
        {"terminal_states": ["Alpha", "Beta"], "fate_entropy_mean_nonterminal": 0.95},
        CX,
    )
    assert "uniform" in r.failures[0]


def test_tf_drivers_weak_not_diagnosed():
    r = run_check("tf_drivers", {"n_significant_by_fate": {"Alpha": 10, "Beta": 1}}, CX)
    assert not r.passed and r.on_fail == "weak"
    assert run_check("tf_drivers", {"n_significant_by_fate": {"Alpha": 10}}, CX).passed


def test_tool_error_always_fails():
    r = run_check("embed", {"error": "boom"}, CX)
    assert not r.passed and r.on_fail == "diagnose"


def test_uncited_lines():
    body = (
        "## Branches\n"
        "Three terminal states were found [met:compute_fates].\n"
        "Alpha has 234 cells.\n"
        "| a | b |\n|---|---|\n"
        f"{PLACEHOLDER}\n"
        "Correlation is not causation.\n"
    )
    assert uncited_lines(body) == ["Alpha has 234 cells."]
    # a number inside an artifact id alone is not a claim
    assert uncited_lines("See [met:compute_pseudotime-2].") == []


def test_driver_table_and_log():
    state = {
        "results": {
            "tf_drivers": {
                "top_drivers_by_fate": {"Beta": [{"tf": "Pdx1", "rho": 0.51, "fdr": 1e-9}], "Alpha": []},
                "fdr": 0.05,
                "min_corr": 0.1,
            }
        },
        "artifacts": {"tf_drivers": ["met:tf_drivers", "tab:tf_drivers"]},
        "weak_steps": [],
        "history": [
            {"type": "check", "step": "s", "attempt": 1, "passed": False, "failures": ["x|y"], "artifacts": ["met:s"]},
            {"type": "verdict", "step": "s", "attempt": 1, "action": "retry", "target_step": "s",
             "new_params": {"a": 1}, "diagnosis": "d"},
            {"type": "check", "step": "s", "attempt": 2, "passed": True, "failures": [], "artifacts": ["met:s-2"]},
        ],
    }  # fmt: skip
    t = driver_table(state)
    assert "| Beta | 1 | Pdx1 | 0.510 | 1.0e-09 | [tab:tf_drivers] |" in t
    assert "| Alpha | - | none significant |" in t
    assert uncited_lines(t) == []
    log = evaluator_log(state)
    assert "check failed" in log and "decision" in log and "after correction" in log
    assert "x/y" in log  # pipes escaped


def test_small_cluster_is_note_not_failure():
    r = run_check(
        "cluster_leiden", {"n_clusters": 20, "silhouette_pca": 0.1, "min_cluster_size": 3}, CX
    )
    assert r.passed and "smallest cluster" in r.notes[0]
