"""Deterministic evaluator checks, one function per step. No ground truth is used.

Each check takes the step's tool summary, its thresholds and a CheckContext (marker
roles and the planner's expectations), and returns a CheckResult. Steps without a
check pass unless the tool raised an error.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import yaml

from grn_agent.config import THRESHOLDS_FILE


@dataclass
class CheckResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    on_fail: str = "diagnose"  # "diagnose" (LLM evaluator) or "weak" (flag and continue)
    notes: list[str] = field(default_factory=list)


@dataclass
class CheckContext:
    """Agent-visible information the checks may use (never ground truth)."""

    roles: dict[str, str] = field(default_factory=dict)  # cell type -> role
    abundance: dict[str, str] = field(default_factory=dict)  # cell type -> common/rare
    expected_terminal: list[str] = field(default_factory=list)  # from the planner


@cache
def thresholds() -> dict[str, Any]:
    return yaml.safe_load(THRESHOLDS_FILE.read_text())


def _base(state: str) -> str:
    return re.sub(r"_\d+$", "", state)


# ---- per-step checks -------------------------------------------------------------------
def check_qc(s: dict, th: dict, cx: CheckContext) -> CheckResult:
    frac = s.get("frac_cells_kept")
    lost = s.get("marker_populations_lost", [])
    f = []
    if frac is not None and not th["min_frac_cells_kept"] <= frac <= th["max_frac_cells_kept"]:
        f.append(
            f"fraction of cells kept {frac:.2f} outside [{th['min_frac_cells_kept']}, "
            f"{th['max_frac_cells_kept']}]: QC is too strict"
        )
    if th.get("forbid_lost_populations") and lost:
        f.append(f"marker-defined populations removed entirely by QC: {lost}")
    return CheckResult(not f, f, {"frac_cells_kept": frac, "populations_lost": lost})


def check_clusters(s: dict, th: dict, cx: CheckContext) -> CheckResult:
    n, sil, mn = s.get("n_clusters"), s.get("silhouette_pca"), s.get("min_cluster_size")
    f, notes = [], []
    if n is not None and n < th["min_clusters"]:
        f.append(f"only {n} clusters (< {th['min_clusters']}): resolution too low")
    if n is not None and n > th["max_clusters"]:
        f.append(f"{n} clusters (> {th['max_clusters']}): resolution too high")
    if mn is not None and n and n > 1 and mn < th["min_cluster_size"]:
        notes.append(f"smallest cluster has {mn} cells (< {th['min_cluster_size']})")
    if sil is not None and sil < th["min_silhouette"]:
        f.append(f"silhouette {sil:.3f} < {th['min_silhouette']}: clusters poorly separated")
    m = {
        "n_clusters": n,
        "silhouette": sil,
        "min_cluster_size": mn,
        "resolution": s.get("resolution"),
    }
    return CheckResult(not f, f, m, notes=notes)


def check_annotation(s: dict, th: dict, cx: CheckContext) -> CheckResult:
    missing = s.get("types_not_assigned_common", [])
    sep = s.get("marker_separation", {})
    assigned = set(s.get("types_assigned", []))
    weak_sep = {
        k: round(v, 2) for k, v in sep.items() if k in assigned and v < th["min_marker_separation"]
    }
    f = []
    if th.get("require_common_types") and missing:
        f.append(
            f"expected cell types not assigned to any cluster: {missing} "
            "(often clusters too coarse; a higher Leiden resolution can separate them)"
        )
    if weak_sep:
        f.append(f"marker sets barely separate clusters: {weak_sep}")
    m = {"types_assigned": sorted(assigned), "types_missing": missing, "weak_separation": weak_sep}
    return CheckResult(not f, f, m)


def check_pseudotime(s: dict, th: dict, cx: CheckContext) -> CheckResult:
    """Direction: pseudotime must fall with progenitor markers and rise with terminal ones."""
    rp = s.get("spearman_pseudotime_vs_progenitor_score")
    rt = s.get("spearman_pseudotime_vs_terminal_score")
    metrics = {"rho_progenitor": rp, "rho_terminal": rt, "root": s.get("root")}
    f = []
    if rp is None or rt is None:
        f.append("direction metrics missing (no marker scores)")
    else:
        if rp >= th["max_rho_progenitor"]:
            f.append(
                f"pseudotime increases with progenitor-marker score (rho={rp:.2f}, "
                f"must be < {th['max_rho_progenitor']}): trajectory looks reversed"
            )
        if rt <= th["min_rho_terminal"]:
            f.append(
                f"pseudotime does not increase with terminal-marker score (rho={rt:.2f}, "
                f"must be > {th['min_rho_terminal']})"
            )
    return CheckResult(not f, f, metrics)


def check_fates(s: dict, th: dict, cx: CheckContext) -> CheckResult:
    states = s.get("terminal_states", [])
    found = {_base(x) for x in states}
    expected = set(cx.expected_terminal)
    missing = sorted(expected - found)
    wrong_role = sorted(t for t in found if cx.roles.get(t) in ("progenitor", "intermediate"))
    unexpected = sorted(found - expected - set(wrong_role))
    dup = sorted({_base(x) for x in states if sum(_base(y) == _base(x) for y in states) > 1})
    ent = s.get("fate_entropy_mean_nonterminal")
    f, notes = [], []
    if len(states) < th["min_terminal_states"]:
        f.append(
            f"only {len(states)} terminal state(s); at least {th['min_terminal_states']} needed"
        )
    if th.get("require_expected_terminal") and missing:
        f.append(
            f"expected terminal states not found: {missing} (found {sorted(found)}). More "
            "macrostates, or naming terminal_states explicitly, can recover them"
        )
    if th.get("forbid_nonterminal_roles") and wrong_role:
        f.append(
            f"populations with role progenitor/intermediate called terminal: {wrong_role}. "
            "Setting terminal_states explicitly avoids this"
        )
    if ent is not None and ent > th["max_mean_fate_entropy"]:
        f.append(
            f"fate probabilities nearly uniform (mean entropy {ent:.2f} > {th['max_mean_fate_entropy']})"
        )
    if unexpected:
        notes.append(f"terminal states not in the plan's expectation: {unexpected}")
    if dup:
        notes.append(f"cell types split into several terminal macrostates: {dup}")
    m = {
        "terminal_states": states,
        "expected": sorted(expected),
        "missing": missing,
        "nonterminal_role": wrong_role,
        "unexpected": unexpected,
        "split": dup,
        "mean_fate_entropy": ent,
        "n_macrostates_used": s.get("n_macrostates_used"),
    }
    return CheckResult(not f, f, m, notes=notes)


def check_tf_activity(s: dict, th: dict, cx: CheckContext) -> CheckResult:
    n = s.get("n_tfs_scored", 0)
    f = [] if n >= th["min_tfs_scored"] else [f"only {n} TFs scored (< {th['min_tfs_scored']})"]
    return CheckResult(not f, f, {"n_tfs_scored": n})


def check_tf_drivers(s: dict, th: dict, cx: CheckContext) -> CheckResult:
    k = th["min_drivers_per_fate"]
    counts = s.get("n_significant_by_fate", {})
    weak = {fate: n for fate, n in counts.items() if n < k}
    f = [f"fates with fewer than {k} significant drivers: {weak}"] if weak else []
    return CheckResult(
        not f, f, {"n_significant_by_fate": counts}, on_fail=th.get("on_fail", "diagnose")
    )


CHECKS: dict[str, Callable[[dict, dict, CheckContext], CheckResult]] = {
    "qc_filter": check_qc,
    "cluster_leiden": check_clusters,
    "annotate_markers": check_annotation,
    "compute_pseudotime": check_pseudotime,
    "compute_fates": check_fates,
    "tf_activity": check_tf_activity,
    "tf_drivers": check_tf_drivers,
}


def run_check(step: str, summary: dict[str, Any], cx: CheckContext | None = None) -> CheckResult:
    if "error" in summary:
        return CheckResult(False, [f"tool error: {summary['error']}"], {})
    fn = CHECKS.get(step)
    if fn is None:
        return CheckResult(True, [], {})
    th = thresholds().get(step, {})
    res = fn(summary, th, cx or CheckContext())
    res.on_fail = th.get("on_fail", res.on_fail)
    return res
