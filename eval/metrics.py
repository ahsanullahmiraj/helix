"""Scoring against ground truth. Never imported by src/grn_agent.

Reads a run folder (tables/cells.csv, tables/tf_drivers*.csv, run_meta.json,
trace.jsonl) and eval/ground_truth_<dataset>.yaml, and returns one flat dict of
metrics. Outcome metrics use ground truth; process metrics use the trace and run_meta.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from grn_agent.faults import FAULTS

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent


@cache
def ground_truth(dataset: str) -> dict[str, Any]:
    return yaml.safe_load((EVAL_DIR / f"ground_truth_{dataset}.yaml").read_text())


@cache
def true_labels(dataset: str) -> pd.Series:
    gt = ground_truth(dataset)
    a = ad.read_h5ad(PROJECT_ROOT / gt["raw_file"], backed="r")
    s = a.obs[gt["label_column"]].astype(str).copy()
    s.index = a.obs_names.astype(str)
    a.file.close()
    return s


def _inverse_label_map(gt: dict[str, Any]) -> dict[str, str]:
    """true label -> knowledge cell-type name."""
    return {lab: kt for kt, labs in gt["label_map"].items() for lab in labs}


def _stage(gt: dict[str, Any]) -> dict[str, int]:
    return {lab: i for i, group in enumerate(gt["lineage_order"]) for lab in group}


def _base(name: str) -> str:
    return re.sub(r"_\d+$", "", str(name))


def _latest(paths: list[Path]) -> Path | None:
    """Latest attempt of an artifact file: name.csv, name-2.csv, name-3.csv ..."""

    def attempt(p: Path) -> int:
        m = re.search(r"-(\d+)$", p.stem)
        return int(m.group(1)) if m else 1

    return max(paths, key=attempt) if paths else None


def _trace(run_dir: Path) -> list[dict[str, Any]]:
    f = run_dir / "trace.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


# ---- outcome metrics (ground truth) -----------------------------------------------------
def terminal_identity(cells: pd.DataFrame, truth: pd.Series, inv: dict[str, str]) -> dict[str, str]:
    """Map each found terminal state to the knowledge type of the majority of its cells."""
    out = {}
    if "terminal_state" not in cells:
        return out
    ts = cells["terminal_state"].dropna()
    for state, idx in ts.groupby(ts).groups.items():
        labs = truth.reindex(idx).dropna().map(inv).dropna()
        out[str(state)] = labs.value_counts().idxmax() if len(labs) else "unknown"
    return out


def driver_fate(state: str, fates: set[str]) -> str | None:
    """Name of a terminal state in the driver table.

    Usually identical. When the agent sets terminal states by cell type, CellRank labels
    the cells "Erythroid_1, Erythroid_2" (merged macrostates) or "Monocyte_1", while
    compute_fates names the fate column by its cell type ("Erythroid", "Monocyte").
    """
    if state in fates:
        return state
    base = {_base(p.strip()) for p in re.split(r",| or ", str(state))}
    match = sorted(base & fates)
    return match[0] if len(match) == 1 else None


def driver_recall(
    drivers: pd.DataFrame, fate_type: dict[str, str], gt: dict[str, Any], k: int
) -> dict[str, float]:
    """Recall@k of literature drivers per branch; branch without a matching fate scores 0."""
    common = [d["tf"] for d in gt["drivers"].get("common", [])]
    names = set(drivers["fate"])
    out = {}
    for branch, items in gt["drivers"].items():
        if branch == "common" or not items:
            continue
        lit = set([d["tf"] for d in items] + common)
        fates = [f for f, t in fate_type.items() if t == branch]
        best = 0.0
        for f in fates:
            name = driver_fate(f, names)
            top = set(
                drivers[drivers["fate"] == name].sort_values("rho", ascending=False).head(k)["tf"]
            )
            best = max(best, len(lit & top) / len(lit))
        out[branch] = best
    return out


def outcome_metrics(run_dir: Path, dataset: str, ks: tuple[int, ...] = (10, 25)) -> dict[str, Any]:
    gt = ground_truth(dataset)
    truth = true_labels(dataset)
    inv = _inverse_label_map(gt)
    m: dict[str, Any] = {}
    cells_f = run_dir / "tables" / "cells.csv"
    if not cells_f.exists():
        return m
    cells = pd.read_csv(cells_f, index_col="cell_id")
    cells.index = cells.index.astype(str)
    t = truth.reindex(cells.index)
    m["n_cells"] = len(cells)
    m["frac_cells_kept"] = len(cells) / len(truth)
    # Fraction of each true population that survived QC (minimum over populations).
    kept = truth.index.isin(cells.index)
    per_pop = pd.Series(kept, index=truth.index).groupby(truth).mean()
    m["min_population_kept"] = float(per_pop.min())
    m["min_population_kept_label"] = str(per_pop.idxmin())

    if "leiden" in cells:
        ok = cells["leiden"].notna() & t.notna()
        m["ari"] = adjusted_rand_score(t[ok], cells.loc[ok, "leiden"].astype(str))
        m["nmi"] = normalized_mutual_info_score(t[ok], cells.loc[ok, "leiden"].astype(str))
    if "cell_type" in cells:
        expected = t.map(inv)
        ok = expected.notna() & cells["cell_type"].notna()
        m["annotation_accuracy"] = float((cells.loc[ok, "cell_type"] == expected[ok]).mean())
    if "pseudotime" in cells:
        stage = t.map(_stage(gt))
        ok = stage.notna() & cells["pseudotime"].notna()
        rho = spearmanr(cells.loc[ok, "pseudotime"], stage[ok]).statistic
        m["direction_rho"] = float(rho)
        m["direction_correct"] = bool(rho > 0)

    fate_type = terminal_identity(cells, truth, inv)
    found = set(fate_type.values())
    expected_terminal = gt["terminal_states"]
    optional = set(gt.get("terminal_states_optional", []))
    if "terminal_state" in cells:
        m["n_terminal_states"] = len(fate_type)
        m["terminal_recovery"] = len(found & set(expected_terminal)) / len(expected_terminal)
        m["terminal_spurious"] = sum(
            1 for v in fate_type.values() if v not in set(expected_terminal) | optional
        )
        m["terminal_types_found"] = ";".join(sorted(found))

    drv = _latest(sorted((run_dir / "tables").glob("tf_drivers*.csv")))
    if drv is not None and fate_type:
        drivers = pd.read_csv(drv)
        n_tfs = drivers["tf"].nunique()
        for k in ks:
            rec = driver_recall(drivers, fate_type, gt, k)
            m[f"driver_recall@{k}"] = float(np.mean(list(rec.values()))) if rec else np.nan
            m[f"driver_recall@{k}_random"] = k / n_tfs  # expected recall of a random ranking
            for b, v in rec.items():
                m[f"driver_recall@{k}_{b}"] = v
        m["n_tfs_tested"] = n_tfs
    return m


# ---- process metrics (trace and run_meta only) ------------------------------------------
def process_metrics(run_dir: Path) -> dict[str, Any]:
    meta = json.loads((run_dir / "run_meta.json").read_text())
    trace = _trace(run_dir)
    llm = meta.get("llm", {})
    m: dict[str, Any] = {
        "run_id": run_dir.name,
        "condition": meta.get("condition", "").split("_")[0],
        "dataset": meta.get("dataset"),
        "fault": meta.get("fault") or "clean",
        "status": meta.get("status"),
        "completed": meta.get("status") == "completed",
        "retries": meta.get("total_retries", 0),
        "weak_steps": ";".join(meta.get("weak_steps", []) or []),
        "llm_calls": llm.get("calls", 0),
        "prompt_tokens": llm.get("prompt_tokens", 0),
        "completion_tokens": llm.get("completion_tokens", 0),
        "cost_usd": llm.get("cost_usd", 0.0),
        "seconds": meta.get("seconds_total"),
        "checks_failed": sum(1 for e in trace if e["event"] == "check" and not e["passed"]),
        # LLM reliability: outputs rejected by validation, executor fallbacks, call latency
        "llm_invalid_outputs": sum(1 for e in trace if e["event"] == "llm_invalid_output"),
        "executor_fallbacks": sum(1 for e in trace if e["event"] == "executor_fallback"),
        "llm_latency_mean": float(np.mean(lat))
        if (lat := [e["latency_s"] for e in trace if e["event"] == "llm_call"])
        else np.nan,
        "model": meta.get("model"),
    }
    # A run only counts as completed when every tool's last execution succeeded:
    # C2 never acts on failures, so its graph can reach the end with broken steps.
    last: dict[str, str] = {}
    for e in trace:
        if e["event"] in ("tool_call", "tool_error") and e.get("tool"):
            last[e["tool"]] = e["event"]
    m["steps_failed"] = sum(1 for v in last.values() if v == "tool_error")
    m["completed"] = bool(m["status"] == "completed" and m["steps_failed"] == 0)
    fault = meta.get("fault")
    if not fault:
        return m
    f = FAULTS[fault]
    injected = f.forced_params(m["dataset"])
    calls = [s for s in meta.get("steps", []) if s["tool"] == f.step]
    final = calls[-1]["params"] if calls else {}
    m["fault_param_corrected"] = bool(final) and any(final.get(k) != v for k, v in injected.items())
    if m["condition"] == "C1":
        m["fault_detected"] = np.nan  # no checks in the fixed pipeline
    else:
        # A check failed between the injection and the next re-run of the faulted step.
        seen, detected = False, False
        for e in trace:
            if e["event"] == "fault_injected":
                seen = True
            elif seen and e["event"] == "check" and not e["passed"]:
                detected = True
                break
            elif (
                seen
                and e["event"] == "tool_call"
                and e.get("tool") == f.step
                and e.get("attempt", 1) > 1
            ):
                break
        m["fault_detected"] = detected
    m["fault_recovered"] = bool(
        m["fault_param_corrected"] and m["completed"] and f.step not in m["weak_steps"]
    )
    return m


def run_metrics(run_dir: Path, ks: tuple[int, ...] = (10, 25)) -> dict[str, Any]:
    p = process_metrics(run_dir)
    return {**p, **outcome_metrics(run_dir, p["dataset"], ks)}
