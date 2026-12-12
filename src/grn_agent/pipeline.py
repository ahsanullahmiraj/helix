"""Fixed pipeline (baseline C1): every tool once, with default parameters, no LLM.

Only two choices are rule-based, because a tool cannot run without them:
- pseudotime method and fate kernel: 'velocity' if spliced/unspliced layers exist,
  otherwise 'dpt' with the pseudotime kernel;
- root: the first cell type with role 'progenitor' in knowledge/markers_<dataset>.yaml.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from grn_agent.config import RUNS_DIR, SEED
from grn_agent.knowledge import load_markers
from grn_agent.tools.base import RunContext, ToolResult, jsonable
from grn_agent.tools.registry import run_tool

PACKAGES = ["scanpy", "anndata", "scvelo", "cellrank", "decoupler", "networkx", "numpy"]


def write_cells_table(ctx: RunContext) -> Path | None:
    """Per-cell results (cluster, cell type, pseudotime, fates), keyed by cell id for scoring."""
    if ctx.adata is None:
        return None
    a = ctx.adata
    cols = [
        c
        for c in ("leiden", "cell_type", "pseudotime", "macrostate", "terminal_state")
        if c in a.obs
    ]
    df = a.obs[cols].copy()
    if "fate_probs" in a.obsm:
        for i, name in enumerate(a.uns["fate_names"]):
            df[f"fate_{name}"] = np.asarray(a.obsm["fate_probs"])[:, i]
    df.index.name = "cell_id"
    path = ctx.run_dir / "tables" / "cells.csv"
    df.to_csv(path)
    return path


def write_run_meta(ctx: RunContext, extra: dict[str, Any]) -> None:
    meta = {
        "run_id": ctx.run_id,
        "dataset": ctx.dataset,
        "seed": ctx.seed,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
        "steps": ctx.step_log,
        "n_artifacts": len(ctx.artifacts),
        **extra,
    }
    (ctx.run_dir / "run_meta.json").write_text(json.dumps(jsonable(meta), indent=2))


def run_fixed_pipeline(
    dataset: str,
    label: str = "fixed",
    runs_dir: Path = RUNS_DIR,
    max_cells: int = 20000,
    seed: int = SEED,
    overrides: dict[str, dict[str, Any]] | None = None,
    verbose: bool = True,
    fault: str | None = None,
) -> tuple[RunContext, dict[str, ToolResult]]:
    """Run all tools in order. `overrides` maps tool name -> parameters (for fault injection)."""
    overrides = overrides or {}
    ctx = RunContext.create(dataset, label=label, runs_dir=runs_dir, seed=seed)
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    results: dict[str, ToolResult] = {}

    def step(name: str, params: dict[str, Any]) -> ToolResult:
        params = {**params, **overrides.get(name, {})}
        res = run_tool(ctx, name, params, condition="C1_fixed")
        results[name] = res
        if verbose:
            secs = ctx.step_log[-1]["seconds"]
            print(f"[{name:>18}] {secs:6.1f} s  {_short(name, res)}")
            for w in res.warnings:
                print(f"{'':>21}warning: {w}")
        return res

    status, error = "completed", None
    try:
        info = step("load_dataset", {"dataset": dataset, "max_cells": max_cells}).summary
        velocity = bool(info["has_velocity_layers"])
        root = load_markers(dataset).by_role("progenitor")[0]
        step("qc_filter", {})
        step("normalize_hvg", {})
        step("embed", {})
        step("cluster_leiden", {})
        step("annotate_markers", {})
        step("compute_pseudotime", {"method": "velocity" if velocity else "dpt", "root": root})
        step("compute_fates", {"kernel": "velocity" if velocity else "pseudotime"})
        step("find_branch_points", {})
        step("tf_activity", {})
        step("tf_drivers", {})
        step("grn_centrality", {})
    except Exception as exc:  # noqa: BLE001 - a failed run is still recorded
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"[ FAILED ] {error}")
    write_cells_table(ctx)
    write_run_meta(
        ctx,
        {
            "condition": "C1_fixed",
            "label": label,
            "status": status,
            "error": error,
            "overrides": overrides,
            "fault": fault,
            "started": started,
            "seconds_total": round(time.perf_counter() - t0, 1),
        },
    )
    ctx.log({"event": "run_end", "status": status, "error": error})
    return ctx, results


def _short(name: str, res: ToolResult) -> str:
    s = res.summary
    match name:
        case "load_dataset":
            return f"{s['n_cells']} cells x {s['n_genes']} genes, layers={s['layers']}"
        case "qc_filter":
            return f"kept {s['cells_after']}/{s['cells_before']} cells, lost={s['marker_populations_lost']}"
        case "cluster_leiden":
            return f"{s['n_clusters']} clusters, silhouette={s['silhouette_pca']:.3f}"
        case "annotate_markers":
            return f"types={s['types_assigned']}, missing={s['types_not_assigned']}"
        case "compute_pseudotime":
            keys = [k for k in s if k.startswith("spearman")]
            return f"{s['method']} root={s['root']} " + " ".join(
                f"{k[20:]}={s[k]:.2f}" for k in keys
            )
        case "compute_fates":
            return f"terminal={s['terminal_states']} entropy={s['fate_entropy_mean_nonterminal']}"
        case "tf_drivers":
            top = {f: [d["tf"] for d in v[:5]] for f, v in s["top_drivers_by_fate"].items()}
            return f"top5={top}"
        case "grn_centrality":
            return f"{s['n_tf_nodes']} TFs, {s['n_edges']} edges"
    return ", ".join(f"{k}={v}" for k, v in list(s.items())[:4] if not isinstance(v, dict | list))
