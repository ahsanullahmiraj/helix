"""Tool contract, determinism and per-tool behaviour on 500-cell subsamples."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import spearmanr

from grn_agent.tools.base import RunContext, ToolError
from grn_agent.tools.registry import PIPELINE_ORDER, TOOLS, run_tool
from grn_agent.tools.tf_activity import _rank_corr


# ---- registry and contract (no data needed) -----------------------------------------
def test_every_tool_has_schema():
    for name, spec in TOOLS.items():
        schema = spec.json_schema()
        assert schema["function"]["name"] == name
        assert schema["function"]["parameters"]["type"] == "object"


def test_unknown_tool_and_bad_params(tmp_path):
    ctx = RunContext.create("pancreas", runs_dir=tmp_path)
    with pytest.raises(ToolError, match="unknown tool"):
        run_tool(ctx, "does_not_exist")
    with pytest.raises(ToolError, match="invalid parameters"):
        run_tool(ctx, "cluster_leiden", {"resolution": 99})
    with pytest.raises(ToolError, match="no dataset loaded"):
        run_tool(ctx, "qc_filter", {})
    lines = (ctx.run_dir / "trace.jsonl").read_text().splitlines()
    assert sum(json.loads(x)["event"] == "tool_error" for x in lines) == 2


def test_run_folders_never_overwritten(tmp_path):
    a = RunContext.create("pancreas", label="same", runs_dir=tmp_path)
    b = RunContext.create("pancreas", label="same", runs_dir=tmp_path)
    assert a.run_dir != b.run_dir and a.run_dir.exists() and b.run_dir.exists()


def test_rank_corr_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(200, 4)), rng.normal(size=(200, 2))
    ours = _rank_corr(a, b)
    for i in range(4):
        for j in range(2):
            assert ours[i, j] == pytest.approx(spearmanr(a[:, i], b[:, j]).statistic, abs=1e-10)


# ---- pipeline runs ------------------------------------------------------------------
def _status(ctx):
    return json.loads((ctx.run_dir / "run_meta.json").read_text())


@pytest.mark.parametrize("fixture", ["pancreas_run", "paul15_run"])
def test_pipeline_completes(fixture, request):
    ctx, results = request.getfixturevalue(fixture)
    meta = _status(ctx)
    assert meta["status"] == "completed", meta["error"]
    assert list(results) == PIPELINE_ORDER
    for res in results.values():
        json.dumps(res.summary)  # summaries must be plain JSON
        for art in res.artifacts:
            assert (ctx.run_dir / art.path).exists(), art
    trace = (ctx.run_dir / "trace.jsonl").read_text().splitlines()
    assert sum(json.loads(x)["event"] == "tool_call" for x in trace) == len(PIPELINE_ORDER)
    assert (ctx.run_dir / "tables" / "cells.csv").exists()


def test_load_strips_precomputed_fields(pancreas_run):
    ctx, results = pancreas_run
    assert len(ctx.raw.obs.columns) == 0 and len(ctx.raw.obsm) == 0 and len(ctx.raw.uns) == 0
    assert results["load_dataset"].summary["removed_precomputed_fields"]["obs_columns"] > 0


def test_method_choice_follows_layers(pancreas_run, paul15_run):
    assert pancreas_run[1]["compute_pseudotime"].summary["method"] == "velocity"
    assert paul15_run[1]["compute_pseudotime"].summary["method"] == "dpt"
    assert paul15_run[1]["load_dataset"].summary["has_velocity_layers"] is False


def test_paul15_qc_skips_mt_filter(paul15_run):
    res = paul15_run[1]["qc_filter"]
    assert res.summary["mt_filter_applied"] is False
    assert any("mitochondrial" in w for w in res.warnings)


def test_fate_probabilities_valid(pancreas_run, paul15_run):
    for ctx, _ in (pancreas_run, paul15_run):
        p = np.asarray(ctx.adata.obsm["fate_probs"])
        assert np.all(p >= -1e-9) and np.allclose(p.sum(axis=1), 1, atol=1e-6)


def test_pseudotime_range(pancreas_run, paul15_run):
    for ctx, _ in (pancreas_run, paul15_run):
        pt = ctx.adata.obs["pseudotime"].to_numpy()
        assert np.isfinite(pt).all() and pt.min() == 0 and pt.max() == pytest.approx(1)


def test_deterministic(pancreas_run, pancreas_run_repeat):
    a, b = pancreas_run[0].adata, pancreas_run_repeat[0].adata
    assert (a.obs["leiden"].astype(str) == b.obs["leiden"].astype(str)).all()
    # Multithreaded BLAS/numba sums are not bit-identical; differences are ~1e-6.
    assert np.allclose(a.obs["pseudotime"], b.obs["pseudotime"], rtol=0, atol=1e-4)
    assert np.allclose(a.obsm["fate_probs"], b.obsm["fate_probs"], rtol=0, atol=1e-4)


def test_wrong_root_reverses_direction(pancreas_run):
    """DPT from a terminal type must give a reversed trajectory (Phase 2 fault scenario)."""
    ctx, _ = pancreas_run
    good = run_tool(ctx, "compute_pseudotime", {"method": "dpt", "root": "Ductal"}).summary
    bad = run_tool(ctx, "compute_pseudotime", {"method": "dpt", "root": "Beta"}).summary
    key = "spearman_pseudotime_vs_progenitor_score"
    assert good[key] < 0 < bad[key]
