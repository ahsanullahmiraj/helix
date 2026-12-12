"""tf_activity (decoupler + CollecTRI) and tf_drivers (TF activity vs fate probability)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from grn_agent.config import COLLECTRI_MOUSE
from grn_agent.tools import plotting
from grn_agent.tools.base import RunContext, ToolError, ToolResult


def load_network() -> pd.DataFrame:
    if not COLLECTRI_MOUSE.exists():
        raise ToolError("CollecTRI cache missing; run scripts/00_check_env.py")
    return pd.read_csv(COLLECTRI_MOUSE, usecols=["source", "target", "weight"])


class TFActivityParams(BaseModel):
    method: Literal["ulm", "mlm"] = Field("ulm", description="decoupler method")
    tmin: int = Field(5, ge=3, le=50, description="minimum targets per TF in the data")


def tf_activity(ctx: RunContext, p: TFActivityParams) -> ToolResult:
    import decoupler as dc

    adata = ctx.require_adata()
    if "counts" not in adata.layers or "highly_variable" not in adata.var:
        raise ToolError("data not normalised; run normalize_hvg first")
    net = load_network()
    getattr(dc.mt, p.method)(adata, net, tmin=p.tmin)
    scores: pd.DataFrame = adata.obsm.pop(f"score_{p.method}")
    adata.obsm.pop(f"padj_{p.method}", None)
    scores = scores.fillna(0.0)
    adata.obsm["tf_activity"] = scores
    adata.uns["tf_activity_params"] = {"method": p.method, "tmin": p.tmin}

    summary: dict = {
        "method": p.method,
        "network": "CollecTRI (mouse)",
        "n_tfs_scored": int(scores.shape[1]),
        "n_tfs_in_network": int(net["source"].nunique()),
    }
    artifacts = []
    if "cell_type" in adata.obs:
        by_type = scores.groupby(adata.obs["cell_type"].to_numpy(), observed=True).mean()
        top = {ct: by_type.loc[ct].nlargest(5).index.tolist() for ct in by_type.index}
        summary["top_tfs_by_cell_type"] = top
        art_t, tpath = ctx.new_artifact(
            "table", "tf_activity_by_cell_type", "csv", "mean TF activity per cell type"
        )
        by_type.T.to_csv(tpath)
        artifacts.append(art_t)
    art_m = ctx.record_metrics("tf_activity", summary, "TF activity inference")
    return ToolResult(tool="tf_activity", summary=summary, artifacts=[art_m, *artifacts])


def _rank_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation between every column of a and every column of b."""
    ra = stats.rankdata(a, axis=0)
    rb = stats.rankdata(b, axis=0)
    ra = (ra - ra.mean(0)) / np.where(ra.std(0) == 0, 1, ra.std(0))
    rb = (rb - rb.mean(0)) / np.where(rb.std(0) == 0, 1, rb.std(0))
    return (ra.T @ rb) / a.shape[0]


def _corr_pvalue(r: np.ndarray, n: int) -> np.ndarray:
    r = np.clip(r, -0.999999, 0.999999)
    t = r * np.sqrt((n - 2) / (1 - r**2))
    return 2 * stats.t.sf(np.abs(t), df=n - 2)


class TFDriverParams(BaseModel):
    fdr: float = Field(0.05, gt=0, le=0.25, description="BH-FDR cut-off")
    top_k: int = Field(10, ge=3, le=50, description="drivers reported per branch")
    min_corr: float = Field(0.1, ge=0.0, le=0.9, description="minimum Spearman rho")


def tf_drivers(ctx: RunContext, p: TFDriverParams) -> ToolResult:
    adata = ctx.require_obs("pseudotime", "cell_type", hint="run compute_fates first")
    if "tf_activity" not in adata.obsm:
        raise ToolError("no TF activity; run tf_activity first")
    if "fate_probs" not in adata.obsm:
        raise ToolError("no fate probabilities; run compute_fates first")
    act: pd.DataFrame = adata.obsm["tf_activity"]
    tfs = act.columns.to_numpy()
    fates = list(adata.uns["fate_names"])
    probs = np.asarray(adata.obsm["fate_probs"])
    n = adata.n_obs

    rho = _rank_corr(act.to_numpy(), probs)  # TFs x fates
    warnings = [
        f"fate '{f}' has constant probability across cells; driver statistics are undefined"
        for j, f in enumerate(fates)
        if np.ptp(probs[:, j]) < 1e-9
    ]
    rho_pt = _rank_corr(act.to_numpy(), adata.obs[["pseudotime"]].to_numpy())[:, 0]
    tables, top, n_sig = [], {}, {}
    for j, fate in enumerate(fates):
        r = rho[:, j]
        pv = _corr_pvalue(r, n)
        q = stats.false_discovery_control(pv, method="bh")
        others = np.delete(rho, j, axis=1)
        spec = r - (others.max(axis=1) if others.shape[1] else 0.0)
        df = pd.DataFrame(
            {
                "fate": fate,
                "tf": tfs,
                "rho": r,
                "pval": pv,
                "fdr": q,
                "specificity": spec,
                "rho_pseudotime": rho_pt,
            }
        ).sort_values("rho", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        sig = df[(df["fdr"] < p.fdr) & (df["rho"] >= p.min_corr)]
        n_sig[fate] = len(sig)
        top[fate] = [
            {"tf": t, "rho": round(float(r_), 3), "fdr": float(f"{q_:.2e}")}
            for t, r_, q_ in sig.head(p.top_k)[["tf", "rho", "fdr"]].itertuples(index=False)
        ]
        tables.append(df)
    full = pd.concat(tables, ignore_index=True)
    ctx.objects["tf_drivers"] = {f: [d["tf"] for d in v] for f, v in top.items()}

    weak = [f for f, k in n_sig.items() if k < 3]
    summary = {
        "fdr": p.fdr,
        "min_corr": p.min_corr,
        "n_cells": n,
        "n_tfs_tested": len(tfs),
        "n_significant_by_fate": n_sig,
        "top_drivers_by_fate": top,
        "fates_with_fewer_than_3_drivers": weak,
    }
    art_m = ctx.record_metrics("tf_drivers", summary, "driver TFs per fate")
    art_t, tpath = ctx.new_artifact("table", "tf_drivers", "csv", "all TFs x fates statistics")
    full.to_csv(tpath, index=False)

    # Heatmap: top drivers x cell types (ordered by pseudotime), z-scored per TF.
    sel = list(dict.fromkeys(t for f in fates for t in [d["tf"] for d in top[f][:5]]))
    artifacts = [art_m, art_t]
    if sel:
        order = adata.obs.groupby("cell_type", observed=True)["pseudotime"].median().sort_values()
        means = act[sel].groupby(adata.obs["cell_type"].to_numpy(), observed=True).mean()
        means = means.loc[[c for c in order.index if c in means.index]]
        z = (means - means.mean()) / means.std().replace(0, 1)
        art_f, fpath = ctx.new_artifact(
            "figure", "heatmap_tf_drivers", "png", "top driver TF activity per cell type"
        )
        plotting.heatmap(z.T, fpath, "Top driver TF activity (z-score per TF)")
        artifacts.append(art_f)
    return ToolResult(tool="tf_drivers", summary=summary, artifacts=artifacts, warnings=warnings)
