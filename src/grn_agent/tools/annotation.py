"""annotate_markers: assign each Leiden cluster to a cell type from knowledge/ markers."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData
from pydantic import BaseModel

from grn_agent.knowledge import MarkerSet, load_markers
from grn_agent.tools import plotting
from grn_agent.tools.base import RunContext, ToolError, ToolResult


def score_key(cell_type: str) -> str:
    return "score_" + re.sub(r"[^A-Za-z0-9]+", "_", cell_type).strip("_")


def _zscore(a: np.ndarray) -> np.ndarray:
    sd = a.std(axis=0)
    sd[sd == 0] = 1.0
    return (a - a.mean(axis=0)) / sd


def marker_populations(adata_counts: AnnData, markers: MarkerSet, min_z: float = 1.0) -> pd.Series:
    """Label each cell by its highest marker set (mean z-score of log expression).

    Used before clustering (e.g. in QC) to see which populations a filter removes.
    Cells with no marker set above `min_z` are 'unassigned'.
    """
    X = adata_counts.X
    totals = np.asarray(X.sum(axis=1)).ravel()
    totals[totals == 0] = 1.0
    names, cols = [], []
    for ct, spec in markers.cell_types.items():
        genes = [g for g in spec.markers if g in adata_counts.var_names]
        if not genes:
            continue
        idx = adata_counts.var_names.get_indexer(genes)
        sub = X[:, idx]
        sub = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
        logx = np.log1p(sub / totals[:, None] * 1e4)
        cols.append(_zscore(logx).mean(axis=1))
        names.append(ct)
    if not cols:
        return pd.Series("unassigned", index=adata_counts.obs_names)
    z = np.column_stack(cols)
    best = z.argmax(axis=1)
    lab = np.where(z.max(axis=1) >= min_z, np.array(names)[best], "unassigned")
    return pd.Series(lab, index=adata_counts.obs_names)


CLUSTER_KEY = "leiden"


class AnnotateParams(BaseModel):
    """No tunable parameters: the marker file is the dataset's file in knowledge/, and
    clusters come from cluster_leiden. Annotation is changed by changing clustering."""


def annotate_markers(ctx: RunContext, p: AnnotateParams) -> ToolResult:
    adata = ctx.require_obs(CLUSTER_KEY, hint="run cluster_leiden first")
    markers = load_markers(ctx.dataset)
    warnings: list[str] = []

    names, zcols = [], []
    for ct, spec in markers.cell_types.items():
        genes = [g for g in spec.markers if g in adata.var_names]
        missing = sorted(set(spec.markers) - set(genes))
        if missing:
            warnings.append(f"{ct}: marker genes not in data: {missing}")
        if not genes:
            continue
        key = score_key(ct)
        ctrl = min(50, max(10, adata.n_vars // 50))
        sc.tl.score_genes(
            adata, genes, score_name=key, ctrl_size=ctrl, random_state=ctx.seed, use_raw=False
        )
        names.append(ct)
        zcols.append(adata.obs[key].to_numpy())
    if not names:
        raise ToolError("no marker genes from the marker file are present in the data")
    z = _zscore(np.column_stack(zcols))
    zdf = pd.DataFrame(z, index=adata.obs_names, columns=names)

    clusters = adata.obs[CLUSTER_KEY]
    cmean = zdf.groupby(clusters.to_numpy(), observed=True).mean()
    cmean.index = cmean.index.astype(str)
    best = cmean.idxmax(axis=1)
    sorted_vals = np.sort(cmean.to_numpy(), axis=1)
    margin = pd.Series(sorted_vals[:, -1] - sorted_vals[:, -2], index=cmean.index)

    adata.obs["cell_type"] = pd.Categorical(clusters.astype(str).map(best))
    role_types = {
        r: [n for n in markers.by_role(r) if n in names] for r in ("progenitor", "terminal")
    }
    for role, types in role_types.items():
        adata.obs[f"{role}_score"] = zdf[types].max(axis=1).to_numpy() if types else 0.0

    # How well each marker set singles out one cluster: best cluster minus the rest.
    separation = {
        ct: float(cmean[ct].max() - cmean[ct].drop(cmean[ct].idxmax()).mean())
        if len(cmean) > 1
        else 0.0
        for ct in names
    }
    assigned = sorted(set(best))
    not_assigned = [n for n in markers.cell_types if n not in assigned]
    adata.uns["annotation"] = {"cluster_to_type": best.to_dict()}
    ctx.objects.pop("vdata", None)

    summary = {
        "cluster_to_type": best.to_dict(),
        "cluster_margin": {k: round(float(v), 3) for k, v in margin.items()},
        "cells_per_type": adata.obs["cell_type"].value_counts().to_dict(),
        "types_assigned": assigned,
        "types_not_assigned": not_assigned,
        "types_not_assigned_common": [
            n for n in not_assigned if markers.cell_types[n].abundance == "common"
        ],
        "marker_separation": separation,
        "roles": {r: markers.by_role(r) for r in ("progenitor", "intermediate", "terminal")},
    }
    art_m = ctx.record_metrics("annotate_markers", summary, "cluster to cell-type assignment")
    art_t, tpath = ctx.new_artifact(
        "table", "cluster_marker_scores", "csv", "mean marker z-score per cluster"
    )
    cmean.to_csv(tpath)
    art_f, fpath = ctx.new_artifact("figure", "umap_cell_type", "png", "UMAP by cell type")
    plotting.umap_categorical(adata, "cell_type", fpath, "Marker-based cell types")
    art_h, hpath = ctx.new_artifact(
        "figure", "heatmap_cluster_markers", "png", "marker z-score per cluster"
    )
    plotting.heatmap(cmean, hpath, "Mean marker z-score per cluster")
    return ToolResult(
        tool="annotate_markers",
        summary=summary,
        artifacts=[art_m, art_t, art_f, art_h],
        warnings=warnings,
    )
