"""compute_pseudotime: diffusion pseudotime (DPT) or scVelo velocity pseudotime."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData
from pydantic import BaseModel, Field
from scipy.stats import spearmanr

from grn_agent.tools import plotting
from grn_agent.tools.base import RunContext, ToolError, ToolResult
from grn_agent.tools.io import VELOCITY_LAYERS


class PseudotimeParams(BaseModel):
    method: Literal["dpt", "velocity"] = Field(
        "dpt", description="'velocity' needs spliced/unspliced layers"
    )
    root: str | None = Field(
        None,
        description="root population: a cell type or a Leiden cluster id. "
        "Required for dpt; optional for velocity (inferred from velocity if omitted)",
    )
    n_dcs: int = Field(10, ge=2, le=30, description="diffusion components")


def _root_mask(adata: AnnData, root: str) -> tuple[np.ndarray, str]:
    for key in ("cell_type", "leiden"):
        if key in adata.obs and root in set(adata.obs[key].astype(str)):
            return (adata.obs[key].astype(str) == root).to_numpy(), key
    options = {
        k: sorted(set(adata.obs[k].astype(str))) for k in ("cell_type", "leiden") if k in adata.obs
    }
    raise ToolError(f"root '{root}' is not a cell type or cluster; options: {options}")


def _pick_root_cell(adata: AnnData, mask: np.ndarray, n_dcs: int) -> int:
    """Cell of the root group that lies farthest from the other cells in diffusion space."""
    dc = adata.obsm["X_diffmap"][:, 1 : n_dcs + 1]
    others = dc[~mask].mean(axis=0) if (~mask).any() else dc.mean(axis=0)
    cand = np.flatnonzero(mask)
    return int(cand[np.argmax(np.linalg.norm(dc[cand] - others, axis=1))])


def _velocity_adata(adata: AnnData) -> AnnData:
    """HVG-restricted copy with size-normalised spliced/unspliced layers and the shared graph."""
    hvg = adata.var["highly_variable"].to_numpy()
    layers = {}
    for k in VELOCITY_LAYERS:
        L = adata.layers[k].tocsr().astype(np.float32)
        tot = np.asarray(L.sum(axis=1)).ravel()
        tot[tot == 0] = 1.0
        L = sp.diags((np.median(tot) / tot).astype(np.float32)) @ L
        layers[k] = sp.csr_matrix(L[:, hvg])
    vdata = AnnData(X=adata.X[:, hvg].copy(), obs=adata.obs.copy(), layers=layers)
    vdata.var_names = adata.var_names[hvg]
    for k in ("X_pca", "X_umap"):
        vdata.obsm[k] = adata.obsm[k].copy()
    for k in ("connectivities", "distances"):
        vdata.obsp[k] = adata.obsp[k].copy()
    vdata.uns["neighbors"] = dict(adata.uns["neighbors"])
    return vdata


def compute_pseudotime(ctx: RunContext, p: PseudotimeParams) -> ToolResult:
    adata = ctx.require_adata()
    if "connectivities" not in adata.obsp:
        raise ToolError("no kNN graph; run embed first")
    warnings: list[str] = []
    artifacts = []

    sc.tl.diffmap(adata, n_comps=max(p.n_dcs + 1, 15))
    root_cell, root_key = None, None
    if p.root is not None:
        mask, root_key = _root_mask(adata, p.root)
        root_cell = _pick_root_cell(adata, mask, p.n_dcs)

    extra: dict = {}
    if p.method == "dpt":
        if root_cell is None:
            raise ToolError("method 'dpt' needs a root (cell type or cluster)")
        adata.uns["iroot"] = root_cell
        sc.tl.dpt(adata, n_dcs=p.n_dcs)
        pt = adata.obs["dpt_pseudotime"].to_numpy().astype(float)
        ctx.objects.pop("vdata", None)
    else:
        if not all(k in adata.layers for k in VELOCITY_LAYERS):
            raise ToolError("method 'velocity' needs spliced and unspliced layers; use 'dpt'")
        import scvelo as scv

        scv.settings.verbosity = 0
        vdata = _velocity_adata(adata)
        nn = adata.uns["neighbors"]["params"]
        scv.pp.moments(vdata, n_pcs=nn.get("n_pcs"), n_neighbors=nn.get("n_neighbors"))
        scv.tl.velocity(vdata, mode="stochastic")
        scv.tl.velocity_graph(vdata, n_jobs=1, show_progress_bar=False)
        scv.tl.velocity_confidence(vdata)
        if root_cell is not None:
            vdata.obs["root_cells"] = 0.0
            vdata.obs.iloc[root_cell, vdata.obs.columns.get_loc("root_cells")] = 1.0
            scv.tl.velocity_pseudotime(vdata, root_key="root_cells")
        else:
            scv.tl.velocity_pseudotime(vdata)
        pt = vdata.obs["velocity_pseudotime"].to_numpy().astype(float)
        ctx.objects["vdata"] = vdata
        conf = vdata.obs["velocity_confidence"].to_numpy()
        extra = {
            "velocity_genes": int(vdata.var["velocity_genes"].sum()),
            "velocity_confidence_mean": float(np.nanmean(conf)),
        }
        art_s, spath = ctx.new_artifact("figure", "velocity_stream", "png", "RNA velocity stream")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        color = "cell_type" if "cell_type" in vdata.obs else None
        scv.pl.velocity_embedding_stream(
            vdata, basis="umap", color=color, ax=ax, show=False, legend_loc="right margin"
        )
        fig.savefig(spath, dpi=plotting.DPI, bbox_inches="tight")
        plt.close(fig)
        artifacts.append(art_s)

    n_inf = int((~np.isfinite(pt)).sum())
    if n_inf:
        warnings.append(f"{n_inf} cells unreachable from the root; pseudotime set to max")
        pt[~np.isfinite(pt)] = np.nanmax(pt[np.isfinite(pt)])
    rng = pt.max() - pt.min()
    pt = (pt - pt.min()) / (rng if rng > 0 else 1.0)
    adata.obs["pseudotime"] = pt
    adata.uns["pseudotime_params"] = {"method": p.method, "root": p.root or "auto"}

    direction = {}
    for role in ("progenitor", "terminal"):
        key = f"{role}_score"
        if key in adata.obs:
            rho = spearmanr(pt, adata.obs[key].to_numpy()).statistic
            direction[f"spearman_pseudotime_vs_{role}_score"] = float(rho)
    if not direction:
        warnings.append("no marker scores; run annotate_markers to get direction metrics")
    order = {}
    if "cell_type" in adata.obs:
        med = pd.Series(pt, index=adata.obs_names).groupby(adata.obs["cell_type"], observed=True)
        order = med.median().sort_values().round(3).to_dict()

    summary = {
        "method": p.method,
        "root": p.root or "auto",
        "root_resolved_from": root_key,
        "root_cell": adata.obs_names[root_cell] if root_cell is not None else None,
        **direction,
        "median_pseudotime_by_cell_type": order,
        **extra,
    }
    art_m = ctx.record_metrics("compute_pseudotime", summary, "pseudotime and direction metrics")
    art_f, fpath = ctx.new_artifact("figure", "umap_pseudotime", "png", "UMAP by pseudotime")
    plotting.umap_continuous(adata, pt, fpath, f"Pseudotime ({p.method}, root={p.root or 'auto'})")
    return ToolResult(
        tool="compute_pseudotime",
        summary=summary,
        artifacts=[art_m, art_f, *artifacts],
        warnings=warnings,
    )
