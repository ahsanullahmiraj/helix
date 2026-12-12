"""normalize_hvg, embed and cluster_leiden."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from pydantic import BaseModel, Field
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import silhouette_score

from grn_agent.tools import plotting
from grn_agent.tools.base import RunContext, ToolError, ToolResult


# ---- normalize_hvg -------------------------------------------------------------------
class NormalizeParams(BaseModel):
    n_top_genes: int = Field(2000, ge=200, le=10000, description="number of highly variable genes")
    target_sum: float = Field(1e4, gt=0, description="counts per cell after normalisation")


def normalize_hvg(ctx: RunContext, p: NormalizeParams) -> ToolResult:
    adata = ctx.require_adata()
    if "counts" not in adata.layers:
        raise ToolError("no counts layer; run qc_filter first")
    adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=p.target_sum)
    sc.pp.log1p(adata)
    adata.uns.pop("log1p", None)
    n_top = min(p.n_top_genes, adata.n_vars)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top, flavor="seurat")
    ctx.objects.clear()
    summary = {"n_hvg": int(adata.var["highly_variable"].sum()), "n_genes": adata.n_vars}
    art = ctx.record_metrics("normalize_hvg", summary, "normalisation and HVG selection")
    return ToolResult(tool="normalize_hvg", summary=summary, artifacts=[art])


# ---- embed ---------------------------------------------------------------------------
class EmbedParams(BaseModel):
    n_pcs: int = Field(30, ge=5, le=100, description="principal components")
    n_neighbors: int = Field(30, ge=5, le=100, description="neighbours in the kNN graph")


def embed(ctx: RunContext, p: EmbedParams) -> ToolResult:
    adata = ctx.require_adata()
    if "highly_variable" not in adata.var:
        raise ToolError("no HVGs; run normalize_hvg first")
    n_pcs = min(p.n_pcs, int(adata.var["highly_variable"].sum()) - 1, adata.n_obs - 1)
    sc.pp.pca(adata, n_comps=n_pcs, mask_var="highly_variable", random_state=ctx.seed)
    sc.pp.neighbors(adata, n_neighbors=p.n_neighbors, n_pcs=n_pcs, random_state=ctx.seed)
    sc.tl.umap(adata, random_state=ctx.seed)
    n_comp, _ = connected_components(adata.obsp["connectivities"], directed=False)
    ctx.objects.clear()
    summary = {
        "n_pcs": n_pcs,
        "n_neighbors": p.n_neighbors,
        "variance_explained": float(adata.uns["pca"]["variance_ratio"].sum()),
        "graph_components": int(n_comp),
    }
    art = ctx.record_metrics("embed", summary, "PCA, kNN graph and UMAP")
    return ToolResult(tool="embed", summary=summary, artifacts=[art])


# ---- cluster_leiden ------------------------------------------------------------------
class LeidenParams(BaseModel):
    resolution: float = Field(1.0, ge=0.05, le=5.0, description="Leiden resolution")


def cluster_leiden(ctx: RunContext, p: LeidenParams) -> ToolResult:
    adata = ctx.require_adata()
    if "connectivities" not in adata.obsp:
        raise ToolError("no kNN graph; run embed first")
    sc.tl.leiden(
        adata,
        resolution=p.resolution,
        key_added="leiden",
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=ctx.seed,
    )
    labels = adata.obs["leiden"]
    sizes = labels.value_counts().sort_index()
    n_clusters = len(sizes)
    pcs = adata.obsm["X_pca"]
    sil = float(silhouette_score(pcs, labels, random_state=ctx.seed)) if n_clusters > 1 else None

    summary = {
        "resolution": p.resolution,
        "n_clusters": n_clusters,
        "cluster_sizes": {str(k): int(v) for k, v in sizes.items()},
        "min_cluster_size": int(sizes.min()),
        "silhouette_pca": sil,
    }
    art_m = ctx.record_metrics("cluster_leiden", summary, "Leiden clustering")
    art_f, path = ctx.new_artifact(
        "figure", "umap_leiden", "png", "UMAP coloured by Leiden cluster"
    )
    plotting.umap_categorical(adata, "leiden", path, f"Leiden clusters (resolution {p.resolution})")
    return ToolResult(tool="cluster_leiden", summary=summary, artifacts=[art_m, art_f])


def mean_by_group(values: np.ndarray | sp.spmatrix, groups: pd.Series) -> pd.DataFrame:
    """Mean of each column of `values` per group (rows = groups)."""
    df = pd.DataFrame(np.asarray(values.todense() if sp.issparse(values) else values))
    df["_g"] = groups.to_numpy()
    return df.groupby("_g", observed=True).mean()
