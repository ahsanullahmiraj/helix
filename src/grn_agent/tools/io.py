"""load_dataset: read a raw .h5ad and strip everything except counts."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel, Field

from grn_agent.config import DATASET_FILES
from grn_agent.tools.base import RunContext, ToolError, ToolResult

VELOCITY_LAYERS = ("spliced", "unspliced")


class LoadParams(BaseModel):
    dataset: str = Field(description="dataset id, e.g. 'pancreas' or 'paul15'")
    max_cells: int = Field(20000, ge=500, le=50000, description="subsample above this size")


def load_dataset(ctx: RunContext, p: LoadParams) -> ToolResult:
    if p.dataset not in DATASET_FILES:
        raise ToolError(f"unknown dataset '{p.dataset}'; known: {sorted(DATASET_FILES)}")
    path = DATASET_FILES[p.dataset]
    if not path.exists():
        raise ToolError(f"{path.name} not found; run scripts/01_download_data.py")
    src = ad.read_h5ad(path)

    # Keep only counts and velocity layers. Precomputed labels, embeddings, graphs
    # and root cells in the source file are removed so that every result comes
    # from the tools. True labels are joined back by cell id in eval/ only.
    removed = {
        "obs_columns": len(src.obs.columns),
        "obsm": len(src.obsm),
        "obsp": len(src.obsp),
        "uns": len(src.uns),
        "var_columns": len(src.var.columns),
    }
    X = src.X if sp.issparse(src.X) else sp.csr_matrix(src.X)
    layers = {k: sp.csr_matrix(src.layers[k]) for k in VELOCITY_LAYERS if k in src.layers}
    adata = ad.AnnData(X=X.astype(np.float32).tocsr(), layers=layers)
    adata.obs_names = src.obs_names.astype(str)
    adata.var_names = src.var_names.astype(str)
    adata.var_names_make_unique()
    del src

    warnings = []
    subsampled = False
    if adata.n_obs > p.max_cells:
        rng = np.random.default_rng(ctx.seed)
        idx = np.sort(rng.choice(adata.n_obs, p.max_cells, replace=False))
        adata = adata[idx].copy()
        subsampled = True
        warnings.append(f"subsampled to {p.max_cells} cells (seed {ctx.seed})")

    sample = adata.X[: min(200, adata.n_obs)].data
    is_counts = bool(np.allclose(sample, np.round(sample)))
    if not is_counts:
        warnings.append("X does not look like raw integer counts")
    n_mt = int(adata.var_names.str.lower().str.startswith("mt-").sum())
    has_velocity = all(k in adata.layers for k in VELOCITY_LAYERS)

    ctx.dataset = p.dataset
    ctx.raw = adata
    ctx.adata = adata.copy()
    ctx.objects.clear()

    summary = {
        "dataset": p.dataset,
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars,
        "layers": list(adata.layers.keys()),
        "has_velocity_layers": has_velocity,
        "x_is_raw_counts": is_counts,
        "n_mitochondrial_genes": n_mt,
        "sparsity": round(1 - adata.X.nnz / (adata.n_obs * adata.n_vars), 4),
        "median_counts_per_cell": float(np.median(np.asarray(adata.X.sum(1)).ravel())),
        "subsampled": subsampled,
        "removed_precomputed_fields": removed,
    }
    art = ctx.record_metrics("load_dataset", summary, "dataset shape and layers")
    return ToolResult(tool="load_dataset", summary=summary, artifacts=[art], warnings=warnings)
