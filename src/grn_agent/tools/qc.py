"""qc_filter: cell and gene filtering, with loss per marker-defined population."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc
from pydantic import BaseModel, Field

from grn_agent.knowledge import load_markers
from grn_agent.tools.annotation import marker_populations
from grn_agent.tools.base import RunContext, ToolError, ToolResult


class QCParams(BaseModel):
    min_genes: int = Field(200, ge=0, le=5000, description="minimum detected genes per cell")
    max_genes: int | None = Field(None, ge=100, description="maximum detected genes per cell")
    min_counts: int = Field(0, ge=0, description="minimum total counts per cell")
    max_pct_mt: float = Field(20.0, gt=0, le=100, description="maximum % mitochondrial counts")
    min_cells: int = Field(3, ge=0, le=500, description="minimum cells expressing a gene")


def qc_filter(ctx: RunContext, p: QCParams) -> ToolResult:
    if ctx.raw is None:
        raise ToolError("no dataset loaded; run load_dataset first")
    adata = ctx.raw.copy()  # QC always starts from the unfiltered input
    warnings: list[str] = []

    adata.var["mt"] = adata.var_names.str.lower().str.startswith("mt-")
    has_mt = bool(adata.var["mt"].any())
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"] if has_mt else [], percent_top=None, log1p=False, inplace=True
    )
    if not has_mt:
        warnings.append("no mitochondrial genes in the dataset; max_pct_mt filter skipped")

    markers = load_markers(ctx.dataset)
    pop_before = marker_populations(adata, markers)

    keep = adata.obs["n_genes_by_counts"].to_numpy() >= p.min_genes
    keep &= adata.obs["total_counts"].to_numpy() >= p.min_counts
    if p.max_genes is not None:
        keep &= adata.obs["n_genes_by_counts"].to_numpy() <= p.max_genes
    if has_mt:
        keep &= adata.obs["pct_counts_mt"].to_numpy() <= p.max_pct_mt
    n_before = adata.n_obs
    adata = adata[keep].copy()
    if adata.n_obs < 50:
        raise ToolError(f"only {adata.n_obs} of {n_before} cells pass QC; parameters too strict")
    genes_before = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=p.min_cells)

    counts_before = pop_before.value_counts()
    counts_after = pop_before[keep].value_counts()
    per_pop = {}
    for pop in markers.cell_types:
        b = int(counts_before.get(pop, 0))
        a = int(counts_after.get(pop, 0))
        per_pop[pop] = {"before": b, "after": a, "frac_kept": round(a / b, 3) if b else None}
    lost = [k for k, v in per_pop.items() if v["before"] >= 5 and v["after"] == 0]

    adata.layers["counts"] = adata.X.copy()
    ctx.adata = adata
    ctx.objects.clear()

    summary = {
        "cells_before": n_before,
        "cells_after": adata.n_obs,
        "frac_cells_kept": round(adata.n_obs / n_before, 4),
        "genes_before": genes_before,
        "genes_after": adata.n_vars,
        "mt_filter_applied": has_mt,
        "median_genes_per_cell": float(np.median(adata.obs["n_genes_by_counts"])),
        "marker_population_loss": per_pop,
        "marker_populations_lost": lost,
    }
    art_m = ctx.record_metrics("qc_filter", summary, "QC filter outcome")
    art_t, path = ctx.new_artifact("table", "qc_population_loss", "csv", "cells per population")
    pd.DataFrame(per_pop).T.to_csv(path)
    return ToolResult(
        tool="qc_filter", summary=summary, artifacts=[art_m, art_t], warnings=warnings
    )
