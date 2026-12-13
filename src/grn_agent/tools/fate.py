"""compute_fates (CellRank 2 GPCCA) and find_branch_points."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from grn_agent.tools import plotting
from grn_agent.tools.base import RunContext, ToolError, ToolResult


def _base_name(state: str) -> str:
    """CellRank names duplicate macrostates 'Beta_1', 'Beta_2'; strip the suffix."""
    return re.sub(r"_\d+$", "", state)


class FateParams(BaseModel):
    kernel: Literal["velocity", "pseudotime"] = Field(
        "pseudotime", description="'velocity' needs compute_pseudotime(method='velocity') first"
    )
    n_macrostates: int = Field(6, ge=2, le=20, description="macrostates for GPCCA")
    terminal_states: list[str] | None = Field(
        None,
        description="cell types to use as terminal states; if omitted they are "
        "predicted from macrostate stability",
    )
    connectivity_weight: float = Field(
        0.2, ge=0.0, le=0.9, description="weight of the similarity kernel in the combination"
    )
    stability_threshold: float = Field(0.96, ge=0.5, le=1.0)


def compute_fates(ctx: RunContext, p: FateParams) -> ToolResult:
    import cellrank as cr

    adata = ctx.require_obs("pseudotime", "cell_type", hint="run annotate_markers and pseudotime")
    warnings: list[str] = []

    if p.kernel == "velocity":
        vdata = ctx.objects.get("vdata")
        if vdata is None:
            raise ToolError("no velocity results; run compute_pseudotime(method='velocity')")
        vdata.obs["cell_type"] = pd.Categorical(adata.obs["cell_type"].astype(str).to_numpy())
        target = vdata
        k_main = cr.kernels.VelocityKernel(vdata).compute_transition_matrix(
            n_jobs=1, show_progress_bar=False
        )
    else:
        target = adata
        k_main = cr.kernels.PseudotimeKernel(
            adata, time_key="pseudotime"
        ).compute_transition_matrix(threshold_scheme="soft", n_jobs=1, show_progress_bar=False)
    if p.connectivity_weight > 0:
        ck = cr.kernels.ConnectivityKernel(target).compute_transition_matrix()
        kernel = (1 - p.connectivity_weight) * k_main + p.connectivity_weight * ck
    else:
        kernel = k_main

    g = cr.estimators.GPCCA(kernel)
    n_used = None
    last_err: Exception | None = None
    for n in (p.n_macrostates, p.n_macrostates + 1):
        try:
            g.fit(n_states=n, cluster_key="cell_type", n_cells=30)
            n_used = n
            break
        except Exception as exc:  # noqa: BLE001 - GPCCA cannot split complex eigenvalue pairs
            last_err = exc
    if n_used is None:
        raise ToolError(f"GPCCA failed for n_macrostates={p.n_macrostates}: {last_err}")
    if n_used != p.n_macrostates:
        warnings.append(
            f"n_macrostates raised from {p.n_macrostates} to {n_used} "
            "(GPCCA cannot split a complex-conjugate eigenvalue pair)"
        )
    macro_names = list(g.macrostates.cat.categories)

    if p.terminal_states:
        wanted = set(p.terminal_states)
        chosen = [m for m in macro_names if _base_name(m) in wanted]
        missing = sorted(wanted - {_base_name(m) for m in chosen})
        if missing:
            warnings.append(f"requested terminal states without a macrostate: {missing}")
        if not chosen:
            raise ToolError(f"none of {sorted(wanted)} is a macrostate; macrostates: {macro_names}")
        # One terminal state per cell type: macrostates of the same type are merged
        # (CellRank combines states joined by ", ").
        groups: dict[str, list[str]] = {}
        for m in chosen:
            groups.setdefault(_base_name(m), []).append(m)
        g.set_terminal_states(states=[", ".join(v) for v in groups.values()])
        merged = {k: v for k, v in groups.items() if len(v) > 1}
        if merged:
            warnings.append(f"macrostates merged into one terminal state per type: {merged}")
    else:
        g.predict_terminal_states(method="stability", stability_threshold=p.stability_threshold)
    if g.terminal_states is None or g.terminal_states.cat.categories.empty:
        raise ToolError(f"no terminal states found among macrostates {macro_names}")

    g.compute_fate_probabilities(
        solver="direct", use_petsc=False, n_jobs=1, show_progress_bar=False
    )
    fp = g.fate_probabilities
    # CellRank names merged states "A_1, A_2" (or "A_1 or A_2"); use their cell type instead.
    names = [
        _base_name(re.split(r",| or ", str(n))[0].strip()) if p.terminal_states else str(n)
        for n in fp.names
    ]
    probs = np.asarray(fp, dtype=float)

    adata.obsm["fate_probs"] = probs
    adata.uns["fate_names"] = names
    adata.obs["macrostate"] = pd.Categorical(g.macrostates.astype(str).replace("nan", np.nan))
    adata.obs["terminal_state"] = pd.Categorical(
        g.terminal_states.astype(str).replace("nan", np.nan)
    )

    k = probs.shape[1]
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1))).sum(axis=1)
    ent_norm = ent / np.log(k) if k > 1 else np.zeros_like(ent)
    non_term = adata.obs["terminal_state"].isna().to_numpy()
    by_type = (
        pd.DataFrame(probs, columns=names, index=adata.obs_names)
        .groupby(adata.obs["cell_type"], observed=True)
        .mean()
    )

    summary = {
        "kernel": p.kernel,
        "n_macrostates_requested": p.n_macrostates,
        "n_macrostates_used": n_used,
        "macrostates": g.macrostates.value_counts().to_dict(),
        "terminal_states": names,
        "terminal_states_from": "requested" if p.terminal_states else "stability",
        "terminal_cell_types": sorted({_base_name(n) for n in names}),
        "fate_entropy_mean_nonterminal": float(ent_norm[non_term].mean())
        if non_term.any()
        else None,
        "max_fate_prob_mean": float(probs.max(axis=1).mean()),
        "mean_fate_prob_by_cell_type": by_type.round(3).to_dict(orient="index"),
    }
    art_m = ctx.record_metrics("compute_fates", summary, "CellRank macrostates and fates")
    art_t, tpath = ctx.new_artifact("table", "fate_probs_by_cell_type", "csv", "mean fate probs")
    by_type.to_csv(tpath)
    art_f, fpath = ctx.new_artifact("figure", "umap_fate_probs", "png", "fate probabilities")
    plotting.umap_grid(adata, probs, names, fpath, f"Fate probabilities ({p.kernel} kernel)")
    art_ms, mpath = ctx.new_artifact("figure", "umap_macrostates", "png", "GPCCA macrostates")
    tmp = adata.obs["macrostate"].cat.add_categories(["none"]).fillna("none")
    adata.obs["_macro_plot"] = tmp
    plotting.umap_categorical(adata, "_macro_plot", mpath, "Macrostates")
    del adata.obs["_macro_plot"]
    return ToolResult(
        tool="compute_fates",
        summary=summary,
        artifacts=[art_m, art_t, art_f, art_ms],
        warnings=warnings,
    )


class BranchParams(BaseModel):
    commit_threshold: float = Field(
        0.6, ge=0.3, le=0.95, description="a cell is committed when its top fate prob exceeds this"
    )


def find_branch_points(ctx: RunContext, p: BranchParams) -> ToolResult:
    adata = ctx.require_obs("cell_type", "pseudotime", hint="run compute_fates first")
    if "fate_probs" not in adata.obsm:
        raise ToolError("no fate probabilities; run compute_fates first")
    probs = adata.obsm["fate_probs"]
    names = list(adata.uns["fate_names"])
    k = probs.shape[1]
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1))).sum(axis=1)
    ent_norm = ent / np.log(k) if k > 1 else np.zeros_like(ent)
    uncommitted = probs.max(axis=1) < p.commit_threshold
    adata.obs["fate_entropy"] = ent_norm

    ct = adata.obs["cell_type"]
    pt = adata.obs["pseudotime"]
    per_type = pd.DataFrame(
        {
            "n_cells": ct.value_counts(),
            "frac_uncommitted": pd.Series(uncommitted, index=adata.obs_names)
            .groupby(ct, observed=True)
            .mean(),
            "mean_fate_entropy": pd.Series(ent_norm, index=adata.obs_names)
            .groupby(ct, observed=True)
            .mean(),
            "median_pseudotime": pt.groupby(ct, observed=True).median(),
        }
    ).sort_values("median_pseudotime")

    # For each pair of fates: cells where both remain likely mark the split between them.
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            both = np.minimum(probs[:, i], probs[:, j])
            s = pd.Series(both, index=adata.obs_names).groupby(ct, observed=True).mean()
            top = s.idxmax()
            sel = (ct == top).to_numpy()
            pairs.append(
                {
                    "fate_a": names[i],
                    "fate_b": names[j],
                    "branch_cell_type": str(top),
                    "shared_prob": round(float(s.max()), 4),
                    "branch_pseudotime": round(float(np.median(pt.to_numpy()[sel])), 3),
                }
            )
    cols = ["fate_a", "fate_b", "branch_cell_type", "shared_prob", "branch_pseudotime"]
    pairs_df = pd.DataFrame(pairs, columns=cols).sort_values("shared_prob", ascending=False)
    warnings = [] if k >= 2 else [f"only {k} fate; no branch points can be located"]

    summary = {
        "commit_threshold": p.commit_threshold,
        "frac_uncommitted_cells": float(uncommitted.mean()),
        "most_uncertain_cell_type": str(per_type["mean_fate_entropy"].idxmax()),
        "n_fates": k,
        "branch_points": pairs_df.head(10).to_dict(orient="records"),
        "uncommitted_by_cell_type": per_type["frac_uncommitted"].round(3).to_dict(),
    }
    art_m = ctx.record_metrics("find_branch_points", summary, "branch points between fates")
    art_t, tpath = ctx.new_artifact("table", "branch_points", "csv", "branch point per fate pair")
    pairs_df.to_csv(tpath, index=False)
    art_t2, t2path = ctx.new_artifact("table", "commitment_by_cell_type", "csv", "commitment")
    per_type.to_csv(t2path)
    art_f, fpath = ctx.new_artifact("figure", "umap_fate_entropy", "png", "fate entropy")
    plotting.umap_continuous(adata, ent_norm, fpath, "Fate entropy (1 = uncommitted)", "magma")
    return ToolResult(
        tool="find_branch_points",
        summary=summary,
        artifacts=[art_m, art_t, art_t2, art_f],
        warnings=warnings,
    )
