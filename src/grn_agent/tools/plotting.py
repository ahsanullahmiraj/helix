"""Plotting helpers. All figures are written with the non-interactive Agg backend."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from anndata import AnnData

DPI = 150


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def umap_categorical(adata: AnnData, key: str, path: Path, title: str = "") -> None:
    xy = adata.obsm["X_umap"]
    cats = adata.obs[key].astype("category")
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(cats.cat.categories):
        m = (cats == c).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=4, color=cmap(i % 20), label=f"{c} ({m.sum()})")
    ax.set_title(title or key)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=3, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    _save(fig, path)


def umap_continuous(
    adata: AnnData, values: np.ndarray, path: Path, title: str, cmap: str = "viridis"
) -> None:
    xy = adata.obsm["X_umap"]
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    sc = ax.scatter(xy[order, 0], xy[order, 1], c=values[order], s=4, cmap=cmap)
    fig.colorbar(sc, ax=ax, shrink=0.7)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    _save(fig, path)


def umap_grid(adata: AnnData, values: np.ndarray, names: list[str], path: Path, title: str) -> None:
    n = len(names)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    xy = adata.obsm["X_umap"]
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.3 * nrow), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= n:
            ax.axis("off")
            continue
        v = values[:, i]
        order = np.argsort(v)
        s = ax.scatter(xy[order, 0], xy[order, 1], c=v[order], s=3, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(names[i], fontsize=9)
    fig.colorbar(s, ax=axes.ravel().tolist(), shrink=0.6)
    fig.suptitle(title)
    _save(fig, path)


def heatmap(df: pd.DataFrame, path: Path, title: str, cmap: str = "RdBu_r", center: bool = True):
    import seaborn as sns

    h = max(3.0, 0.28 * df.shape[0] + 1.5)
    w = max(4.0, 0.45 * df.shape[1] + 2.5)
    fig, ax = plt.subplots(figsize=(w, h))
    kw = {"center": 0} if center else {}
    sns.heatmap(df, cmap=cmap, ax=ax, cbar_kws={"shrink": 0.6}, **kw)
    ax.set_title(title)
    _save(fig, path)


def network(g: nx.DiGraph, path: Path, title: str, seed: int, color_attr: str = "lineage") -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    pos = nx.spring_layout(g, seed=seed, k=1.2 / max(1, np.sqrt(g.number_of_nodes())))
    groups = sorted({str(g.nodes[n].get(color_attr, "other")) for n in g.nodes})
    cmap = plt.get_cmap("tab10")
    colors = [cmap(groups.index(str(g.nodes[n].get(color_attr, "other"))) % 10) for n in g.nodes]
    pr = np.array([g.nodes[n].get("pagerank", 0.01) for n in g.nodes])
    sizes = 200 + 3000 * pr / (pr.max() if pr.max() > 0 else 1)
    ecol = ["#c0392b" if d.get("weight", 1) > 0 else "#2c3e50" for _, _, d in g.edges(data=True)]
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color=ecol, alpha=0.4, arrowsize=8, width=0.8)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=sizes, alpha=0.9)
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=7)
    for i, grp in enumerate(groups):
        ax.scatter([], [], color=cmap(i % 10), label=grp)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(title + "  (red = activation, dark = repression; size = PageRank)")
    ax.axis("off")
    _save(fig, path)
