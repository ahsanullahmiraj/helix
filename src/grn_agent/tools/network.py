"""grn_centrality: TF-target subnetwork of driver TFs and network centrality."""

from __future__ import annotations

import networkx as nx
import pandas as pd
from pydantic import BaseModel, Field

from grn_agent.tools import plotting
from grn_agent.tools.base import RunContext, ToolError, ToolResult
from grn_agent.tools.tf_activity import load_network


class GRNParams(BaseModel):
    top_k_per_fate: int = Field(10, ge=3, le=50, description="driver TFs taken per fate")
    targets: str = Field("hvg", pattern="^(hvg|tfs_only)$", description="which targets to keep")
    min_edge_weight: float = Field(0.0, ge=0.0, le=1.0, description="minimum |edge weight|")


def grn_centrality(ctx: RunContext, p: GRNParams) -> ToolResult:
    adata = ctx.require_adata()
    drivers: dict[str, list[str]] | None = ctx.objects.get("tf_drivers")
    if not drivers:
        raise ToolError("no driver TFs; run tf_drivers first")
    tf_fate: dict[str, str] = {}
    for fate, tfs in drivers.items():
        for tf in tfs[: p.top_k_per_fate]:
            tf_fate[tf] = fate if tf not in tf_fate else "shared"
    if not tf_fate:
        raise ToolError("tf_drivers returned no significant TFs; nothing to build")

    net = load_network()
    net = net[net["weight"].abs() >= p.min_edge_weight]
    keep_targets = set(tf_fate)
    if p.targets == "hvg":
        keep_targets |= set(adata.var_names[adata.var["highly_variable"].to_numpy()])
    sub = net[net["source"].isin(tf_fate) & net["target"].isin(keep_targets)]

    g = nx.DiGraph()
    for tf, fate in tf_fate.items():
        g.add_node(tf, is_tf=True, lineage=fate)
    for s, t, w in sub[["source", "target", "weight"]].itertuples(index=False):
        if t not in g:
            g.add_node(t, is_tf=False, lineage="target")
        g.add_edge(s, t, weight=float(w))

    # PageRank on reversed edges: regulators of many well-connected targets rank high.
    pr = nx.pagerank(g.reverse(copy=True), alpha=0.85, weight=None)  # weights are signed
    btw = nx.betweenness_centrality(g, normalized=True, weight=None)
    rows = []
    for n_ in g.nodes:
        g.nodes[n_]["pagerank"] = pr[n_]
        g.nodes[n_]["betweenness"] = btw[n_]
        g.nodes[n_]["out_degree"] = g.out_degree(n_)
        g.nodes[n_]["in_degree"] = g.in_degree(n_)
        rows.append({"node": n_, **g.nodes[n_]})
    nodes = pd.DataFrame(rows).sort_values("pagerank", ascending=False)
    tf_rows = nodes[nodes["is_tf"]]

    art_g, gpath = ctx.new_artifact("data", "grn", "graphml", "driver TF network (Cytoscape)")
    nx.write_graphml(g, gpath)
    art_t, tpath = ctx.new_artifact("table", "grn_centrality", "csv", "node centrality")
    nodes.to_csv(tpath, index=False)
    tf_graph = g.subgraph(list(tf_fate)).copy()
    art_f, fpath = ctx.new_artifact("figure", "grn_tf_network", "png", "TF-TF regulatory network")
    plotting.network(tf_graph, fpath, "Driver TF network", seed=ctx.seed)

    summary = {
        "n_tf_nodes": len(tf_fate),
        "n_target_nodes": g.number_of_nodes() - len(tf_fate),
        "n_edges": g.number_of_edges(),
        "n_tf_tf_edges": tf_graph.number_of_edges(),
        "top_tfs_by_pagerank": tf_rows.head(10)[["node", "lineage", "pagerank"]]
        .round(4)
        .to_dict(orient="records"),
        "top_tfs_by_out_degree": tf_rows.sort_values("out_degree", ascending=False)
        .head(10)[["node", "lineage", "out_degree"]]
        .to_dict(orient="records"),
        "top_tfs_by_betweenness": tf_rows.sort_values("betweenness", ascending=False)
        .head(5)[["node", "lineage", "betweenness"]]
        .round(4)
        .to_dict(orient="records"),
    }
    art_m = ctx.record_metrics("grn_centrality", summary, "network centrality of driver TFs")
    return ToolResult(
        tool="grn_centrality", summary=summary, artifacts=[art_m, art_g, art_t, art_f]
    )
