"""Export a run's driver-TF network for Cytoscape.

Writes to results/cytoscape/<run_id>/:
  network.graphml   nodes and edges with all attributes (File > Import > Network from File)
  nodes.csv         node table: is_tf, lineage, pagerank, betweenness, degrees, best_rho, best_fate
  edges.csv         edge table: source, target, weight (+1 activation, -1 repression)

Usage:
    python scripts/06_export_cytoscape.py                 # latest completed agent run
    python scripts/06_export_cytoscape.py --run <run_id>
"""

from __future__ import annotations

import argparse
import json
import sys

import networkx as nx
import pandas as pd

from grn_agent.config import RESULTS_DIR, RUNS_DIR


def latest_run() -> str:
    for d in sorted(RUNS_DIR.glob("*"), reverse=True):
        meta = d / "run_meta.json"
        if (
            meta.exists()
            and list((d / "tables").glob("grn*.graphml"))
            and json.loads(meta.read_text()).get("status") == "completed"
        ):
            return d.name
    raise SystemExit("no completed run with a network found in runs/")


def newest(paths: list) -> object:
    return max(paths, key=lambda p: p.stat().st_mtime)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None, help="run id (folder name in runs/)")
    args = parser.parse_args()
    run_id = args.run or latest_run()
    run_dir = RUNS_DIR / run_id

    g = nx.read_graphml(newest(list((run_dir / "tables").glob("grn*.graphml"))))
    drivers = pd.read_csv(newest(list((run_dir / "tables").glob("tf_drivers*.csv"))))
    best = drivers.sort_values("rho", ascending=False).drop_duplicates("tf").set_index("tf")
    for n, data in g.nodes(data=True):
        if n in best.index:
            data["best_rho"] = float(best.loc[n, "rho"])
            data["best_fate"] = str(best.loc[n, "fate"])
        data["label"] = n

    out = RESULTS_DIR / "cytoscape" / run_id
    out.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(g, out / "network.graphml")
    nodes = pd.DataFrame([{"id": n, **d} for n, d in g.nodes(data=True)])
    nodes.to_csv(out / "nodes.csv", index=False)
    edges = pd.DataFrame([{"source": u, "target": v, **d} for u, v, d in g.edges(data=True)])
    edges.to_csv(out / "edges.csv", index=False)
    n_tf = int(nodes["is_tf"].astype(str).str.lower().eq("true").sum())
    print(f"run {run_id}: {g.number_of_nodes()} nodes ({n_tf} TFs), {g.number_of_edges()} edges")
    print(
        f"written to {out.relative_to(RESULTS_DIR.parent)}/ (network.graphml, nodes.csv, edges.csv)"
    )
    print("Cytoscape: File > Import > Network from File > network.graphml; style nodes by")
    print("'lineage' (colour) and 'pagerank' (size), edges by 'weight' (colour: +1 / -1).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
