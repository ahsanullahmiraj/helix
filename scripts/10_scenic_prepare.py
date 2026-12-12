"""Extra E3, step 1 of 3: export the analysed cells of a clean C3 run for pySCENIC.

Replays a recorded clean C3 run (no API calls; tools are deterministic and seeded) into
data/scenic/<dataset>/replay/, checks that the replay reproduces the original driver
table, and writes what pySCENIC and the comparison need to data/scenic/<dataset>/:

    expr_lognorm.npz   cells x genes, log-normalised (same matrix decoupler used)
    genes.txt cells.txt hvg.txt
    obs.csv            cell type, pseudotime, terminal state, fate probabilities
    collectri_activity.npz + collectri_tfs.txt   decoupler ULM activity (cells x TFs)
    meta.json          source run, sizes, CollecTRI step runtime

Step 2 runs in the separate `scenic` env: scripts/scenic/run_pyscenic.py.
Step 3 compares: scripts/11_scenic_compare.py.

Usage:
    python scripts/10_scenic_prepare.py --dataset pancreas
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grn_agent.config import DATA_DIR, RUNS_DIR
from grn_agent.graph import run_agent
from grn_agent.llm import ReplayLLM

SOURCE_RUNS = {  # clean C3 experiment runs (repeat 1)
    "pancreas": "20261112-194307_pancreas_exp_C3_clean_r1",
    "paul15": "20261112-195911_paul15_exp_C3_clean_r1",
}


def tool_seconds(run_dir: Path, tool: str) -> float:
    secs = [
        e["seconds"]
        for e in map(json.loads, (run_dir / "trace.jsonl").read_text().splitlines())
        if e.get("event") == "tool_call" and e.get("tool") == tool
    ]
    return float(secs[-1]) if secs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(SOURCE_RUNS))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    src = RUNS_DIR / SOURCE_RUNS[args.dataset]
    out = DATA_DIR / "scenic" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    meta_src = json.loads((src / "run_meta.json").read_text())

    def factory(ctx):
        return ReplayLLM(src / "llm_calls.jsonl", log=ctx.log)

    ctx = None
    for _node, _u, ctx in run_agent(
        args.dataset,
        factory,
        goal=meta_src["goal"],
        label="scenic_prep",
        runs_dir=out / "replay",
    ):
        pass
    same = (ctx.run_dir / "tables" / "tf_drivers.csv").read_bytes() == (
        src / "tables" / "tf_drivers.csv"
    ).read_bytes()
    print(f"replay {ctx.run_id}: driver table identical to the source run: {same}")
    if not same:
        print("replay differs from the source run; stopping")
        return 1

    adata = ctx.adata
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    sp.save_npz(out / "expr_lognorm.npz", X.astype(np.float32))
    (out / "genes.txt").write_text("\n".join(adata.var_names) + "\n")
    (out / "cells.txt").write_text("\n".join(adata.obs_names) + "\n")
    (out / "hvg.txt").write_text("\n".join(adata.var_names[adata.var["highly_variable"]]) + "\n")
    obs = adata.obs[["cell_type", "pseudotime"]].copy()
    probs = np.asarray(adata.obsm["fate_probs"])
    for j, f in enumerate(adata.uns["fate_names"]):
        obs[f"fate_{f}"] = probs[:, j]
    obs.to_csv(out / "obs.csv")
    act = adata.obsm["tf_activity"]
    np.savez_compressed(out / "collectri_activity.npz", act=act.to_numpy(np.float32))
    (out / "collectri_tfs.txt").write_text("\n".join(act.columns) + "\n")
    meta = {
        "dataset": args.dataset,
        "source_run": src.name,
        "replay_run": ctx.run_id,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_hvg": int(adata.var["highly_variable"].sum()),
        "fates": list(adata.uns["fate_names"]),
        "n_collectri_tfs": int(act.shape[1]),
        "collectri_tf_activity_seconds": tool_seconds(src, "tf_activity"),
        "collectri_tf_drivers_seconds": tool_seconds(src, "tf_drivers"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
