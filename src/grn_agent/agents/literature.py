"""Literature node (extra E2, optional): PubMed evidence for the top driver TFs.

Runs after the evaluator has finished all steps and before the reporter, only when the
run was started with a literature source (`--literature`). It takes the top TFs per
fate from the tf_drivers result, labels each (fate, TF) pair from PubMed abstracts
(see grn_agent.literature), and writes tab:literature and met:literature.
"""

from __future__ import annotations

import csv
from typing import Any

from grn_agent.agents.common import AgentDeps
from grn_agent.literature import Pair, counts, load_terms, run_check
from grn_agent.state import AgentState

TOP_N = 5  # same as the driver table in the report
COLUMNS = ["fate", "rank", "tf", "rho", "label", "pmid", "year", "title", "quote", "reason",
           "aliases", "n_hits", "pmids_shown", "query", "error"]  # fmt: skip


def driver_pairs(res: dict[str, Any], top_n: int = TOP_N) -> list[Pair]:
    return [
        Pair(fate=fate, tf=d["tf"], rank=i, rho=d.get("rho"))
        for fate, drivers in res.get("top_drivers_by_fate", {}).items()
        for i, d in enumerate(drivers[:top_n], 1)
    ]


def literature_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    ctx = deps.ctx
    res = state.get("results", {}).get("tf_drivers") or {}
    pairs = driver_pairs(res)
    if not pairs:
        rec = {"type": "literature", "status": "skipped", "reason": "no driver-TF result"}
        ctx.log({"event": "literature", **rec})
        return {"literature": rec, "history": [rec]}

    rows = run_check(
        pairs, load_terms(state["dataset"]), deps.markers.organism, deps.literature,
        deps.llm, ctx.log,
    )  # fmt: skip
    tab, path = ctx.new_artifact(
        "table", "literature", "csv", "PubMed evidence label per (fate, driver TF) pair"
    )
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n = counts(rows)
    met = ctx.record_metrics(
        "literature",
        {"n_pairs": len(rows), **n, "top_n_per_fate": TOP_N},
        "literature check: number of (fate, TF) pairs per label",
    )
    status = "failed" if n["search_failed"] == len(rows) else "done"
    keep = ("fate", "rank", "tf", "label", "pmid", "year", "quote")
    rec = {
        "type": "literature",
        "status": status,
        "counts": n,
        "pairs": [{k: r[k] for k in keep} for r in rows],
        "artifacts": [tab.id, met.id],
    }
    ctx.log({"event": "literature", "status": status, "counts": n, "artifacts": rec["artifacts"]})
    artifacts = {**state.get("artifacts", {}), "literature": [tab.id, met.id]}
    return {"literature": rec, "artifacts": artifacts, "history": [{**rec, "pairs": len(rows)}]}
