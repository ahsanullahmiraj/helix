"""Literature check (extra E2) on finished runs, scored against the ground-truth drivers.

Takes the top driver TFs per fate from existing runs (default: the clean C3 experiment
runs), labels every unique (dataset, fate, TF) pair from PubMed abstracts with the same
code the agent's literature node uses, and adds the literature driver pairs from
eval/ground_truth_*.yaml as a reference set: how often does the check find support for
TFs that are known drivers?

Outputs in results/literature/: pairs.csv, summary.md, numbers.json, trace.jsonl and
llm_calls.jsonl (all LLM requests and responses). Run folders are not modified.

Usage:
    python scripts/09_literature_check.py
    python scripts/09_literature_check.py --pattern "*_exp_C3_*" --top-n 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import ground_truth
from grn_agent.config import RUNS_DIR, load_llm_settings
from grn_agent.knowledge import load_markers
from grn_agent.literature import Pair, PubMed, check_pair, fate_base, load_terms
from grn_agent.llm import ChatLLM

OUT = ROOT / "results" / "literature"
LABELS = ["supports", "contradicts", "mentioned", "no_evidence", "unverified", "search_failed"]


def top_drivers(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Last tf_drivers result recorded in the run's trace (what the agent reported)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for line in (run_dir / "trace.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "tool_call" and e.get("tool") == "tf_drivers":
            out = e["summary"].get("top_drivers_by_fate", {})
    return out


def gt_pairs(dataset: str, fates: set[str]) -> dict[tuple[str, str], str]:
    """(fate, TF) -> reference key for the literature drivers; 'common' goes to every fate."""
    drivers = ground_truth(dataset)["drivers"]
    out = {}
    for branch, items in drivers.items():
        targets = sorted(fates) if branch == "common" else [branch]
        for fate in targets:
            for d in items:
                out[(fate, d["tf"])] = d["ref"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pattern", default="*_exp_C3_clean_r*", help="run folder glob")
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    runs = sorted(d for d in RUNS_DIR.glob(args.pattern) if (d / "trace.jsonl").exists())
    if not runs:
        print(f"no runs match {args.pattern}")
        return 1
    # unique pairs: (dataset, fate, tf) -> info
    pairs: dict[tuple[str, str, str], dict[str, Any]] = {}
    for d in runs:
        dataset = json.loads((d / "run_meta.json").read_text())["dataset"]
        for fate, drivers in top_drivers(d).items():
            for rank, drv in enumerate(drivers[: args.top_n], 1):
                key = (dataset, fate_base(fate), drv["tf"])
                info = pairs.setdefault(key, {"agent_runs": 0, "best_rank": rank, "gt_ref": ""})
                info["agent_runs"] += 1
                info["best_rank"] = min(info["best_rank"], rank)
    datasets = sorted({k[0] for k in pairs})
    for ds in datasets:
        terminal = set(load_markers(ds).by_role("terminal"))
        for (fate, tf), ref in gt_pairs(ds, terminal).items():
            info = pairs.setdefault((ds, fate, tf), {"agent_runs": 0, "best_rank": None})
            info["gt_ref"] = ref
    print(f"{len(runs)} runs, {len(pairs)} unique (dataset, fate, TF) pairs")

    args.out.mkdir(parents=True, exist_ok=True)
    for f in ("trace.jsonl", "llm_calls.jsonl"):
        (args.out / f).unlink(missing_ok=True)

    def log(e: dict[str, Any]) -> None:
        with open(args.out / "trace.jsonl", "a") as fh:
            fh.write(json.dumps(e, default=str) + "\n")

    llm = ChatLLM(load_llm_settings(), log=log, record_path=args.out / "llm_calls.jsonl")
    source = PubMed()
    aliases: dict[str, list[str]] = {}
    rows = []
    for i, ((ds, fate, tf), info) in enumerate(sorted(pairs.items()), 1):
        terms, organism = load_terms(ds), load_markers(ds).organism
        r = check_pair(Pair(fate, tf, info["best_rank"] or 0), terms, organism, source, llm, log,
                       aliases)  # fmt: skip
        rows.append({"dataset": ds, **info, "in_agent_top": info["agent_runs"] > 0,
                     "in_ground_truth": bool(info.get("gt_ref")), **r})  # fmt: skip
        print(f"[{i}/{len(pairs)}] {ds:8} {fate:15} {tf:9} {r['label']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "pairs.csv", index=False)

    def shares(sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        c = sub["label"].value_counts().reindex(LABELS, fill_value=0)
        return {"n": n, **{k: int(v) for k, v in c.items()},
                "supports_share": round(c["supports"] / n, 3) if n else None}  # fmt: skip

    groups = {
        "agent_top": df[df.in_agent_top],
        "agent_top_not_gt": df[df.in_agent_top & ~df.in_ground_truth],
        "agent_top_and_gt": df[df.in_agent_top & df.in_ground_truth],
        "ground_truth": df[df.in_ground_truth],
        "ground_truth_specific": df[df.in_ground_truth & ~df.gt_ref.isin(_common_refs(datasets))],
    }
    numbers: dict[str, Any] = {
        "runs": [d.name for d in runs],
        "top_n": args.top_n,
        "n_pairs": len(df),
        "llm": {k: round(v, 6) if isinstance(v, float) else v for k, v in llm.totals.items()},
        "llm_invalid_outputs": sum(
            1
            for x in (args.out / "trace.jsonl").read_text().splitlines()
            if json.loads(x).get("event") == "llm_invalid_output"
        ),
        "pubmed_requests": source.stats,
    }
    for ds in [*datasets, "all"]:
        sub = df if ds == "all" else df[df.dataset == ds]
        numbers[ds] = {
            g: shares(sub.loc[sub.index.intersection(v.index)]) for g, v in groups.items()
        }
    (args.out / "numbers.json").write_text(json.dumps(numbers, indent=2))
    write_summary(df, numbers, datasets, args.out / "summary.md")
    print(json.dumps(numbers["all"], indent=1))
    print(f"LLM {numbers['llm']}, invalid outputs {numbers['llm_invalid_outputs']}, "
          f"PubMed {source.stats}")  # fmt: skip
    print(f"-> {args.out.relative_to(ROOT)}/")
    return 0


def _common_refs(datasets: list[str]) -> set[str]:
    return {d["ref"] for ds in datasets for d in ground_truth(ds)["drivers"].get("common", [])}


def write_summary(df: pd.DataFrame, numbers: dict[str, Any], datasets: list[str], path: Path):
    lines = [
        "# Literature check (extra E2) on finished runs",
        "",
        (
            f"Runs: {len(numbers['runs'])} ({', '.join(numbers['runs'])}); top {numbers['top_n']} "
            f"driver TFs per fate; {numbers['n_pairs']} unique (dataset, fate, TF) pairs including "
            "the ground-truth driver pairs. Generated by scripts/09_literature_check.py."
        ),
        "",
        (
            "| Dataset | Pair set | n | supports | contradicts | mentioned | no evidence | "
            "unverified | search failed | supports share |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    names = {
        "agent_top": "agent top TFs",
        "agent_top_not_gt": "agent top TFs, not in ground truth",
        "agent_top_and_gt": "agent top TFs, in ground truth",
        "ground_truth": "ground-truth drivers",
        "ground_truth_specific": "ground-truth drivers (branch-specific)",
    }
    for ds in [*datasets, "all"]:
        for g, label in names.items():
            s = numbers[ds][g]
            if not s["n"]:
                continue
            share = f"{s['supports_share']:.0%}"
            lines.append(
                f"| {ds} | {label} | {s['n']} | {s['supports']} | {s['contradicts']} | "
                f"{s['mentioned']} | {s['no_evidence']} | {s['unverified']} | "
                f"{s['search_failed']} | {share} |"
            )
    lines += ["", "## Pairs with a quoted abstract sentence", ""]
    lines += ["| Dataset | Fate | TF | Agent top | Ground truth | Label | PMID | Quote |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    shown = df[df.label.isin(["supports", "contradicts", "mentioned"])]
    for _, r in shown.sort_values(["dataset", "fate", "label", "tf"]).iterrows():
        quote = str(r["quote"]).replace("|", "/")
        lines.append(
            f"| {r.dataset} | {r.fate} | {r.tf} | {'yes' if r.in_agent_top else 'no'} | "
            f"{'yes' if r.in_ground_truth else 'no'} | {r.label} | {r.pmid} | {quote} |"
        )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
