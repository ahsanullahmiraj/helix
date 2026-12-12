"""Extra E5: score the code analyst on finished runs.

For every run started with `--code` (default: run folders whose label contains
"code_eval_v2", the batch recorded with the final code), this script
- recomputes the two fixed tasks with a reference implementation on the same input
  files the generated code read (runs/<id>/code/input/) and compares them pair by pair:
    driver_dynamics:    |rho - rho_ref| <= 0.01 and n_cells equal
    driver_specificity: |diff - diff_ref| <= 0.01 and the same side of p = 0.05
- collects attempts, first-try passes, sandbox runtime, LLM tokens and cost of the
  code_analyst node, static rejections, and the open questions asked.

Outputs: results/code_analyst/{summary.md, per_run.csv, pairs.csv, numbers.json}.

Usage:
    python scripts/13_code_eval.py                      # runs/*code_eval_v2* (final code)
    python scripts/13_code_eval.py --pattern "*code_eval_r*"   # first batch
    python scripts/13_code_eval.py --runs runs/<id> ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "code_analyst"
TOP_N = 5
TOL = 0.01


def events(run: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run / "trace.jsonl").read_text().splitlines()]


def top_pairs(drv: pd.DataFrame) -> list[tuple[str, str]]:
    top = drv.sort_values("rho", ascending=False).groupby("fate", sort=False).head(TOP_N)
    return list(zip(top["fate"], top["tf"], strict=True))


def reference(inp: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.read_csv(inp / "cells.csv", index_col=0)
    act = pd.read_csv(inp / "tf_activity.csv.gz", index_col=0)
    drv = pd.read_csv(inp / "tf_drivers.csv")
    fcols = [c for c in cells.columns if c.startswith("fate_")]
    lineage = cells[fcols].idxmax(axis=1).str[len("fate_") :]
    prog = cells["cell_role"] == "progenitor"
    dyn, spec = [], []
    for fate, tf in top_pairs(drv):
        sel = (lineage == fate).to_numpy()
        r = spearmanr(act.loc[sel, tf], cells.loc[sel, "pseudotime"]).statistic
        dyn.append({"fate": fate, "tf": tf, "rho_ref": r, "n_cells_ref": int(sel.sum())})
        end = (cells["terminal_fate"] == fate).to_numpy()
        a, b = act.loc[end, tf], act.loc[prog.to_numpy(), tf]
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) and len(b) else np.nan
        spec.append({"fate": fate, "tf": tf, "diff_ref": a.mean() - b.mean(), "pval_ref": p})
    return pd.DataFrame(dyn), pd.DataFrame(spec)


def compare(run: Path, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    ref_dyn, ref_spec = reference(run / "code" / "input")
    rows = []
    got = metrics.get("met:code_driver_dynamics", {}).get("driver_dynamics")
    if got:
        m = ref_dyn.merge(pd.DataFrame(got), on=["fate", "tf"], how="left")
        for _, x in m.iterrows():
            ok = (
                x["rho"] is not None
                and pd.notna(x["rho"])
                and abs(x["rho"] - x["rho_ref"]) <= TOL
                and x["n_cells"] == x["n_cells_ref"]
            )
            rows.append({"task": "driver_dynamics", "fate": x["fate"], "tf": x["tf"],
                         "value": x["rho"], "ref": x["rho_ref"], "match": bool(ok)})  # fmt: skip
    got = metrics.get("met:code_driver_specificity", {}).get("driver_specificity")
    if got:
        m = ref_spec.merge(pd.DataFrame(got), on=["fate", "tf"], how="left")
        for _, x in m.iterrows():
            ok = (
                pd.notna(x["diff"])
                and abs(x["diff"] - x["diff_ref"]) <= TOL
                and pd.notna(x["pval"])
                and (x["pval"] < 0.05) == (x["pval_ref"] < 0.05)
            )
            rows.append({"task": "driver_specificity", "fate": x["fate"], "tf": x["tf"],
                         "value": x["diff"], "ref": x["diff_ref"], "match": bool(ok)})  # fmt: skip
    for r in rows:
        r["run"] = run.name
    return rows


def score_run(run: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta = json.loads((run / "run_meta.json").read_text())
    ev = events(run)
    metrics = json.loads((run / "metrics.json").read_text())
    att = [e for e in ev if e.get("event") == "code_attempt"]
    calls = [e for e in ev if e.get("event") == "llm_call" and e.get("node") == "code_analyst"]
    rejected = [
        e
        for e in ev
        if e.get("event") == "llm_invalid_output"
        and e.get("node") == "code_analyst"
        and "rejected before running" in e.get("error", "")
    ]
    tasks = {t["task"]: t for t in metrics.get("met:code_analyses", {}).get("tasks", [])}
    oq = metrics.get("met:code_open_question", {})
    pairs = compare(run, metrics)
    row = {
        "run": run.name,
        "dataset": json.loads((run / "run_meta.json").read_text()).get("dataset")
        or run.name.split("_")[1],
        "status": meta.get("status"),
        "code_status": meta.get("code_status"),
        "tasks_passed": sum(t["status"] == "passed" for t in tasks.values()),
        "tasks": len(tasks),
        "passed_first_try": sum(
            t["status"] == "passed" and t["attempts"] == 1 for t in tasks.values()
        ),
        "attempts": sum(t["attempts"] for t in tasks.values()),
        "sandbox_runs": len(att),
        "sandbox_failures": sum(not e["passed"] for e in att),
        "static_rejections": len(rejected),
        "sandbox_seconds": round(sum(e.get("seconds", 0) for e in att), 1),
        "code_llm_calls": len(calls),
        "code_prompt_tokens": sum(e["prompt_tokens"] for e in calls),
        "code_completion_tokens": sum(e["completion_tokens"] for e in calls),
        "code_cost_usd": round(sum(e["cost_usd"] for e in calls), 5),
        "run_cost_usd": meta.get("llm", {}).get("cost_usd"),
        "dyn_match": np.mean(
            [p["match"] for p in pairs if p["task"] == "driver_dynamics"] or [np.nan]
        ),
        "spec_match": np.mean(
            [p["match"] for p in pairs if p["task"] == "driver_specificity"] or [np.nan]
        ),
        "open_question": oq.get("question"),
        "open_answer": oq.get("answer"),
    }
    for t, v in tasks.items():
        row[f"{t}_attempts"] = v["attempts"]
        row[f"{t}_status"] = v["status"]
    return row, pairs


def pct(x: float) -> str:
    return "-" if pd.isna(x) else f"{100 * x:.0f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="*", type=Path, default=None)
    ap.add_argument("--pattern", default="*code_eval_v2*", help="run folder glob under runs/")
    args = ap.parse_args()
    runs = args.runs or sorted((ROOT / "runs").glob(args.pattern))
    runs = [r for r in runs if (r / "run_meta.json").exists() and (r / "code" / "input").exists()]
    if not runs:
        print("no runs with code analyses found")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rows, pairs = [], []
    for r in runs:
        row, p = score_run(r)
        rows.append(row)
        pairs += p
    df, pf = pd.DataFrame(rows), pd.DataFrame(pairs)
    df.to_csv(OUT / "per_run.csv", index=False)
    pf.to_csv(OUT / "pairs.csv", index=False)
    numbers: dict[str, Any] = {}
    lines = [
        "# Code analyst (extra E5)",
        "",
        (
            "Live agent runs with `--code`. Each run asks three follow-up questions answered "
            "by LLM-written Python in the bwrap sandbox. The two fixed tasks are compared pair "
            f"by pair with a reference implementation on the same inputs (tolerance {TOL}). "
            "Generated by scripts/13_code_eval.py."
        ),
        "",
        "| | " + " | ".join(df["dataset"].unique()) + " | all |",
        "|---|" + "---|" * (df["dataset"].nunique() + 1),
    ]
    groups = [*((d, g) for d, g in df.groupby("dataset", sort=False)), ("all", df)]
    stats = {}
    for name, g in groups:
        pg = pf[pf["run"].isin(g["run"])] if len(pf) else pf
        stats[name] = {
            "n_runs": len(g),
            "tasks_passed": int(g["tasks_passed"].sum()),
            "tasks": int(g["tasks"].sum()),
            "passed_first_try": int(g["passed_first_try"].sum()),
            "attempts": int(g["attempts"].sum()),
            "static_rejections": int(g["static_rejections"].sum()),
            "sandbox_failures": int(g["sandbox_failures"].sum()),
            "dyn_match": float(pg.loc[pg["task"] == "driver_dynamics", "match"].mean())
            if len(pg)
            else np.nan,
            "spec_match": float(pg.loc[pg["task"] == "driver_specificity", "match"].mean())
            if len(pg)
            else np.nan,
            "sandbox_seconds_mean": float(g["sandbox_seconds"].mean()),
            "code_cost_usd_mean": float(g["code_cost_usd"].mean()),
            "run_cost_usd_mean": float(g["run_cost_usd"].mean()),
            "code_tokens_mean": float(
                (g["code_prompt_tokens"] + g["code_completion_tokens"]).mean()
            ),
        }
    numbers = stats
    keys = [
        ("Runs", lambda s: str(s["n_runs"])),
        ("Tasks passed", lambda s: f"{s['tasks_passed']}/{s['tasks']}"),
        ("Passed on the first try", lambda s: f"{s['passed_first_try']}/{s['tasks']}"),
        ("Attempts (scripts written)", lambda s: str(s["attempts"])),
        ("Scripts rejected by the static check", lambda s: str(s["static_rejections"])),
        ("Sandbox runs that failed the output check", lambda s: str(s["sandbox_failures"])),
        ("Driver dynamics: pairs matching the reference", lambda s: pct(s["dyn_match"])),
        ("Driver specificity: pairs matching the reference", lambda s: pct(s["spec_match"])),
        ("Sandbox time per run, s", lambda s: f"{s['sandbox_seconds_mean']:.1f}"),
        ("LLM tokens of the code node per run", lambda s: f"{s['code_tokens_mean']:.0f}"),
        ("Cost of the code node per run, $", lambda s: f"{s['code_cost_usd_mean']:.4f}"),
        ("Cost of the whole run, $", lambda s: f"{s['run_cost_usd_mean']:.4f}"),
    ]
    for label, fn in keys:
        lines.append(f"| {label} | " + " | ".join(fn(stats[n]) for n, _ in groups) + " |")
    lines += ["", "## Open questions asked", ""]
    for _, x in df.iterrows():
        lines.append(f"- {x['run']} ({x.get('open_question_status', '-')}): {x['open_question']}")
        lines.append(f"  - Answer: {x['open_answer']}")
    lines.append("")
    mism = pf[~pf["match"]] if len(pf) else pf
    if len(mism):
        lines += ["## Pairs that do not match the reference", "",
                  "| run | task | fate | TF | value | reference |", "|---|---|---|---|---|---|"]  # fmt: skip
        for _, x in mism.head(30).iterrows():
            lines.append(
                f"| {x['run']} | {x['task']} | {x['fate']} | {x['tf']} | {x['value']} | {x['ref']:.4f} |"
            )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print((OUT / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
