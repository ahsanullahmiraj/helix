"""Collect everything the report needs into results/report_assets/.

Run after 05_make_figures.py. Copies figures (PNG + PDF), tables (CSV + LaTeX),
numbers.json, two example run folders (without the SQLite checkpoint), and Markdown
excerpts of three evaluator episodes (two recoveries and one failure) taken from
trace.jsonl. Also copies the reproducibility check and the results of the extras E2-E5
(literature, scenic, counterfactual, code_analyst) if they exist.

Usage:
    python scripts/07_report_assets.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
OUT = RESULTS / "report_assets"

EXAMPLE_RUNS = {
    "pancreas_wrong_root": "20261112-194735_pancreas_exp_C3_wrong_root_r1",
    "paul15_clean": "20261112-195911_paul15_exp_C3_clean_r1",
}
EPISODES = {
    "recovery_pancreas_wrong_root": "20261112-194735_pancreas_exp_C3_wrong_root_r1",
    "recovery_pancreas_bad_resolution": "20261112-195228_pancreas_exp_C3_bad_resolution_r1",
    "failure_paul15_harsh_qc": "20261112-200759_paul15_exp_C3_harsh_qc_r1",
}
# Per-run figures worth showing in the report (latest attempt of each is used).
RUN_FIGURES = {
    "pancreas_wrong_root": [
        "velocity_stream", "umap_cell_type", "umap_pseudotime", "umap_fate_probs",
        "umap_fate_entropy", "heatmap_tf_drivers", "grn_tf_network",
    ],
    "paul15_clean": ["umap_cell_type", "umap_pseudotime", "umap_fate_probs", "heatmap_tf_drivers"],
}  # fmt: skip


def latest(folder: Path, stem: str) -> Path | None:
    cands = [p for p in folder.glob(f"{stem}*.png") if re.fullmatch(rf"{stem}(-\d+)?", p.stem)]

    def n(p: Path) -> int:
        m = re.search(r"-(\d+)$", p.stem)
        return int(m.group(1)) if m else 1

    return max(cands, key=n) if cands else None


def episode_markdown(name: str, run_id: str) -> str:
    run_dir = RUNS / run_id
    meta = json.loads((run_dir / "run_meta.json").read_text())
    events = [json.loads(x) for x in (run_dir / "trace.jsonl").read_text().splitlines()]
    t0 = datetime.fromisoformat(events[0]["ts"])
    lines = [
        f"# Episode: {name}",
        "",
        (
            f"Run `{run_id}` - dataset **{meta['dataset']}**, condition {meta['condition']}, "
            f"fault `{meta.get('fault') or 'none'}`. Final status **{meta['status']}**, "
            f"retries {meta['total_retries']}, weak steps {meta['weak_steps'] or 'none'}, "
            f"{meta['llm']['calls']} LLM calls, cost <= ${meta['llm']['cost_usd']:.4f}, "
            f"{meta['seconds_total']} s."
        ),
        "",
        (
            "Excerpt of `trace.jsonl` (only fault, failed checks, decisions, limits and the checks "
            "that passed after a correction). Times are seconds from the start of the run."
        ),
        "",
    ]
    for e in events:
        t = (datetime.fromisoformat(e["ts"]) - t0).total_seconds()
        ev = e["event"]
        if ev == "plan":
            p = e["plan"]
            lines.append(
                f"- **{t:5.0f} s planner**: root `{p['root_cell_type']}`, expected terminal "
                f"states {p['expected_terminal_states']}"
            )
        elif ev == "fault_injected":
            lines.append(
                f"- **{t:5.0f} s fault injected** into `{e['step']}`: `{json.dumps(e['params'])}`"
            )
        elif ev == "check" and (not e["passed"] or e["attempt"] > 1):
            res = "PASS after correction" if e["passed"] else "FAIL"
            detail = "" if e["passed"] else ": " + "; ".join(e["failures"])
            lines.append(
                f"- **{t:5.0f} s check `{e['step']}` attempt {e['attempt']}: {res}**{detail} "
                f"(evidence: {', '.join(e.get('artifacts', [])[:2]) or '-'})"
            )
        elif ev == "verdict":
            lines.append(
                f"- **{t:5.0f} s evaluator decision**: `{e['action']}` -> `{e['target_step']}` "
                f"`{json.dumps(e['new_params'])}`  \n  _Diagnosis (LLM):_ {e['diagnosis']}"
            )
        elif ev in ("limit", "auto_weak"):
            lines.append(f"- **{t:5.0f} s {ev.replace('_', ' ')}** at `{e['step']}`: {e['reason']}")
        elif ev == "llm_invalid_output":
            lines.append(f"- {t:5.0f} s LLM output rejected by validation: {e['error'][:200]}")
        elif ev == "run_end":
            lines.append(f"- **{t:5.0f} s run end**: status `{e['status']}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("figures", "tables", "example_runs", "episodes"):
        (OUT / sub).mkdir(parents=True)

    # summary figures and architecture
    for f in sorted((RESULTS / "figures").glob("*")):
        shutil.copy2(f, OUT / "figures" / f.name)
    for f in ("architecture.png", "architecture.svg", "architecture.mmd"):
        shutil.copy2(ROOT / "docs" / f, OUT / "figures" / f)
    # per-run figures
    for key, run_id in EXAMPLE_RUNS.items():
        for stem in RUN_FIGURES[key]:
            src = latest(RUNS / run_id / "figures", stem)
            if src:
                shutil.copy2(src, OUT / "figures" / f"{key}__{stem}.png")
    # tables and numbers
    for f in (
        "main_table.csv",
        "main_table.tex",
        "fault_table.csv",
        "fault_table.tex",
        "runs_metrics.csv",
    ):
        shutil.copy2(RESULTS / f, OUT / "tables" / f)
    shutil.copy2(RESULTS / "numbers.json", OUT / "numbers.json")
    repro = ROOT / "results_rerun" / "reproducibility.md"
    if repro.exists():  # written by scripts/08_compare_reruns.py
        shutil.copy2(repro, OUT / "reproducibility.md")
    lit = RESULTS / "literature"
    if lit.exists():  # written by scripts/09_literature_check.py (extra E2)
        (OUT / "literature").mkdir(exist_ok=True)
        for f in ("summary.md", "hand_check.md", "pairs.csv", "numbers.json"):
            if (lit / f).exists():
                shutil.copy2(lit / f, OUT / "literature" / f)
    sc = RESULTS / "scenic"
    if sc.exists():  # written by scripts/11_scenic_compare.py (extra E3)
        (OUT / "scenic").mkdir(exist_ok=True)
        for f in ("summary.md", "numbers.json", "top_drivers.csv", "scenic_vs_collectri.png",
                  "scenic_vs_collectri.pdf"):  # fmt: skip
            if (sc / f).exists():
                shutil.copy2(sc / f, OUT / "scenic" / f)
    cf = RESULTS / "counterfactual"
    if cf.exists():  # written by scripts/12_counterfactual.py (extra E4)
        shutil.copytree(cf, OUT / "counterfactual", dirs_exist_ok=True)
    ca = RESULTS / "code_analyst"
    if ca.exists():  # written by scripts/13_code_eval.py (extra E5)
        shutil.copytree(ca, OUT / "code_analyst", dirs_exist_ok=True)
    # example run folders (without the SQLite checkpoint)
    for key, run_id in EXAMPLE_RUNS.items():
        shutil.copytree(
            RUNS / run_id,
            OUT / "example_runs" / f"{key}__{run_id}",
            ignore=shutil.ignore_patterns("checkpoints.sqlite"),
        )
    # episode excerpts
    for name, run_id in EPISODES.items():
        (OUT / "episodes" / f"{name}.md").write_text(episode_markdown(name, run_id))

    index = ["# Report assets", "", "Generated by `scripts/07_report_assets.py`. Contents:", ""]
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and "example_runs" not in p.parts:
            index.append(f"- `{p.relative_to(OUT)}`")
    index += [
        "",
        "Example runs (complete folders with report.md, trace.jsonl, figures, tables):",
        "",
    ]
    index += [f"- `example_runs/{d.name}/`" for d in sorted((OUT / "example_runs").iterdir())]
    (OUT / "README.md").write_text("\n".join(index) + "\n")
    n = sum(1 for p in OUT.rglob("*") if p.is_file())
    print(f"{n} files written to results/report_assets/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
