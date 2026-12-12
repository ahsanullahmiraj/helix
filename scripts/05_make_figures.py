"""Build all experiment tables, figures and numbers.json from the raw run folders.

Reads results/experiments/index.csv (written by 04_run_experiments.py), scores every
run with eval/metrics.py, and writes to results/:
  runs_metrics.csv     one row per run (all metrics)
  main_table.csv/.tex  mean (sd) per dataset x scenario x condition
  fault_table.csv/.tex detection and recovery per fault scenario
  numbers.json         every number the report quotes
  figures/             outcomes.{png,pdf}, faults.{png,pdf}, cost.{png,pdf}

Usage:
    python scripts/05_make_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import run_metrics

RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
INDEX = RESULTS / "experiments" / "index.csv"
FIG = RESULTS / "figures"

# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs, light mode).
# Slots 1-5 of the dataviz reference palette (validated: adjacent pairs, light mode).
COLORS = {"C1": "#2a78d6", "C2": "#eb6834", "C3": "#1baf7a", "C4": "#eda100", "C5": "#e87ba4"}
NAMES = {
    "C1": "C1 fixed pipeline",
    "C2": "C2 one-shot LLM",
    "C3": "C3 agent (DeepSeek)",
    "C4": "C4 agent (local qwen2.5 7B)",
    "C5": "C5 agent (local qwen2.5 3B)",
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SCEN = ["clean", "wrong_root", "bad_resolution", "harsh_qc"]
MAIN_CONDS = ["C1", "C2", "C3"]  # main experiment; C4/C5 (extra E1) get fig_local
CONDS = MAIN_CONDS  # set in main() to the main conditions present
METRICS = [
    "completed", "ari", "nmi", "annotation_accuracy", "direction_correct", "direction_rho",
    "terminal_recovery", "terminal_spurious", "driver_recall@10", "driver_recall@25",
    "retries", "llm_calls", "cost_usd", "seconds",
]  # fmt: skip


def collect() -> pd.DataFrame:
    idx = pd.read_csv(INDEX)
    rows = []
    for r in idx.itertuples(index=False):
        d = RUNS / str(r.run_id)
        if not isinstance(r.run_id, str) or not (d / "run_meta.json").exists():
            continue
        m = run_metrics(d)
        m.update(condition=r.condition, scenario=r.scenario, repeat=r.repeat)
        rows.append(m)
    df = pd.DataFrame(rows)
    for c in ("direction_correct", "completed", "fault_detected", "fault_recovered"):
        if c in df:
            df[c] = pd.to_numeric(df[c].map({True: 1.0, False: 0.0}), errors="coerce").where(
                df[c].notna()
            )
    return df


def summarise(df: pd.DataFrame, metrics: list[str], keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys)
    out = g[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_runs"] = g.size()
    return out.reset_index()


def latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    """Minimal booktabs table (pandas to_latex needs a newer jinja2 than the env has)."""
    cols = list(df.columns)
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\begin{tabular}{" + "l" * 3 + "r" * (len(cols) - 3) + "}", "\\toprule",
        " & ".join(c.replace("_", "\\_").replace("@", "@") for c in cols) + " \\\\", "\\midrule",
    ]  # fmt: skip
    for row in df.itertuples(index=False):
        lines.append(" & ".join(str(v).replace("_", "\\_") for v in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def fmt(mean: float, sd: float, n: int, pct: bool = False) -> str:
    if pd.isna(mean):
        return "-"
    if pct:
        return f"{100 * mean:.0f}%"
    return f"{mean:.2f}" if n < 2 or pd.isna(sd) else f"{mean:.2f} ({sd:.2f})"


# ---- figures ------------------------------------------------------------------------
def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped_bars(ax, summ: pd.DataFrame, metric: str, ylim=(0, 1.05), pct=False) -> None:
    w = 0.8 / len(CONDS)
    x = np.arange(len(SCEN))
    for i, c in enumerate(CONDS):
        sub = summ[summ["condition"] == c].set_index("scenario").reindex(SCEN)
        vals = sub[f"{metric}_mean"].to_numpy(dtype=float)
        sds = sub[f"{metric}_std"].to_numpy(dtype=float)
        pos = x + (i - (len(CONDS) - 1) / 2) * w
        ax.bar(pos, np.nan_to_num(vals), w, color=COLORS[c], edgecolor=SURFACE, lw=2,
               label=NAMES[c], zorder=2)  # fmt: skip
        ok = ~np.isnan(sds)
        ax.errorbar(pos[ok], vals[ok], yerr=sds[ok], fmt="none", ecolor=INK2, elinewidth=1,
                    capsize=2, zorder=3)  # fmt: skip
        for p, v in zip(pos, vals, strict=True):
            if not np.isnan(v):
                txt = f"{100 * v:.0f}" if pct else f"{v:.2f}"
                ax.text(p, v + 0.02 * (ylim[1] - ylim[0]), txt, ha="center", va="bottom",
                        fontsize=6, color=INK2)  # fmt: skip
    ax.set_xticks(x, [s.replace("_", "\n") for s in SCEN])
    ax.set_ylim(*ylim)
    _style(ax)


def fig_outcomes(summ: pd.DataFrame) -> None:
    panels = [
        ("terminal_recovery", "Terminal states recovered"),
        ("direction_correct", "Trajectory direction correct"),
        ("annotation_accuracy", "Annotation accuracy"),
        ("driver_recall@10", "Driver-TF recall@10"),
    ]
    datasets = list(summ["dataset"].unique())
    fig, axes = plt.subplots(len(datasets), 4, figsize=(15, 3.3 * len(datasets)), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for r, ds in enumerate(datasets):
        s = summ[summ["dataset"] == ds]
        for c, (m, title) in enumerate(panels):
            ax = axes[r, c]
            grouped_bars(ax, s, m, pct=True)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
            ax.set_title(f"{ds}: {title}", fontsize=9.5, color=INK, loc="left")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(CONDS), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "outcomes")


def fig_faults(df: pd.DataFrame) -> None:
    f = df[(df["scenario"] != "clean") & df["condition"].isin(["C2", "C3"])]
    datasets = list(f["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 3.4), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    faults = SCEN[1:]
    for k, ds in enumerate(datasets):
        ax = axes[0, k]
        s = f[f["dataset"] == ds]
        x = np.arange(len(faults))
        bars = [
            ("C2", "fault_detected", "C2: problem flagged by a check", None),
            ("C3", "fault_detected", "C3: problem detected", None),
            ("C3", "fault_param_corrected", "C3: faulted parameter corrected", ".."),
            ("C3", "fault_recovered", "C3: run completed after correction", "////"),
        ]
        w = 0.2
        for i, (cond, col, lab, hatch) in enumerate(bars):
            v = s[s["condition"] == cond].groupby("scenario")[col].mean().reindex(faults)
            pos = x + (i - 1.5) * w
            color = COLORS[cond]
            ax.bar(pos, v.fillna(0), w, color=color, edgecolor=SURFACE, lw=2, hatch=hatch,
                   label=lab, zorder=2)  # fmt: skip
            for p, val in zip(pos, v, strict=True):
                if not pd.isna(val):
                    ax.text(p, val + 0.02, f"{100 * val:.0f}%", ha="center", va="bottom",
                            fontsize=7, color=INK2)  # fmt: skip
        ax.set_xticks(x, [s_.replace("_", "\n") for s_ in faults])
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(f"{ds}: fault detection and recovery", fontsize=9.5, color=INK, loc="left")
        _style(ax)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.04))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "faults")


def fig_cost(df: pd.DataFrame) -> None:
    """Three separate single-axis panels: LLM calls, cost, wall-clock time per run."""
    panels = [("llm_calls", "LLM calls per run"), ("cost_usd", "Cost per run (USD, upper bound)"),
              ("seconds", "Wall-clock time per run (s)")]  # fmt: skip
    datasets = list(df["dataset"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    fig.patch.set_facecolor(SURFACE)
    for ax, (m, title) in zip(axes, panels, strict=True):
        w = 0.8 / len(CONDS)
        x = np.arange(len(datasets))
        for i, c in enumerate(CONDS):
            g = df[df["condition"] == c].groupby("dataset")[m]
            mean = g.mean().reindex(datasets)
            sd = g.std().reindex(datasets)
            pos = x + (i - (len(CONDS) - 1) / 2) * w
            ax.bar(pos, mean.fillna(0), w, color=COLORS[c], edgecolor=SURFACE, lw=2,
                   label=NAMES[c], zorder=2)  # fmt: skip
            ax.errorbar(pos, mean, yerr=sd, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
            top = (mean + sd.fillna(0)).max() if len(mean) else 0
            for p, v in zip(pos, mean, strict=True):
                if not pd.isna(v):
                    label = f"{v:.3f}" if m == "cost_usd" else f"{v:.0f}"
                    ax.text(p, v + 0.03 * top, label, ha="center", va="bottom", fontsize=7,
                            color=INK2)  # fmt: skip
        ax.set_xticks(x, datasets)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        _style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(CONDS), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.05))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "cost")


def fig_local(df: pd.DataFrame) -> None:
    """Extra E1: the agent with DeepSeek (C3) vs local models (C4 7B, C5 3B)."""
    conds = [c for c in ("C3", "C4", "C5") if c in set(df["condition"])]
    d = df[df["condition"].isin(conds)]
    panels = [
        ("completed", "Runs completed", True),
        ("fault_recovered", "Faults recovered", True),
        ("terminal_recovery", "Terminal states recovered", True),
        ("llm_invalid_outputs", "Rejected LLM outputs per run", False),
        ("llm_latency_mean", "Mean seconds per LLM call", False),
        ("seconds", "Wall-clock time per run (s)", False),
    ]
    datasets = list(d["dataset"].unique())
    fig, grid = plt.subplots(2, 3, figsize=(10, 6))
    fig.patch.set_facecolor(SURFACE)
    axes = list(grid.flat)
    for ax, (m, title, pct) in zip(axes, panels, strict=True):
        w = 0.8 / len(conds)
        x = np.arange(len(datasets))
        for i, c in enumerate(conds):
            mean = d[d["condition"] == c].groupby("dataset")[m].mean().reindex(datasets)
            pos = x + (i - (len(conds) - 1) / 2) * w
            ax.bar(pos, mean.fillna(0), w, color=COLORS[c], edgecolor=SURFACE, lw=2,
                   label=NAMES[c], zorder=2)  # fmt: skip
            for p_, v in zip(pos, mean, strict=True):
                if not pd.isna(v):
                    txt = f"{100 * v:.0f}%" if pct else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
                    ax.text(p_, v, txt, ha="center", va="bottom", fontsize=7, color=INK2)
        if pct:
            ax.set_ylim(0, 1.15)
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_xticks(x, datasets)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        _style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(conds), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "local_llm")


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------
def main() -> int:
    global RESULTS, RUNS, INDEX, FIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    args = parser.parse_args()
    RESULTS, RUNS = args.results_dir.resolve(), args.runs_dir.resolve()
    INDEX, FIG = RESULTS / "experiments" / "index.csv", RESULTS / "figures"
    warnings.filterwarnings("ignore")
    if not INDEX.exists():
        raise SystemExit("no results/experiments/index.csv; run scripts/04_run_experiments.py")
    df = collect()
    global CONDS
    CONDS = [c for c in MAIN_CONDS if c in set(df["condition"])]
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "runs_metrics.csv", index=False)
    metrics = [m for m in METRICS if m in df]
    summ = summarise(df, metrics, ["dataset", "scenario", "condition"])

    # main table: readable mean (sd)
    rows = []
    for d in summ.to_dict(orient="records"):
        rows.append(
            {
                "dataset": d["dataset"],
                "scenario": d["scenario"],
                "condition": d["condition"],
                "runs": d["n_runs"],
                "completed": fmt(d["completed_mean"], 0, 1, pct=True),
                "ARI": fmt(d["ari_mean"], d["ari_std"], d["n_runs"]),
                "annot_acc": fmt(
                    d["annotation_accuracy_mean"], d["annotation_accuracy_std"], d["n_runs"]
                ),
                "direction_ok": fmt(d["direction_correct_mean"], 0, 1, pct=True),
                "terminal_rec": fmt(
                    d["terminal_recovery_mean"], d["terminal_recovery_std"], d["n_runs"]
                ),
                "spurious": fmt(
                    d["terminal_spurious_mean"], d["terminal_spurious_std"], d["n_runs"]
                ),
                "recall@10": fmt(
                    d["driver_recall@10_mean"], d["driver_recall@10_std"], d["n_runs"]
                ),
                "retries": fmt(d["retries_mean"], d["retries_std"], d["n_runs"]),
                "cost_usd": f"{d['cost_usd_mean']:.4f}",
                "seconds": f"{d['seconds_mean']:.0f}",
            }
        )
    order = {s: i for i, s in enumerate(SCEN)}
    main_tab = pd.DataFrame(rows).sort_values(
        ["dataset", "scenario", "condition"],
        key=lambda s: s.map(order) if s.name == "scenario" else s,
    )
    main_tab.to_csv(RESULTS / "main_table.csv", index=False)
    latex(
        main_tab,
        RESULTS / "main_table.tex",
        "Outcome and cost per dataset, scenario and condition; mean (sd) over repeats.",
        "tab:main",
    )

    faulted = df[df["scenario"] != "clean"]
    ft = (
        faulted.groupby(["dataset", "scenario", "condition"])
        .agg(
            runs=("run_id", "size"),
            detected=("fault_detected", "mean"),
            param_corrected=("fault_param_corrected", "mean"),
            recovered=("fault_recovered", "mean"),
            direction_ok=("direction_correct", "mean"),
            terminal_rec=("terminal_recovery", "mean"),
            ari=("ari", "mean"),
            retries=("retries", "mean"),
        )
        .reset_index()
    )
    ft.to_csv(RESULTS / "fault_table.csv", index=False)
    ftx = ft.copy()
    for c in ("detected", "param_corrected", "recovered", "direction_ok"):
        ftx[c] = ftx[c].map(lambda v: "-" if pd.isna(v) else f"{100 * v:.0f}\\%")
    for c in ("terminal_rec", "ari", "retries"):
        ftx[c] = ftx[c].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    latex(
        ftx,
        RESULTS / "fault_table.tex",
        "Fault detection and recovery (C1 has no checks).",
        "tab:faults",
    )

    numbers = {
        "n_runs": len(df),
        "n_runs_by_condition": df["condition"].value_counts().to_dict(),
        "total_cost_usd": round(float(df["cost_usd"].sum()), 4),
        "mean_cost_usd_per_run": df.groupby("condition")["cost_usd"].mean().round(4).to_dict(),
        "mean_seconds_per_run": df.groupby("condition")["seconds"].mean().round(1).to_dict(),
        "mean_llm_calls_per_run": df.groupby("condition")["llm_calls"].mean().round(1).to_dict(),
        "completion_rate": df.groupby("condition")["completed"].mean().round(3).to_dict(),
        "fault_detected_rate": faulted.groupby("condition")["fault_detected"]
        .mean()
        .round(3)
        .to_dict(),
        "fault_recovered_rate": faulted.groupby("condition")["fault_recovered"]
        .mean()
        .round(3)
        .to_dict(),
        "llm_invalid_outputs_per_run": df.groupby("condition")["llm_invalid_outputs"]
        .mean()
        .round(2)
        .to_dict(),
        "executor_fallbacks_per_run": df.groupby("condition")["executor_fallbacks"]
        .mean()
        .round(2)
        .to_dict(),
        "llm_latency_mean_s": df.groupby("condition")["llm_latency_mean"].mean().round(2).to_dict(),
        "random_recall@10": df.groupby("dataset")["driver_recall@10_random"]
        .mean()
        .round(4)
        .to_dict(),
        "by_cell": {},
    }
    for d in summ.to_dict(orient="records"):
        cell = numbers["by_cell"].setdefault(d["dataset"], {}).setdefault(d["scenario"], {})
        cell[d["condition"]] = {
            k[: -len("_mean")]: (None if pd.isna(v) else round(float(v), 4))
            for k, v in d.items()
            if k.endswith("_mean")
        } | {"n_runs": int(d["n_runs"])}
    (RESULTS / "numbers.json").write_text(json.dumps(numbers, indent=2))

    fig_outcomes(summ)
    if {"C4", "C5"} & set(df["condition"]):
        fig_local(df)
    if len(faulted):
        fig_faults(df)
    fig_cost(df)
    print(
        f"{len(df)} runs scored -> results/runs_metrics.csv, main_table, fault_table, numbers.json, figures/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
