"""Extra E4: counterfactual check. Reverse the trajectory and test which conclusions hold.

For each clean C3 run (3 repeats per dataset) the script replays the recorded run (no API
calls; tools are deterministic and seeded), checks that the replay reproduces the
original driver statistics, then reverses the direction of differentiation and re-runs the
downstream tools with the run's own final parameters:

    DPT runs:      pseudotime := 1 - pseudotime (pseudotime kernel)
    velocity runs: pseudotime := 1 - pseudotime and RNA velocity negated (velocity kernel)

Two variants:
    A  same terminal states as the original run (fate-by-fate comparison)
    B  terminal states chosen by CellRank's stability criterion (no names given)

Measured: whether the agent's deterministic checks (src/grn_agent/checks) fail on the
reversed result, top-10 driver overlap and full-ranking correlation per fate, driver
recall against the eval/ ground truth (scoring only, outside the agent), branch-point
changes, and the original-direction pseudotime correlation of the drivers. A conclusion
that does not change when the direction is reversed is not supported by the direction.

Outputs: results/counterfactual/{summary.md, per_run.csv, per_fate.csv, branch_points.csv,
numbers.json, counterfactual.png/.pdf}. Replays go to data/counterfactual/<dataset>/.

Usage:
    python scripts/12_counterfactual.py                 # both datasets, 3 runs each
    python scripts/12_counterfactual.py --dataset paul15 --max-runs 1
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import (
    _inverse_label_map,
    driver_recall,
    ground_truth,
    terminal_identity,
    true_labels,
)
from grn_agent.checks import CheckContext, run_check
from grn_agent.config import DATA_DIR, RUNS_DIR
from grn_agent.graph import run_agent
from grn_agent.knowledge import load_markers
from grn_agent.llm import ReplayLLM
from grn_agent.tools.base import RunContext, ToolError
from grn_agent.tools.registry import run_tool

OUT = ROOT / "results" / "counterfactual"
SOURCE_RUNS = {  # clean C3 experiment runs
    "pancreas": [
        "20261112-194307_pancreas_exp_C3_clean_r1",
        "20261112-201025_pancreas_exp_C3_clean_r2",
        "20261112-203325_pancreas_exp_C3_clean_r3",
    ],
    "paul15": [
        "20261112-195911_paul15_exp_C3_clean_r1",
        "20261112-202302_paul15_exp_C3_clean_r2",
        "20261112-204623_paul15_exp_C3_clean_r3",
    ],
}
DOWNSTREAM = ["compute_fates", "find_branch_points", "tf_drivers", "grn_centrality"]
K = 10
COLORS = {"original": "#2a78d6", "A": "#eb6834", "B": "#1baf7a"}  # dataviz palette slots 1-3


# ---- helpers (pure, unit-tested) -------------------------------------------------------
def trace_events(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run_dir / "trace.jsonl").read_text().splitlines()]


def last_params(events: list[dict[str, Any]], tool: str) -> dict[str, Any]:
    """Parameters of the last successful call of a tool (the ones the run ended with)."""
    calls = [e for e in events if e.get("event") == "tool_call" and e.get("tool") == tool]
    if not calls:
        raise ValueError(f"no successful call of {tool} in the trace")
    return dict(calls[-1]["params"])


def reverse_trajectory(obs: pd.DataFrame, vdata: Any | None) -> None:
    """Reverse differentiation in place: pseudotime 1 - t; RNA velocity negated if present."""
    obs["pseudotime"] = 1.0 - obs["pseudotime"].to_numpy(dtype=float)
    if vdata is not None:
        vdata.layers["velocity"] = -np.asarray(vdata.layers["velocity"])


def direction_summary(obs: pd.DataFrame) -> dict[str, float]:
    """Same direction metrics as compute_pseudotime (Spearman vs marker scores)."""
    out = {}
    for role in ("progenitor", "terminal"):
        if f"{role}_score" in obs:
            rho = spearmanr(obs["pseudotime"], obs[f"{role}_score"]).statistic
            out[f"spearman_pseudotime_vs_{role}_score"] = float(rho)
    return out


def top_tfs(drivers: pd.DataFrame, fate: str, k: int = K) -> list[str]:
    d = drivers[drivers["fate"] == fate].sort_values("rho", ascending=False)
    return list(d["tf"].head(k))


def jaccard(a: list[str] | set[str], b: list[str] | set[str]) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else float("nan")


def ranking_rho(orig: pd.DataFrame, rev: pd.DataFrame, fate: str) -> float:
    """Spearman correlation of the per-TF driver statistic before and after reversal."""
    a = orig[orig["fate"] == fate].set_index("tf")["rho"]
    b = rev[rev["fate"] == fate].set_index("tf")["rho"]
    common = a.index.intersection(b.index)
    return float(spearmanr(a[common], b[common]).statistic) if len(common) > 2 else float("nan")


def replay_matches(orig: pd.DataFrame, rep: pd.DataFrame, tol: float = 1e-3) -> tuple[bool, float]:
    """Replay check: driver statistics identical; rho_pseudotime within tol.

    scVelo's velocity pseudotime is iterative and differs between processes in the fifth
    decimal; fate probabilities and every driver statistic are reproduced exactly.
    """
    if orig.shape != rep.shape or list(orig.columns) != list(rep.columns):
        return False, float("nan")
    exact = [c for c in orig.columns if c != "rho_pseudotime"]
    d = float((orig["rho_pseudotime"] - rep["rho_pseudotime"]).abs().max())
    return bool(orig[exact].equals(rep[exact]) and d <= tol), d


# ---- one run -------------------------------------------------------------------------------
def table(ctx: RunContext, res: Any, name: str) -> pd.DataFrame:
    art = next(
        a
        for a in res.artifacts
        if a.kind == "table" and a.id.split(":", 1)[1].split("-")[0] == name
    )
    return pd.read_csv(ctx.run_dir / art.path)


def downstream(ctx: RunContext, params: dict[str, dict], cx: CheckContext,
               terminal_states: list[str] | None, label: str) -> dict[str, Any]:  # fmt: skip
    """Re-run compute_fates .. grn_centrality on the current (reversed) state."""
    out: dict[str, Any] = {"variant": label}
    fp = {**params["compute_fates"], "terminal_states": terminal_states}
    try:
        r = run_tool(ctx, "compute_fates", fp, node="counterfactual", variant=label)
    except ToolError as exc:
        out["error"] = str(exc)
        out["checks"] = {"compute_fates": {"passed": False, "failures": [f"tool error: {exc}"]}}
        return out
    checks = {"compute_fates": run_check("compute_fates", r.summary, cx)}
    out["terminal_states"] = r.summary["terminal_states"]
    out["fate_summary"] = r.summary
    rb = run_tool(ctx, "find_branch_points", params["find_branch_points"], node="counterfactual")
    out["branch_points"] = pd.DataFrame(rb.summary["branch_points"])
    rd = run_tool(ctx, "tf_drivers", params["tf_drivers"], node="counterfactual")
    checks["tf_drivers"] = run_check("tf_drivers", rd.summary, cx)
    out["drivers"] = table(ctx, rd, "tf_drivers")
    rg = run_tool(ctx, "grn_centrality", params["grn_centrality"], node="counterfactual")
    out["grn_summary"] = rg.summary
    out["checks"] = {k: {"passed": v.passed, "failures": v.failures} for k, v in checks.items()}
    return out


def fate_types(adata: Any, dataset: str) -> dict[str, str]:
    gt = ground_truth(dataset)
    cells = adata.obs[["terminal_state"]].copy()
    cells.index = cells.index.astype(str)
    return terminal_identity(cells, true_labels(dataset), _inverse_label_map(gt))


def recall(drivers: pd.DataFrame, ftype: dict[str, str], dataset: str, k: int) -> float:
    rec = driver_recall(drivers, ftype, ground_truth(dataset), k)
    return float(np.mean(list(rec.values()))) if rec else float("nan")


def analyse_run(dataset: str, src_name: str) -> dict[str, Any]:
    src = RUNS_DIR / src_name
    events = trace_events(src)
    meta = json.loads((src / "run_meta.json").read_text())
    plan = next(e["plan"] for e in events if e.get("event") == "plan")
    markers = load_markers(dataset)
    cx = CheckContext(
        roles={n: c.role for n, c in markers.cell_types.items()},
        abundance={n: c.abundance for n, c in markers.cell_types.items()},
        expected_terminal=list(plan.get("expected_terminal_states", [])),
    )
    params = {t: last_params(events, t) for t in DOWNSTREAM}
    pt_method = last_params(events, "compute_pseudotime")["method"]

    ctx = None
    for _node, _u, ctx in run_agent(
        dataset,
        lambda c: ReplayLLM(src / "llm_calls.jsonl", log=c.log),
        goal=meta["goal"],
        label="counterfactual",
        runs_dir=DATA_DIR / "counterfactual" / dataset,
    ):
        pass
    orig_drv_path = max((src / "tables").glob("tf_drivers*.csv"))
    rep_drv_path = ctx.run_dir / "tables" / orig_drv_path.name
    same, max_dpt = replay_matches(pd.read_csv(orig_drv_path), pd.read_csv(rep_drv_path))
    print(
        f"[{src_name}] replay {ctx.run_id}: driver statistics identical: {same} "
        f"(max |delta rho_pseudotime| {max_dpt:.1e})",
        flush=True,
    )
    if not same:
        raise RuntimeError(f"replay of {src_name} differs from the source run")

    adata = ctx.adata
    orig = {
        "drivers": pd.read_csv(orig_drv_path),
        "terminal_states": list(adata.uns["fate_names"]),
        "branch_points": pd.read_csv(max((src / "tables").glob("branch_points*.csv"))),
        "ftype": fate_types(adata, dataset),
        "direction": direction_summary(adata.obs),
    }
    pt_orig = adata.obs["pseudotime"].to_numpy(dtype=float).copy()
    rho_pt = orig["drivers"].drop_duplicates("tf").set_index("tf")["rho_pseudotime"]

    vdata = ctx.objects.get("vdata") if params["compute_fates"]["kernel"] == "velocity" else None
    reverse_trajectory(adata.obs, vdata)
    rev_dir = direction_summary(adata.obs)
    pt_check = run_check("compute_pseudotime", rev_dir, cx)
    orig_pt_check = run_check("compute_pseudotime", orig["direction"], cx)

    fates = orig["terminal_states"]
    var_a = downstream(ctx, params, cx, fates, "A")
    if "error" not in var_a:
        var_a["ftype"] = fate_types(adata, dataset)
    var_b = downstream(ctx, params, cx, None, "B")
    if "error" not in var_b:
        var_b["ftype"] = fate_types(adata, dataset)

    row: dict[str, Any] = {
        "dataset": dataset,
        "source_run": src_name,
        "pseudotime_method": pt_method,
        "fate_kernel": params["compute_fates"]["kernel"],
        "orig_rho_progenitor": orig["direction"].get("spearman_pseudotime_vs_progenitor_score"),
        "orig_rho_terminal": orig["direction"].get("spearman_pseudotime_vs_terminal_score"),
        "orig_pseudotime_check": orig_pt_check.passed,
        "rev_rho_progenitor": rev_dir.get("spearman_pseudotime_vs_progenitor_score"),
        "rev_rho_terminal": rev_dir.get("spearman_pseudotime_vs_terminal_score"),
        "rev_pseudotime_check": pt_check.passed,
        "rev_pseudotime_failures": " | ".join(pt_check.failures),
        "orig_terminal": ";".join(fates),
    }
    for k in (10, 25):
        row[f"orig_recall@{k}"] = recall(orig["drivers"], orig["ftype"], dataset, k)
    fate_rows, bp_rows = [], []
    for v in (var_a, var_b):
        tag = v["variant"]
        row[f"{tag}_fates_check"] = v["checks"]["compute_fates"]["passed"]
        row[f"{tag}_fates_failures"] = " | ".join(v["checks"]["compute_fates"]["failures"])
        if "error" in v:
            row[f"{tag}_error"] = v["error"]
            continue
        row[f"{tag}_drivers_check"] = v["checks"]["tf_drivers"]["passed"]
        row[f"{tag}_terminal"] = ";".join(v["terminal_states"])
        roles = sorted({cx.roles.get(t.split("_")[0], "?") for t in v["terminal_states"]})
        row[f"{tag}_terminal_roles"] = ";".join(roles)
        row[f"{tag}_entropy"] = v["fate_summary"].get("fate_entropy_mean_nonterminal")
        for k in (10, 25):
            row[f"{tag}_recall@{k}"] = recall(v["drivers"], v["ftype"], dataset, k)
        if tag == "A":
            for f in fates:
                o, r = top_tfs(orig["drivers"], f), top_tfs(v["drivers"], f)
                fate_rows.append(
                    {
                        "dataset": dataset,
                        "source_run": src_name,
                        "fate": f,
                        "top10_jaccard": jaccard(o, r),
                        "ranking_rho": ranking_rho(orig["drivers"], v["drivers"], f),
                        "orig_top10": ";".join(o),
                        "rev_top10": ";".join(r),
                        "orig_top10_rho_pt": float(rho_pt.reindex(o).mean()),
                        "rev_top10_rho_pt": float(rho_pt.reindex(r).mean()),
                    }
                )
            ob = orig["branch_points"].set_index(["fate_a", "fate_b"])
            rb = v["branch_points"].set_index(["fate_a", "fate_b"])
            for key in ob.index.intersection(rb.index):
                bp_rows.append(
                    {
                        "dataset": dataset,
                        "source_run": src_name,
                        "fate_a": key[0],
                        "fate_b": key[1],
                        "orig_branch_cell_type": ob.loc[key, "branch_cell_type"],
                        "rev_branch_cell_type": rb.loc[key, "branch_cell_type"],
                        "orig_shared_prob": ob.loc[key, "shared_prob"],
                        "rev_shared_prob": rb.loc[key, "shared_prob"],
                    }
                )
    row["n_pseudotime_cells"] = len(pt_orig)
    return {"row": row, "fates": fate_rows, "branches": bp_rows}


# ---- outputs -------------------------------------------------------------------------------
def row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |"


def pct(x: float) -> str:
    return "-" if pd.isna(x) else f"{100 * x:.0f}%"


def write_summary(runs: pd.DataFrame, fates: pd.DataFrame, bps: pd.DataFrame) -> dict:
    numbers: dict[str, Any] = {}
    lines = [
        "# Counterfactual check: reversed trajectory (extra E4)",
        "",
        (
            "Clean C3 runs replayed offline, then the direction of differentiation reversed "
            "(pseudotime 1 - t; RNA velocity negated for velocity runs) and compute_fates, "
            "find_branch_points, tf_drivers and grn_centrality re-run with the run's own "
            "parameters. A: same terminal states as the original run. B: terminal states "
            "chosen by CellRank (stability). Checks are the agent's own deterministic "
            "checks. Generated by scripts/12_counterfactual.py."
        ),
        "",
    ]
    for ds, r in runs.groupby("dataset", sort=False):
        f = fates[fates["dataset"] == ds]
        b = bps[bps["dataset"] == ds] if len(bps) else bps
        n = len(r)

        def cnt(col: str, r: pd.DataFrame = r) -> int:
            return int((r[col] == False).sum()) if col in r else 0

        same_bp = (
            float((b["orig_branch_cell_type"] == b["rev_branch_cell_type"]).mean())
            if len(b)
            else float("nan")
        )
        nums = {
            "n_runs": n,
            "kernel": ";".join(sorted(set(r["fate_kernel"]))),
            "orig_rho_progenitor": float(r["orig_rho_progenitor"].mean()),
            "orig_rho_terminal": float(r["orig_rho_terminal"].mean()),
            "rev_rho_progenitor": float(r["rev_rho_progenitor"].mean()),
            "rev_rho_terminal": float(r["rev_rho_terminal"].mean()),
            "pseudotime_check_failed_reversed": cnt("rev_pseudotime_check"),
            "pseudotime_check_failed_original": cnt("orig_pseudotime_check"),
            "A_fates_check_failed": cnt("A_fates_check"),
            "B_fates_check_failed": cnt("B_fates_check"),
            "A_drivers_check_failed": cnt("A_drivers_check"),
            "top10_jaccard_mean": float(f["top10_jaccard"].mean()),
            "ranking_rho_mean": float(f["ranking_rho"].mean()),
            "orig_top10_rho_pt_mean": float(f["orig_top10_rho_pt"].mean()),
            "rev_top10_rho_pt_mean": float(f["rev_top10_rho_pt"].mean()),
            "branch_cell_type_unchanged": same_bp,
        }
        for k in (10, 25):
            for tag in ("orig", "A", "B"):
                col = f"{tag}_recall@{k}"
                nums[col] = float(r[col].mean()) if col in r else float("nan")
        numbers[ds] = nums
        lines += [
            f"## {ds} ({n} runs, {nums['kernel']} kernel)",
            "",
            "| | original | reversed A (same end states) | reversed B (CellRank picks) |",
            "|---|---|---|---|",
            row(
                "Pseudotime vs progenitor / terminal markers (rho)",
                f"{nums['orig_rho_progenitor']:.2f} / {nums['orig_rho_terminal']:.2f}",
                f"{nums['rev_rho_progenitor']:.2f} / {nums['rev_rho_terminal']:.2f}",
                "same as A",
            ),
            row(
                "Direction check failed",
                f"{nums['pseudotime_check_failed_original']}/{n}",
                f"{nums['pseudotime_check_failed_reversed']}/{n}",
                f"{nums['pseudotime_check_failed_reversed']}/{n}",
            ),
            row(
                "Terminal-state check failed",
                f"0/{n}",
                f"{nums['A_fates_check_failed']}/{n}",
                f"{nums['B_fates_check_failed']}/{n}",
            ),
            row("Driver recall@10", *(pct(nums[f"{t}_recall@10"]) for t in ("orig", "A", "B"))),
            row("Driver recall@25", *(pct(nums[f"{t}_recall@25"]) for t in ("orig", "A", "B"))),
            row(
                "Top-10 drivers shared with original (Jaccard, mean over fates)",
                "-",
                pct(nums["top10_jaccard_mean"]),
                "-",
            ),
            row(
                "Driver ranking vs original (Spearman, mean over fates)",
                "-",
                f"{nums['ranking_rho_mean']:.2f}",
                "-",
            ),
            row(
                "Top-10 drivers: mean rho with original pseudotime",
                f"{nums['orig_top10_rho_pt_mean']:.2f}",
                f"{nums['rev_top10_rho_pt_mean']:.2f}",
                "-",
            ),
            row("Branch cell type unchanged (fate pairs)", "-", pct(same_bp), "-"),
            "",
            "Terminal states chosen by CellRank after reversal (B):",
            "",
        ]
        for _, x in r.iterrows():
            lines.append(
                f"- {x['source_run']}: {x.get('B_terminal', x.get('B_error', '-'))} "
                f"(roles: {x.get('B_terminal_roles', '-')}); check: "
                f"{'pass' if x['B_fates_check'] else 'FAIL: ' + str(x['B_fates_failures'])}"
            )
        lines += ["", "Top-10 drivers per fate, run 1 (original -> reversed A):", ""]
        first = f[f["source_run"] == r["source_run"].iloc[0]]
        lines += ["| Fate | Jaccard | original top 5 | reversed top 5 |", "|---|---|---|---|"]
        for _, x in first.iterrows():
            lines.append(
                f"| {x['fate']} | {pct(x['top10_jaccard'])} | "
                f"{', '.join(x['orig_top10'].split(';')[:5])} | {', '.join(x['rev_top10'].split(';')[:5])} |"
            )
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    return numbers


def figure(numbers: dict, fates: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = list(numbers)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(ds))
    w = 0.26
    for i, (tag, lab) in enumerate(
        [("orig", "original"), ("A", "reversed A"), ("B", "reversed B")]
    ):
        vals = [numbers[d][f"{tag}_recall@25"] for d in ds]
        key = "original" if tag == "orig" else tag
        bars = axes[0].bar(x + (i - 1) * w, vals, w, label=lab, color=COLORS[key])
        axes[0].bar_label(bars, labels=[f"{100 * v:.0f}%" for v in vals], fontsize=7, padding=2)
    axes[0].set_xticks(x, ds)
    axes[0].set_ylabel("driver recall@25")
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Known drivers in the top 25", fontsize=10)
    for i, d in enumerate(ds):
        f = fates[fates["dataset"] == d]
        jit = (np.arange(len(f)) % 7 - 3) * 0.03
        axes[1].scatter(
            np.full(len(f), i) + jit, f["top10_jaccard"], s=14, color=COLORS["A"], alpha=0.7
        )
        axes[1].hlines(f["top10_jaccard"].mean(), i - 0.25, i + 0.25, color="#333333")
    axes[1].set_xticks(x, ds)
    axes[1].set_ylim(-0.02, 1)
    axes[1].set_ylabel("top-10 Jaccard, original vs reversed A")
    axes[1].set_title("Drivers per fate after reversal (line = mean)", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"counterfactual.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(SOURCE_RUNS), nargs="+", default=list(SOURCE_RUNS))
    ap.add_argument("--max-runs", type=int, default=3)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, fates, bps = [], [], []
    for ds in args.dataset:
        for name in SOURCE_RUNS[ds][: args.max_runs]:
            res = analyse_run(ds, name)
            rows.append(res["row"])
            fates += res["fates"]
            bps += res["branches"]
            print(
                json.dumps({k: v for k, v in res["row"].items() if "recall" in k or "check" in k}),
                flush=True,
            )
    runs, fates_df, bps_df = pd.DataFrame(rows), pd.DataFrame(fates), pd.DataFrame(bps)
    runs.to_csv(OUT / "per_run.csv", index=False)
    fates_df.to_csv(OUT / "per_fate.csv", index=False)
    bps_df.to_csv(OUT / "branch_points.csv", index=False)
    numbers = write_summary(runs, fates_df, bps_df)
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    figure(numbers, fates_df)
    print((OUT / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
