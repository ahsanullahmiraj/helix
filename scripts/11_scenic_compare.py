"""Extra E3, step 3 of 3: compare pySCENIC regulons with decoupler + CollecTRI.

Same cells, same fate probabilities, same driver statistic (Spearman of activity with
fate probability, BH-FDR < 0.05, rho >= 0.1; grn_agent.tools.tf_activity); only the
TF-activity method differs:
- CollecTRI: decoupler ULM on the curated CollecTRI network (what the agent uses);
- SCENIC: AUCell on pySCENIC regulons (GRNBoost2 co-expression, then cisTarget motif
  pruning; variant "nomotif" = GRNBoost2 top-50 targets without motif evidence).

Reports per dataset: TFs covered; target overlap with CollecTRI; per-TF activity
agreement; driver recall@10/25 against eval/ ground truth; literature support of the
top-5 drivers per fate (E2 labels, reused from results/literature/pairs.csv where the
pair was already checked); run-to-run stability over GRNBoost2 seeds; runtime and
memory. Writes results/scenic/{summary.md,numbers.json,top_drivers.csv,
scenic_vs_collectri.png/.pdf}, and literature_labels.csv plus the LLM logs when new pairs
are checked.

Usage:
    python scripts/11_scenic_compare.py                 # all datasets/variants found
    python scripts/11_scenic_compare.py --no-literature # skip PubMed/LLM calls
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import (
    _inverse_label_map,
    _latest,
    driver_recall,
    ground_truth,
    terminal_identity,
    true_labels,
)
from grn_agent.config import COLLECTRI_MOUSE, DATA_DIR, RUNS_DIR, load_llm_settings
from grn_agent.knowledge import load_markers
from grn_agent.literature import Pair, PubMed, check_pair, fate_base, load_terms
from grn_agent.llm import ChatLLM
from grn_agent.tools.tf_activity import _corr_pvalue, _rank_corr

SCENIC = DATA_DIR / "scenic"
OUT = ROOT / "results" / "scenic"
LIT_PAIRS = ROOT / "results" / "literature" / "pairs.csv"
FDR, MIN_CORR, TOP_N, KS = 0.05, 0.1, 5, (10, 25)
VARIANTS = {"motif": "", "nomotif": "_nomotif"}  # file suffix per SCENIC variant
COLORS = {"CollecTRI": "#2a78d6", "SCENIC": "#eb6834", "SCENIC (no motifs)": "#1baf7a"}


def rank_drivers(act: pd.DataFrame, probs: np.ndarray, fates: list[str]) -> pd.DataFrame:
    """The agent's tf_drivers statistic on any cells x TFs activity matrix."""
    rho = _rank_corr(act.to_numpy(), probs)
    rows = []
    for j, fate in enumerate(fates):
        r = rho[:, j]
        q = stats.false_discovery_control(_corr_pvalue(r, len(act)), method="bh")
        df = pd.DataFrame({"fate": fate, "tf": act.columns, "rho": r, "fdr": q})
        df = df.sort_values("rho", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        df["significant"] = (df["fdr"] < FDR) & (df["rho"] >= MIN_CORR)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def top(drivers: pd.DataFrame, n: int = TOP_N) -> dict[str, list[str]]:
    sig = drivers[drivers["significant"]]
    return {f: g.head(n)["tf"].tolist() for f, g in sig.groupby("fate", sort=False)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else float("nan")


def load_dataset(ds: str) -> dict[str, Any]:
    d = SCENIC / ds
    meta = json.loads((d / "meta.json").read_text())
    obs = pd.read_csv(d / "obs.csv", index_col=0)
    obs.index = obs.index.astype(str)
    fates = meta["fates"]
    probs = obs[[f"fate_{f}" for f in fates]].to_numpy()
    coll = pd.DataFrame(
        np.load(d / "collectri_activity.npz")["act"],
        index=obs.index,
        columns=(d / "collectri_tfs.txt").read_text().splitlines(),
    )
    src = RUNS_DIR / meta["source_run"]
    cells = pd.read_csv(src / "tables" / "cells.csv", index_col="cell_id")
    cells.index = cells.index.astype(str)
    gt = ground_truth(ds)
    fate_type = terminal_identity(cells, true_labels(ds), _inverse_label_map(gt))
    agent_drivers = pd.read_csv(_latest(sorted((src / "tables").glob("tf_drivers*.csv"))))
    return {
        "meta": meta,
        "obs": obs,
        "fates": fates,
        "probs": probs,
        "coll": coll,
        "gt": gt,
        "fate_type": fate_type,
        "agent_drivers": agent_drivers,
        "genes": (d / "genes.txt").read_text().splitlines(),
    }


def seeds_of(ds: str, sfx: str) -> list[Path]:
    return sorted(p for p in (SCENIC / ds).glob("seed*") if (p / f"aucell{sfx}.csv.gz").exists())


def recall(drivers: pd.DataFrame, D: dict[str, Any]) -> dict[str, float]:
    out = {}
    n_tfs = drivers["tf"].nunique()
    for k in KS:
        rec = driver_recall(drivers, D["fate_type"], D["gt"], k)
        out[f"recall@{k}"] = float(np.mean(list(rec.values()))) if rec else float("nan")
        out[f"recall@{k}_random"] = k / n_tfs
    return out


def method_stats(name: str, act: pd.DataFrame, D: dict[str, Any]) -> dict[str, Any]:
    drv = rank_drivers(act, D["probs"], D["fates"])
    return {
        "method": name,
        "n_tfs": act.shape[1],
        **recall(drv, D),
        "top": top(drv),
        "drivers": drv,
    }


def literature_labels(pairs: list[tuple[str, str, str]], use_llm: bool) -> dict[tuple, str]:
    """Label for (dataset, fate base, tf): reuse E2 labels, else run the E2 check."""
    known: dict[tuple, str] = {}
    if LIT_PAIRS.exists():
        lp = pd.read_csv(LIT_PAIRS)
        known = {(r.dataset, r.fate, r.tf): r.label for r in lp.itertuples()}
    own = OUT / "literature_labels.csv"  # labels this script added earlier
    if own.exists():
        known |= {(r.dataset, r.fate, r.tf): r.label for r in pd.read_csv(own).itertuples()}
    todo = [p for p in dict.fromkeys(pairs) if p not in known]
    if todo and use_llm:
        OUT.mkdir(parents=True, exist_ok=True)
        log_f = OUT / "literature_trace.jsonl"

        def log(e: dict[str, Any]) -> None:
            with open(log_f, "a") as fh:
                fh.write(json.dumps(e, default=str) + "\n")

        llm = ChatLLM(load_llm_settings(), log=log, record_path=OUT / "literature_llm_calls.jsonl")
        src, aliases = PubMed(), {}
        for i, (ds, fate, tf) in enumerate(todo, 1):
            r = check_pair(
                Pair(fate, tf), load_terms(ds), load_markers(ds).organism, src, llm, log, aliases
            )
            known[(ds, fate, tf)] = r["label"]
            print(f"  literature [{i}/{len(todo)}] {ds} {fate} {tf}: {r['label']}", flush=True)
        print(f"  literature LLM {llm.totals}, PubMed {src.stats}")
        new = pd.DataFrame(
            [{"dataset": d, "fate": f, "tf": t, "label": known[(d, f, t)]} for d, f, t in todo]
        )
        if own.exists():
            new = pd.concat([pd.read_csv(own), new], ignore_index=True)
        new.drop_duplicates(["dataset", "fate", "tf"], keep="last").to_csv(own, index=False)
    return known


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-literature", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    net = pd.read_csv(COLLECTRI_MOUSE, usecols=["source", "target"])
    coll_targets = net.groupby("source")["target"].apply(set).to_dict()

    numbers: dict[str, Any] = {}
    top_rows, lit_pairs = [], []
    for ds in ("pancreas", "paul15"):
        if not (SCENIC / ds / "meta.json").exists():
            continue
        D = load_dataset(ds)
        genes = set(D["genes"])
        res: dict[str, Any] = {"n_cells": len(D["obs"]), "fates": D["fates"]}
        coll = method_stats("CollecTRI", D["coll"], D)
        # sanity: same statistic reproduces the agent's own ranking
        a = D["agent_drivers"].sort_values(["fate", "rank"])
        res["agent_ranking_reproduced"] = top(coll["drivers"]) == {
            f: g[(g.fdr < FDR) & (g.rho >= MIN_CORR)].head(TOP_N)["tf"].tolist()
            for f, g in a.groupby("fate", sort=False)
        }
        res["CollecTRI"] = {k: v for k, v in coll.items() if k != "drivers"}
        res["CollecTRI"]["seconds"] = (
            D["meta"]["collectri_tf_activity_seconds"] + D["meta"]["collectri_tf_drivers_seconds"]
        )
        for f, tfs in coll["top"].items():
            top_rows += [
                {"dataset": ds, "method": "CollecTRI", "seed": "", "fate": f, "rank": i, "tf": t}
                for i, t in enumerate(tfs, 1)
            ]
            lit_pairs += [(ds, fate_base(f), t) for t in tfs]

        for variant, sfx in VARIANTS.items():
            seeds = seeds_of(ds, sfx)
            if not seeds:
                continue
            label = "SCENIC" if variant == "motif" else "SCENIC (no motifs)"
            per_seed, regs, tops = [], [], []
            for sd in seeds:
                auc = pd.read_csv(sd / f"aucell{sfx}.csv.gz", index_col=0)
                auc.index = auc.index.astype(str)
                auc = auc.reindex(D["obs"].index)
                st = method_stats(label, auc, D)
                timing = json.loads((sd / f"timing{sfx}.json").read_text())
                tgrn = json.loads((sd / "timing_grn.json").read_text())
                st["seconds"] = tgrn["grnboost2_s"] + timing["regulons_s"] + timing["aucell_s"]
                st["peak_mem_gb"] = max(tgrn["grnboost2_peak_mem_gb"], timing["peak_mem_gb"])
                reg = json.loads((sd / f"regulons{sfx}.json").read_text())
                st["median_regulon_size"] = timing["median_regulon_size"]
                # targets also in CollecTRI for the same TF, vs chance
                shared = [t for t in reg if t in coll_targets]
                frac = [len(set(reg[t]) & coll_targets[t]) / len(reg[t]) for t in shared if reg[t]]
                chance = [len(coll_targets[t] & genes) / len(genes) for t in shared]
                st["tfs_in_collectri"] = len(shared)
                st["target_in_collectri_mean"] = float(np.mean(frac)) if frac else float("nan")
                st["target_in_collectri_chance"] = (
                    float(np.mean(chance)) if chance else float("nan")
                )
                # per-TF agreement of activity across cells
                both = [t for t in auc.columns if t in D["coll"].columns]
                rhos = [stats.spearmanr(auc[t], D["coll"][t]).statistic for t in both]
                st["activity_rho_median"] = float(np.nanmedian(rhos)) if rhos else float("nan")
                st["n_shared_tfs_activity"] = len(both)
                per_seed.append(st)
                regs.append(set(reg))
                tops.append(st["top"])
                for f, tfs in st["top"].items():
                    top_rows += [
                        {
                            "dataset": ds,
                            "method": label,
                            "seed": sd.name,
                            "fate": f,
                            "rank": i,
                            "tf": t,
                        }
                        for i, t in enumerate(tfs, 1)
                    ]
            # literature: first seed's top-5
            for f, tfs in per_seed[0]["top"].items():
                lit_pairs += [(ds, fate_base(f), t) for t in tfs]
            agg = {
                "n_seeds": len(per_seed),
                **{
                    k: float(np.mean([s[k] for s in per_seed]))
                    for k in (
                        "n_tfs",
                        "recall@10",
                        "recall@25",
                        "recall@10_random",
                        "recall@25_random",
                        "seconds",
                        "peak_mem_gb",
                        "median_regulon_size",
                        "tfs_in_collectri",
                        "target_in_collectri_mean",
                        "target_in_collectri_chance",
                        "activity_rho_median",
                    )
                },
                "recall@25_per_seed": [s["recall@25"] for s in per_seed],
                "top_seed0": per_seed[0]["top"],
            }
            if len(per_seed) > 1:
                pairs = list(itertools.combinations(range(len(per_seed)), 2))
                agg["regulon_tf_jaccard"] = float(
                    np.mean([jaccard(regs[i], regs[j]) for i, j in pairs])
                )
                agg["top5_jaccard"] = float(
                    np.mean(
                        [
                            jaccard(set(tops[i].get(f, [])), set(tops[j].get(f, [])))
                            for i, j in pairs
                            for f in D["fates"]
                        ]
                    )
                )
            res[label] = agg
        numbers[ds] = res

    pd.DataFrame(top_rows).to_csv(OUT / "top_drivers.csv", index=False)
    labels = literature_labels(lit_pairs, use_llm=not args.no_literature)
    for ds, res in numbers.items():
        for label in ("CollecTRI", "SCENIC", "SCENIC (no motifs)"):
            if label not in res:
                continue
            tops = res[label]["top"] if label == "CollecTRI" else res[label]["top_seed0"]
            labs = [
                labels.get((ds, fate_base(f), t), "not checked")
                for f, tfs in tops.items()
                for t in tfs
            ]
            res[label]["literature"] = {k: labs.count(k) for k in sorted(set(labs))}
            res[label]["literature_supports_share"] = (
                labs.count("supports") / len(labs) if labs else float("nan")
            )
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2, default=str))
    write_summary(numbers)
    plot(numbers)
    print(
        json.dumps(
            {
                ds: {
                    m: {k: v for k, v in r.items() if not isinstance(v, dict | list)}
                    for m, r in res.items()
                    if isinstance(r, dict)
                }
                for ds, res in numbers.items()
            },
            indent=1,
            default=str,
        )
    )
    return 0


def fmt(v: Any, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if pct:
        return f"{v:.0%}"
    if isinstance(v, float):
        return f"{v:.0f}" if v.is_integer() or abs(v) >= 100 else f"{v:.2f}"
    return str(v)


def write_summary(numbers: dict[str, Any]) -> None:
    lines = [
        "# SCENIC vs CollecTRI (extra E3)",
        "",
        (
            "Same cells, fate probabilities and driver statistic; only the TF-activity "
            "method differs. SCENIC values are means over GRNBoost2 seeds. Generated by "
            "scripts/11_scenic_compare.py."
        ),
        "",
    ]
    rows = [
        ("TFs scored", "n_tfs", False),
        ("Driver recall@10 (random)", "recall@10", True),
        ("Driver recall@25 (random)", "recall@25", True),
        ("Top-5 drivers with literature support", "literature_supports_share", True),
        ("Median regulon size (targets)", "median_regulon_size", False),
        ("Regulon targets also CollecTRI targets (chance)", "target_in_collectri_mean", True),
        (
            "Activity agreement with CollecTRI (median Spearman per TF)",
            "activity_rho_median",
            False,
        ),
        ("Regulon TFs shared between seeds (Jaccard)", "regulon_tf_jaccard", True),
        ("Top-5 drivers shared between seeds (Jaccard)", "top5_jaccard", True),
        ("Runtime, s", "seconds", False),
        ("Peak memory, GB", "peak_mem_gb", False),
    ]
    for ds, res in numbers.items():
        methods = [m for m in ("CollecTRI", "SCENIC", "SCENIC (no motifs)") if m in res]
        lines += [
            f"## {ds} ({res['n_cells']} cells)",
            "",
            "| | " + " | ".join(methods) + " |",
            "|---|" + "---|" * len(methods),
        ]
        for name, key, pct in rows:
            cells = []
            for m in methods:
                v = res[m].get(key)
                s = fmt(v, pct)
                if key.startswith("recall@") and v is not None:
                    s += f" ({fmt(res[m].get(key + '_random'), True)})"
                if key == "target_in_collectri_mean" and m != "CollecTRI":
                    s += f" ({fmt(res[m].get('target_in_collectri_chance'), True)})"
                cells.append(s)
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += [
            "",
            (
                f"Agent's own ranking reproduced from exported activity: "
                f"{res['agent_ranking_reproduced']}"
            ),
            "",
        ]
        lines += [
            "| Fate | " + " | ".join(f"{m} top {TOP_N}" for m in methods) + " |",
            "|---|" + "---|" * len(methods),
        ]
        for f in res["fates"]:
            tops = [
                (res[m]["top"] if m == "CollecTRI" else res[m]["top_seed0"]).get(f, [])
                for m in methods
            ]
            lines.append(f"| {f} | " + " | ".join(", ".join(t) or "-" for t in tops) + " |")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def plot(numbers: dict[str, Any]) -> None:
    panels = [
        ("TFs scored", "n_tfs", False),
        ("Driver recall@25", "recall@25", True),
        ("Top-5 drivers with\nliterature support", "literature_supports_share", True),
        ("Runtime (s, log scale)", "seconds", False),
    ]
    dsets = list(numbers)
    methods = [m for m in COLORS if any(m in numbers[d] for d in dsets)]
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 3.4))
    w = 0.8 / len(methods)
    for ax, (title, key, pct) in zip(axes, panels, strict=True):
        for i, m in enumerate(methods):
            xs = [k + (i - (len(methods) - 1) / 2) * w for k in range(len(dsets))]
            vals = [numbers[d].get(m, {}).get(key, np.nan) for d in dsets]
            bars = ax.bar(xs, vals, w * 0.92, color=COLORS[m], label=m)
            for b, v in zip(bars, vals, strict=True):
                if np.isfinite(v):
                    txt = f"{v:.0%}" if pct else (f"{v:.0f}" if v >= 10 else f"{v:.1f}")
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        b.get_height(),
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
            if key == "recall@25":
                rnd = [numbers[d].get(m, {}).get("recall@25_random", np.nan) for d in dsets]
                ax.scatter(
                    xs,
                    rnd,
                    marker="_",
                    s=120,
                    color="#374151",
                    zorder=3,
                    label="random" if i == 0 else None,
                )
        ax.set_xticks(range(len(dsets)), dsets)
        ax.set_title(title, fontsize=9)
        if key == "seconds":
            ax.set_yscale("log")
        if pct:
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    handles, labs = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labs,
        loc="upper center",
        ncol=len(labs),
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"scenic_vs_collectri.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
