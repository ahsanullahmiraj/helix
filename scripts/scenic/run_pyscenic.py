"""Extra E3, step 2 of 3: pySCENIC on the exported cells (runs in the `scenic` env).

Standalone on purpose: pySCENIC 0.12.1 needs older numpy/pandas/dask than the agent's
env, so this script imports nothing from grn_agent.

    conda activate scenic
    python scripts/scenic/run_pyscenic.py --dataset pancreas --stage grn        # GRNBoost2
    python scripts/scenic/run_pyscenic.py --dataset pancreas --stage regulons   # cisTarget + AUCell
    python scripts/scenic/run_pyscenic.py --dataset pancreas --stage regulons --no-motifs

Per seed, in data/scenic/<dataset>/seed<k>/:
    adjacencies.csv.gz   GRNBoost2 TF-target links with importance (stage grn)
    regulons.json        regulons {TF: [targets]}: motif-pruned with cisTarget (both
                         databases), or with --no-motifs the GRNBoost2 top-50 targets per
                         TF that correlate positively (no motif evidence)
    aucell.csv.gz        regulon activity per cell (AUCell)
    timing_grn.json      GRNBoost2 seconds and peak memory (stage grn)
    timing.json          regulon and AUCell seconds and peak memory (this process + workers)
With --no-motifs the files are regulons_nomotif.json, aucell_nomotif.csv.gz and
timing_nomotif.json, so both variants can exist side by side.

Inputs (data/scenic/): expression and gene lists from scripts/10_scenic_prepare.py;
cisTarget files in data/scenic/db/ (mm10 v10 rankings x2, motif table) and the TF lists
(pySCENIC's resources/mm_mgi_tfs.txt and Lambert et al. 2018 TF_names_v_1.01.txt).
GRNBoost2 targets = highly variable genes + expressed TFs (keeps the run within a
laptop's time and memory); AUCell ranks all genes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
SCENIC = ROOT / "data" / "scenic"
DB = SCENIC / "db"
RANKINGS = [
    "mm10_10kbp_up_10kbp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
    "mm10_500bp_up_100bp_down_full_tx_v10_clust.genes_vs_motifs.rankings.feather",
]
MOTIFS = "motifs-v10nr_clust-nr.mgi-m0.001-o0.0.tbl"
# Regressor TFs: pySCENIC's mouse list (GO-based, resources/mm_mgi_tfs.txt) restricted to
# the curated human TF census of Lambert et al. 2018 (symbols mapped by case, GATA1 ->
# Gata1). The GO-based list alone contains ribosomal proteins, histones and enzymes.
MGI_TFS = "mm_mgi_tfs.txt"
LAMBERT_TFS = "lambert2018_TF_names_v1.01.txt"
MIN_CELL_FRAC = 0.01  # a TF must be detected in >= 1% of cells to be a regressor


class PeakMemory:
    """Peak resident memory of this process and its children (dask workers), in GB."""

    def __init__(self, every: float = 0.5):
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, args=(every,), daemon=True)

    def _run(self, every: float) -> None:
        me = psutil.Process()
        while not self._stop.is_set():
            try:
                rss = me.memory_info().rss + sum(
                    c.memory_info().rss for c in me.children(recursive=True)
                )
                self.peak = max(self.peak, rss / 2**30)
            except psutil.Error:
                pass
            time.sleep(every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def load(dataset: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    d = SCENIC / dataset
    X = sp.load_npz(d / "expr_lognorm.npz").toarray()
    genes = (d / "genes.txt").read_text().splitlines()
    cells = (d / "cells.txt").read_text().splitlines()
    hvg = (d / "hvg.txt").read_text().splitlines()
    expr = pd.DataFrame(X, index=cells, columns=genes)
    curated = {t.strip().capitalize() for t in (DB / LAMBERT_TFS).read_text().splitlines()}
    all_tfs = set((DB / MGI_TFS).read_text().split()) & curated
    detected = (expr > 0).mean(axis=0) >= MIN_CELL_FRAC
    tfs = sorted(t for t in all_tfs if t in expr.columns and detected[t])
    return expr, hvg, tfs


def grn_stage(expr: pd.DataFrame, targets: list[str], tfs: list[str], seed: int,
              workers: int, out: Path) -> dict:  # fmt: skip
    from arboreto.algo import grnboost2
    from distributed import Client, LocalCluster

    timing: dict = {"seed": seed, "n_tfs": len(tfs), "n_targets": len(targets)}
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        with (
            LocalCluster(
                n_workers=workers,
                threads_per_worker=1,
                processes=True,
                dashboard_address=None,
                memory_limit="2GB",
            ) as cluster,  # fmt: skip
            Client(cluster) as client,
        ):
            adj = grnboost2(expr[targets], tf_names=tfs, client_or_address=client, seed=seed,
                            verbose=False)  # fmt: skip
        timing["grnboost2_s"] = round(time.perf_counter() - t0, 1)
    timing["grnboost2_peak_mem_gb"] = round(mem.peak, 2)
    timing["n_links"] = len(adj)
    adj.to_csv(out / "adjacencies.csv.gz", index=False)
    (out / "timing_grn.json").write_text(json.dumps(timing, indent=2))
    return timing


def regulon_stage(expr: pd.DataFrame, targets: list[str], seed: int, workers: int, out: Path,
                  motifs: bool) -> dict:  # fmt: skip
    from pyscenic.aucell import aucell
    from pyscenic.utils import modules_from_adjacencies

    adj = pd.read_csv(out / "adjacencies.csv.gz")
    sfx = "" if motifs else "_nomotif"
    timing: dict = {"seed": seed, "motif_pruning": motifs}
    with PeakMemory() as mem:
        t1 = time.perf_counter()
        modules = list(modules_from_adjacencies(adj, expr[targets]))
        if motifs:
            from ctxcore.rnkdb import FeatherRankingDatabase
            from pyscenic.prune import df2regulons, prune2df

            dbs = [FeatherRankingDatabase(str(DB / f), name=f.split(".")[0]) for f in RANKINGS]
            df = prune2df(dbs, modules, str(DB / MOTIFS), num_workers=workers,
                          client_or_address="custom_multiprocessing")  # fmt: skip
            regulons = df2regulons(df)
        else:
            # no motif evidence: one module per TF, its top-50 positively correlated targets
            regulons = [m for m in modules if {"top50", "activating"} <= set(m.context)]
        timing["regulons_s"] = round(time.perf_counter() - t1, 1)
        t2 = time.perf_counter()
        auc = aucell(expr, regulons, num_workers=workers, seed=seed)
        timing["aucell_s"] = round(time.perf_counter() - t2, 1)
    timing["peak_mem_gb"] = round(mem.peak, 2)
    reg = {r.transcription_factor: sorted(r.gene2weight) for r in regulons}
    timing["n_modules"] = len(modules)
    timing["n_regulons"] = len(reg)
    timing["median_regulon_size"] = float(np.median([len(v) for v in reg.values()])) if reg else 0
    (out / f"regulons{sfx}.json").write_text(json.dumps(reg, indent=0))
    names = {r.name: r.transcription_factor for r in regulons}
    auc = auc.rename(columns=lambda c: names.get(c, str(c).split("(")[0]))
    with gzip.open(out / f"aucell{sfx}.csv.gz", "wt") as fh:
        auc.to_csv(fh)
    (out / f"timing{sfx}.json").write_text(json.dumps(timing, indent=2))
    return timing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["pancreas", "paul15"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stage", choices=["grn", "regulons", "all"], default="all")
    ap.add_argument("--no-motifs", action="store_true", help="skip cisTarget pruning")
    args = ap.parse_args()

    expr, hvg, tfs = load(args.dataset)
    targets = sorted(set(hvg) | set(tfs))
    print(f"{args.dataset}: {expr.shape[0]} cells, {expr.shape[1]} genes; "
          f"{len(tfs)} TFs as regressors, {len(targets)} GRNBoost2 targets", flush=True)  # fmt: skip
    for seed in args.seeds:
        out = SCENIC / args.dataset / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        if args.stage in ("grn", "all"):
            print(f"seed {seed} grn: {json.dumps(grn_stage(expr, targets, tfs, seed, args.workers, out))}",
                  flush=True)  # fmt: skip
        if args.stage in ("regulons", "all"):
            t = regulon_stage(expr, targets, seed, args.workers, out, motifs=not args.no_motifs)
            print(f"seed {seed} regulons: {json.dumps(t)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
