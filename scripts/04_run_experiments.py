"""Run the experiment matrix from eval/scenarios.yaml, one subprocess per run.

Runs are ordered repeat by repeat, so the first full repeat of the matrix finishes
first. Each finished run is appended to results/experiments/index.csv; re-running the
script skips runs already in the index (resume after an interruption).

Usage:
    python scripts/04_run_experiments.py --config eval/scenarios.yaml
    python scripts/04_run_experiments.py --config eval/scenarios.yaml --dry-run
    python scripts/04_run_experiments.py --config eval/scenarios.yaml --max-repeats 2
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.baselines import command

RUNS = ROOT / "runs"
INDEX = ROOT / "results" / "experiments" / "index.csv"
FIELDS = [
    "condition",
    "dataset",
    "scenario",
    "repeat",
    "label",
    "run_id",
    "returncode",
    "seconds",
    "finished",
]


def matrix(cfg: dict, max_repeats: int | None) -> list[dict]:
    reps = max(c["repeats"] for c in cfg["conditions"].values())
    if max_repeats:
        reps = min(reps, max_repeats)
    jobs = []
    for r in range(1, reps + 1):
        for ds in cfg["datasets"]:
            for sc in cfg["scenarios"]:
                for cond, c in cfg["conditions"].items():
                    if r <= c["repeats"]:
                        label = f"exp_{cond}_{sc}_r{r}"
                        jobs.append(
                            {
                                "condition": cond,
                                "dataset": ds,
                                "scenario": sc,
                                "repeat": r,
                                "label": label,
                            }
                        )
    return jobs


def done_keys() -> set[tuple]:
    if not INDEX.exists():
        return set()
    with open(INDEX) as fh:
        return {(r["dataset"], r["label"]) for r in csv.DictReader(fh) if r["run_id"]}


def find_run(dataset: str, label: str, after: float) -> str:
    cands = [d for d in RUNS.glob(f"*_{dataset}_{label}*") if d.stat().st_mtime >= after - 1]
    return max(cands, key=lambda d: d.stat().st_mtime).name if cands else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "eval" / "scenarios.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-repeats", type=int, default=None)
    parser.add_argument("--max-runs", type=int, default=None, help="stop after this many new runs")
    parser.add_argument("--runs-dir", type=Path, default=None, help="run folders (default runs/)")
    parser.add_argument(
        "--results-dir", type=Path, default=None, help="index location (default results/)"
    )
    args = parser.parse_args()
    global RUNS, INDEX
    if args.runs_dir:
        RUNS = args.runs_dir.resolve()
        RUNS.mkdir(parents=True, exist_ok=True)
        os.environ["GRN_RUNS_DIR"] = str(RUNS)  # inherited by every run subprocess
    if args.results_dir:
        INDEX = args.results_dir.resolve() / "experiments" / "index.csv"

    cfg = yaml.safe_load(args.config.read_text())
    jobs = matrix(cfg, args.max_repeats)
    done = done_keys()
    todo = [j for j in jobs if (j["dataset"], j["label"]) not in done]
    print(
        f"{len(jobs)} runs in the matrix, {len(jobs) - len(todo)} already done, {len(todo)} to run"
    )
    if args.dry_run:
        for j in todo:
            print(
                " ",
                j["dataset"],
                j["label"],
                " ".join(command(j["condition"], j["dataset"], j["scenario"], j["label"])[1:]),
            )
        return 0

    INDEX.parent.mkdir(parents=True, exist_ok=True)
    new_file = not INDEX.exists()
    with open(INDEX, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for n, j in enumerate(todo, 1):
            if args.max_runs and n > args.max_runs:
                break
            cmd = command(j["condition"], j["dataset"], j["scenario"], j["label"])
            t0 = time.time()
            proc = subprocess.run(
                cmd,
                check=False,
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            secs = round(time.time() - t0, 1)
            run_id = find_run(j["dataset"], j["label"], t0)
            row = {**j, "run_id": run_id, "returncode": proc.returncode, "seconds": secs,
                   "finished": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
            w.writerow(row)
            fh.flush()
            tail = (
                proc.stderr.strip().splitlines()[-1][:160]
                if proc.returncode and proc.stderr
                else ""
            )
            print(
                f"[{n}/{len(todo)}] {j['dataset']:8} {j['label']:28} rc={proc.returncode} {secs:6.1f} s  {run_id} {tail}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
