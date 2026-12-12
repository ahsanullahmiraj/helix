"""Baseline C1: run every tool once with default parameters (no LLM, no checks).

Usage:
    python scripts/02_run_fixed_pipeline.py --dataset pancreas
    python scripts/02_run_fixed_pipeline.py --dataset paul15 --label smoke --max-cells 500
"""

from __future__ import annotations

import argparse
import sys
import warnings

from grn_agent.faults import FAULTS
from grn_agent.pipeline import run_fixed_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["pancreas", "paul15"])
    parser.add_argument("--label", default="fixed", help="suffix for the run folder name")
    parser.add_argument("--max-cells", type=int, default=20000)
    parser.add_argument("--inject", choices=sorted(FAULTS), default=None, help="fault scenario")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    overrides = {}
    if args.inject:
        f = FAULTS[args.inject]
        overrides = {f.step: f.forced_params(args.dataset)}
    label = args.label if args.label != "fixed" or not args.inject else f"fixed_{args.inject}"
    ctx, _ = run_fixed_pipeline(
        args.dataset, label=label, max_cells=args.max_cells, overrides=overrides, fault=args.inject
    )
    print(f"\nRun folder: runs/{ctx.run_id}  ({len(ctx.artifacts)} artifacts)")
    meta = (ctx.run_dir / "run_meta.json").read_text()
    return 0 if '"status": "completed"' in meta else 1


if __name__ == "__main__":
    sys.exit(main())
