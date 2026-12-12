"""Run the agent (planner, executor, evaluator, reporter) on one dataset.

Usage:
    python scripts/03_run_agent.py --dataset pancreas
    python scripts/03_run_agent.py --dataset pancreas --inject wrong_root
    python scripts/03_run_agent.py --dataset paul15 --replay runs/<run_id>/llm_calls.jsonl
    python scripts/03_run_agent.py --dataset pancreas --literature   # + PubMed check (E2)
    python scripts/03_run_agent.py --dataset pancreas --code         # + code analyses (E5)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from grn_agent.config import DEFAULT_GOAL, PROJECT_ROOT, load_llm_settings
from grn_agent.faults import FAULTS
from grn_agent.graph import export_mermaid, run_agent
from grn_agent.literature import PubMed
from grn_agent.llm import ChatLLM, ReplayLLM


def describe(node: str, update: dict) -> str:
    if node == "planner":
        p = update["plan"]
        return (
            f"plan: root={p['root_cell_type']}, expected terminal={p['expected_terminal_states']}"
        )
    if node == "executor":
        ev = update["history"][-1]
        tag = "  [FAULT INJECTED]" if ev["fault_injected"] else ""
        err = f"  ERROR: {ev['error']}" if ev["error"] else ""
        return f"{ev['step']} (attempt {ev['attempt']}) params={json.dumps(ev['params'])}{tag}{err}"
    if node == "evaluator":
        lines = []
        for ev in update.get("history", []):
            if ev["type"] == "check":
                res = "PASS" if ev["passed"] else "FAIL: " + "; ".join(ev["failures"])
                lines.append(f"check {ev['step']}: {res}")
            elif ev["type"] == "verdict":
                lines.append(
                    f"verdict: {ev['action']} -> {ev['target_step']} {ev['new_params']} | {ev['diagnosis']}"
                )
            elif ev["type"] == "limit":
                lines.append(f"limit: {ev['reason']}")
        return "\n               ".join(lines)
    if node == "literature":
        ev = update["history"][-1]
        if ev["status"] != "done":
            return f"literature check {ev['status']}: {ev.get('reason', '')}"
        c = ev["counts"]
        return (
            f"{ev['pairs']} TF-fate pairs: supports {c['supports']}, contradicts "
            f"{c['contradicts']}, mentioned {c['mentioned']}, no evidence {c['no_evidence']}, "
            f"unverified {c['unverified']}, search failed {c['search_failed']}"
        )
    if node == "code_analyst":
        ev = update["history"][-1]
        if ev["status"] != "done":
            return f"code analyses {ev['status']}: {ev.get('reason', '')}"
        c = ev["counts"]
        return (
            f"{c['passed']}/{c['tasks']} tasks passed ({c['passed_first_try']} on the first try, "
            f"{c['attempts']} attempts)"
        )
    if node == "reporter":
        ev = update["history"][-1]
        return f"report.md written; {len(ev['cited'])} artifact ids cited, unknown={ev['unknown_citations']}"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["pancreas", "paul15"])
    parser.add_argument("--goal", default=DEFAULT_GOAL)
    parser.add_argument("--inject", choices=sorted(FAULTS), default=None, help="fault scenario")
    parser.add_argument("--label", default=None, help="suffix for the run folder name")
    parser.add_argument("--max-cells", type=int, default=20000)
    parser.add_argument("--replay", type=Path, default=None, help="llm_calls.jsonl to replay")
    parser.add_argument("--llm", choices=["deepseek", "ollama"], default="deepseek")
    parser.add_argument("--model", default=None, help="model name (default from config)")
    parser.add_argument(
        "--condition",
        choices=["C3", "C2"],
        default="C3",
        help="C3 full agent (default); C2 one-shot (checks recorded, never acted on)",
    )
    parser.add_argument(
        "--literature",
        action="store_true",
        help="check the top driver TFs against PubMed before the report (extra E2); "
        "on by default when replaying a run that used it",
    )
    parser.add_argument(
        "--code",
        action="store_true",
        help="answer follow-up questions with LLM-written code in a sandbox (extra E5; needs "
        "bwrap); on by default when replaying a run that used it",
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    use_lit, use_code = args.literature, args.code
    if args.replay and (args.replay.parent / "run_meta.json").exists():
        src_meta = json.loads((args.replay.parent / "run_meta.json").read_text())
        use_lit = use_lit or src_meta.get("literature", False)
        use_code = use_code or src_meta.get("code", False)

    export_mermaid(PROJECT_ROOT / "docs" / "architecture.mmd")
    base = "agent" if args.condition == "C3" else "oneshot"
    label = args.label or (f"{base}_{args.inject}" if args.inject else base)

    def factory(ctx):
        kw = {"log": ctx.log, "record_path": ctx.run_dir / "llm_calls.jsonl"}
        if args.replay:
            return ReplayLLM(args.replay, **kw)
        return ChatLLM(load_llm_settings(args.llm, args.model), **kw)

    ctx = None
    for node, update, ctx in run_agent(
        args.dataset,
        factory,
        goal=args.goal,
        fault=args.inject,
        label=label,
        max_cells=args.max_cells,
        condition=args.condition,
        literature=PubMed() if use_lit else None,
        code=use_code,
    ):
        print(f"[{node:>9}] {describe(node, update)}", flush=True)
    meta = json.loads((ctx.run_dir / "run_meta.json").read_text())
    llm = meta["llm"]
    print(
        f"\nstatus={meta['status']} retries={meta['total_retries']} weak={meta['weak_steps']} "
        f"time={meta['seconds_total']} s | LLM calls={llm['calls']} "
        f"tokens={llm['prompt_tokens']}+{llm['completion_tokens']} cost<=${llm['cost_usd']:.4f}"
    )
    print(f"Run folder: runs/{ctx.run_id}")
    return 0 if meta["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
