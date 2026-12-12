"""Code analyst node (extra E5, optional): follow-up analyses in LLM-written code.

Runs after the evaluator has finished all steps (and before the literature node and the
reporter), only when the run was started with `--code`. For each task in
prompts/code_tasks.yaml the LLM writes a Python script (function calling, tool
`run_python`), which runs in the bwrap sandbox (grn_agent.sandbox) on files exported
from the run: cell table, TF activity, driver table. A deterministic check tests the
output (well-formed result.json, every expected (fate, TF) pair present, values in
range, promised files written). On failure the LLM gets the error and rewrites the
script, at most MAX_ATTEMPTS times per task. Passed outputs become run artifacts
(fig:code_*, tab:code_*, met:code_*).

The LLM never sees the data, only the file description, its own code and the errors.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from grn_agent import sandbox
from grn_agent.agents.common import AgentDeps, dumps, load_prompt
from grn_agent.config import PROMPTS_DIR
from grn_agent.llm import LLMError
from grn_agent.state import AgentState

MAX_ATTEMPTS = 3  # per task
TOP_N = 5  # top driver TFs per fate used by the tasks
MAX_NUMBERS = 30  # entries in the open question's "numbers"
RUN_PYTHON = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Run a complete Python script in the sandbox (inputs in input/, outputs in out/).",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "the complete Python script"},
                "purpose": {"type": "string", "description": "one sentence: what the script does"},
            },
            "required": ["code", "purpose"],
        },
    },
}


@cache
def load_tasks() -> list[dict[str, Any]]:
    return yaml.safe_load((PROMPTS_DIR / "code_tasks.yaml").read_text())["tasks"]


# ---- workspace export -----------------------------------------------------------------------
def terminal_fate(state_label: Any, fates: list[str]) -> str | None:
    """Driver-table fate name of a CellRank terminal-state label ("Erythroid_1, Erythroid_2")."""
    if state_label is None or (isinstance(state_label, float) and math.isnan(state_label)):
        return None
    s = str(state_label)
    if s in fates:
        return s
    bases = {re.sub(r"_\d+$", "", p.strip()) for p in re.split(r",| or ", s)}
    match = sorted(bases & set(fates))
    return match[0] if len(match) == 1 else None


def export_inputs(adata: Any, drivers: pd.DataFrame, roles: dict[str, str], out: Path) -> str:
    """Write the sandbox inputs and return their description for the prompt."""
    out.mkdir(parents=True, exist_ok=True)
    fates = list(adata.uns["fate_names"])
    probs = np.asarray(adata.obsm["fate_probs"])
    cells = pd.DataFrame(index=adata.obs_names.astype(str))
    cells.index.name = "cell_id"
    cells["cell_type"] = adata.obs["cell_type"].astype(str).to_numpy()
    cells["cell_role"] = cells["cell_type"].map(roles).fillna("unknown")
    cells["pseudotime"] = adata.obs["pseudotime"].to_numpy(dtype=float)
    cells["terminal_fate"] = [terminal_fate(x, fates) for x in adata.obs["terminal_state"]]
    for j, f in enumerate(fates):
        cells[f"fate_{f}"] = probs[:, j]
    cells.to_csv(out / "cells.csv", float_format="%.5g")
    act: pd.DataFrame = adata.obsm["tf_activity"].copy()
    act.index = cells.index
    act.to_csv(out / "tf_activity.csv.gz", float_format="%.4g")
    drivers.to_csv(out / "tf_drivers.csv", index=False)
    n_term = cells["terminal_fate"].notna().sum()
    desc = f"""- cells.csv: {len(cells)} rows, one per cell, index column cell_id. Columns:
  cell_type (annotated type: {sorted(cells["cell_type"].unique())}),
  cell_role (from prior knowledge: progenitor / intermediate / terminal / unknown),
  pseudotime (0 = start, 1 = end), terminal_fate ({n_term} end-state cells labelled
  with their fate name, empty for the others), and one fate probability column per fate:
  {", ".join(f"fate_{f}" for f in fates)} (rows sum to 1).
- tf_activity.csv.gz: {act.shape[0]} rows (cells, index column cell_id, same order as
  cells.csv) x {act.shape[1]} columns (TF names); TF activity scores (decoupler ULM on
  CollecTRI targets), roughly -10..10.
- tf_drivers.csv: {len(drivers)} rows, one per (fate, TF): columns {list(drivers.columns)}.
  rho = Spearman correlation of TF activity with the fate probability (higher = stronger
  driver candidate); fdr = BH-adjusted p-value; rank = rank within the fate.
- Fates: {fates}."""
    (out / "DATA.md").write_text(desc + "\n")
    return desc


# ---- deterministic check --------------------------------------------------------------------
def expected_pairs(drivers: pd.DataFrame, top_n: int = TOP_N) -> set[tuple[str, str]]:
    top = drivers.sort_values("rho", ascending=False).groupby("fate", sort=False).head(top_n)
    return set(zip(top["fate"].astype(str), top["tf"].astype(str), strict=True))


def _ok_value(kind: str, v: Any) -> bool:
    if kind == "str":
        return isinstance(v, str) and bool(v)
    if v is None:  # null = undefined statistic (e.g. constant activity); allowed
        return kind in ("number", "corr", "prob")
    if kind == "int":
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0
    if not isinstance(v, int | float) or isinstance(v, bool) or not math.isfinite(v):
        return False
    if kind == "corr":
        return -1.0 - 1e-9 <= v <= 1.0 + 1e-9
    if kind == "prob":
        return 0.0 <= v <= 1.0
    return True


def check_task(task: dict[str, Any], res: sandbox.SandboxResult, expected: set) -> list[str]:
    """Reasons the task output is not acceptable (empty list = passed)."""
    f: list[str] = []
    if res.timed_out:
        return [f"script exceeded the {sandbox.Limits().wall_seconds:.0f} s time limit"]
    if res.returncode != 0:
        return [f"script exited with code {res.returncode}: {res.stderr[-1200:]}"]
    if res.result is None:
        return [res.result_error or "no result.json"]
    for name in task.get("files", []):
        if name not in res.files:
            f.append(f"out/{name} was not written (written: {res.files})")
    key = task.get("result_key")
    if key:
        rows = res.result.get(key)
        if not isinstance(rows, list):
            return [*f, f'result.json must contain "{key}": a list of objects']
        fields: dict[str, str] = task["fields"]
        seen: set[tuple[str, str]] = set()
        bad: list[str] = []
        for i, r in enumerate(rows):
            if not isinstance(r, dict):
                bad.append(f"row {i} is not an object")
                continue
            for fld, kind in fields.items():
                if fld not in r or not _ok_value(kind, r[fld]):
                    bad.append(
                        f"row {i}: field '{fld}' missing or not a valid {kind} ({r.get(fld)!r})"
                    )
            if isinstance(r.get("fate"), str) and isinstance(r.get("tf"), str):
                pair = (r["fate"], r["tf"])
                if pair in seen:
                    bad.append(f"duplicate row for {pair}")
                seen.add(pair)
        f += bad[:8]
        missing, extra = sorted(expected - seen), sorted(seen - expected)
        if missing:
            f.append(f"{len(missing)} expected (fate, TF) pairs missing, e.g. {missing[:4]}")
        if extra:
            f.append(f"{len(extra)} unexpected (fate, TF) pairs, e.g. {extra[:4]}")
    else:  # open question
        r = res.result
        if not isinstance(r.get("question"), str) or not r["question"].strip():
            f.append('result.json needs a non-empty "question"')
        if not isinstance(r.get("answer"), str) or not 0 < len(r["answer"]) <= 600:
            f.append('result.json needs an "answer" of 1-600 characters')
        nums = r.get("numbers")
        if not isinstance(nums, dict) or not 0 < len(nums) <= MAX_NUMBERS:
            n = len(nums) if isinstance(nums, dict) else "no object"
            f.append(f'result.json needs "numbers": an object of 1-{MAX_NUMBERS} entries (got {n})')
        else:
            bad = [
                k
                for k, v in nums.items()
                if not isinstance(v, dict)
                or v.get("value") is None
                or not _ok_value("number", v.get("value"))
                or not isinstance(v.get("meaning"), str)
                or not v["meaning"].strip()
            ]
            if bad:
                f.append(
                    'each "numbers" entry must be {"value": <finite number>, "meaning": '
                    f'"<what was computed>"}}; invalid: {bad[:5]}'
                )
        if not any(x.endswith((".png", ".csv")) for x in res.files):
            f.append("save at least one figure (.png) or table (.csv) in out/")
    return f


# ---- node -----------------------------------------------------------------------------------
def _register(ctx: Any, task_id: str, res: sandbox.SandboxResult, workdir: Path) -> list[str]:
    ids = []
    for rel in res.files:
        src = workdir / "out" / rel
        stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(rel).stem)
        ext = src.suffix.lstrip(".").lower()
        if ext == "png":
            art, dst = ctx.new_artifact(
                "figure", f"code_{task_id}_{stem}", "png", f"code analysis {task_id}"
            )
        elif ext == "csv":
            art, dst = ctx.new_artifact(
                "table", f"code_{task_id}_{stem}", "csv", f"code analysis {task_id}"
            )
        else:
            continue
        shutil.copy2(src, dst)
        ids.append(art.id)
    met = ctx.record_metrics(
        f"code_{task_id}", res.result or {}, f"code analysis {task_id}: result.json"
    )
    return [met.id, *ids]


def _brief_result(result: dict[str, Any] | None, max_chars: int = 2500) -> Any:
    s = json.dumps(result, default=str)
    return json.loads(s) if len(s) <= max_chars else s[:max_chars] + " ... (truncated)"


def code_analyst_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    ctx = deps.ctx
    arts = state.get("artifacts", {}).get("tf_drivers", [])
    table_ids = [a for a in arts if a.startswith("tab:tf_drivers")]
    reason = None
    if not sandbox.available():
        reason = "bwrap is not installed; no generated code is run without the sandbox"
    elif not table_ids or ctx.adata is None or "fate_probs" not in ctx.adata.obsm:
        reason = "no driver-TF result"
    if reason:
        rec = {"type": "code_analyses", "status": "skipped", "reason": reason}
        ctx.log({"event": "code_analyses", **rec})
        return {"code_analyses": rec, "history": [rec]}

    drivers = pd.read_csv(ctx.run_dir / ctx.artifacts[table_ids[-1]].path)
    root = ctx.run_dir / "code"
    roles = {n: c.role for n, c in deps.markers.cell_types.items()}
    description = export_inputs(ctx.adata, drivers, roles, root / "input")
    expected = expected_pairs(drivers)
    results, new_ids = [], []
    for task in load_tasks():
        previous: list[dict[str, Any]] = []
        out = {"task": task["id"], "title": task["title"], "status": "failed", "attempts": 0}
        for attempt in range(1, MAX_ATTEMPTS + 1):
            out["attempts"] = attempt
            spec = (
                f'{{"{task["result_key"]}": [{{{", ".join(f"{k}: {v}" for k, v in task["fields"].items())}}}, ...]}} '
                f"with one row per (fate, TF) pair; files: {task['files']}"
                if task["result_key"]
                else "see the task text"
            )
            system, user = load_prompt(
                "code_analyst",
                goal=state["goal"],
                dataset=state["dataset"],
                task_id=task["id"],
                question=" ".join(task["question"].split()),
                result_spec=spec,
                data_description=description,
                previous=dumps(previous, 6000) if previous else "(none)",
            )

            def validate(call: dict[str, Any]) -> None:
                errs = sandbox.static_check(str(call["args"].get("code", "")))
                if errs:
                    raise ValueError("code rejected before running: " + "; ".join(errs))

            try:
                _, args = deps.llm.choose_tool(
                    "code_analyst",
                    system,
                    user,
                    [RUN_PYTHON],
                    validate,
                    context={"task": task["id"]},
                )
            except LLMError as exc:
                previous.append({"attempt": attempt, "error": str(exc)[:1500]})
                ctx.log({"event": "code_attempt", "task": task["id"], "attempt": attempt,
                         "passed": False, "failures": [str(exc)[:500]]})  # fmt: skip
                continue
            workdir = root / f"{task['id']}_a{attempt}"
            if workdir.exists():
                shutil.rmtree(workdir)
            workdir.mkdir(parents=True)
            res = sandbox.run_code(args["code"], workdir, root / "input")
            failures = check_task(task, res, expected)
            ctx.log({"event": "code_attempt", "task": task["id"], "attempt": attempt,
                     "purpose": args.get("purpose", ""), "passed": not failures,
                     "failures": failures, "code_file": str((workdir / "main.py").relative_to(ctx.run_dir)),
                     **res.brief()})  # fmt: skip
            if not failures:
                ids = _register(ctx, task["id"], res, workdir)
                new_ids += ids
                out.update(status="passed", purpose=args.get("purpose", ""), seconds=round(res.seconds, 1),
                           artifacts=ids, result=_brief_result(res.result))  # fmt: skip
                break
            previous.append({"attempt": attempt, "code": args["code"], "failures": failures,
                             "stdout_tail": res.stdout[-600:]})  # fmt: skip
        results.append(out)
    counts = {
        "tasks": len(results),
        "passed": sum(r["status"] == "passed" for r in results),
        "passed_first_try": sum(r["status"] == "passed" and r["attempts"] == 1 for r in results),
        "attempts": sum(r["attempts"] for r in results),
    }
    met = ctx.record_metrics("code_analyses", {"counts": counts, "tasks": [
        {k: r.get(k) for k in ("task", "status", "attempts", "seconds")} for r in results]},
        "code analyst: status and attempts per task")  # fmt: skip
    rec = {"type": "code_analyses", "status": "done", "counts": counts, "tasks": results}
    ctx.log({"event": "code_analyses", "status": "done", "counts": counts})
    artifacts = {**state.get("artifacts", {}), "code_analyses": [met.id, *new_ids]}
    hist = {"type": "code_analyses", "status": "done", "counts": counts}
    return {"code_analyses": rec, "artifacts": artifacts, "history": [hist]}
