"""Executor node: the LLM picks the step's tool and arguments by function calling; run it."""

from __future__ import annotations

from typing import Any

from grn_agent.agents.common import AgentDeps, abbreviate, full_params, load_prompt, param_errors
from grn_agent.llm import LLMError
from grn_agent.state import AgentState
from grn_agent.tools.base import ToolError
from grn_agent.tools.registry import TOOLS


def executor_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    ctx = deps.ctx
    steps, idx = state["steps"], state["step_idx"]
    step = steps[idx]
    attempt = state["attempts"].get(step, 0) + 1
    suggested = state["params"][step]
    rationale = next((s["rationale"] for s in state["plan"]["steps"] if s["tool"] == step), "")
    previous = {s: abbreviate(state["results"][s]) for s in steps[:idx] if s in state["results"]}

    # Parameter changes made by the evaluator are binding on a re-run.
    directive = state.get("directives", {}).get(step, {}) if attempt > 1 else {}

    def validate(call: dict[str, Any]) -> None:
        errs = param_errors(step, call["args"])
        if not errs and directive:
            args = full_params(step, call["args"])
            want = full_params(step, {**suggested, **directive})
            errs = [
                f"parameter '{k}' must be {want[k]!r} as set by the evaluator, not {args[k]!r}"
                for k in directive
                if args.get(k) != want.get(k)
            ]
        if errs:
            raise ValueError("; ".join(errs))

    system, user = load_prompt(
        "executor",
        goal=state["goal"],
        step=step,
        step_number=str(idx + 1),
        n_steps=str(len(steps)),
        attempt=str(attempt),
        rationale=rationale or "(none)",
        suggested_params=suggested,
        feedback=state.get("feedback", {}).get(step, "(none)"),
        previous=previous,
    )
    events: list[dict[str, Any]] = []
    try:
        _, args = deps.llm.choose_tool(
            "executor",
            system,
            user,
            [TOOLS[step].json_schema()],
            validate,
            context={"step": step, "suggested_params": suggested},
        )
        args = full_params(step, args)
    except LLMError as exc:
        args = suggested
        events.append({"type": "executor_fallback", "step": step, "error": str(exc)})
        ctx.log({"event": "executor_fallback", "step": step, "error": str(exc)})

    injected = None
    if deps.fault and deps.fault.step == step and attempt == 1:
        injected = deps.fault.forced_params(state["dataset"])
        args = {**args, **injected}
        ctx.log(
            {"event": "fault_injected", "fault": deps.fault.name, "step": step, "params": injected}
        )

    try:
        res = deps.runner(ctx, step, args, node="executor", attempt=attempt)
        summary, arts, warnings = res.summary, res.artifact_ids(), res.warnings
    except ToolError as exc:
        summary, arts, warnings = {"error": str(exc)}, [], []

    events.append(
        {
            "type": "execute",
            "step": step,
            "attempt": attempt,
            "params": args,
            "upstream": {s: state["params"][s] for s in steps[:idx]},
            "fault_injected": injected is not None,
            "artifacts": arts,
            "warnings": warnings,
            "error": summary.get("error"),
        }
    )
    return {
        "attempts": {**state["attempts"], step: attempt},
        "params": {**state["params"], step: args},
        "results": {**state["results"], step: summary},
        "artifacts": {**state["artifacts"], step: arts},
        "history": events,
    }
