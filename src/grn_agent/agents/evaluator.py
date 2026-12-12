"""Evaluator node: deterministic checks first; on failure the LLM diagnoses and decides.

Decisions are validated (target step, parameter names, bounds, actual change) and
bounded by the retry limits in config (per step and per run).
"""

from __future__ import annotations

from typing import Any

from grn_agent.agents.common import (
    AgentDeps,
    abbreviate,
    full_params,
    load_prompt,
    markers_json,
    param_errors,
)
from grn_agent.checks import CheckContext, run_check
from grn_agent.config import MAX_RETRIES_PER_RUN, MAX_RETRIES_PER_STEP
from grn_agent.llm import LLMError
from grn_agent.state import AgentState, CheckRecord, Verdict
from grn_agent.tools.registry import TOOLS


def _advance(state: AgentState, record: CheckRecord, extra: dict[str, Any]) -> dict[str, Any]:
    idx = state["step_idx"] + 1
    done = idx >= len(state["steps"])
    return {
        "step_idx": idx,
        "last_check": record,
        "next_node": "reporter" if done else "executor",
        "status": "completed" if done else "running",
        **extra,
    }


def _weak(state: AgentState, step: str) -> list[str]:
    return state["weak_steps"] if step in state["weak_steps"] else [*state["weak_steps"], step]


def check_context(state: AgentState, deps: AgentDeps) -> CheckContext:
    m = deps.markers
    return CheckContext(
        roles={n: ct.role for n, ct in m.cell_types.items()},
        abundance={n: ct.abundance for n, ct in m.cell_types.items()},
        expected_terminal=list(state.get("plan", {}).get("expected_terminal_states", [])),
    )


def attempt_history(state: AgentState, steps: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Parameters and check outcome of every execution of the given steps."""
    out: dict[str, list[dict[str, Any]]] = {}
    pending: dict[str, dict[str, Any]] = {}
    for h in state.get("history", []):
        if h["type"] == "execute" and h["step"] in steps:
            pending[h["step"]] = {
                "attempt": h["attempt"],
                "params": h["params"],
                "upstream": h.get("upstream", {}),
            }
        elif h["type"] == "check" and h["step"] in pending:
            rec = pending.pop(h["step"])
            rec["passed"] = h["passed"]
            rec["failures"] = h["failures"]
            out.setdefault(h["step"], []).append(rec)
    return out


def _stop(record: CheckRecord, status: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    return {"last_check": record, "next_node": "reporter", "status": status, "history": events}


def evaluator_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    ctx = deps.ctx
    steps, idx = state["steps"], state["step_idx"]
    step = steps[idx]
    attempt = state["attempts"][step]
    summary = state["results"][step]
    chk = run_check(step, summary, check_context(state, deps))
    record: CheckRecord = {
        "step": step,
        "attempt": attempt,
        "passed": chk.passed,
        "failures": chk.failures,
        "metrics": chk.metrics,
        "notes": chk.notes,
    }
    ctx.log({"event": "check", **record, "artifacts": state["artifacts"].get(step, [])})
    events: list[dict[str, Any]] = [
        {"type": "check", **record, "artifacts": state["artifacts"].get(step, [])}
    ]
    if chk.passed or not deps.act_on_checks:
        # Condition C2 (one-shot): the check is recorded but never acted on.
        return _advance(state, record, {"history": events})

    tool_error = "error" in summary
    if chk.on_fail == "weak" and not tool_error:
        events.append({"type": "auto_weak", "step": step, "reason": "; ".join(chk.failures)})
        ctx.log({"event": "auto_weak", "step": step, "reason": "; ".join(chk.failures)})
        return _advance(state, record, {"weak_steps": _weak(state, step), "history": events})
    step_retries = state["retries"].get(step, 0)
    total = state["total_retries"]
    if total >= MAX_RETRIES_PER_RUN:
        events.append({"type": "limit", "step": step, "reason": "run retry limit reached"})
        ctx.log({"event": "limit", "step": step, "reason": "run retry limit reached"})
        return _stop(record, "retries_exhausted", events)
    if step_retries >= MAX_RETRIES_PER_STEP:
        events.append({"type": "limit", "step": step, "reason": "step retry limit reached"})
        ctx.log({"event": "limit", "step": step, "reason": "step retry limit reached"})
        if tool_error:
            return _stop(record, "failed", events)
        return _advance(state, record, {"weak_steps": _weak(state, step), "history": events})

    allowed_targets = steps[: idx + 1]
    history = attempt_history(state, allowed_targets)

    def validate(v: Verdict) -> None:
        if v.target_step not in allowed_targets:
            raise ValueError(f"target_step must be one of {allowed_targets}")
        if v.action == "retry" and v.target_step != step:
            raise ValueError(f"action 'retry' must target the failed step '{step}'")
        if v.action == "revisit" and v.target_step == step:
            raise ValueError("action 'revisit' must target an earlier step; use 'retry'")
        if v.action == "accept_weak":
            return
        used = state["retries"].get(v.target_step, 0)
        if used >= MAX_RETRIES_PER_STEP:
            raise ValueError(
                f"step '{v.target_step}' has used all {MAX_RETRIES_PER_STEP} retries; "
                "target another step or choose accept_weak"
            )
        errs = param_errors(v.target_step, v.new_params)
        if errs:
            raise ValueError("; ".join(errs))
        old = state["params"].get(v.target_step, {})
        merged = full_params(v.target_step, {**old, **v.new_params})
        if merged == old:
            raise ValueError("new_params do not change anything; propose a real change")
        # Tools are deterministic: the same parameters for the target and every step
        # before it would reproduce a configuration that already led to this failure.
        t_idx = steps.index(v.target_step)
        upstream = {s: state["params"][s] for s in steps[:t_idx]}
        for h in history.get(v.target_step, []):
            if h["params"] == merged and h["upstream"] == upstream:
                raise ValueError(
                    f"'{v.target_step}' already ran with these parameters (attempt "
                    f"{h['attempt']}) and the same upstream settings; that configuration "
                    "led to the current failure. Propose different parameters"
                )

    system, user = load_prompt(
        "evaluator",
        step=step,
        attempt=str(attempt),
        step_retries=str(step_retries),
        max_step_retries=str(MAX_RETRIES_PER_STEP),
        total_retries=str(total),
        max_total_retries=str(MAX_RETRIES_PER_RUN),
        params=state["params"][step],
        failures="\n".join(f"- {f}" for f in chk.failures + chk.notes),
        expected_terminal=state["plan"].get("expected_terminal_states", []),
        metrics=chk.metrics,
        summary=abbreviate(summary),
        earlier={s: state["params"][s] for s in allowed_targets},
        history={
            s: [{k: v for k, v in h.items() if k != "upstream"} for h in hs]
            for s, hs in history.items()
        },
        target_retries={s: state["retries"].get(s, 0) for s in allowed_targets},
        markers=markers_json(deps.markers),
        schemas={s: TOOLS[s].params.model_json_schema() for s in allowed_targets},
    )
    try:
        verdict = deps.llm.structured(
            "evaluator", system, user, Verdict, validate, context={"step": step, "check": record}
        )
    except LLMError as exc:
        verdict = Verdict(
            diagnosis=f"no valid decision from the LLM ({exc})",
            action="accept_weak",
            target_step=step,
        )
    vrec = {"type": "verdict", "step": step, "attempt": attempt, **verdict.model_dump()}
    events.append(vrec)
    ctx.log({"event": "verdict", **vrec})

    if verdict.action == "accept_weak":
        if tool_error:
            return _stop(record, "failed", events)
        return _advance(state, record, {"weak_steps": _weak(state, step), "history": events})

    target = verdict.target_step
    t_idx = steps.index(target)
    merged = full_params(target, {**state["params"][target], **verdict.new_params})
    feedback = f"{verdict.diagnosis} Changed parameters: {verdict.new_params}"
    return {
        "step_idx": t_idx,
        "params": {**state["params"], target: merged},
        "retries": {**state["retries"], target: state["retries"].get(target, 0) + 1},
        "total_retries": total + 1,
        # Results of the target step and everything after it are now stale.
        "results": {s: r for s, r in state["results"].items() if s not in steps[t_idx:]},
        "feedback": {**state.get("feedback", {}), target: feedback},
        "directives": {**state.get("directives", {}), target: dict(verdict.new_params)},
        "last_check": record,
        "next_node": "executor",
        "history": events,
    }
