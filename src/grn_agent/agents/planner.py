"""Planner node: load the dataset, then ask the LLM for an ordered plan with parameters."""

from __future__ import annotations

from typing import Any

from grn_agent.agents.common import (
    AgentDeps,
    full_params,
    load_prompt,
    markers_json,
    param_errors,
)
from grn_agent.state import AgentState, Plan
from grn_agent.tools.registry import PIPELINE_ORDER, TOOLS

PLAN_STEPS = PIPELINE_ORDER[1:]  # load_dataset runs before planning


def planner_node(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    ctx, markers = deps.ctx, deps.markers
    load = deps.runner(
        ctx,
        "load_dataset",
        {"dataset": state["dataset"], "max_cells": deps.max_cells},
        node="planner",
    )
    summary = load.summary

    def validate(plan: Plan) -> None:
        got = [s.tool for s in plan.steps]
        if got != PLAN_STEPS:
            raise ValueError(f"steps must be exactly {PLAN_STEPS} in this order; got {got}")
        errs = [e for s in plan.steps for e in param_errors(s.tool, s.params)]
        progenitors = markers.by_role("progenitor")
        if plan.root_cell_type not in progenitors:
            errs.append(f"root_cell_type must be one of {progenitors}")
        bad = [t for t in plan.expected_terminal_states if t not in markers.cell_types]
        if bad:
            errs.append(f"unknown cell types in expected_terminal_states: {bad}")
        if errs:
            raise ValueError("; ".join(errs))

    system, user = load_prompt(
        "planner",
        step_order=" -> ".join(PLAN_STEPS),
        goal=state["goal"],
        dataset_summary=summary,
        markers=markers_json(markers),
        tools=[TOOLS[s].json_schema()["function"] for s in PLAN_STEPS],
    )
    plan = deps.llm.structured(
        "planner", system, user, Plan, validate, context={"summary": summary}
    )
    params = {s.tool: full_params(s.tool, s.params) for s in plan.steps}
    ctx.log({"event": "plan", "plan": plan.model_dump(), "params": params})
    return {
        "dataset_summary": summary,
        "plan": plan.model_dump(),
        "steps": PLAN_STEPS,
        "step_idx": 0,
        "params": params,
        "attempts": {},
        "results": {},
        "artifacts": {"load_dataset": load.artifact_ids()},
        "retries": {},
        "total_retries": 0,
        "weak_steps": [],
        "feedback": {},
        "directives": {},
        "last_check": None,
        "next_node": "executor",
        "status": "running",
        "history": [{"type": "plan", "plan": plan.model_dump()}],
    }
