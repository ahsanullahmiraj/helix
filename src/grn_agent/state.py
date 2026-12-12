"""Agent state and the structured outputs of the LLM roles.

The state holds only JSON-serialisable data (it is checkpointed to SQLite after every
node). The AnnData object lives in the RunContext, outside the state.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


# ---- LLM outputs ------------------------------------------------------------------------
class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str
    params: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[PlanStep]
    root_cell_type: str = Field(description="progenitor population where differentiation starts")
    expected_terminal_states: list[str] = Field(description="cell types expected as end states")
    notes: str = ""


class Verdict(BaseModel):
    """Evaluator decision after a failed check."""

    model_config = ConfigDict(extra="forbid")
    diagnosis: str = Field(description="likely cause of the failure, in one or two sentences")
    action: Literal["retry", "revisit", "accept_weak"]
    target_step: str = Field(description="tool name of the step to re-run")
    new_params: dict[str, Any] = Field(default_factory=dict)


# ---- graph state ------------------------------------------------------------------------
class CheckRecord(TypedDict):
    step: str
    attempt: int
    passed: bool
    failures: list[str]
    metrics: dict[str, Any]
    notes: list[str]


class AgentState(TypedDict, total=False):
    run_id: str
    dataset: str
    goal: str
    fault: str | None
    dataset_summary: dict[str, Any]
    plan: dict[str, Any]  # Plan.model_dump()
    steps: list[str]  # tool names in execution order
    step_idx: int
    params: dict[str, dict[str, Any]]  # current parameters per step
    attempts: dict[str, int]  # executions per step
    results: dict[str, dict[str, Any]]  # latest summary per step (or {"error": ...})
    artifacts: dict[str, list[str]]  # latest artifact ids per step
    retries: dict[str, int]  # evaluator-requested re-runs per step
    total_retries: int
    weak_steps: list[str]
    feedback: dict[str, str]  # evaluator diagnosis passed to the executor per step
    directives: dict[str, dict[str, Any]]  # evaluator parameter changes (binding)
    last_check: CheckRecord | None
    next_node: Literal["executor", "reporter"]
    status: str
    report_path: str | None
    literature: dict[str, Any]  # literature node result (extra E2, optional)
    code_analyses: dict[str, Any]  # code analyst node result (extra E5, optional)
    history: Annotated[list[dict[str, Any]], operator.add]  # append-only event log
