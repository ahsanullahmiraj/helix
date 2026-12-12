"""Helpers shared by the role nodes: dependencies, prompt loading, parameter checks."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from string import Template
from typing import Any

from pydantic import ValidationError

from grn_agent.config import PROMPTS_DIR
from grn_agent.faults import Fault
from grn_agent.knowledge import MarkerSet
from grn_agent.llm import BaseLLM
from grn_agent.tools.base import RunContext, ToolResult
from grn_agent.tools.registry import TOOLS

Runner = Callable[..., ToolResult]  # run_tool(ctx, name, params, **meta)


@dataclass
class AgentDeps:
    """Everything a node needs besides the graph state (not checkpointed)."""

    ctx: RunContext
    llm: BaseLLM
    runner: Runner
    markers: MarkerSet
    fault: Fault | None = None
    max_cells: int = 20000
    act_on_checks: bool = True  # False = condition C2 (one-shot, checks only recorded)
    literature: Any = None  # LiteratureSource (PubMed) enables the literature node (E2)
    code: bool = False  # enables the code analyst node (E5)


def load_prompt(name: str, **values: Any) -> tuple[str, str]:
    """Return (system, user) from prompts/<name>.md; `$var` placeholders are filled."""
    text = (PROMPTS_DIR / f"{name}.md").read_text()
    system, user = text.split("=== USER ===", 1)
    filled = {k: v if isinstance(v, str) else dumps(v) for k, v in values.items()}
    return system.strip(), Template(user.strip()).safe_substitute(filled)


def dumps(obj: Any, max_chars: int | None = None) -> str:
    s = json.dumps(obj, indent=1, default=str)
    if max_chars and len(s) > max_chars:
        s = s[:max_chars] + "\n... (truncated)"
    return s


def abbreviate(summary: dict[str, Any], max_items: int = 8) -> dict[str, Any]:
    """Shorten long lists/dicts in a tool summary for prompts."""
    out: dict[str, Any] = {}
    for k, v in summary.items():
        if isinstance(v, dict) and len(v) > max_items:
            out[k] = dict(list(v.items())[:max_items]) | {"...": f"{len(v) - max_items} more"}
        elif isinstance(v, list) and len(v) > max_items:
            out[k] = v[:max_items] + [f"... {len(v) - max_items} more"]
        else:
            out[k] = v
    return out


def param_errors(tool: str, params: dict[str, Any]) -> list[str]:
    """Unknown parameter names and pydantic validation errors for one tool."""
    if tool not in TOOLS:
        return [f"unknown tool '{tool}'"]
    model = TOOLS[tool].params
    unknown = sorted(set(params) - set(model.model_fields))
    errs = (
        [f"{tool}: unknown parameter(s) {unknown}; allowed {sorted(model.model_fields)}"]
        if unknown
        else []
    )
    try:
        model.model_validate(params)
    except ValidationError as exc:
        for e in exc.errors():
            loc = ".".join(str(x) for x in e["loc"])
            errs.append(f"{tool}.{loc}: {e['msg']}")
    return errs


def full_params(tool: str, params: dict[str, Any]) -> dict[str, Any]:
    """Validated parameters with defaults filled in (assumes param_errors is empty)."""
    return TOOLS[tool].params.model_validate(params).model_dump()


def markers_json(markers: MarkerSet) -> dict[str, Any]:
    return {
        n: {"role": ct.role, "abundance": ct.abundance, "markers": ct.markers}
        for n, ct in markers.cell_types.items()
    }
