"""Tool registry: name -> function, parameter model and description.

``run_tool`` validates parameters with the tool's pydantic model, runs the tool,
times it and writes one line to the run's trace.jsonl.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from grn_agent.tools.annotation import AnnotateParams, annotate_markers
from grn_agent.tools.base import RunContext, ToolError, ToolResult
from grn_agent.tools.clustering import (
    EmbedParams,
    LeidenParams,
    NormalizeParams,
    cluster_leiden,
    embed,
    normalize_hvg,
)
from grn_agent.tools.fate import BranchParams, FateParams, compute_fates, find_branch_points
from grn_agent.tools.io import LoadParams, load_dataset
from grn_agent.tools.network import GRNParams, grn_centrality
from grn_agent.tools.qc import QCParams, qc_filter
from grn_agent.tools.tf_activity import TFActivityParams, TFDriverParams, tf_activity, tf_drivers
from grn_agent.tools.trajectory import PseudotimeParams, compute_pseudotime


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[[RunContext, Any], ToolResult]
    params: type[BaseModel]
    description: str

    def json_schema(self) -> dict[str, Any]:
        """OpenAI-style function schema for LLM function calling (Phase 2)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.params.model_json_schema(),
            },
        }


_SPECS = [
    ToolSpec("load_dataset", load_dataset, LoadParams, "Load a dataset (counts only)."),
    ToolSpec("qc_filter", qc_filter, QCParams, "Filter low-quality cells and rare genes."),
    ToolSpec("normalize_hvg", normalize_hvg, NormalizeParams, "Log-normalise and select HVGs."),
    ToolSpec("embed", embed, EmbedParams, "PCA, kNN graph and UMAP."),
    ToolSpec("cluster_leiden", cluster_leiden, LeidenParams, "Leiden clustering."),
    ToolSpec(
        "annotate_markers", annotate_markers, AnnotateParams, "Name clusters from marker genes."
    ),
    ToolSpec(
        "compute_pseudotime",
        compute_pseudotime,
        PseudotimeParams,
        "Order cells in pseudotime by DPT from a root, or by RNA velocity.",
    ),
    ToolSpec(
        "compute_fates",
        compute_fates,
        FateParams,
        "CellRank macrostates, terminal states and fate probabilities.",
    ),
    ToolSpec(
        "find_branch_points",
        find_branch_points,
        BranchParams,
        "Locate where fates split from fate probabilities.",
    ),
    ToolSpec("tf_activity", tf_activity, TFActivityParams, "Infer TF activity per cell."),
    ToolSpec(
        "tf_drivers", tf_drivers, TFDriverParams, "Correlate TF activity with each fate; FDR."
    ),
    ToolSpec(
        "grn_centrality", grn_centrality, GRNParams, "Driver TF network and centrality metrics."
    ),
]
TOOLS: dict[str, ToolSpec] = {s.name: s for s in _SPECS}
PIPELINE_ORDER: list[str] = [s.name for s in _SPECS]


def run_tool(
    ctx: RunContext, name: str, params: dict[str, Any] | None = None, **meta: Any
) -> ToolResult:
    """Validate, run and trace one tool call. Errors are logged and re-raised as ToolError."""
    if name not in TOOLS:
        raise ToolError(f"unknown tool '{name}'; known: {sorted(TOOLS)}")
    spec = TOOLS[name]
    try:
        p = spec.params.model_validate(params or {})
    except ValidationError as exc:
        ctx.log({"event": "tool_error", "tool": name, "params": params, "error": str(exc), **meta})
        raise ToolError(f"invalid parameters for {name}: {exc}") from exc
    t0 = time.perf_counter()
    try:
        result = spec.fn(ctx, p)
    except Exception as exc:
        dt = time.perf_counter() - t0
        ctx.log(
            {
                "event": "tool_error",
                "tool": name,
                "params": p.model_dump(),
                "seconds": round(dt, 2),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=5),
                **meta,
            }
        )
        if isinstance(exc, ToolError):
            raise
        raise ToolError(f"{name} failed: {type(exc).__name__}: {exc}") from exc
    dt = time.perf_counter() - t0
    ctx.step_log.append({"tool": name, "params": p.model_dump(), "seconds": round(dt, 2)})
    ctx.log(
        {
            "event": "tool_call",
            "tool": name,
            "params": p.model_dump(),
            "seconds": round(dt, 2),
            "summary": result.summary,
            "artifacts": result.artifact_ids(),
            "warnings": result.warnings,
            **meta,
        }
    )
    return result
