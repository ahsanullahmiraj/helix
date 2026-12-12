"""Shared tool contract: run context, tool results, artifacts and the trace log.

Every tool has the signature ``fn(ctx: RunContext, p: <Params model>) -> ToolResult``.
Tools work on ``ctx.adata`` in memory and return a small JSON summary plus artifact
records. The LLM only ever sees ``ToolResult`` objects, never expression matrices.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from anndata import AnnData
from pydantic import BaseModel, Field

from grn_agent.config import RUNS_DIR, SEED

ArtifactKind = Literal["figure", "table", "metric", "data"]
_PREFIX = {"figure": "fig", "table": "tab", "metric": "met", "data": "dat"}
_SUBDIR = {"figure": "figures", "table": "tables", "metric": "tables", "data": "tables"}


class ToolError(RuntimeError):
    """Raised by a tool when its inputs are invalid or its preconditions are not met."""


class Artifact(BaseModel):
    id: str = Field(description="unique id within the run, e.g. fig:umap_leiden")
    kind: ArtifactKind
    path: str = Field(description="path relative to the run folder")
    description: str = ""


class ToolResult(BaseModel):
    tool: str
    summary: dict[str, Any]
    artifacts: list[Artifact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def artifact_ids(self) -> list[str]:
        return [a.id for a in self.artifacts]


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays and paths to plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if np.isnan(v) else round(v, 6)
    if isinstance(obj, float):
        return None if np.isnan(obj) else round(obj, 6)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class RunContext:
    """Mutable state shared by the tools during one run."""

    run_dir: Path
    dataset: str
    seed: int = SEED
    adata: AnnData | None = None
    raw: AnnData | None = None  # stripped input, kept so QC can be re-run from scratch
    objects: dict[str, Any] = field(default_factory=dict)  # non-AnnData intermediates
    artifacts: dict[str, Artifact] = field(default_factory=dict)
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    step_log: list[dict[str, Any]] = field(default_factory=list)

    # ---- construction -------------------------------------------------------------
    @classmethod
    def create(
        cls, dataset: str, label: str = "run", runs_dir: Path = RUNS_DIR, seed: int = SEED
    ) -> RunContext:
        """Create a new run folder. Never reuses an existing folder."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = re.sub(r"[^A-Za-z0-9_-]+", "-", label)
        base = f"{stamp}_{dataset}_{safe}"
        run_dir = runs_dir / base
        n = 1
        while run_dir.exists():
            n += 1
            run_dir = runs_dir / f"{base}_{n}"
        for sub in ("figures", "tables"):
            (run_dir / sub).mkdir(parents=True)
        set_seeds(seed)
        return cls(run_dir=run_dir, dataset=dataset, seed=seed)

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    # ---- adata access -------------------------------------------------------------
    def require_adata(self) -> AnnData:
        if self.adata is None:
            raise ToolError("no dataset loaded; run load_dataset first")
        return self.adata

    def require_obs(self, *keys: str, hint: str = "") -> AnnData:
        adata = self.require_adata()
        missing = [k for k in keys if k not in adata.obs]
        if missing:
            raise ToolError(f"missing .obs keys {missing}. {hint}".strip())
        return adata

    # ---- artifacts ----------------------------------------------------------------
    def new_artifact(
        self, kind: ArtifactKind, name: str, ext: str, description: str = ""
    ) -> tuple[Artifact, Path]:
        """Reserve a unique artifact id and file path. Re-runs get a -2, -3 ... suffix."""
        base_id = f"{_PREFIX[kind]}:{name}"
        art_id, n = base_id, 1
        while art_id in self.artifacts:
            n += 1
            art_id = f"{base_id}-{n}"
        stem = art_id.split(":", 1)[1]
        rel = f"{_SUBDIR[kind]}/{stem}.{ext}"
        art = Artifact(id=art_id, kind=kind, path=rel, description=description)
        self.artifacts[art_id] = art
        return art, self.run_dir / rel

    def record_metrics(self, name: str, values: dict[str, Any], description: str = "") -> Artifact:
        """Store a metric group in metrics.json; returns its artifact (id met:<name>)."""
        art, _ = self.new_artifact("metric", name, "json", description)
        art.path = "metrics.json"
        self.metrics[art.id] = _jsonable(values)
        (self.run_dir / "metrics.json").write_text(json.dumps(self.metrics, indent=2))
        return art

    # ---- trace --------------------------------------------------------------------
    def log(self, event: dict[str, Any]) -> None:
        """Append one event to trace.jsonl."""
        rec = {"ts": datetime.now().isoformat(timespec="milliseconds"), **event}
        with open(self.run_dir / "trace.jsonl", "a") as fh:
            fh.write(json.dumps(_jsonable(rec)) + "\n")


def jsonable(obj: Any) -> Any:
    return _jsonable(obj)
