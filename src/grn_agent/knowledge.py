"""Loader for agent-visible prior knowledge in knowledge/markers_<dataset>.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from grn_agent.config import KNOWLEDGE_DIR

Role = Literal["progenitor", "intermediate", "terminal"]


class CellTypeMarkers(BaseModel):
    role: Role
    markers: list[str]
    abundance: Literal["common", "rare"] = "common"


class MarkerSet(BaseModel):
    dataset: str
    organism: str
    cell_types: dict[str, CellTypeMarkers]

    def by_role(self, role: Role) -> list[str]:
        return [n for n, ct in self.cell_types.items() if ct.role == role]


def load_markers(dataset: str, knowledge_dir: Path = KNOWLEDGE_DIR) -> MarkerSet:
    path = knowledge_dir / f"markers_{dataset}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no marker file for dataset '{dataset}' at {path.name}")
    return MarkerSet.model_validate(yaml.safe_load(path.read_text()))
