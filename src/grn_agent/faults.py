"""Fault injection for experiments and the demo.

A fault forces parameters of one step on its first execution only. The LLM roles are
never told about the fault; they must detect it from the evaluator checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Fault:
    name: str
    step: str
    params: dict[str, dict[str, Any]]  # dataset -> forced parameters
    description: str

    def forced_params(self, dataset: str) -> dict[str, Any]:
        if dataset not in self.params:
            raise ValueError(f"fault '{self.name}' has no setting for dataset '{dataset}'")
        return self.params[dataset]


FAULTS: dict[str, Fault] = {
    "wrong_root": Fault(
        name="wrong_root",
        step="compute_pseudotime",
        # A terminal population as root reverses the trajectory (verified for both).
        params={"pancreas": {"root": "Beta"}, "paul15": {"root": "Erythroid"}},
        description="pseudotime root forced to a terminal cell type",
    ),
    "bad_resolution": Fault(
        name="bad_resolution",
        step="cluster_leiden",
        # 0.1 gives 3 clusters on both datasets; terminal types then get no cluster (probed).
        params={"pancreas": {"resolution": 0.1}, "paul15": {"resolution": 0.1}},
        description="Leiden resolution forced far too low",
    ),
    "harsh_qc": Fault(
        name="harsh_qc",
        step="qc_filter",
        # min_genes near the median: keeps ~45% of cells and depletes rare or
        # intermediate populations to 12-23% (probed with marker-defined populations).
        params={"pancreas": {"min_genes": 2500}, "paul15": {"min_genes": 900}},
        description="QC minimum genes per cell forced far too high",
    ),
}
