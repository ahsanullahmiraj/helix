"""Shared fixtures: 500-cell runs of the fixed pipeline on both datasets."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

from grn_agent.config import DATASET_FILES, PROJECT_ROOT

EVAL_DIR = (PROJECT_ROOT / "eval").resolve()
N_CELLS = 500

# ---- guard: record every file opened under eval/ while the guard is active ---------
_eval_opens: list[str] = []
_guard_active = False


def _audit(event: str, args: tuple) -> None:
    if not _guard_active or event != "open" or not args:
        return
    target = args[0]
    if isinstance(target, int):
        return
    try:
        path = Path(target.decode() if isinstance(target, bytes) else target).resolve()
    except (TypeError, ValueError, OSError):
        return
    if path == EVAL_DIR or EVAL_DIR in path.parents:
        _eval_opens.append(str(path))


sys.addaudithook(_audit)


def _need(dataset: str) -> None:
    if not DATASET_FILES[dataset].exists():
        pytest.skip(f"{dataset} not downloaded; run scripts/01_download_data.py")


def _run(dataset: str, runs_dir: Path):
    global _guard_active
    from grn_agent.pipeline import run_fixed_pipeline

    warnings.filterwarnings("ignore")
    _guard_active = True
    try:
        return run_fixed_pipeline(
            dataset, label="test", runs_dir=runs_dir, max_cells=N_CELLS, verbose=False
        )
    finally:
        _guard_active = False


@pytest.fixture(scope="session")
def eval_opens() -> list[str]:
    return _eval_opens


@pytest.fixture(scope="session")
def pancreas_run(tmp_path_factory):
    _need("pancreas")
    return _run("pancreas", tmp_path_factory.mktemp("runs"))


@pytest.fixture(scope="session")
def pancreas_run_repeat(tmp_path_factory):
    _need("pancreas")
    return _run("pancreas", tmp_path_factory.mktemp("runs_repeat"))


@pytest.fixture(scope="session")
def paul15_run(tmp_path_factory):
    _need("paul15")
    return _run("paul15", tmp_path_factory.mktemp("runs"))
