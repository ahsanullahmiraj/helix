"""Scoring functions in eval/metrics.py (synthetic data, no runs needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import driver_fate, driver_recall, terminal_identity

GT = {
    "drivers": {
        "common": [{"tf": "Neurog3"}],
        "Beta": [{"tf": "Pdx1"}, {"tf": "Pax4"}],
        "Alpha": [{"tf": "Arx"}],
        "Epsilon": [],
    }
}


def test_terminal_identity_uses_true_majority():
    cells = pd.DataFrame(
        {"terminal_state": ["Beta", "Beta", "Beta", "GMP", "GMP", None]},
        index=["a", "b", "c", "d", "e", "f"],
    )
    truth = pd.Series(["Beta", "Beta", "Alpha", "16Neu", "16Neu", "Ductal"], index=cells.index)
    inv = {"Beta": "Beta", "Alpha": "Alpha", "16Neu": "Neutrophil", "Ductal": "Ductal"}
    # the state named after an intermediate type is really the neutrophil end
    assert terminal_identity(cells, truth, inv) == {"Beta": "Beta", "GMP": "Neutrophil"}


def test_driver_recall():
    drivers = pd.DataFrame(
        {
            "fate": ["Beta"] * 4 + ["Alpha"] * 2,
            "tf": ["Pdx1", "X", "Neurog3", "Pax4", "Y", "Arx"],
            "rho": [0.9, 0.8, 0.7, 0.1, 0.9, 0.5],
        }
    )
    rec = driver_recall(drivers, {"Beta": "Beta", "Alpha": "Alpha"}, GT, k=3)
    assert rec["Beta"] == pytest.approx(2 / 3)  # Pdx1, Neurog3 of {Pdx1, Pax4, Neurog3}
    assert rec["Alpha"] == pytest.approx(1 / 2)  # Arx of {Arx, Neurog3}
    assert "Epsilon" not in rec  # no literature drivers: not scored
    # a branch without a matching fate scores 0
    assert driver_recall(drivers, {"Beta": "Beta"}, GT, k=3)["Alpha"] == 0


def test_driver_recall_matches_merged_terminal_state_names():
    """Terminal states set by cell type are labelled 'Beta_1, Beta_2' or 'Alpha_3' on the
    cells, while the driver table names the fate 'Beta' / 'Alpha' (regression test)."""
    drivers = pd.DataFrame(
        {"fate": ["Beta"] * 3 + ["Alpha"] * 2, "tf": ["Pdx1", "X", "Neurog3", "Y", "Arx"],
         "rho": [0.9, 0.8, 0.7, 0.9, 0.5]}
    )  # fmt: skip
    rec = driver_recall(drivers, {"Beta_1, Beta_2": "Beta", "Alpha_3": "Alpha"}, GT, k=3)
    assert rec["Beta"] == pytest.approx(2 / 3) and rec["Alpha"] == pytest.approx(1 / 2)
    assert driver_fate("Ductal_3", {"Ductal_3", "Beta"}) == "Ductal_3"  # exact name first
    assert driver_fate("Beta_1, Alpha_2", {"Beta", "Alpha"}) is None  # ambiguous: no match
