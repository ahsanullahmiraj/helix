"""Unit tests for the pure helpers of scripts/12_counterfactual.py (extra E4)."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from grn_agent.checks import run_check
from grn_agent.config import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "scripts" / "12_counterfactual.py"


@pytest.fixture(scope="module")
def cf():
    spec = importlib.util.spec_from_file_location("counterfactual", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _obs(n: int = 50) -> pd.DataFrame:
    t = np.linspace(0, 1, n)
    return pd.DataFrame({"pseudotime": t, "progenitor_score": 1 - t, "terminal_score": t})


def test_reverse_flips_pseudotime_and_velocity(cf):
    obs = _obs()
    vel = np.arange(6, dtype=float).reshape(2, 3)
    vdata = SimpleNamespace(layers={"velocity": vel.copy()})
    cf.reverse_trajectory(obs, vdata)
    assert np.allclose(obs["pseudotime"], 1 - np.linspace(0, 1, 50))
    assert np.allclose(vdata.layers["velocity"], -vel)
    cf.reverse_trajectory(obs, None)  # DPT run: no velocity
    assert np.allclose(obs["pseudotime"], np.linspace(0, 1, 50))


def test_direction_check_fails_after_reversal(cf):
    obs = _obs()
    assert run_check("compute_pseudotime", cf.direction_summary(obs)).passed
    cf.reverse_trajectory(obs, None)
    d = cf.direction_summary(obs)
    assert d["spearman_pseudotime_vs_progenitor_score"] == pytest.approx(1.0)
    res = run_check("compute_pseudotime", d)
    assert not res.passed and "reversed" in res.failures[0]


def test_jaccard_and_top_tfs(cf):
    assert cf.jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert np.isnan(cf.jaccard([], []))
    drv = pd.DataFrame(
        {"fate": ["X"] * 3 + ["Y"] * 3, "tf": list("abcabc"), "rho": [0.1, 0.9, 0.5, 0.3, 0.2, 0.1]}
    )
    assert cf.top_tfs(drv, "X", 2) == ["b", "c"]
    rev = drv.assign(rho=-drv["rho"])
    assert cf.ranking_rho(drv, rev, "X") == pytest.approx(-1.0)


def test_last_params_takes_final_call(cf):
    ev = [
        {"event": "tool_call", "tool": "compute_fates", "params": {"n": 1}},
        {"event": "tool_error", "tool": "compute_fates", "params": {"n": 2}},
        {"event": "tool_call", "tool": "compute_fates", "params": {"n": 3}},
    ]
    assert cf.last_params(ev, "compute_fates") == {"n": 3}
    with pytest.raises(ValueError):
        cf.last_params(ev, "tf_drivers")


def test_replay_matches_tolerates_only_pseudotime_noise(cf):
    a = pd.DataFrame(
        {"fate": ["X", "X"], "tf": ["a", "b"], "rho": [0.5, 0.1], "rho_pseudotime": [0.2, -0.3]}
    )
    ok, d = cf.replay_matches(a, a.assign(rho_pseudotime=a["rho_pseudotime"] + 1e-5))
    assert ok and d == pytest.approx(1e-5)
    assert not cf.replay_matches(a, a.assign(rho_pseudotime=a["rho_pseudotime"] + 0.01))[0]
    assert not cf.replay_matches(a, a.assign(rho=[0.5, 0.2]))[0]
