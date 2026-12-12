"""Extra E5: sandbox boundary, static check, output check, and the code analyst node."""

from __future__ import annotations

from pathlib import Path

import pytest

from grn_agent import sandbox
from grn_agent.agents.code_analyst import (
    check_task,
    code_analyst_node,
    load_tasks,
    terminal_fate,
)
from grn_agent.agents.common import AgentDeps
from grn_agent.config import PROJECT_ROOT
from grn_agent.graph import export_mermaid
from grn_agent.knowledge import load_markers
from grn_agent.llm import FakeLLM

needs_bwrap = pytest.mark.skipif(not sandbox.available(), reason="bwrap not installed")

GOOD = {
    "driver_dynamics": """
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
cells = pd.read_csv("input/cells.csv", index_col=0)
act = pd.read_csv("input/tf_activity.csv.gz", index_col=0)
drv = pd.read_csv("input/tf_drivers.csv")
fcols = [c for c in cells.columns if c.startswith("fate_")]
lineage = cells[fcols].idxmax(axis=1).str[5:]
rows = []
fates = list(dict.fromkeys(drv["fate"]))
fig, axes = plt.subplots(1, len(fates), figsize=(3 * len(fates), 3), squeeze=False)
for ax, fate in zip(axes[0], fates):
    top = drv[drv["fate"] == fate].sort_values("rho", ascending=False).head(5)["tf"]
    sel = lineage == fate
    pt = cells.loc[sel, "pseudotime"]
    for tf in top:
        r = spearmanr(act.loc[sel, tf], pt).statistic
        rows.append({"fate": fate, "tf": tf, "rho": None if np.isnan(r) else float(r), "n_cells": int(sel.sum())})
        b = pd.cut(pt, 10)
        ax.plot(act.loc[sel, tf].groupby(b, observed=False).mean().to_numpy(), label=tf)
    ax.set_title(fate)
fig.savefig("out/driver_dynamics.png")
json.dump({"driver_dynamics": rows}, open("out/result.json", "w"))
""",
    "driver_specificity": """
import json
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
cells = pd.read_csv("input/cells.csv", index_col=0)
act = pd.read_csv("input/tf_activity.csv.gz", index_col=0)
drv = pd.read_csv("input/tf_drivers.csv")
prog = cells["cell_role"] == "progenitor"
rows = []
for fate in dict.fromkeys(drv["fate"]):
    top = drv[drv["fate"] == fate].sort_values("rho", ascending=False).head(5)["tf"]
    end = cells["terminal_fate"] == fate
    for tf in top:
        a, b = act.loc[end, tf], act.loc[prog, tf]
        p = mannwhitneyu(a, b).pvalue if len(a) and len(b) else float("nan")
        rows.append({"fate": fate, "tf": tf, "diff": float(a.mean() - b.mean()),
                     "pval": None if np.isnan(p) else float(p)})
pd.DataFrame(rows).to_csv("out/driver_specificity.csv", index=False)
json.dump({"driver_specificity": rows}, open("out/result.json", "w"))
""",
    "open_question": """
import json
import pandas as pd
cells = pd.read_csv("input/cells.csv", index_col=0)
n = cells["terminal_fate"].value_counts()
n.to_csv("out/end_state_counts.csv")
json.dump({"question": "How many end-state cells does each fate have?",
           "answer": "Counts per fate: " + ", ".join(f"{k} {v}" for k, v in n.items()),
           "numbers": {str(k): {"value": int(v), "meaning": f"end-state cells of {k}"}
                       for k, v in n.items()}}, open("out/result.json", "w"))
""",
}


# ---- static check ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "import subprocess",
        "from socket import create_connection",
        "x = open('/etc/passwd').read()",
        "x = open('../eval/ground_truth_pancreas.yaml')",
        "eval('1+1')",
        "().__class__.__base__.__subclasses__()",
        "getattr(object, 'x')",
        "import importlib",
        "def f(:",
    ],
)
def test_static_check_rejects(code):
    assert sandbox.static_check(code)


def test_static_check_accepts_task_scripts():
    for code in GOOD.values():
        assert sandbox.static_check(code) == []
    # text in f-strings that starts with "/" is not a path (false positives seen in live runs)
    ok = 'n = 4\nx = f"{n}/6 top drivers are fate-specific"\ny = f"rho/pt={n}"\nz = "..."'
    assert sandbox.static_check(ok) == []
    assert sandbox.static_check('open("/home/user/.env")')
    assert sandbox.static_check('open("~/x")')
    assert sandbox.static_check('open("input/../../eval/x")')


# ---- sandbox boundary (static check bypassed on purpose) -------------------------------------
def _ws(tmp_path: Path) -> tuple[Path, Path]:
    inp = tmp_path / "input"
    inp.mkdir()
    (inp / "data.txt").write_text("hello")
    work = tmp_path / "w"
    work.mkdir()
    return work, inp


@needs_bwrap
def test_sandbox_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-should-not-leak")
    work, inp = _ws(tmp_path)
    code = f"""
import json, os, socket
out = {{"env": sorted(os.environ), "project": os.path.exists({str(PROJECT_ROOT)!r}),
        "eval": os.path.exists({str(PROJECT_ROOT / "eval")!r}), "input": open("input/data.txt").read()}}
try:
    socket.create_connection(("1.1.1.1", 80), timeout=2); out["net"] = "open"
except OSError:
    out["net"] = "blocked"
try:
    open("input/new.txt", "w").write("x"); out["input_writable"] = True
except OSError:
    out["input_writable"] = False
json.dump(out, open("out/result.json", "w"))
"""
    res = sandbox.run_code(code, work, inp)
    assert res.returncode == 0, res.stderr
    r = res.result
    assert r["net"] == "blocked"
    assert not r["project"] and not r["eval"]
    assert not any("KEY" in k or "DEEPSEEK" in k for k in r["env"])
    assert r["input"] == "hello" and not r["input_writable"]
    assert not (inp / "new.txt").exists()


@needs_bwrap
def test_sandbox_time_and_memory_limits(tmp_path):
    work, inp = _ws(tmp_path)
    res = sandbox.run_code("while True: pass", work, inp, sandbox.Limits(wall_seconds=3))
    assert res.timed_out
    res = sandbox.run_code(
        "x = bytearray(4 * 2**30)", work, inp, sandbox.Limits(memory_bytes=2**30)
    )
    assert res.returncode != 0 and "MemoryError" in res.stderr


# ---- output check ---------------------------------------------------------------------------
def _res(result, files=("driver_specificity.csv", "result.json"), rc=0) -> sandbox.SandboxResult:
    return sandbox.SandboxResult(rc, 1.0, result=result, files=list(files))


def test_check_task_rows():
    task = next(t for t in load_tasks() if t["id"] == "driver_specificity")
    exp = {("Beta", "Pdx1"), ("Beta", "Nkx6-1")}
    ok = {"driver_specificity": [
        {"fate": "Beta", "tf": "Pdx1", "diff": 1.2, "pval": 0.001},
        {"fate": "Beta", "tf": "Nkx6-1", "diff": -0.3, "pval": None},
    ]}  # fmt: skip
    assert check_task(task, _res(ok), exp) == []
    missing = {"driver_specificity": ok["driver_specificity"][:1]}
    assert any("missing" in f for f in check_task(task, _res(missing), exp))
    bad = {
        "driver_specificity": [
            {**ok["driver_specificity"][0], "pval": 3.0},
            ok["driver_specificity"][1],
        ]
    }
    assert any("pval" in f for f in check_task(task, _res(bad), exp))
    assert any("not written" in f for f in check_task(task, _res(ok, files=["result.json"]), exp))
    crashed = sandbox.SandboxResult(1, 1.0, stderr="KeyError: 'x'")
    assert "KeyError" in check_task(task, crashed, exp)[0]


def test_check_task_open_question():
    task = next(t for t in load_tasks() if t["id"] == "open_question")
    ok = {"question": "Q?", "answer": "A.", "numbers": {"n": {"value": 3, "meaning": "cells"}}}
    assert check_task(task, _res(ok, files=["x.png", "result.json"]), set()) == []
    assert check_task(task, _res({**ok, "numbers": {}}, files=["x.png"]), set())
    assert check_task(task, _res(ok, files=["result.json"]), set())
    bare = {**ok, "numbers": {"n": 3}}  # a number without its meaning is rejected
    assert check_task(task, _res(bare, files=["x.png"]), set())


def test_terminal_fate_mapping():
    fates = ["Erythroid", "Monocyte", "Dendritic cell"]
    assert terminal_fate("Erythroid_1, Erythroid_2", fates) == "Erythroid"
    assert terminal_fate("Monocyte_1", fates) == "Monocyte"
    assert terminal_fate("Dendritic cell", fates) == "Dendritic cell"
    assert terminal_fate(float("nan"), fates) is None
    assert terminal_fate("Progenitor_1", fates) is None


def test_mermaid_shows_code_node(tmp_path):
    text = export_mermaid(tmp_path / "g.mmd", code=True)
    assert "code_analyst" in text


# ---- node, end to end on a real 500-cell run -------------------------------------------------
@needs_bwrap
def test_code_analyst_node_retries_and_registers(pancreas_run):
    ctx, results = pancreas_run
    calls: list[str] = []

    def policy(mode, messages, context):
        task = context["task"]
        calls.append(task)
        n = calls.count(task)
        if task == "driver_dynamics" and n == 1:
            return "run_python", {"code": "import os", "purpose": "rejected statically"}
        if task == "driver_dynamics" and n == 2:  # runs but crashes -> sandbox failure
            return "run_python", {
                "code": "import pandas as pd\npd.read_csv('input/nope.csv')",
                "purpose": "bug",
            }
        return "run_python", {"code": GOOD[task], "purpose": f"answer {task}"}

    deps = AgentDeps(ctx=ctx, llm=FakeLLM({"code_analyst": policy}, log=ctx.log), runner=None,
                     markers=load_markers("pancreas"), code=True)  # fmt: skip
    state = {
        "goal": "test",
        "dataset": "pancreas",
        "artifacts": {"tf_drivers": results["tf_drivers"].artifact_ids()},
    }
    up = code_analyst_node(state, deps)
    ca = up["code_analyses"]
    assert ca["status"] == "done"
    by = {t["task"]: t for t in ca["tasks"]}
    assert all(t["status"] == "passed" for t in ca["tasks"]), ca
    assert by["driver_dynamics"]["attempts"] == 2  # static rejection is re-asked, crash retried
    assert by["driver_specificity"]["attempts"] == 1
    ids = up["artifacts"]["code_analyses"]
    assert "met:code_driver_dynamics" in ids and "fig:code_driver_dynamics_driver_dynamics" in ids
    for a in ids:
        assert (ctx.run_dir / ctx.artifacts[a].path).exists()
    rows = ctx.metrics["met:code_driver_specificity"]["driver_specificity"]
    assert len(rows) == 5 * len(ctx.adata.uns["fate_names"])
