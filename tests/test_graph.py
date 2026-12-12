"""Graph logic with a fake LLM and a fake tool runner: routing, retries, revisits, limits."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from typing import Any

import pytest

from grn_agent.agents.planner import PLAN_STEPS
from grn_agent.graph import export_mermaid, run_agent
from grn_agent.llm import FakeLLM, ReplayLLM
from grn_agent.tools.base import ToolError, ToolResult

PROGENITOR = "Ductal"


# ---- fakes ------------------------------------------------------------------------------
class FakeRunner:
    """Pseudotime direction depends on the root (and optionally on Leiden resolution)."""

    def __init__(self, needs_resolution: float | None = None, velocity_layers: bool = False):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.needs_resolution = needs_resolution
        self.velocity_layers = velocity_layers
        self.resolution = 1.0
        self.fates = ["Beta", "Alpha"]
        self.n_drivers = 10

    def __call__(self, ctx, name, params, **meta):
        self.calls.append((name, dict(params)))
        s: dict[str, Any] = {"ok": True}
        if name == "load_dataset":
            s = {"n_cells": 100, "has_velocity_layers": self.velocity_layers, "layers": []}
        elif name == "cluster_leiden":
            self.resolution = params["resolution"]
            s = {"n_clusters": 5}
        elif name == "compute_pseudotime":
            if params["method"] == "velocity" and not self.velocity_layers:
                raise ToolError("method 'velocity' needs spliced and unspliced layers; use 'dpt'")
            good = params["root"] == PROGENITOR
            if self.needs_resolution is not None:
                good = good and self.resolution == self.needs_resolution
            s = {
                "root": params["root"],
                "spearman_pseudotime_vs_progenitor_score": -0.8 if good else 0.8,
                "spearman_pseudotime_vs_terminal_score": 0.6 if good else -0.5,
            }
        elif name == "compute_fates":
            s = {"terminal_states": self.fates, "fate_entropy_mean_nonterminal": 0.3}
        elif name == "tf_activity":
            s = {"n_tfs_scored": 300}
        elif name == "tf_drivers":
            s = {
                "n_significant_by_fate": {f: self.n_drivers for f in self.fates},
                "top_drivers_by_fate": {
                    f: [{"tf": "Tf1", "rho": 0.5, "fdr": 1e-5}] for f in self.fates
                },
                "fdr": 0.05,
                "min_corr": 0.1,
            }
        art, _ = ctx.new_artifact("metric", name, "json", f"{name} metrics")
        return ToolResult(tool=name, summary=s, artifacts=[art])

    def executed(self) -> list[str]:
        return [n for n, _ in self.calls if n != "load_dataset"]

    def params_of(self, step: str) -> list[dict[str, Any]]:
        return [p for n, p in self.calls if n == step]


def plan_policy(pseudotime_params: dict[str, Any] | None = None):
    pp = pseudotime_params or {"method": "dpt", "root": PROGENITOR}

    def policy(mode, messages, context):
        steps = [
            {"tool": t, "params": pp if t == "compute_pseudotime" else {}, "rationale": "r"}
            for t in PLAN_STEPS
        ]
        return {"steps": steps, "root_cell_type": PROGENITOR, "expected_terminal_states": ["Beta"]}

    return policy


def echo_executor(mode, messages, context):
    return context["step"], context["suggested_params"]


def reporter_policy(mode, messages, context):
    return "## Dataset\n100 cells [met:load_dataset]. Unknown [fig:does_not_exist]."


def verdict(new_params, action="retry", target="compute_pseudotime") -> dict[str, Any]:
    return {"diagnosis": "d", "action": action, "target_step": target, "new_params": new_params}


def constant(answer):
    return lambda mode, messages, context: answer


def sequence(answers):
    it = iter(answers)
    return lambda mode, messages, context: next(it)


def run(
    tmp_path,
    evaluator=None,
    fault=None,
    runner=None,
    planner=None,
    executor=None,
    record=False,
) -> SimpleNamespace:
    runner = runner or FakeRunner()
    holder: dict[str, Any] = {}

    def factory(ctx):
        holder["llm"] = FakeLLM(
            {
                "planner": planner or plan_policy(),
                "executor": executor or echo_executor,
                "evaluator": evaluator or constant(verdict({"root": PROGENITOR})),
                "reporter": reporter_policy,
            },
            log=ctx.log,
            record_path=ctx.run_dir / "llm_calls.jsonl" if record else None,
        )
        return holder["llm"]

    updates, ctx = [], None
    for node, update, ctx in run_agent(
        "pancreas", factory, fault=fault, runs_dir=tmp_path, runner=runner
    ):
        updates.append((node, update))
    meta = json.loads((ctx.run_dir / "run_meta.json").read_text())
    trace = [json.loads(x) for x in (ctx.run_dir / "trace.jsonl").read_text().splitlines()]
    return SimpleNamespace(
        ctx=ctx, runner=runner, llm=holder["llm"], updates=updates, meta=meta, trace=trace
    )


def events(r: SimpleNamespace, name: str) -> list[dict[str, Any]]:
    return [e for e in r.trace if e["event"] == name]


# ---- tests ------------------------------------------------------------------------------
def test_clean_run(tmp_path):
    r = run(tmp_path)
    assert r.meta["status"] == "completed" and r.meta["total_retries"] == 0
    assert r.runner.executed() == PLAN_STEPS
    nodes = [n for n, _ in r.updates]
    assert nodes[0] == "planner" and nodes[-1] == "reporter"
    assert nodes.count("executor") == len(PLAN_STEPS) == nodes.count("evaluator")
    assert ("evaluator", "json") not in r.llm.calls  # no failed check, no diagnosis call
    assert (r.ctx.run_dir / "report.md").exists()
    assert events(r, "report")[0]["unknown_citations"] == ["fig:does_not_exist"]
    assert len(events(r, "llm_call")) == len(r.llm.calls) == r.meta["llm"]["calls"]
    with sqlite3.connect(r.ctx.run_dir / "checkpoints.sqlite") as con:
        assert con.execute("select count(*) from checkpoints").fetchone()[0] > len(PLAN_STEPS)


def test_wrong_root_detected_and_fixed(tmp_path):
    r = run(tmp_path, fault="wrong_root")
    assert [p["root"] for p in r.runner.params_of("compute_pseudotime")] == ["Beta", PROGENITOR]
    assert r.meta["status"] == "completed" and r.meta["total_retries"] == 1
    checks = [e["passed"] for e in events(r, "check") if e["step"] == "compute_pseudotime"]
    assert checks == [False, True]
    assert len(events(r, "fault_injected")) == 1
    v = events(r, "verdict")[0]
    assert v["action"] == "retry" and v["new_params"] == {"root": PROGENITOR}
    # Each attempt has its own artifact id; the failed attempt's evidence is kept.
    arts = [e["artifacts"] for e in events(r, "check") if e["step"] == "compute_pseudotime"]
    assert arts == [["met:compute_pseudotime"], ["met:compute_pseudotime-2"]]
    assert r.runner.executed().count("compute_fates") == 1  # downstream ran once, after the fix


def test_step_retry_limit_accepts_weak(tmp_path):
    roots = ["Alpha", "Delta", "Epsilon", "Pre-endocrine"]
    r = run(tmp_path, evaluator=sequence(verdict({"root": x}) for x in roots), fault="wrong_root")
    assert r.runner.executed().count("compute_pseudotime") == 4  # 1 + 3 retries
    assert r.meta["total_retries"] == 3
    assert r.meta["weak_steps"] == ["compute_pseudotime"]
    assert r.meta["status"] == "completed"  # continues with a weak flag
    assert events(r, "limit")[0]["reason"] == "step retry limit reached"


def test_run_retry_limit_goes_to_reporter(tmp_path, monkeypatch):
    import grn_agent.agents.evaluator as ev

    monkeypatch.setattr(ev, "MAX_RETRIES_PER_RUN", 2)
    roots = ["Alpha", "Delta", "Epsilon"]
    r = run(tmp_path, evaluator=sequence(verdict({"root": x}) for x in roots), fault="wrong_root")
    assert r.meta["status"] == "retries_exhausted"
    assert r.updates[-1][0] == "reporter"
    assert "compute_fates" not in r.runner.executed()


def test_revisit_earlier_step(tmp_path):
    r = run(
        tmp_path,
        runner=FakeRunner(needs_resolution=0.5),
        evaluator=constant(verdict({"resolution": 0.5}, "revisit", "cluster_leiden")),
    )
    ex = r.runner.executed()
    i = ex.index("compute_pseudotime")
    assert ex[i + 1 : i + 4] == ["cluster_leiden", "annotate_markers", "compute_pseudotime"]
    assert r.meta["status"] == "completed" and r.meta["total_retries"] == 1
    assert [p["resolution"] for p in r.runner.params_of("cluster_leiden")] == [1.0, 0.5]


def test_invalid_verdict_is_retried(tmp_path):
    answers = [
        verdict({"root_cluster": PROGENITOR}),  # unknown parameter name
        verdict({"root": "Beta"}),  # no change versus the failed attempt
        verdict({"root": PROGENITOR}),
    ]
    r = run(tmp_path, evaluator=sequence(answers), fault="wrong_root")
    errs = [e["error"] for e in events(r, "llm_invalid_output")]
    assert len(errs) == 2 and "unknown parameter" in errs[0] and "do not change" in errs[1]
    assert r.meta["status"] == "completed"


def test_no_velocity_layers_tool_error_recovered(tmp_path):
    """Planner asks for velocity on a dataset without layers; the evaluator switches to DPT."""
    r = run(
        tmp_path,
        planner=plan_policy({"method": "velocity", "root": PROGENITOR}),
        evaluator=constant(verdict({"method": "dpt"})),
    )
    checks = [e for e in events(r, "check") if e["step"] == "compute_pseudotime"]
    assert "tool error" in checks[0]["failures"][0] and checks[1]["passed"]
    assert r.meta["status"] == "completed"


def test_executor_cannot_call_other_tools(tmp_path):
    r = run(tmp_path, executor=constant(("grn_centrality", {})))
    assert r.runner.executed() == PLAN_STEPS  # the disallowed tool never runs out of turn
    fallbacks = [e["step"] for e in events(r, "executor_fallback")]
    assert fallbacks == PLAN_STEPS[:-1]  # grn_centrality is allowed on its own step


def test_replay_reproduces_run(tmp_path):
    r1 = run(tmp_path / "a", fault="wrong_root", record=True)
    out = list(
        run_agent(
            "pancreas",
            lambda ctx: ReplayLLM(r1.ctx.run_dir / "llm_calls.jsonl", log=ctx.log),
            fault="wrong_root",
            runs_dir=tmp_path / "b",
            runner=FakeRunner(),
        )
    )
    ctx2 = out[-1][2]
    meta2 = json.loads((ctx2.run_dir / "run_meta.json").read_text())
    assert meta2["status"] == r1.meta["status"] and meta2["total_retries"] == 1
    assert meta2["llm"]["calls"] == r1.meta["llm"]["calls"]


def test_mermaid_export(tmp_path):
    text = export_mermaid(tmp_path / "g.mmd")
    for node in ("planner", "executor", "evaluator", "reporter", "__start__", "__end__"):
        assert node in text


@pytest.mark.parametrize("bad", [{"steps": []}, {"not": "a plan"}])
def test_planner_rejects_bad_plans(tmp_path, bad):
    r = run(tmp_path, planner=sequence([bad, plan_policy()(None, None, None)]))
    assert len(events(r, "llm_invalid_output")) == 1 and r.meta["status"] == "completed"


def test_weak_drivers_flagged_without_llm(tmp_path):
    runner = FakeRunner()
    runner.n_drivers = 1
    r = run(tmp_path, runner=runner)
    assert r.meta["status"] == "completed" and r.meta["weak_steps"] == ["tf_drivers"]
    assert r.meta["total_retries"] == 0 and ("evaluator", "json") not in r.llm.calls
    assert len(events(r, "auto_weak")) == 1
    report = (r.ctx.run_dir / "report.md").read_text()
    assert "flagged weak" in report and "| Beta | 1 | Tf1 | 0.500 |" in report


def test_missing_terminal_state_triggers_fate_retry(tmp_path):
    runner = FakeRunner()
    runner.fates = ["Alpha", "Ductal"]  # expected Beta missing, progenitor called terminal
    r = run(
        tmp_path,
        runner=runner,
        evaluator=constant(verdict({"n_macrostates": 9}, target="compute_fates")),
    )
    check = next(e for e in events(r, "check") if e["step"] == "compute_fates")
    assert not check["passed"]
    assert check["metrics"]["missing"] == ["Beta"] and check["metrics"]["nonterminal_role"] == [
        "Ductal"
    ]
    assert [p["n_macrostates"] for p in runner.params_of("compute_fates")][1] == 9


def test_repeated_failed_params_rejected(tmp_path):
    """No oscillation: a parameter set that already failed cannot be proposed again."""
    runner = FakeRunner(needs_resolution=2.0)
    answers = [
        verdict({"resolution": 0.5}, "revisit", "cluster_leiden"),
        verdict({"resolution": 1.0}, "revisit", "cluster_leiden"),  # failed at attempt 1
        verdict({"resolution": 2.0}, "revisit", "cluster_leiden"),
    ]
    r = run(tmp_path, runner=runner, evaluator=sequence(answers))
    errs = [e["error"] for e in events(r, "llm_invalid_output")]
    assert len(errs) == 1 and "already ran with these parameters" in errs[0]
    assert [p["resolution"] for p in runner.params_of("cluster_leiden")] == [1.0, 0.5, 2.0]
    assert r.meta["status"] == "completed"


def test_revisit_target_budget_enforced(tmp_path):
    """A step revisited 3 times cannot be targeted again, even from a later step."""
    runner = FakeRunner(needs_resolution=9.9)  # never fixable
    proposals = (round(0.3 + 0.1 * i, 1) for i in range(100))

    def evaluator(mode, messages, context):
        return verdict({"resolution": next(proposals)}, "revisit", "cluster_leiden")

    r = run(tmp_path, runner=runner, evaluator=evaluator)
    assert len(runner.params_of("cluster_leiden")) == 4  # 1 + 3 revisits
    errs = [e["error"] for e in events(r, "llm_invalid_output")]
    assert any("used all 3 retries" in e for e in errs)
    assert r.meta["status"] == "completed" and "compute_pseudotime" in r.meta["weak_steps"]


def test_evaluator_params_binding_for_executor(tmp_path):
    def stubborn(mode, messages, context):
        args = dict(context["suggested_params"])
        if context["step"] == "compute_pseudotime":
            args["n_dcs"] = 30  # ignores the evaluator
        return context["step"], args

    r = run(
        tmp_path,
        fault="wrong_root",
        executor=stubborn,
        evaluator=constant(verdict({"root": PROGENITOR, "n_dcs": 15})),
    )
    pt = r.runner.params_of("compute_pseudotime")
    assert pt[1]["n_dcs"] == 15 and pt[1]["root"] == PROGENITOR
    assert any("set by the evaluator" in e["error"] for e in events(r, "llm_invalid_output"))


def test_replay_reports_zero_cost(tmp_path):
    r1 = run(tmp_path / "a", record=True)
    out = list(
        run_agent(
            "pancreas",
            lambda ctx: ReplayLLM(r1.ctx.run_dir / "llm_calls.jsonl", log=ctx.log),
            runs_dir=tmp_path / "b",
            runner=FakeRunner(),
        )
    )
    meta = json.loads((out[-1][2].run_dir / "run_meta.json").read_text())
    assert meta["llm"]["calls"] == r1.meta["llm"]["calls"] and meta["llm"]["cost_usd"] == 0


def test_c2_records_checks_but_never_acts(tmp_path):
    holder = {}

    def factory(ctx):
        holder["llm"] = FakeLLM(
            {
                "planner": plan_policy(),
                "executor": echo_executor,
                "evaluator": constant(verdict({"root": PROGENITOR})),
                "reporter": reporter_policy,
            },
            log=ctx.log,
        )
        return holder["llm"]

    runner = FakeRunner()
    out = list(
        run_agent(
            "pancreas",
            factory,
            fault="wrong_root",
            runs_dir=tmp_path,
            runner=runner,
            condition="C2",
        )
    )
    ctx = out[-1][2]
    meta = json.loads((ctx.run_dir / "run_meta.json").read_text())
    trace = [json.loads(x) for x in (ctx.run_dir / "trace.jsonl").read_text().splitlines()]
    assert meta["condition"] == "C2_oneshot" and meta["total_retries"] == 0
    assert [p["root"] for p in runner.params_of("compute_pseudotime")] == ["Beta"]  # never fixed
    assert any(e["event"] == "check" and not e["passed"] for e in trace)  # but recorded
    assert ("evaluator", "json") not in holder["llm"].calls
