"""StateGraph wiring and the run entry point.

START -> planner -> executor -> evaluator --(next step | retry | revisit)--> executor
                                          --(done | limits reached)-------> reporter -> END
Optional nodes between the evaluator's exit and the reporter, in this order:
code_analyst (extra E5, `code=True`) and literature (extra E2, a literature source).
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from grn_agent.agents.code_analyst import code_analyst_node
from grn_agent.agents.common import AgentDeps, Runner
from grn_agent.agents.evaluator import evaluator_node
from grn_agent.agents.executor import executor_node
from grn_agent.agents.literature import literature_node
from grn_agent.agents.planner import planner_node
from grn_agent.agents.reporter import reporter_node
from grn_agent.config import DEFAULT_GOAL, MAX_RETRIES_PER_RUN, MAX_RETRIES_PER_STEP, RUNS_DIR, SEED
from grn_agent.faults import FAULTS
from grn_agent.knowledge import load_markers
from grn_agent.llm import BaseLLM
from grn_agent.pipeline import write_cells_table, write_run_meta
from grn_agent.state import AgentState
from grn_agent.tools.base import RunContext
from grn_agent.tools.registry import run_tool

NODES = ("planner", "executor", "evaluator", "reporter")


def agent_version() -> str:
    """Hash of the code that decides LLM call order (agents, prompts, checks, faults).

    A recorded run can be replayed only by the same agent version, because ReplayLLM
    returns recorded responses in call order.
    """
    import hashlib

    root = Path(__file__).resolve().parent
    files = sorted(
        [*(root / "agents").glob("*.py"), *(root / "prompts").glob("*.md"),
         *(root / "checks").glob("*"), root / "faults.py", root / "graph.py", root / "state.py"]
    )  # fmt: skip
    h = hashlib.sha1()
    for f in files:
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:10]


def _traced(name: str, fn: Callable[..., dict[str, Any]], deps: AgentDeps):
    """Wrap a node so that entry, exit and duration go to trace.jsonl."""

    def node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        step = None
        if name in ("executor", "evaluator") and state.get("steps"):
            step = state["steps"][state["step_idx"]]
        update = fn(state, deps)
        deps.ctx.log(
            {
                "event": "node",
                "node": name,
                "step": step,
                "seconds": round(time.perf_counter() - t0, 2),
                "next": update.get("next_node"),
                "status": update.get("status", state.get("status")),
            }
        )
        return update

    return node


def route_after_evaluator(state: AgentState) -> str:
    return state["next_node"]


def build_graph(deps: AgentDeps, checkpointer: Any = None):
    g = StateGraph(AgentState)
    g.add_node("planner", _traced("planner", planner_node, deps))
    g.add_node("executor", _traced("executor", executor_node, deps))
    g.add_node("evaluator", _traced("evaluator", evaluator_node, deps))
    g.add_node("reporter", _traced("reporter", reporter_node, deps))
    g.add_edge(START, "planner")
    g.add_edge("planner", "executor")
    g.add_edge("executor", "evaluator")
    # optional nodes before the report, chained backwards from the reporter
    finish = "reporter"
    if deps.literature is not None:  # literature check (E2)
        g.add_node("literature", _traced("literature", literature_node, deps))
        g.add_edge("literature", finish)
        finish = "literature"
    if deps.code:  # code analyst (E5)
        g.add_node("code_analyst", _traced("code_analyst", code_analyst_node, deps))
        g.add_edge("code_analyst", finish)
        finish = "code_analyst"
    g.add_conditional_edges(
        "evaluator", route_after_evaluator, {"executor": "executor", "reporter": finish}
    )
    g.add_edge("reporter", END)
    return g.compile(checkpointer=checkpointer)


def export_mermaid(path: Path, literature: bool = False, code: bool = False) -> str:
    """Write the graph structure as Mermaid (no LLM or data needed)."""

    class _Null:
        pass

    deps = AgentDeps(ctx=_Null(), llm=_Null(), runner=lambda *a, **k: None, markers=_Null())  # type: ignore[arg-type]
    deps.literature = _Null() if literature else None
    deps.code = code
    text = build_graph(deps).get_graph().draw_mermaid()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def run_agent(
    dataset: str,
    llm_factory: Callable[[RunContext], BaseLLM],
    goal: str = DEFAULT_GOAL,
    fault: str | None = None,
    label: str = "agent",
    runs_dir: Path = RUNS_DIR,
    max_cells: int = 20000,
    seed: int = SEED,
    runner: Runner = run_tool,
    condition: str = "C3",
    literature: Any = None,
    code: bool = False,
) -> Iterator[tuple[str, dict[str, Any], RunContext]]:
    """Run the agent and yield (node, state update, ctx) after every node.

    `literature`: a LiteratureSource (grn_agent.literature.PubMed) adds the optional
    literature node before the reporter (extra E2); None (default) leaves it out.
    `code`: True adds the code analyst node (extra E5; needs bwrap).
    """
    ctx = RunContext.create(dataset, label=label, runs_dir=runs_dir, seed=seed)
    llm = llm_factory(ctx)
    deps = AgentDeps(
        ctx=ctx,
        llm=llm,
        runner=runner,
        markers=load_markers(dataset),
        fault=FAULTS[fault] if fault else None,
        max_cells=max_cells,
        act_on_checks=condition == "C3",
        literature=literature,
        code=code,
    )
    if condition not in ("C2", "C3"):
        raise ValueError(f"condition must be C2 or C3, got {condition}")
    conn = sqlite3.connect(ctx.run_dir / "checkpoints.sqlite", check_same_thread=False)
    graph = build_graph(deps, checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": ctx.run_id}, "recursion_limit": 200}
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    init: AgentState = {
        "run_id": ctx.run_id,
        "dataset": dataset,
        "goal": goal,
        "fault": fault,
        "history": [],
    }
    ctx.log(
        {
            "event": "run_start",
            "dataset": dataset,
            "goal": goal,
            "fault": fault,
            "condition": condition,
            "literature": literature is not None,
            "code": code,
        }
    )
    error = None
    try:
        for chunk in graph.stream(init, config, stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update or {}, ctx
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        ctx.log({"event": "run_error", "error": error})
        raise
    finally:
        final = graph.get_state(config).values
        write_cells_table(ctx)
        write_run_meta(
            ctx,
            {
                "condition": "C3_agent" if condition == "C3" else "C2_oneshot",
                "agent_version": agent_version(),
                "label": label,
                "goal": goal,
                "fault": fault,
                "model": llm.model_name,
                "temperature": 0.0,
                "limits": {"per_step": MAX_RETRIES_PER_STEP, "per_run": MAX_RETRIES_PER_RUN},
                "status": "error" if error else final.get("status"),
                "error": error,
                "total_retries": final.get("total_retries", 0),
                "weak_steps": final.get("weak_steps", []),
                "literature": literature is not None,
                "literature_counts": final.get("literature", {}).get("counts"),
                "pubmed_requests": dict(getattr(literature, "stats", {}) or {}),
                "code": code,
                "code_counts": final.get("code_analyses", {}).get("counts"),
                "code_status": final.get("code_analyses", {}).get("status"),
                "llm": {
                    k: round(v, 6) if isinstance(v, float) else v for k, v in llm.totals.items()
                },
                "started": started,
                "seconds_total": round(time.perf_counter() - t0, 1),
            },
        )
        ctx.log({"event": "run_end", "status": final.get("status"), "error": error})
        conn.close()
