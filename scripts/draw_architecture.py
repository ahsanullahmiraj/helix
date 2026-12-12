"""Draw the agent architecture for slides and the report.

Writes docs/architecture.png and docs/architecture.svg. The graph structure itself is
exported automatically as Mermaid to docs/architecture.mmd by scripts/03_run_agent.py.

Usage:
    python scripts/draw_architecture.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from grn_agent.config import PROJECT_ROOT

Y = 3.2  # centre line of the boxes
H = 1.3  # box height
# key: (centre x, width, title, fill colour, subtitle)
NODES = {
    "START": (0.75, 1.3, "START", "#e5e7eb", ""),
    "planner": (3.0, 2.3, "Planner", "#dbeafe", "LLM: plan + initial\nparameters (JSON)"),
    "executor": (6.4, 2.3, "Executor", "#dcfce7", "LLM function call\n-> tested tool"),
    "evaluator": (
        10.9,
        2.75,
        "Evaluator",
        "#fef3c7",
        "code checks first,\nLLM diagnosis on failure",
    ),
    "reporter": (14.5, 2.4, "Reporter", "#ede9fe", "LLM report; every\nclaim cites an artifact"),
    "END": (16.8, 1.2, "END", "#e5e7eb", ""),
}
INK = "#374151"
# optional literature node (extra E2), drawn dashed above the evaluator -> reporter edge
LIT = (
    15.2,
    3.2,
    "Literature",
    "#e0f2fe",
    "optional: PubMed evidence per\ndriver TF, quotes verified",
)
LIT_Y = Y + 2.15
# optional code analyst node (extra E5), dashed, left of the literature node
CODE = (
    11.6,
    3.2,
    "Code analyst",
    "#fce7f3",
    "optional: LLM-written code in\na sandbox, output checked",
)


def left(k: str) -> float:
    return NODES[k][0] - NODES[k][1] / 2


def right(k: str) -> float:
    return NODES[k][0] + NODES[k][1] / 2


def box(ax, key: str) -> None:
    x, w, title, color, sub = NODES[key]
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, Y - H / 2), w, H, boxstyle="round,pad=0.04,rounding_size=0.15",
            fc=color, ec=INK, lw=1.3,
        )
    )  # fmt: skip
    ax.text(
        x, Y + (0.25 if sub else 0), title, ha="center", va="center", fontsize=13, weight="bold"
    )
    if sub:
        ax.text(x, Y - 0.25, sub, ha="center", va="center", fontsize=8.5, color=INK)


def arrow(ax, start, end, rad=0.0, color=INK, label="", at=None, ls="-") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start, end, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
            mutation_scale=16, color=color, lw=1.6, linestyle=ls,
        )
    )  # fmt: skip
    if label:
        x, y = at or ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(x, y, label, ha="center", va="center", fontsize=9.5, color=color,
                bbox={"fc": "white", "ec": "none", "pad": 1.5})  # fmt: skip


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 17.7)
    ax.set_ylim(-0.4, 6.4)
    ax.axis("off")
    for k in NODES:
        box(ax, k)

    green, red, amber = "#15803d", "#b91c1c", "#b45309"
    mid = (right("executor") + left("evaluator")) / 2
    arrow(ax, (right("START"), Y), (left("planner"), Y))
    arrow(ax, (right("planner"), Y), (left("executor"), Y))
    # executor -> evaluator (upper lane) and evaluator -> executor "pass" (lower lane)
    arrow(ax, (right("executor"), Y + 0.3), (left("evaluator"), Y + 0.3), label="tool summary",
          at=(mid, Y + 0.55))  # fmt: skip
    arrow(ax, (left("evaluator"), Y - 0.3), (right("executor"), Y - 0.3), color=green,
          label="pass: next step", at=(mid, Y - 0.55))  # fmt: skip
    # retry over the top, revisit under the bottom
    top, bottom = Y + H / 2, Y - H / 2
    arrow(ax, (NODES["evaluator"][0], top), (NODES["executor"][0], top), rad=0.45, color=red,
          label="fail: retry the step with new parameters", at=(mid - 0.9, top + 1.25))  # fmt: skip
    arrow(ax, (NODES["evaluator"][0], bottom), (NODES["executor"][0], bottom), rad=-0.45,
          color=amber, label="fail, cause upstream: revisit an earlier step",
          at=(mid, bottom - 1.25))  # fmt: skip
    arrow(ax, (right("evaluator"), Y), (left("reporter"), Y), label="done /\nlimits reached",
          at=((right("evaluator") + left("reporter")) / 2, Y + 1.0))  # fmt: skip
    arrow(ax, (right("reporter"), Y), (left("END"), Y))

    # optional literature node (--literature): evaluator -> literature -> reporter
    lx, lw, ltitle, lcolor, lsub = LIT
    ax.add_patch(
        FancyBboxPatch(
            (lx - lw / 2, LIT_Y - H / 2), lw, H, boxstyle="round,pad=0.04,rounding_size=0.15",
            fc=lcolor, ec=INK, lw=1.3, linestyle="--",
        )
    )  # fmt: skip
    ax.text(lx, LIT_Y + 0.27, ltitle, ha="center", va="center", fontsize=11.5, weight="bold")
    ax.text(lx, LIT_Y - 0.22, lsub, ha="center", va="center", fontsize=8.5, color=INK)
    cx, cw, ctitle, ccolor, csub = CODE
    ax.add_patch(
        FancyBboxPatch(
            (cx - cw / 2, LIT_Y - H / 2), cw, H, boxstyle="round,pad=0.04,rounding_size=0.15",
            fc=ccolor, ec=INK, lw=1.3, linestyle="--",
        )
    )  # fmt: skip
    ax.text(cx, LIT_Y + 0.27, ctitle, ha="center", va="center", fontsize=11.5, weight="bold")
    ax.text(cx, LIT_Y - 0.22, csub, ha="center", va="center", fontsize=8.5, color=INK)
    # evaluator -> code -> literature -> reporter; each optional node can be left out
    arrow(ax, (NODES["evaluator"][0] + 0.3, top), (cx + 0.3, LIT_Y - H / 2), ls="--")
    arrow(ax, (cx + cw / 2, LIT_Y), (lx - lw / 2, LIT_Y), ls="--")
    arrow(ax, (lx, LIT_Y - H / 2), (NODES["reporter"][0] + 0.4, top), ls="--")

    ax.text(0.1, 6.1, "GRN-Trajectory Agent: LangGraph StateGraph", fontsize=15, weight="bold")
    notes = [
        (
            "Tools: 12 deterministic, seeded, unit-tested functions (scanpy, scVelo, CellRank 2, "
            "decoupler + CollecTRI, networkx). The LLM sees JSON summaries only."
        ),
        (
            "Evaluator decisions are validated (target step, parameter names and bounds, no repeated "
            "configuration). Limits: 3 retries per step, 8 per run."
        ),
        (
            "Ground truth (eval/) is never read by the agent. State is checkpointed to SQLite after "
            "every node; trace.jsonl logs every node, tool call, check and verdict."
        ),
    ]
    for i, n in enumerate(notes):
        ax.text(0.1, 0.35 - i * 0.33, "- " + n, fontsize=9, color=INK, va="center")

    out = PROJECT_ROOT / "docs"
    fig.savefig(out / "architecture.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "architecture.svg", bbox_inches="tight")
    print("written docs/architecture.png and docs/architecture.svg")


if __name__ == "__main__":
    main()
