"""Experiment conditions: how each one is launched.

C1  fixed pipeline   scripts/02_run_fixed_pipeline.py  (no LLM, no checks)
C2  one-shot LLM     scripts/03_run_agent.py --condition C2  (plan once, checks recorded only)
C3  full agent       scripts/03_run_agent.py --condition C3
C4  full agent, local qwen2.5:7b via Ollama   (extra E1)
C5  full agent, local qwen2.5:3b via Ollama   (extra E1)
"""

from __future__ import annotations

import sys

CONDITIONS = ("C1", "C2", "C3", "C4", "C5")
LOCAL = {"C4": "grn-qwen2.5-7b", "C5": "grn-qwen2.5-3b"}


def command(condition: str, dataset: str, scenario: str, label: str) -> list[str]:
    """Command line for one experiment run."""
    inject = [] if scenario == "clean" else ["--inject", scenario]
    if condition == "C1":
        script = ["scripts/02_run_fixed_pipeline.py"]
    elif condition in ("C2", "C3"):
        script = ["scripts/03_run_agent.py", "--condition", condition]
    elif condition in LOCAL:
        script = ["scripts/03_run_agent.py", "--condition", "C3", "--llm", "ollama",
                  "--model", LOCAL[condition]]  # fmt: skip
    else:
        raise ValueError(f"unknown condition {condition}")
    return [sys.executable, *script, "--dataset", dataset, "--label", label, *inject]
