"""Paths, seeds, LLM settings, retry limits and check thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = two levels above src/grn_agent/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PRIORS_DIR = DATA_DIR / "priors"
# GRN_RUNS_DIR redirects run folders (used for the clean reproducibility re-run).
RUNS_DIR = Path(os.getenv("GRN_RUNS_DIR", str(PROJECT_ROOT / "runs"))).resolve()
RESULTS_DIR = PROJECT_ROOT / "results"
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

SEED = 0

# Raw dataset files, one per dataset id.
DATASET_FILES: dict[str, Path] = {
    "pancreas": RAW_DIR / "pancreas.h5ad",
    "paul15": RAW_DIR / "paul15.h5ad",
}

# CollecTRI TF-target network for mouse, cached by scripts/00_check_env.py.
COLLECTRI_MOUSE = PRIORS_DIR / "collectri_mouse.csv"

# Retry limits for the evaluator loop.
MAX_RETRIES_PER_STEP = 3
MAX_RETRIES_PER_RUN = 8

# Evaluator check thresholds (no ground truth involved).
THRESHOLDS_FILE = Path(__file__).resolve().parent / "checks" / "thresholds.yaml"

# DeepSeek prices in USD per 1M tokens for deepseek-flash, peak rates (off-peak is half).
# Source: api-docs.deepseek.com/quick_start/pricing, read 2026-11-12. Logged cost is
# therefore an upper bound.
PRICE_PER_M = {"input_cache_hit": 0.006, "input_cache_miss": 0.30, "output": 1.20}

DEFAULT_GOAL = (
    "Find where cell lineages branch in this differentiation dataset, which "
    "transcription factors drive each branch, and the evidence behind each claim."
)


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.0
    # DeepSeek enables thinking mode by default; thinking mode ignores temperature.
    extra_body: dict | None = None
    provider: str = "deepseek"  # "deepseek" (priced API) or "ollama" (local, cost 0)
    timeout: float = 120.0


# Local models served by Ollama (extra E1). The grn-* names are Modelfile variants in
# ollama/ with a 20k-token context; Ollama's default context would truncate prompts.
OLLAMA_MODELS = {"7b": "grn-qwen2.5-7b", "3b": "grn-qwen2.5-3b"}


def load_llm_settings(provider: str | None = None, model: str | None = None) -> LLMSettings:
    """LLM settings from the environment (and .env in the project root).

    provider: "deepseek" (default) or "ollama"; can also be set with LLM_PROVIDER.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    provider = provider or os.getenv("LLM_PROVIDER", "deepseek")
    if provider == "ollama":
        return LLMSettings(
            api_key="ollama",  # required by the client, ignored by Ollama
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            model=model or os.getenv("OLLAMA_MODEL", OLLAMA_MODELS["7b"]),
            provider="ollama",
            timeout=900.0,  # local generation on a laptop GPU can be slow
        )
    if provider != "deepseek":
        raise ValueError(f"unknown LLM provider '{provider}'")
    key = os.getenv("DEEPSEEK_API_KEY", "")
    if not key or key.startswith("sk-your-key"):
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and add the key."
        )
    return LLMSettings(
        api_key=key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=model or os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        extra_body={"thinking": {"type": "disabled"}},
    )
