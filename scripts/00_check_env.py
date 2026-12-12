"""Environment check: Python, packages, RAM, DeepSeek function calling, CollecTRI cache, data.

Usage:
    python scripts/00_check_env.py [--skip-llm] [--refresh-collectri]
    python scripts/00_check_env.py --llm ollama --model grn-qwen2.5-7b

Exit code 0 when every check passes.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from collections.abc import Callable

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"
results: list[tuple[str, bool]] = []


def check(name: str, fn: Callable[[], str]) -> None:
    try:
        detail = fn()
        ok = True
    except Exception as exc:  # noqa: BLE001 - every failure is reported, none is fatal
        detail = f"{type(exc).__name__}: {exc}"
        ok = False
    tag = f"{GREEN}[ OK ]{RESET}" if ok else f"{RED}[FAIL]{RESET}"
    print(f"{tag} {name}: {detail}")
    results.append((name, ok))


def check_python() -> str:
    v = sys.version_info
    if (v.major, v.minor) != (3, 11):
        raise RuntimeError(f"Python 3.11 required, found {v.major}.{v.minor}")
    return sys.version.split()[0]


PACKAGES = [
    "numpy", "pandas", "scipy", "sklearn", "numba", "umap", "scanpy", "anndata", "scvelo",
    "cellrank", "decoupler", "igraph", "leidenalg", "networkx", "langgraph",
    "langgraph.checkpoint.sqlite", "langchain_openai", "pydantic", "dotenv", "gradio",
    "matplotlib", "seaborn", "yaml", "psutil", "pytest", "grn_agent",
]  # fmt: skip


def check_imports() -> str:
    missing = []
    for name in PACKAGES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{name} ({type(exc).__name__})")
    if missing:
        raise ImportError(", ".join(missing))
    import numpy

    if int(numpy.__version__.split(".")[0]) >= 2:
        raise RuntimeError(f"numpy {numpy.__version__} found; scvelo needs numpy < 2")
    return f"{len(PACKAGES)} packages, numpy {numpy.__version__}"


def check_ram() -> str:
    import psutil

    vm = psutil.virtual_memory()
    total, avail = vm.total / 2**30, vm.available / 2**30
    if total < 7:
        raise RuntimeError(f"only {total:.1f} GB total RAM visible")
    return f"{total:.1f} GB total, {avail:.1f} GB available"


def check_llm(provider: str, model: str | None) -> str:
    """Function calling and JSON output through the project's own LLM wrapper."""
    from pydantic import BaseModel

    from grn_agent.config import load_llm_settings
    from grn_agent.llm import ChatLLM

    s = load_llm_settings(provider, model)
    if s.provider == "ollama":
        import json
        import urllib.request

        base = s.base_url.removesuffix("/v1")
        with urllib.request.urlopen(f"{base}/api/tags", timeout=10) as r:
            names = {m["name"].split(":")[0] for m in json.load(r)["models"]}
        if s.model not in names:
            raise RuntimeError(f"model {s.model} not in Ollama; see ollama/Modelfile.*")
    llm = ChatLLM(s)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "set_resolution",
                "description": "Set the Leiden clustering resolution.",
                "parameters": {
                    "type": "object",
                    "properties": {"resolution": {"type": "number"}},
                    "required": ["resolution"],
                },
            },
        }
    ]

    class Ok(BaseModel):
        ok: bool

    t0 = time.perf_counter()
    name, args = llm.choose_tool(
        "check",
        "You operate tools.",
        "Call the tool to set the clustering resolution to 0.8.",
        tools,
    )
    if name != "set_resolution" or abs(float(args["resolution"]) - 0.8) > 1e-9:
        raise RuntimeError(f"unexpected tool call {name}({args})")
    obj = llm.structured(
        "check", "Answer with JSON only.", 'Return the JSON object {"ok": true}.', Ok
    )
    if not obj.ok:
        raise RuntimeError("JSON output check failed")
    dt = time.perf_counter() - t0
    tok = llm.totals["prompt_tokens"] + llm.totals["completion_tokens"]
    return f"{s.provider} {s.model}: tool call {name}({args}) and JSON ok, {tok} tokens, {dt:.1f} s"


def check_collectri(refresh: bool) -> str:
    import pandas as pd

    from grn_agent.config import COLLECTRI_MOUSE

    if refresh or not COLLECTRI_MOUSE.exists():
        import decoupler as dc

        COLLECTRI_MOUSE.parent.mkdir(parents=True, exist_ok=True)
        net = dc.op.collectri(organism="mouse")
        net.to_csv(COLLECTRI_MOUSE, index=False)
        how = "downloaded"
    else:
        how = "cached"
    net = pd.read_csv(COLLECTRI_MOUSE)
    need = {"source", "target", "weight"}
    if not need.issubset(net.columns):
        raise RuntimeError(f"missing columns {need - set(net.columns)}")
    tfs = set(net["source"])
    for tf in ("Neurog3", "Gata1", "Spi1"):
        if tf not in tfs:
            raise RuntimeError(f"expected mouse TF {tf} not in network")
    return f"{how}, {len(net)} edges, {len(tfs)} TFs -> data/priors/{COLLECTRI_MOUSE.name}"


def check_datasets() -> str:
    import anndata as ad

    from grn_agent.config import DATASET_FILES

    parts = []
    for name, path in DATASET_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"{name} missing; run scripts/01_download_data.py")
        a = ad.read_h5ad(path, backed="r")
        parts.append(f"{name} {a.n_obs}x{a.n_vars} layers={list(a.layers.keys())}")
        a.file.close()
    return "; ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-llm", action="store_true", help="skip the LLM call")
    parser.add_argument("--llm", choices=["deepseek", "ollama"], default="deepseek")
    parser.add_argument("--model", default=None, help="model name (default from config)")
    parser.add_argument("--refresh-collectri", action="store_true", help="re-download CollecTRI")
    args = parser.parse_args()

    check("Python", check_python)
    check("Imports", check_imports)
    check("RAM", check_ram)
    if args.skip_llm:
        print(f"{YELLOW}[SKIP]{RESET} DeepSeek function calling")
    else:
        check(f"LLM function calling ({args.llm})", lambda: check_llm(args.llm, args.model))
    check("CollecTRI (mouse)", lambda: check_collectri(args.refresh_collectri))
    check("Datasets", check_datasets)

    n_fail = sum(not ok for _, ok in results)
    if n_fail:
        print(f"\n{RED}{n_fail} check(s) failed.{RESET}")
        return 1
    print(f"\n{GREEN}All {len(results)} checks passed.{RESET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
