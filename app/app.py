"""Gradio demo: start an agent run and watch the planner, executor and evaluator live.

Usage:
    python app/app.py            # then open http://127.0.0.1:7860

Two modes:
- Live: real DeepSeek calls (needs DEEPSEEK_API_KEY in .env).
- Replay: re-runs a recorded run with its saved LLM responses (no API, works offline).
"""

from __future__ import annotations

import html
import json
import math
import shutil
import tempfile
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import gradio as gr
import pandas as pd

from grn_agent.config import OLLAMA_MODELS, RUNS_DIR, load_llm_settings
from grn_agent.graph import agent_version, run_agent
from grn_agent.literature import PubMed
from grn_agent.llm import ChatLLM, ReplayLLM

warnings.filterwarnings("ignore")

LIVE, REPLAY = "Live", "Replay"
# Dataset choices: label shown in the UI -> dataset name used by the pipeline.
DATASETS = {"Pancreas": "pancreas", "Bone Marrow": "paul15"}
# Goal pre-filled in the demo. The scripts and experiments keep config.DEFAULT_GOAL.
APP_GOAL = (
    "Find where cell lineages branch in this differentiation dataset, which "
    "transcription factors drive each branch, along with evidence."
)
# Model choices for live runs: label -> (provider, model name, run-folder tag).
# Local models run through Ollama (extra E1); see ollama/ for the Modelfiles.
MODELS = {
    "DeepSeek": ("deepseek", None, ""),
    "Qwen2.5 7B": ("ollama", OLLAMA_MODELS["7b"], "qwen7b_"),
    "Qwen2.5 3B": ("ollama", OLLAMA_MODELS["3b"], "qwen3b_"),
}
DEFAULT_MODEL = "DeepSeek"
NO_FAULT = "none"
# Fault choices: plain-language label shown in the UI -> fault name in faults.py.
FAULT_LABELS = {
    "None": NO_FAULT,
    "Wrong Starting Cell": "wrong_root",
    "Rough Clustering": "bad_resolution",
    "Harsh Quality Control": "harsh_qc",
}
DATASET_NAMES = {v: k for k, v in DATASETS.items()}
FAULT_NAMES = {v: k for k, v in FAULT_LABELS.items()}


def status_md(text: str) -> str:
    """Status box content: fixed 'Live Summary' title above the current status line."""
    return f"<div class='status-title'>Live Summary</div>\n\n{text}"


N_STEPS = 11

CSS = """
/* Gradio draws every table, row and cell border in the text colour (white here) */
#trace table, #trace thead, #trace tbody, #trace tr {
  border: none !important; outline: none !important; box-shadow: none !important;
}
#trace table {width: 100%; border-collapse: collapse; font-size: 13px;}
#results .prose table, #results .prose tr, #results .prose th, #results .prose td {
  border-color: rgba(255, 255, 255, 0.15) !important;
}
#trace th, #trace td {
  border: none !important; border-bottom: 1px solid rgba(255, 255, 255, 0.12) !important;
  padding: 5px 8px; text-align: center !important; vertical-align: middle; color: #e2e8f0;
}
/* Details holds long text: left-aligned inside the cell for readability */
#trace td:nth-child(5) {text-align: left !important;}
#trace th {background: rgba(255, 255, 255, 0.08); color: #f8fafc;}
#trace .pass td:nth-child(4) {color: #4ade80; font-weight: 600;}
#trace .fail {background: rgba(239, 68, 68, 0.22);}
#trace .fail td:nth-child(4) {color: #fca5a5; font-weight: 700;}
#trace .decision {background: rgba(245, 158, 11, 0.20);}
#trace .fault {background: rgba(139, 92, 246, 0.25);}
#trace .done {background: rgba(16, 185, 129, 0.20);}
#trace code {font-size: 12px; background: rgba(255, 255, 255, 0.10); color: #e2e8f0;}
.centrality {border-collapse: collapse; font-size: 13px;}
.centrality th, .centrality td {
  padding: 3px 8px; border: none; border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}
"""


def network_svg(size: int = 520, n_nodes: int = 34, link: float = 125.0) -> str:
    """Seamless tile of a faint node-and-edge pattern (a regulatory network motif) as SVG.

    Node positions are fixed (no randomness), and edges are drawn with wrap-around so
    the tile repeats without visible seams.
    """
    # evenly spread but irregular points: R2 low-discrepancy sequence plus a fixed jitter
    nodes = [
        (
            (size * ((0.5 + i * 0.7548776662) % 1) + 28 * math.sin(i * 12.9898)) % size,
            (size * ((0.5 + i * 0.5698402910) % 1) + 28 * math.cos(i * 78.233)) % size,
        )
        for i in range(n_nodes)
    ]
    shifts = [(dx, dy) for dx in (-size, 0, size) for dy in (-size, 0, size)]
    parts: list[str] = []
    for i, (x1, y1) in enumerate(nodes):
        for x2, y2 in nodes[i + 1 :]:
            # shortest offset on the torus, so edges cross the tile border correctly
            vx = (x2 - x1 + size / 2) % size - size / 2
            vy = (y2 - y1 + size / 2) % size - size / 2
            d = math.hypot(vx, vy)
            if d > link:
                continue
            alpha = 0.16 * (1 - d / link) + 0.04
            for dx, dy in shifts:
                parts.append(
                    f"<line x1='{x1 + dx:.1f}' y1='{y1 + dy:.1f}' x2='{x1 + vx + dx:.1f}' "
                    f"y2='{y1 + vy + dy:.1f}' stroke='#93c5fd' stroke-width='1' "
                    f"stroke-opacity='{alpha:.3f}'/>"
                )
    for i, (x, y) in enumerate(nodes):
        hub = i % 7 == 0  # a few larger "hub" nodes
        r, color, alpha = (3.2, "#67e8f9", 0.45) if hub else (1.8, "#93c5fd", 0.3)
        for dx, dy in shifts:
            parts.append(
                f"<circle cx='{x + dx:.1f}' cy='{y + dy:.1f}' r='{r}' fill='{color}' "
                f"fill-opacity='{alpha}'/>"
            )
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size}' "
        f"viewBox='0 0 {size} {size}'>{''.join(parts)}</svg>"
    )
    return "data:image/svg+xml;charset=utf-8," + quote(svg)


# Dark navy page with a faint gene-network pattern. Inputs, status and results sit on
# separate white cards so the trace table keeps its light-theme colours.
BACKGROUND_CSS = f"""
body, gradio-app, .gradio-container {{background-color: #030b1d !important;}}
body {{
  background-image: url("{network_svg()}"),
    radial-gradient(ellipse at 80% 0%, rgba(56, 189, 248, 0.14), transparent 55%),
    radial-gradient(ellipse at 0% 100%, rgba(99, 102, 241, 0.10), transparent 50%),
    linear-gradient(160deg, #030b1d 0%, #06163a 60%, #0b1f4a 100%) !important;
  background-repeat: repeat, no-repeat, no-repeat, no-repeat !important;
  background-size: 520px 520px, cover, cover, cover !important;
  background-attachment: fixed !important;
}}
gradio-app, .gradio-container {{background: transparent !important;}}
#panel {{background: transparent !important; border: none !important; gap: 18px;}}
/* Gradio merges consecutive inputs into one bordered "form"; split them into separate cards */
#panel .form {{
  background: transparent !important; border: none !important; box-shadow: none !important;
  gap: 12px !important; overflow: visible !important;
}}
#status, #results {{
  background: rgba(255, 255, 255, 0.07) !important;
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  border: 1px solid rgba(255, 255, 255, 0.18) !important;
  border-radius: 12px !important;
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.3) !important;
}}
#status {{padding: 8px 14px !important;}}
#results {{padding: 8px !important;}}
/* blocks inside the results card do not need a second card */
#results .block {{
  border: none !important; box-shadow: none !important; background: transparent !important;
}}
/* Frosted-glass cards with light text (inputs, status line, results) */
#controls, #status, #results {{
  --block-background-fill: transparent;
  --block-label-background-fill: transparent;
  --block-label-text-color: #e2e8f0;
  --block-title-text-color: #e2e8f0;
  --block-info-text-color: #cbd5e1;
  --body-text-color: #f1f5f9;
  --body-text-color-subdued: #cbd5e1;
  --input-background-fill: rgba(255, 255, 255, 0.06);
  --input-background-fill-focus: rgba(255, 255, 255, 0.12);
  --input-border-color: rgba(255, 255, 255, 0.22);
  --input-border-color-focus: rgba(125, 211, 252, 0.35);
  --input-shadow-focus: none;
  --input-placeholder-color: #94a3b8;
  --checkbox-label-background-fill: rgba(255, 255, 255, 0.06);
  --checkbox-label-background-fill-hover: rgba(255, 255, 255, 0.12);
  --checkbox-label-background-fill-selected: rgba(125, 211, 252, 0.10);
  --checkbox-label-border-color-selected: rgba(125, 211, 252, 0.35);
  --checkbox-label-text-color: #f1f5f9;
  --checkbox-label-text-color-selected: #ffffff;
  --checkbox-label-border-color: rgba(255, 255, 255, 0.2);
  --checkbox-background-color: rgba(255, 255, 255, 0.1);
  --checkbox-border-color: rgba(255, 255, 255, 0.4);
  --button-secondary-background-fill: rgba(255, 255, 255, 0.1);
  --button-secondary-background-fill-hover: rgba(255, 255, 255, 0.18);
  --button-secondary-text-color: #f1f5f9;
  --button-secondary-border-color: rgba(255, 255, 255, 0.25);
}}
#status, #results {{
  --background-fill-primary: transparent;
  --background-fill-secondary: rgba(255, 255, 255, 0.05);
  --border-color-primary: rgba(255, 255, 255, 0.15);
  --table-even-background-fill: rgba(255, 255, 255, 0.04);
  --table-odd-background-fill: transparent;
  --table-border-color: rgba(255, 255, 255, 0.15);
  --code-background-fill: rgba(255, 255, 255, 0.08);
  --link-text-color: #7dd3fc;
  --link-text-color-hover: #bae6fd;
  --link-text-color-visited: #c4b5fd;
}}
#status *, #results .prose, #results .prose * {{color: #e2e8f0;}}
#controls .block {{
  position: relative; z-index: 0;
  background: rgba(255, 255, 255, 0.07) !important;
  border: 1px solid rgba(255, 255, 255, 0.18) !important;
  border-radius: 12px !important;
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.3) !important;
}}
/* The blur sits on a layer behind the card, not on the card itself: backdrop-filter on
   the card would make Gradio's dropdown list (position: fixed) position itself relative
   to the card and end up off-screen. */
#controls .block::before {{
  content: ""; position: absolute; inset: 0; z-index: -1; pointer-events: none;
  border-radius: inherit;
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
}}
#controls input, #controls textarea {{color: #f1f5f9 !important;}}
/* dropdown lists stay solid so the choices are readable */
/* Dropdown lists (Gradio 6: div.options > ul.option-list > li.item) stay solid and
   dark so the choices are readable */
#controls div.options {{
  background: rgba(15, 23, 42, 0.55) !important; color: #f1f5f9 !important;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  border: 1px solid rgba(255, 255, 255, 0.18) !important; border-radius: 10px !important;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.45) !important;
  z-index: 1000 !important; padding: 4px !important;
}}
/* each choice looks like a Mode chip: faint blue tint and border on hover */
#controls div.options li.item {{
  color: #f1f5f9 !important; background: transparent !important;
  border: 1px solid transparent; border-radius: 8px; margin: 2px 0;
}}
#controls div.options li.item:hover, #controls div.options li.item.active {{
  background: rgba(125, 211, 252, 0.10) !important;
  border-color: rgba(125, 211, 252, 0.35);
}}
/* dropdowns are pick-only (filterable=False makes the box read-only): no text caret */
#controls input[readonly] {{caret-color: transparent; cursor: pointer;}}
/* each glass card is its own layer (z-index: 0); lift the card whose dropdown is
   open, otherwise the list is drawn underneath the next card */
#controls .block:focus-within {{z-index: 100 !important;}}
/* Run button: light-blue glass like the selected Mode option, a bit stronger so it is
   still the main action (replaces Gradio's orange) */
#run-btn {{
  background: rgba(125, 211, 252, 0.16) !important; color: #f8fafc !important;
  border: 1px solid rgba(125, 211, 252, 0.45) !important; border-radius: 10px !important;
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.3) !important;
  font-weight: 600; letter-spacing: 0.04em;
}}
#run-btn:hover {{
  background: rgba(125, 211, 252, 0.26) !important;
  border-color: rgba(125, 211, 252, 0.7) !important;
}}
#run-btn:disabled {{opacity: 0.5;}}
/* Figures gallery and network image: captions, labels and the toolbar / navigation
   buttons in light text on dark glass (Gradio draws them grey) */
#gallery, #net-img,
#gallery .caption, #net-img .caption, #gallery .caption-label, #net-img .caption-label,
#gallery label, #net-img label, #gallery label span, #net-img label span,
#gallery .block-label, #net-img .block-label {{
  color: #f1f5f9 !important; opacity: 1 !important;
}}
#gallery .caption, #net-img .caption {{font-size: 0.95rem;}}
#gallery .caption-label, #net-img .caption-label,
#gallery .block-label, #net-img .block-label {{
  background: rgba(15, 23, 42, 0.75) !important;
  border-color: rgba(255, 255, 255, 0.2) !important;
}}
#gallery .icon-button-wrapper, #net-img .icon-button-wrapper {{
  background: rgba(15, 23, 42, 0.75) !important;
  border: 1px solid rgba(255, 255, 255, 0.2) !important; border-radius: 8px;
}}
#gallery button, #net-img button, #gallery button svg, #net-img button svg,
#gallery .icon-button, #net-img .icon-button {{
  color: #f1f5f9 !important; opacity: 1 !important;
}}
#gallery .icon-button:hover, #net-img .icon-button:hover {{
  background: rgba(125, 211, 252, 0.18) !important;
}}
#gallery .thumbnail-item {{border-color: rgba(255, 255, 255, 0.25) !important;}}
#gallery .thumbnail-item:hover, #gallery .thumbnail-item.selected {{
  border-color: #7dd3fc !important;
}}
/* Gradio fills the preview backdrop, thumbnail tiles and caption labels from these
   theme variables (light by default); set them dark inside the gallery and image */
#gallery, #net-img {{
  --background-fill-primary: #0b1223 !important;
  --background-fill-secondary: rgba(15, 23, 42, 0.85) !important;
  --block-background-fill: rgba(15, 23, 42, 0.85) !important;
  --block-label-text-color: #f1f5f9 !important;
  --body-text-color: #f1f5f9 !important;
  --border-color-primary: rgba(255, 255, 255, 0.2) !important;
}}
#gallery span.preview::before {{background: #0b1223 !important; opacity: 0.92 !important;}}
#gallery .thumbnails {{background: transparent !important;}}
#gallery .thumbnail-item {{background: rgba(15, 23, 42, 0.85) !important;}}
#gallery .thumbnail-lg:hover .caption-label {{opacity: 1 !important;}}
/* TF centrality table under the network: light text */
#net-table, #net-table th, #net-table td {{color: #f1f5f9 !important;}}
#net-table th {{background: rgba(255, 255, 255, 0.08) !important;}}
#status .status-title {{
  font-weight: 600; font-size: 1.05rem; color: #f8fafc !important;
  margin-bottom: 4px; letter-spacing: 0.02em;
}}
footer {{display: none !important;}}
"""
# Optional looping background video (gitignored). Without it the network pattern above
# is the background.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BACKGROUND_VIDEO = ASSETS_DIR / "background.mp4"


def on_load_js(video: Path = BACKGROUND_VIDEO) -> str:
    """JavaScript run by Gradio once the page has loaded.

    Forces the light theme (used for the demo) and, if the video file
    exists, puts a muted, looping, full-screen video behind the whole page.
    """
    src = f"/gradio_api/file={video}" if video.exists() else ""
    return f"""
() => {{
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {{
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
    return;
  }}
  const src = "{src}";
  if (src && !document.getElementById('bg-video')) {{
    const v = document.createElement('video');
    Object.assign(v, {{id: 'bg-video', src: src, autoplay: true, muted: true,
                      loop: true, playsInline: true}});
    document.body.prepend(v);
    v.play().catch(() => {{}});
  }}
}}
"""


FONTS_DIR = ASSETS_DIR / "fonts"  # Playfair Display (SIL OFL 1.1, see fonts/OFL.txt)


def font_url(name: str) -> str:
    return f"/gradio_api/file={FONTS_DIR / name}"


# Title block in the style of the slides: Playfair Display, white, left-aligned, italic
# subtitle, thin light-blue rule as wide as the left panel. The font is served locally
# so the page does not depend on Google Fonts. Gradio's orange accent becomes light blue.
TITLE_CSS = f"""
@font-face {{
  font-family: "Playfair Display"; font-style: normal; font-weight: 400 900;
  src: url("{font_url("PlayfairDisplay.ttf")}") format("truetype");
}}
@font-face {{
  font-family: "Playfair Display"; font-style: italic; font-weight: 400 900;
  src: url("{font_url("PlayfairDisplay-Italic.ttf")}") format("truetype");
}}
#hero {{background: transparent !important; border: none !important; padding: 0 !important;}}
#hero * {{background: transparent !important;}}
/* Wordmark: large HELIX, thin light-blue vertical rule, italic subtitle on five lines */
#hero .hero {{
  display: flex; align-items: center; justify-content: center; gap: 44px;
  padding: 26px calc(30% + 100px) 22px 0;  /* right padding shifts the centred group left */
}}
#hero .hero-title {{
  font-family: "Playfair Display", Georgia, "Times New Roman", serif !important;
  font-weight: 900; font-size: 5.6rem; line-height: 1; letter-spacing: 0.06em;
  color: #ffffff !important; text-shadow: 0 2px 18px rgba(0, 0, 0, 0.55);
}}
#hero .hero-rule {{width: 1px; height: 104px; background: #7dd3fc !important;}}
#hero .hero-sub {{
  font-family: "Playfair Display", Georgia, "Times New Roman", serif !important;
  font-style: italic; font-weight: 400; font-size: 1.5rem; line-height: 1.38;
  color: #bfd0f0 !important; text-shadow: 0 1px 8px rgba(0, 0, 0, 0.6);
}}
:root, body, gradio-app, .gradio-container {{
  --color-accent: #7dd3fc !important;
  --color-accent-soft: rgba(125, 211, 252, 0.2) !important;
  --checkbox-background-color-selected: #4f9cc4 !important;
  --checkbox-border-color-selected: #4f9cc4 !important;
  --checkbox-border-color-focus: #7dd3fc !important;
}}
"""


VIDEO_CSS = """
#bg-video {
  position: fixed; inset: 0; width: 100vw; height: 100vh; object-fit: cover;
  z-index: 0; pointer-events: none; filter: brightness(0.8);
}
gradio-app {position: relative; z-index: 1;}
"""


# ---- trace formatting -------------------------------------------------------------------
def _short(params: dict[str, Any]) -> str:
    keep = {k: v for k, v in params.items() if v is not None}
    return html.escape(json.dumps(keep))


def rows_for(node: str, update: dict[str, Any]) -> list[tuple[str, str, str, str, str]]:
    """Convert one graph update into trace rows: (css class, node, step, result, detail)."""
    out = []
    if node == "planner":
        p = update.get("plan", {})
        pt = next(
            (s["params"] for s in p.get("steps", []) if s["tool"] == "compute_pseudotime"), {}
        )
        out.append(
            (
                "",
                "planner",
                "plan",
                "11 steps",
                (
                    f"root <b>{html.escape(p.get('root_cell_type', '?'))}</b>, expected terminal "
                    f"{html.escape(', '.join(p.get('expected_terminal_states', [])))}; "
                    f"pseudotime <code>{_short(pt)}</code>"
                ),
            )
        )
    for ev in update.get("history", []):
        t = ev.get("type")
        if t == "execute":
            cls = "fault" if ev["fault_injected"] else ""
            res = "error" if ev["error"] else "ran"
            detail = f"<code>{_short(ev['params'])}</code>"
            if ev["fault_injected"]:
                detail += " <b>[fault injected]</b>"
            if ev["error"]:
                detail += f"<br>{html.escape(ev['error'][:300])}"
                cls = "fail"
            out.append((cls, "executor", f"{ev['step']} #{ev['attempt']}", res, detail))
        elif t == "check":
            if ev["passed"]:
                note = "; ".join(ev.get("notes", [])) or ""
                out.append(("pass", "evaluator", ev["step"], "PASS", html.escape(note)))
            else:
                out.append(
                    (
                        "fail",
                        "evaluator",
                        ev["step"],
                        "FAIL",
                        html.escape("; ".join(ev["failures"])),
                    )
                )
        elif t == "verdict":
            out.append(
                (
                    "decision",
                    "evaluator",
                    ev["step"],
                    ev["action"].upper(),
                    (
                        f"&rarr; <b>{ev['target_step']}</b> <code>{_short(ev['new_params'])}</code>"
                        f"<br><i>{html.escape(ev['diagnosis'])}</i>"
                    ),
                )
            )
        elif t in ("limit", "auto_weak"):
            out.append(("decision", "evaluator", ev["step"], "WEAK", html.escape(ev["reason"])))
        elif t == "literature":
            if ev["status"] != "done":
                out.append(
                    (
                        "fail",
                        "literature",
                        "PubMed",
                        ev["status"],
                        html.escape(ev.get("reason", "")),
                    )
                )
            else:
                c = ev["counts"]
                out.append(
                    (
                        "done",
                        "literature",
                        "PubMed",
                        f"{ev['pairs']} pairs",
                        (
                            f"supports {c['supports']}, contradicts {c['contradicts']}, "
                            f"mentioned {c['mentioned']}, no evidence {c['no_evidence']}, "
                            f"unverified {c['unverified']}"
                        ),
                    )
                )
        elif t == "code_analyses":
            if ev["status"] != "done":
                out.append(
                    ("fail", "code", "sandbox", ev["status"], html.escape(ev.get("reason", "")))
                )
            else:
                c = ev["counts"]
                kind = "done" if c["passed"] == c["tasks"] else "fail"
                out.append(
                    (
                        kind,
                        "code",
                        "sandbox",
                        f"{c['passed']}/{c['tasks']} passed",
                        f"{c['passed_first_try']} on the first try, {c['attempts']} scripts written",
                    )
                )
        elif t == "report":
            out.append(
                (
                    "done",
                    "reporter",
                    "report.md",
                    "written",
                    (
                        f"{len(ev['cited'])} artifact ids cited; unknown: {len(ev['unknown_citations'])}; "
                        f"uncited lines: {len(ev['uncited_lines'])}"
                    ),
                )
            )
    return out


def render_trace(rows: list[tuple[str, ...]]) -> str:
    body = "".join(
        f"<tr class='{c}'><td>{i}</td><td>{n}</td><td>{html.escape(s)}</td><td>{r}</td><td>{d}</td></tr>"
        for i, (c, n, s, r, d) in enumerate(rows, 1)
    )
    return (
        "<div id='trace'><table><tr><th>#</th><th>Nodes</th><th>Steps</th><th>Results</th>"
        f"<th>Details</th></tr>{body}</table></div>"
    )


# ---- run folder readers -----------------------------------------------------------------
def llm_totals(run_dir: Path) -> dict[str, float]:
    calls, cost = 0, 0.0
    trace = run_dir / "trace.jsonl"
    if trace.exists():
        for line in trace.read_text().splitlines():
            e = json.loads(line)
            if e["event"] == "llm_call":
                calls += 1
                cost += e["cost_usd"]
    return {"calls": calls, "cost": cost}


def figures(run_dir: Path) -> list[tuple[str, str]]:
    files = sorted((run_dir / "figures").glob("*.png"), key=lambda p: p.stat().st_mtime)
    return [(str(f), f.stem) for f in files]


def network_outputs(run_dir: Path) -> tuple[str | None, str]:
    imgs = sorted(
        (run_dir / "figures").glob("grn_tf_network*.png"), key=lambda p: p.stat().st_mtime
    )
    tabs = sorted((run_dir / "tables").glob("grn_centrality*.csv"), key=lambda p: p.stat().st_mtime)
    df = pd.DataFrame()
    if tabs:
        df = pd.read_csv(tabs[-1])
        df = df[df["is_tf"]].drop(columns=["is_tf"]).head(25)
        df = df.round({"pagerank": 4, "betweenness": 4})
    # Plain HTML table: gr.Dataframe needs pandas Styler (jinja2 >= 3.1.2), but pygpcca
    # pins jinja2 3.0.3.
    table = df.to_html(index=False, border=0, classes="centrality") if len(df) else ""
    return (str(imgs[-1]) if imgs else None), table


def zip_run(run_dir: Path) -> str:
    out = Path(tempfile.mkdtemp(prefix="grn_run_")) / run_dir.name
    return shutil.make_archive(str(out), "zip", root_dir=run_dir.parent, base_dir=run_dir.name)


def recorded_runs() -> list[str]:
    """Runs recorded by the current agent version (only those can be replayed)."""
    out, version = [], agent_version()
    for d in sorted(RUNS_DIR.glob("*"), reverse=True):
        meta = d / "run_meta.json"
        if (d / "llm_calls.jsonl").exists() and meta.exists():
            m = json.loads(meta.read_text())
            if m.get("agent_version") != version or m.get("status") == "error":
                continue  # recorded by different agent code: replay would diverge
            lit = (" | literature" if m.get("literature") else "") + (
                " | code" if m.get("code") else ""
            )
            out.append(
                f"{d.name} | {m.get('dataset')} | fault={m.get('fault') or NO_FAULT} | "
                f"{m.get('status')}{lit}"
            )
    return out


def ollama_running(base_url: str) -> bool:
    """True if the Ollama server answers (its OpenAI-compatible /models endpoint)."""
    import urllib.request

    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


# ---- main callback ----------------------------------------------------------------------
def start(
    mode: str,
    dataset: str,
    goal: str,
    fault: str,
    replay: str | None,
    use_lit: bool = False,
    use_code: bool = False,
    model_name: str = DEFAULT_MODEL,
) -> Iterator[tuple[Any, ...]]:
    fault_name = None if fault == NO_FAULT else fault
    replay_file = None
    provider, model, tag = MODELS.get(model_name, MODELS[DEFAULT_MODEL])
    if mode == REPLAY:
        if not replay:
            yield render_trace([]), "Choose a recorded run to replay.", [], "", None, "", None
            return
        rid = replay.split(" | ")[0]
        meta = json.loads((RUNS_DIR / rid / "run_meta.json").read_text())
        dataset, goal, fault_name = meta["dataset"], meta["goal"], meta.get("fault")
        use_lit = bool(meta.get("literature"))
        use_code = bool(meta.get("code"))
        replay_file = RUNS_DIR / rid / "llm_calls.jsonl"
    elif provider == "ollama" and not ollama_running(load_llm_settings(provider, model).base_url):
        msg = (
            "The local model server (Ollama) is not running. Start it in a terminal with "
            "`ollama serve`, then click Run again."
        )
        yield render_trace([]), msg, [], "", None, "", None
        return

    def factory(ctx):
        kw = {"log": ctx.log, "record_path": ctx.run_dir / "llm_calls.jsonl"}
        if replay_file:
            return ReplayLLM(replay_file, **kw)
        return ChatLLM(load_llm_settings(provider, model), **kw)

    rows: list[tuple[str, ...]] = []
    t0 = time.time()
    label = ("replay_" if replay_file else "ui_" + tag) + (fault_name or "clean")
    # status line uses the same names as the controls (Pancreas, Wrong Starting Cell, ...)
    head = (
        f"**{DATASET_NAMES.get(dataset, dataset)}**, "
        f"fault: {FAULT_NAMES.get(fault_name or NO_FAULT, fault_name)}, "
        + ("mode: Replay" if replay_file else f"mode: Live, model: {model_name}")
    )
    if use_lit:
        head += ", Literature Check on"
    if use_code:
        head += ", Code Analyses on"
    yield (
        render_trace(rows),
        f"{head} - starting (loading data, planning)...",
        [],
        "",
        None,
        None,
        None,
    )

    ctx, state = None, {"step": 0, "retries": 0, "status": "running"}
    try:
        for node, update, ctx in run_agent(
            dataset,
            factory,
            goal=goal,
            fault=fault_name,
            label=label,
            literature=PubMed() if use_lit else None,
            code=use_code,
        ):
            rows += rows_for(node, update)
            state["step"] = update.get("step_idx", state["step"])
            state["retries"] = update.get("total_retries", state["retries"])
            state["status"] = update.get("status", state["status"])
            tot = llm_totals(ctx.run_dir)
            status = (
                f"{head} - run `{ctx.run_id}` - step {min(state['step'] + 1, N_STEPS)}/{N_STEPS}, "
                f"retries {state['retries']}, LLM calls {tot['calls']}, cost <= ${tot['cost']:.4f}, "
                f"{time.time() - t0:.0f} s"
            )
            yield render_trace(rows), status, figures(ctx.run_dir), "", None, "", None
    except Exception as exc:  # noqa: BLE001 - show the error in the UI
        msg = f"{head} - **error**: {html.escape(str(exc))}"
        gal = figures(ctx.run_dir) if ctx else []
        yield render_trace(rows), msg, gal, "", None, "", None
        return

    meta = json.loads((ctx.run_dir / "run_meta.json").read_text())
    report = (ctx.run_dir / "report.md").read_text() if (ctx.run_dir / "report.md").exists() else ""
    report = report.split("## Appendix B")[0]  # the artifact index links do not resolve in the UI
    net_img, net_df = network_outputs(ctx.run_dir)
    llm = meta["llm"]
    status = (
        f"{head} - run `{ctx.run_id}` **{meta['status']}** - retries {meta['total_retries']}, "
        f"weak steps {meta['weak_steps'] or 'none'}, LLM calls {llm['calls']}, "
        f"cost <= ${llm['cost_usd']:.4f}, {meta['seconds_total']} s"
    )
    yield (
        render_trace(rows),
        status,
        figures(ctx.run_dir),
        report,
        net_img,
        net_df,
        zip_run(ctx.run_dir),
    )


def build() -> gr.Blocks:
    with gr.Blocks(title="Helix: GRN-Trajectory Agent") as demo:
        gr.HTML(
            "<div class='hero'><div class='hero-title'>HELIX</div>"
            "<div class='hero-rule'></div><div class='hero-sub'>A self-correcting<br>"
            "LLM agent<br>for single-cell<br>differentiation<br>analysis</div></div>",
            elem_id="hero",
        )
        with gr.Row(elem_id="panel"):
            with gr.Column(scale=1, elem_id="controls"):
                mode = gr.Radio([LIVE, REPLAY], value=LIVE, label="Mode")
                # filterable=False: clicking opens the list; no typing into the box
                model = gr.Dropdown(
                    list(MODELS), value=DEFAULT_MODEL, label="Model", filterable=False
                )
                dataset = gr.Dropdown(
                    list(DATASETS.items()), value="pancreas", label="Dataset", filterable=False
                )
                goal = gr.Textbox(APP_GOAL, label="Goal", lines=3)
                fault = gr.Dropdown(
                    list(FAULT_LABELS.items()),
                    value=NO_FAULT,
                    label="Fault Injection",
                    filterable=False,
                )
                replay = gr.Dropdown(
                    recorded_runs(),
                    label="Recorded run (replay mode)",
                    allow_custom_value=False,
                    filterable=False,
                    visible=False,
                )
                # Optional nodes: literature = E2 (driver TFs vs PubMed), code = E5
                # (LLM-written analyses in a bwrap sandbox)
                extras = gr.CheckboxGroup(
                    [("Literature Check", "literature"), ("Code Analyses", "code")],
                    value=[],
                    label="Additional Features",
                )
                refresh = gr.Button("Refresh recorded runs", size="sm", visible=False)
                run_btn = gr.Button("Run", variant="primary", elem_id="run-btn")
            with gr.Column(scale=3):
                status = gr.Markdown(status_md("Warming Up"), elem_id="status")
                with gr.Tabs(elem_id="results"):
                    with gr.Tab("Live Trace"):
                        trace = gr.HTML(render_trace([]))
                    with gr.Tab("Figures"):
                        gallery = gr.Gallery(
                            label="Figures",
                            show_label=False,
                            columns=3,
                            height=600,
                            elem_id="gallery",
                        )
                    with gr.Tab("Report"):
                        report = gr.Markdown()
                    with gr.Tab("Network"):
                        net_img = gr.Image(
                            label="Driver TF network",
                            show_label=False,
                            type="filepath",
                            elem_id="net-img",
                        )
                        gr.Markdown("**TF Centrality**")
                        net_df = gr.HTML(elem_id="net-table")
                    with gr.Tab("Downloads"):
                        zip_file = gr.File(label="Run folder (zip)")
        refresh.click(lambda: gr.Dropdown(choices=recorded_runs()), outputs=replay)
        # Show only the inputs the chosen mode uses: a replay takes dataset, goal, fault
        # and extras from the recorded run, a live run does not need a recorded run.
        live_inputs = [model, dataset, goal, fault, extras]
        replay_inputs = [replay, refresh]
        mode.change(
            lambda m: (
                [gr.update(visible=m == LIVE)] * len(live_inputs)
                + [gr.update(visible=m == REPLAY)] * len(replay_inputs)
            ),
            inputs=mode,
            outputs=live_inputs + replay_inputs,
        )

        def start_ui(mode, dataset, goal, fault, replay, extras, model):
            for out in start(
                mode, dataset, goal, fault, replay, "literature" in extras, "code" in extras, model
            ):
                yield (out[0], status_md(out[1]), *out[2:])

        run_btn.click(
            start_ui,
            inputs=[mode, dataset, goal, fault, replay, extras, model],
            outputs=[trace, status, gallery, report, net_img, net_df, zip_file],
            concurrency_limit=1,
        )
    return demo


if __name__ == "__main__":
    gr.set_static_paths([ASSETS_DIR])
    build().queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        allowed_paths=[str(RUNS_DIR)],
        theme=gr.themes.Default(),
        css=CSS + BACKGROUND_CSS + TITLE_CSS + VIDEO_CSS,
        js=on_load_js(),
        footer_links=[],  # no API / Gradio / Settings links under the demo
    )
