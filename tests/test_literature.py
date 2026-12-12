"""Literature check (extra E2): PubMed client helpers, quote verification, graph node.

No network: a fake literature source returns fixed abstracts.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from grn_agent.graph import export_mermaid, run_agent
from grn_agent.literature import (
    Abstract,
    LitJudgement,
    Pair,
    PubMed,
    SearchTerms,
    build_query,
    check_pair,
    clean_aliases,
    fate_base,
    names_tf,
    parse_pubmed_xml,
    validator,
)
from grn_agent.llm import FakeLLM, ReplayLLM
from tests.test_graph import FakeRunner, constant, echo_executor, plan_policy, reporter_policy

SENTENCE = "Tf1 is required for beta cell differentiation in mice."
ABSTRACTS = {
    "111": Abstract(pmid="111", title="Tf1 and the endocrine pancreas", year="2001",
                    text=f"Background text. {SENTENCE} More text."),
    "222": Abstract(pmid="222", title="An unrelated islet study", year="2010",
                    text="Islets were imaged at rest. Nothing about transcription factors."),
}  # fmt: skip
TERMS = SearchTerms("pancreas", ["development"], {"Beta": ["beta cell"], "Alpha": ["alpha cell"]})


class FakeSource:
    def __init__(self, fail: bool = False):
        self.stats = {"network": 0, "cache": 0}
        self.queries: list[str] = []
        self.fail = fail

    def aliases(self, symbol, organism):
        return ["TF-1"]

    def search(self, query, retmax):
        from grn_agent.literature import LiteratureError

        if self.fail:
            raise LiteratureError("network down")
        self.queries.append(query)
        return 2, ["111", "222"]

    def fetch(self, pmids):
        return [ABSTRACTS[p] for p in pmids]


def supports(mode, messages, context):
    if context["fate"] == "Beta":
        return {"label": "supports", "pmid": "111", "quote": SENTENCE, "reason": "knockout"}
    return {"label": "no_evidence", "pmid": None, "quote": "", "reason": "none"}


def logger(events):
    return events.append


# ---- helpers -----------------------------------------------------------------------------
def test_clean_aliases_drops_accessions_and_words():
    raw = "AW491843, 2410004A20Rik, PU.1, Nan, Sfpi-1, pu.1, Dis1, Tcfpu1, Extra1"
    assert clean_aliases("Spi1", raw) == ["PU.1", "Sfpi-1", "Dis1", "Tcfpu1"]


def test_names_tf_is_case_aware_for_word_symbols():
    assert names_tf("REST represses neuronal genes in beta cells.", ["Rest"])
    assert not names_tf("Islets were imaged at rest.", ["Rest"])
    assert names_tf("PAX4 is needed.", ["Pax4"]) and names_tf("pu.1 binds", ["Spi1", "PU.1"])
    assert not names_tf("Pax40 is something else.", ["Pax4"])
    assert names_tf("HCF-1 is required.", ["Hcfc1", "HCF1"]) and names_tf("Pax4 x", ["Pax-4"])
    assert names_tf("NKX2-2 binds", ["Nkx2-2"]) and not names_tf("Nkx22 binds", ["Nkx2-2"])
    # protein-style names
    assert names_tf("C/EBPε is expressed only in myeloid cells.", ["Cebpe"])
    assert names_tf("transcripts of RAR alpha, RAR gamma and RXR beta", ["Rarg"])
    assert names_tf("RARγ-deficient mice", ["Rarg"]) and names_tf(
        "Hox 2.3 in HEL", ["Hoxb7", "Hox-2.3"]
    )
    assert not names_tf("RAR alpha only", ["Rarg"]) and not names_tf("β-catenin", ["Ctnnb1"])
    assert not names_tf("the rest of the cells", ["Rest", "NRSF"])
    assert names_tf("Nkx2.2 is required", ["Nkx2-2"])


def test_build_query_and_fate_base():
    q = build_query(["Pax4", "Pax-4"], ["beta cell"], ["development"])
    assert q == '("Pax4"[tiab] OR "Pax-4"[tiab]) AND ("beta cell"[tiab]) AND ("development"[tiab])'
    assert fate_base("Dendritic cell_2") == "Dendritic cell" and fate_base("Beta") == "Beta"
    assert TERMS.for_fate("Unknown_3") == ["unknown"]


def test_validator_rejects_bad_pmid_paraphrase_and_missing_tf():
    check = validator(list(ABSTRACTS.values()), ["Tf1", "TF-1"])
    check(LitJudgement(label="supports", pmid="111", quote=SENTENCE))
    check(
        LitJudgement(
            label="supports",
            pmid="111",
            quote="  tf1 is required for BETA cell differentiation in mice ",
        )
    )
    check(LitJudgement(label="no_evidence"))
    bad = [
        LitJudgement(label="supports", pmid="999", quote=SENTENCE),
        LitJudgement(label="supports", pmid="111", quote="Tf1 drives beta cell differentiation in mice."),
        LitJudgement(label="mentioned", pmid="222", quote="Islets were imaged at rest."),
        LitJudgement(label="supports", pmid="111", quote="Tf1"),
    ]  # fmt: skip
    for j in bad:
        with pytest.raises(ValueError):
            check(j)


def test_parse_pubmed_xml():
    xml = """<?xml version="1.0"?><PubmedArticleSet><PubmedArticle><MedlineCitation>
    <PMID Version="1">42</PMID><Article><Journal><JournalIssue><PubDate><Year>1999</Year>
    </PubDate></JournalIssue></Journal><ArticleTitle>Pax4 <i>in</i> beta cells</ArticleTitle>
    <Abstract><AbstractText Label="RESULTS">Pax4   is
    required.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>
    </PubmedArticleSet>"""
    (a,) = parse_pubmed_xml(xml)
    assert (a.pmid, a.year, a.title, a.text) == (
        "42",
        "1999",
        "Pax4 in beta cells",
        "RESULTS: Pax4 is required.",
    )


def test_pubmed_offline_uses_cache_only(tmp_path):
    pm = PubMed(cache_dir=tmp_path, offline=True)
    events: list[dict[str, Any]] = []
    llm = FakeLLM({"literature": supports})
    row = check_pair(Pair("Beta", "Pax4"), TERMS, "mouse", pm, llm, events.append)
    assert row["label"] == "search_failed" and "offline" in row["error"]
    assert llm.calls == [] and pm.stats == {"network": 0, "cache": 0}


def test_check_pair_label_and_retry_on_bad_quote():
    events: list[dict[str, Any]] = []
    answers = iter(
        [
            {"label": "supports", "pmid": "111", "quote": "Tf1 drives beta cells.", "reason": ""},
            {"label": "supports", "pmid": "111", "quote": SENTENCE, "reason": "knockout"},
        ]
    )
    llm = FakeLLM({"literature": lambda m, msgs, ctx: next(answers)}, log=events.append)
    row = check_pair(Pair("Beta", "Tf1", 1, 0.5), TERMS, "mouse", FakeSource(), llm, events.append)
    assert row["label"] == "supports" and row["pmid"] == "111" and row["year"] == "2001"
    assert [e["event"] for e in events].count("llm_invalid_output") == 1
    assert '"TF-1"[tiab]' in row["query"] and row["n_hits"] == 2


def test_check_pair_unverified_after_retries():
    bad = {
        "label": "supports",
        "pmid": "111",
        "quote": "Invented sentence about Tf1.",
        "reason": "",
    }
    llm = FakeLLM({"literature": constant(bad)})
    row = check_pair(Pair("Beta", "Tf1"), TERMS, "mouse", FakeSource(), llm, lambda e: None)
    assert row["label"] == "unverified" and row["pmid"] == "" and len(llm.calls) == 3


# ---- graph -------------------------------------------------------------------------------
def run_lit(tmp_path, source, policy=supports, replay=None, record=True):
    holder: dict[str, Any] = {}

    def factory(ctx):
        kw = {"log": ctx.log, "record_path": ctx.run_dir / "llm_calls.jsonl" if record else None}
        if replay:
            holder["llm"] = ReplayLLM(replay, **kw)
        else:
            holder["llm"] = FakeLLM(
                {
                    "planner": plan_policy(),
                    "executor": echo_executor,
                    "evaluator": constant({}),
                    "reporter": reporter_policy,
                    "literature": policy,
                },
                **kw,
            )
        return holder["llm"]

    nodes, ctx = [], None
    for node, _u, ctx in run_agent(
        "pancreas", factory, runs_dir=tmp_path, runner=FakeRunner(), literature=source
    ):
        nodes.append(node)
    meta = json.loads((ctx.run_dir / "run_meta.json").read_text())
    return nodes, ctx, meta, holder["llm"]


def test_literature_node_runs_before_reporter(tmp_path):
    nodes, ctx, meta, llm = run_lit(tmp_path, FakeSource())
    assert nodes[-2:] == ["literature", "reporter"]
    assert meta["literature"] is True and meta["status"] == "completed"
    assert (
        meta["literature_counts"]["supports"] == 1 and meta["literature_counts"]["no_evidence"] == 1
    )
    assert (ctx.run_dir / "tables" / "literature.csv").exists()
    report = (ctx.run_dir / "report.md").read_text()
    assert "## Literature evidence (PubMed)" in report
    assert (
        "[PMID 111](https://pubmed.ncbi.nlm.nih.gov/111/)" in report
        and "[tab:literature]" in report
    )
    assert report.index("## Literature evidence") < report.index("## Appendix A")
    # the reporter is told it may use the literature labels
    rep = [c for c in llm.calls if c[0] == "reporter"]
    assert rep
    calls = [json.loads(x) for x in (ctx.run_dir / "llm_calls.jsonl").read_text().splitlines()]
    sys_prompt = next(c for c in calls if c["node"] == "reporter")["messages"][0]["content"]
    assert "literature_check" in sys_prompt


def test_default_run_has_no_literature_node(tmp_path):
    nodes, ctx, meta, _ = run_lit(tmp_path, None)
    assert "literature" not in nodes and meta["literature"] is False
    assert "Literature evidence" not in (ctx.run_dir / "report.md").read_text()
    calls = [json.loads(x) for x in (ctx.run_dir / "llm_calls.jsonl").read_text().splitlines()]
    sys_prompt = next(c for c in calls if c["node"] == "reporter")["messages"][0]["content"]
    assert "literature_check" not in sys_prompt


def test_literature_search_failure_does_not_break_run(tmp_path):
    _, ctx, meta, _ = run_lit(tmp_path, FakeSource(fail=True))
    assert meta["status"] == "completed" and meta["literature_counts"]["search_failed"] == 2
    assert "The literature check did not run" in (ctx.run_dir / "report.md").read_text()


def test_literature_run_replays(tmp_path):
    _, ctx, _, _ = run_lit(tmp_path / "a", FakeSource())
    _, ctx2, meta2, _ = run_lit(
        tmp_path / "b", FakeSource(), replay=ctx.run_dir / "llm_calls.jsonl"
    )
    a = (ctx.run_dir / "tables" / "literature.csv").read_text()
    assert a == (ctx2.run_dir / "tables" / "literature.csv").read_text()
    assert meta2["llm"]["cost_usd"] == 0


def test_mermaid_shows_optional_literature_node(tmp_path):
    text = export_mermaid(tmp_path / "g.mmd", literature=True)
    assert "literature" in text
    assert "literature" not in export_mermaid(tmp_path / "h.mmd")
