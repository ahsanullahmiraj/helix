"""Literature check (extra E2): PubMed evidence for "TF X drives fate Y" claims.

For each (fate, TF) pair the check
1. looks up the TF's gene aliases in NCBI Gene (e.g. Spi1 -> PU.1),
2. searches PubMed titles/abstracts for the TF AND words for the cell type AND a
   development context word (terms from knowledge/literature_<dataset>.yaml),
3. fetches the top abstracts and asks the LLM (through llm.py) for one label:
   supports / contradicts / mentioned / no_evidence, with a PMID and a quoted sentence.

Code verifies every label: the PMID must be one of the abstracts shown, and the quote
must appear word for word in that abstract and name the TF. A label that fails this
check after the allowed retries is stored as "unverified".

Network access goes through `PubMed`, which caches every response under
data/pubmed_cache/ (re-runs, tests and replays then work offline) and keeps to NCBI's
limit of 3 requests per second without an API key. Only gene names, the organism,
cell-type words and the general context words are sent to NCBI.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from grn_agent.config import DATA_DIR, PROMPTS_DIR
from grn_agent.llm import BaseLLM, LLMError

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PUBMED_CACHE = DATA_DIR / "pubmed_cache"
ORGANISM = {"mouse": "Mus musculus", "human": "Homo sapiens"}
LABELS = ("supports", "contradicts", "mentioned", "no_evidence")
MAX_ABSTRACTS = 5
MAX_ABSTRACT_CHARS = 2500
MAX_ALIASES = 4
MIN_QUOTE_CHARS = 20

LogFn = Callable[[dict[str, Any]], None]


class LiteratureError(RuntimeError):
    """A PubMed request failed (network down and no cached response)."""


# ---- data ------------------------------------------------------------------------------
class Abstract(BaseModel):
    pmid: str
    title: str
    year: str = ""
    text: str = ""


class LitJudgement(BaseModel):
    """LLM output for one (fate, TF) pair."""

    model_config = ConfigDict(extra="forbid")
    label: Literal["supports", "contradicts", "mentioned", "no_evidence"]
    pmid: str | None = Field(None, description="PMID of the abstract the quote is taken from")
    quote: str = Field("", description="one sentence copied word for word from that abstract")
    reason: str = Field("", description="one short sentence explaining the label")


@dataclass(frozen=True)
class SearchTerms:
    """Agent-visible search words (knowledge/literature_<dataset>.yaml)."""

    dataset: str
    context: list[str]
    cell_types: dict[str, list[str]]

    def for_fate(self, fate: str) -> list[str]:
        return self.cell_types.get(fate_base(fate)) or [fate_base(fate).lower()]


@dataclass
class Pair:
    fate: str
    tf: str
    rank: int = 0
    rho: float | None = None


# ---- PubMed client -----------------------------------------------------------------------
class LiteratureSource(Protocol):
    stats: dict[str, int]

    def aliases(self, symbol: str, organism: str) -> list[str]: ...
    def search(self, query: str, retmax: int) -> tuple[int, list[str]]: ...
    def fetch(self, pmids: list[str]) -> list[Abstract]: ...


@dataclass
class PubMed:
    """NCBI E-utilities client with an on-disk response cache."""

    cache_dir: Path = PUBMED_CACHE
    min_interval: float = 0.34  # NCBI: at most 3 requests/s without an API key
    timeout: float = 30.0
    offline: bool = False  # True: cache only, never touch the network
    stats: dict[str, int] = field(default_factory=lambda: {"network": 0, "cache": 0})
    _last: float = 0.0

    def _get(self, endpoint: str, params: dict[str, Any]) -> str:
        query = urllib.parse.urlencode(sorted(params.items()))
        key = hashlib.sha1(f"{endpoint}?{query}".encode()).hexdigest()
        path = self.cache_dir / f"{key}.txt"
        if path.exists():
            self.stats["cache"] += 1
            return path.read_text()
        if self.offline:
            raise LiteratureError(f"offline and not cached: {endpoint} {params}")
        last_err = ""
        for attempt in range(3):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                with urllib.request.urlopen(
                    f"{EUTILS}{endpoint}?{query}", timeout=self.timeout
                ) as r:
                    text = r.read().decode("utf-8")
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(2.0 * (attempt + 1))
        else:
            raise LiteratureError(f"{endpoint} failed after 3 attempts: {last_err}")
        self.stats["network"] += 1
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return text

    def aliases(self, symbol: str, organism: str) -> list[str]:
        term = f'{symbol}[sym] AND "{ORGANISM.get(organism, organism)}"[orgn]'
        ids = json.loads(self._get("esearch.fcgi", {"db": "gene", "term": term, "retmode": "json"}))
        ids = ids["esearchresult"]["idlist"][:3]
        if not ids:
            return []
        res = json.loads(
            self._get("esummary.fcgi", {"db": "gene", "id": ",".join(ids), "retmode": "json"})
        )["result"]
        for gid in ids:
            rec = res.get(gid, {})
            if rec.get("name", "").lower() == symbol.lower():
                return clean_aliases(symbol, rec.get("otheraliases", ""))
        return []

    def search(self, query: str, retmax: int) -> tuple[int, list[str]]:
        params = {"db": "pubmed", "term": query, "retmax": retmax, "sort": "relevance",
                  "retmode": "json"}  # fmt: skip
        res = json.loads(self._get("esearch.fcgi", params))["esearchresult"]
        return int(res.get("count", 0)), list(res.get("idlist", []))

    def fetch(self, pmids: list[str]) -> list[Abstract]:
        if not pmids:
            return []
        xml = self._get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
        return parse_pubmed_xml(xml)


def clean_aliases(symbol: str, raw: str) -> list[str]:
    """Usable aliases from NCBI Gene's comma-separated list (no accessions, no RIKEN ids)."""
    out: list[str] = []
    for a in (x.strip() for x in raw.split(",")):
        if (
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9.\-]{2,11}", a)
            or re.fullmatch(r"[A-Za-z]{1,3}\d{4,}", a)  # EST / clone accessions
            or "Rik" in a
            or (len(a) < 4 and not re.search(r"\d", a))  # e.g. "Nan": an English word
            or a.lower() == symbol.lower()
            or a.lower() in (o.lower() for o in out)
        ):
            continue
        out.append(a)
    return out[:MAX_ALIASES]


def parse_pubmed_xml(xml: str) -> list[Abstract]:
    root = ET.fromstring(xml)
    out = []
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID") or ""
        title_el = art.find(".//ArticleTitle")
        title = squash("".join(title_el.itertext())) if title_el is not None else ""
        parts = []
        for el in art.findall(".//Abstract/AbstractText"):
            text = squash("".join(el.itertext()))
            label = el.get("Label")
            parts.append(f"{label}: {text}" if label and text else text)
        year = art.findtext(".//PubDate/Year") or (art.findtext(".//PubDate/MedlineDate") or "")[:4]
        body = " ".join(p for p in parts if p)[:MAX_ABSTRACT_CHARS]
        out.append(Abstract(pmid=pmid, title=title, year=year, text=body))
    return out


# ---- helpers ---------------------------------------------------------------------------
def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def fate_base(fate: str) -> str:
    """'Dendritic cell_2' -> 'Dendritic cell' (CellRank numbers split macrostates)."""
    return re.sub(r"_\d+$", "", fate)


def normalize(s: str) -> str:
    """For verbatim-quote matching: Unicode NFKC, lower case, one space, plain quotes."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    s = s.replace("‐", "-").replace("‑", "-").replace("–", "-").replace("−", "-")
    return squash(s).strip(" .\"'")


GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "κ": "kappa"}
GREEK_SUFFIX = {"a": "alpha", "b": "beta", "g": "gamma", "d": "delta", "e": "epsilon"}


def _squeeze(s: str) -> str:
    """Lower case, Greek letters spelled out, letters and digits only (digit-digit
    separators kept as "_"): C/EBPε -> cebpepsilon, Nkx2.2 -> nkx2_2."""
    s = unicodedata.normalize("NFKC", s)
    for g, word in GREEK.items():
        s = s.replace(g, word).replace(g.upper(), word)
    s = re.sub(r"(?<=\d)[^a-z0-9]+(?=\d)", "_", s.lower())  # keep Nkx2-2 apart from Nkx22
    return re.sub(r"[^a-z0-9_]", "", s)


def names_tf(text: str, names: list[str]) -> bool:
    """True if `text` names the TF.

    Plain-word symbols (Rest, Jun) must match in their own or upper case, so that "the
    rest of" does not count. Symbols with a digit or punctuation (Pax4, PU.1) match in
    any case, with or without a letter-digit hyphen, and also when written in protein
    style across 1-3 word pieces: "Hox 2.3" for Hox-2.3, "C/EBPε" for Cebpe, "RAR gamma"
    for Rarg (a final a/b/g/d/e of the symbol read as a Greek letter).
    """
    t = unicodedata.normalize("NFKC", text)
    loose: set[str] = set()
    for n in names:
        if re.search(r"[\d.\-]", n):
            # letter-digit joins may carry a hyphen or not: HCF1 = HCF-1, Pax4 = Pax-4
            core = re.sub(r"(?<=[A-Za-z])-(?=\d)", "", n)
            pat = re.sub(r"(?<=[A-Za-z])(?=\d)", "-?", re.escape(core))
            flags = re.IGNORECASE
            loose.add(_squeeze(n))
        else:
            pat, flags = f"(?:{re.escape(n)}|{re.escape(n.upper())})", 0
        if re.search(rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])", t, flags):
            return True
        if len(n) >= 4 and n[-1] in GREEK_SUFFIX and n[-2].isalpha():
            loose.add(_squeeze(n[:-1]) + GREEK_SUFFIX[n[-1]])
    pieces = re.findall(r"[^\s\-/(),;:\[\]]+", t)
    for i in range(len(pieces)):
        for w in (1, 2, 3):
            if i + w <= len(pieces) and _squeeze("".join(pieces[i : i + w])) in loose:
                return True
    return False


def tiab(terms: list[str]) -> str:
    return " OR ".join(f'"{t}"[tiab]' for t in terms)


def build_query(names: list[str], cell_terms: list[str], context: list[str] | None) -> str:
    q = f"({tiab(names)}) AND ({tiab(cell_terms)})"
    return f"{q} AND ({tiab(context)})" if context else q


def load_terms(dataset: str, knowledge_dir: Path | None = None) -> SearchTerms:
    import yaml

    from grn_agent.config import KNOWLEDGE_DIR

    path = (knowledge_dir or KNOWLEDGE_DIR) / f"literature_{dataset}.yaml"
    d = yaml.safe_load(path.read_text())
    return SearchTerms(dataset=d["dataset"], context=d["context"], cell_types=d["cell_types"])


def validator(abstracts: list[Abstract], names: list[str]) -> Callable[[LitJudgement], None]:
    """Reject labels whose PMID or quote cannot be found in the abstracts shown."""
    by_id = {a.pmid: a for a in abstracts}

    def check(j: LitJudgement) -> None:
        if j.label == "no_evidence":
            return
        if j.pmid not in by_id:
            raise ValueError(f"pmid {j.pmid!r} is not one of the abstracts shown: {sorted(by_id)}")
        a = by_id[j.pmid]
        q = normalize(j.quote)
        if len(q) < MIN_QUOTE_CHARS:
            raise ValueError("quote is missing or too short; copy one full sentence")
        if q not in normalize(f"{a.title} {a.text}"):
            raise ValueError(
                f"the quote does not appear word for word in PMID {j.pmid}; copy the sentence "
                "exactly as written, or use label no_evidence"
            )
        if not names_tf(j.quote, names):
            raise ValueError(f"the quote does not name the TF ({', '.join(names)})")

    return check


# ---- the check ---------------------------------------------------------------------------
def _prompt(**values: Any) -> tuple[str, str]:
    from string import Template

    text = (PROMPTS_DIR / "literature.md").read_text()
    system, user = text.split("=== USER ===", 1)
    return system.strip(), Template(user.strip()).safe_substitute(values)


def check_pair(
    pair: Pair,
    terms: SearchTerms,
    organism: str,
    source: LiteratureSource,
    llm: BaseLLM,
    log: LogFn,
    alias_cache: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Search, fetch and label one (fate, TF) pair. Never raises on network/LLM failure."""
    cache = alias_cache if alias_cache is not None else {}
    row: dict[str, Any] = {
        "fate": pair.fate, "tf": pair.tf, "rank": pair.rank, "rho": pair.rho,
        "aliases": "", "query": "", "n_hits": 0, "pmids_shown": "", "label": "",
        "pmid": "", "year": "", "title": "", "quote": "", "reason": "", "error": "",
    }  # fmt: skip
    cell_terms = terms.for_fate(pair.fate)
    try:
        if pair.tf not in cache:
            cache[pair.tf] = source.aliases(pair.tf, organism)
        names = [pair.tf, *cache[pair.tf]]
        row["aliases"] = ";".join(cache[pair.tf])
        query = build_query(names, cell_terms, terms.context)
        n_hits, pmids = source.search(query, MAX_ABSTRACTS)
        if n_hits == 0:  # fall back to TF AND cell type, without the context words
            query = build_query(names, cell_terms, None)
            n_hits, pmids = source.search(query, MAX_ABSTRACTS)
        abstracts = [a for a in source.fetch(pmids) if a.text or a.title]
    except (LiteratureError, ValueError, KeyError, ET.ParseError) as exc:
        row.update(label="search_failed", error=str(exc)[:300])
        log({"event": "literature_pair", **{k: row[k] for k in ("fate", "tf", "label", "error")}})
        return row
    row.update(query=query, n_hits=n_hits, pmids_shown=";".join(a.pmid for a in abstracts))
    if not abstracts:
        row.update(label="no_evidence", reason="no PubMed abstract matched the search")
    else:
        shown = "\n\n".join(
            f"[PMID {a.pmid}] ({a.year}) {a.title}\n{a.text or '(no abstract)'}" for a in abstracts
        )
        system, user = _prompt(
            tf=pair.tf,
            aliases=", ".join(cache[pair.tf]) or "none",
            fate=fate_base(pair.fate),
            cell_terms=", ".join(cell_terms),
            abstracts=shown,
        )
        try:
            j = llm.structured(
                "literature",
                system,
                user,
                LitJudgement,
                validate=validator(abstracts, names),
                context={"fate": pair.fate, "tf": pair.tf},
            )
            a = next((x for x in abstracts if x.pmid == j.pmid), None)
            row.update(label=j.label, reason=j.reason)
            if j.label != "no_evidence" and a is not None:
                row.update(pmid=a.pmid, year=a.year, title=a.title, quote=squash(j.quote))
        except LLMError as exc:
            row.update(label="unverified", error=str(exc)[:300])
    log(
        {
            "event": "literature_pair",
            **{k: row[k] for k in ("fate", "tf", "n_hits", "pmids_shown", "label", "pmid")},
        }
    )
    return row


def run_check(
    pairs: list[Pair],
    terms: SearchTerms,
    organism: str,
    source: LiteratureSource,
    llm: BaseLLM,
    log: LogFn,
) -> list[dict[str, Any]]:
    aliases: dict[str, list[str]] = {}
    return [check_pair(p, terms, organism, source, llm, log, aliases) for p in pairs]


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {k: 0 for k in (*LABELS, "unverified", "search_failed")}
    for r in rows:
        out[r["label"]] = out.get(r["label"], 0) + 1
    return out
