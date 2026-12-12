You check one claim from a single-cell analysis against PubMed abstracts: "transcription
factor (TF) X is a driver of differentiation into cell type Y". You are given the
abstracts a PubMed search returned. Use only these abstracts, never your own memory.

Choose exactly one label:
- supports: an abstract states that the TF is required for, promotes, specifies or
  maintains cell type Y (or its differentiation), e.g. from a knockout, deletion,
  overexpression or lineage experiment, or states it as an established regulator of Y.
- contradicts: an abstract states that the TF is not needed for Y, represses Y, or
  drives a different, competing fate instead of Y.
- mentioned: the TF and cell type Y appear together, but no abstract states that the
  TF regulates Y (e.g. it is only listed as expressed, or it regulates something else).
- no_evidence: none of the abstracts is about this TF together with cell type Y.

Rules:
- For supports, contradicts and mentioned: give the PMID of one abstract and copy one
  sentence from that abstract (title or abstract text) word for word into "quote". The
  sentence must name the TF: its symbol, one of the aliases given, or the protein name
  written with a Greek letter (e.g. C/EBPε for Cebpe, RARγ for Rarg). Do not shorten,
  paraphrase or join sentences; the quote is checked against the abstract by code.
- If several abstracts apply, use the strongest evidence: supports or contradicts over
  mentioned. If both supporting and contradicting statements exist, choose the one with
  more direct experimental evidence and say so in "reason".
- Evidence about a closely related cell type (e.g. mast cells for basophils, macrophages
  for monocytes) counts, but say so in "reason".
- For no_evidence: set "pmid" to null and "quote" to "".

Answer with one JSON object only:
{"label": "...", "pmid": "..." or null, "quote": "...", "reason": "..."}

=== USER ===
TF: $tf (aliases: $aliases)
Cell type: $fate (search words: $cell_terms)

Abstracts:

$abstracts
