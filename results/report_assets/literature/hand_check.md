# Literature check: hand check of the quoted labels (extra E2)

Checked by reading each quoted sentence (and the LLM's reason where the quote alone
was not enough) for the 54 pairs labelled supports, contradicts or mentioned in
`pairs.csv` (run of `scripts/09_literature_check.py` on 2026-11-13). The question asked
for each pair: does the quoted sentence justify the label for this TF and cell type?

| Label given | n | Correct | Lenient | Wrong |
|---|---|---|---|---|
| supports | 26 | 23 | 3 | 0 |
| contradicts | 2 | 1 | 0 | 1 |
| mentioned | 26 | 19 | 0 | 7 |
| **all** | **54** | **43** | **3** | **8** |

**Lenient supports** (the quote supports a weaker claim than "drives this fate"):
- pancreas Beta / Hcfc1: "HCF-1 ... required for maintaining pancreatic beta-cell
  function": function, not differentiation.
- pancreas Beta / Mnx1: "key role in development of the human pancreas": pancreas, not
  beta cells specifically.
- pancreas Delta / Isl1: the quote is about Ldb1 loss and only compares it with the Isl1
  mutant: indirect.

**Wrong labels:**
- pancreas Epsilon / Neurod1, contradicts: the quote ("an early function of NeuroD1 in
  regulating the specification of alpha, PP and epsilon cells") does not show the
  direction; the contradiction rests on the LLM's reading of the rest of the abstract.
- Missed support, labelled mentioned although the quote states a role: paul15
  Megakaryocyte / Tcf3 ("modulates megakaryocyte development"), Megakaryocyte / Stat6
  ("megakaryocyte differentiation by STAT6 pathway"), Megakaryocyte / Ets1
  ("megakaryopoiesis-essential proteins, including ERG and ETS1"), pancreas Beta / Pdx1
  ("a key insulin transcription factor").
- Mentioned although the quote does not name the cell type (should be no evidence):
  pancreas Epsilon / Isl1 (quote about beta cells), paul15 Basophil / Nfkb1 (network
  pharmacology), paul15 Monocyte / Hmga2 (HSC to CMP).

**Reading:** no "supports" label was false; the errors lean towards under-calling
(4 missed supports) and towards "mentioned" where "no evidence" fits (3). For a report
this is the safe direction: a TF is not wrongly presented as literature-backed. The
verbatim-quote check guarantees that each quote exists in the cited abstract; it does
not guarantee that the label is right, which is why this hand check is needed.

The 29 "no evidence" labels were not all re-read: 18 had zero PubMed hits; the 11 with
hits were checked from the LLM's reason and none named a relevant TF-cell type
statement. One alias was ambiguous (Nr2c2 alias TAK1 is also a kinase name); the LLM
labelled that pair no evidence.
