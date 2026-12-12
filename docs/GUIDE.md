# Guide to the GRN-Trajectory Agent

A guide for readers who are new to the project. No biology or AI-agent background is
needed. Read "Start here" first; sections 1-6 then go deeper and can be read in any
order. The design decisions and full results are in the
[project report](report/GRN_Trajectory_Agent_Report.pdf).

| I want to... | Go to |
|---|---|
| understand the idea in five minutes | [Start here](#start-here) |
| run it | [Run it yourself](#run-it-yourself) |
| learn the biology | [1. The biology in one page](#1-the-biology-in-one-page) |
| look up a term | [2. Glossary](#2-glossary-of-analysis-terms) |
| know what each tool does | [3. The tools](#3-the-tools-srcgrn_agenttools-and-why-each-is-there) |
| understand the agent loop and its checks | [4. How the agent works](#4-how-the-agent-works) |
| read a figure | [5. How to read the figures](#5-how-to-read-the-figures) |
| see how well it works | [6. The experiment](#6-the-experiment) |

---

## Start here

### What this project does

Young, unspecialised cells turn into specialised ones, such as the insulin-producing
cells of the pancreas. Biologists can measure which genes are active in thousands of
single cells during this process, but working out the story from that data takes a long
chain of analysis steps. Each step has settings, and one bad setting can quietly make
every later result wrong.

This project is an AI agent that runs that chain and **checks its own work**. When a
result looks wrong, it works out the likely cause, changes a setting and tries again.

- **Input:** one single-cell dataset (an `.h5ad` file: a table of cells x genes).
- **Output:** a written report with figures and tables that answers two questions:
  where do the cell types branch apart, and which control genes (transcription factors,
  TFs) are linked to each branch? Every number in the report should point to the
  figure, table or metric it came from.

The language model never sees the raw data. It chooses settings and interprets short
summaries; ordinary, tested Python code does the calculations.

### One run from start to finish

This is a real recorded run on the pancreas dataset. To test the agent, a mistake was
planted on purpose: the analysis was told that development starts at **Beta** cells,
which are actually an end point. The agent was not told about this.

1. **Plan.** The agent reads a summary of the dataset (3,696 cells) and a list of
   textbook marker genes. It plans 11 steps and correctly picks Ductal cells as the
   starting point.
2. **Prepare the data.** It filters, groups and names the cells. All seven expected
   cell types are found, and every check passes.

   ![Cells coloured by cell type](../results/report_assets/example_runs/pancreas_wrong_root__20261112-194735_pancreas_exp_C3_wrong_root_r1/figures/umap_cell_type.png)

   *Each dot is one cell, and similar cells are close together. Development runs from
   Ductal (left) over the arch to the hormone-producing cells (right).*
3. **The planted mistake.** The next step orders the cells from early to late, but its
   starting point has been switched to Beta.
4. **The check fails.** If the order is right, signs of immature cells should fade over
   time. Here they get stronger (correlation +0.80, it should be below 0), so the
   check reports that the order looks reversed.
5. **Diagnosis and fix.** The language model reads the failed check and concludes that
   Beta is an end point, "so pseudotime runs backwards". It asks for the step again,
   starting from Ductal.
6. **The check passes.** The correlation is now -0.79.

   | Before: starts at Beta (wrong) | After: starts at Ductal (fixed) |
   |---|---|
   | ![Reversed order](../results/report_assets/example_runs/pancreas_wrong_root__20261112-194735_pancreas_exp_C3_wrong_root_r1/figures/umap_pseudotime.png) | ![Corrected order](../results/report_assets/example_runs/pancreas_wrong_root__20261112-194735_pancreas_exp_C3_wrong_root_r1/figures/umap_pseudotime-2.png) |

   *Dark = early, yellow = late.*
7. **A second problem, not planted.** The next step looks for the end points. It misses
   Delta and Epsilon cells and wrongly calls Ductal an end point. The check catches
   this too, and the agent corrects it on the second try.
8. **Report.** The agent finds the branch points, ranks the TFs for each branch and
   writes the report, including a log of both corrections.

The run took about two minutes, 17 language-model calls and at most $0.012. You can
read [the full report](../results/report_assets/example_runs/pancreas_wrong_root__20261112-194735_pancreas_exp_C3_wrong_root_r1/report.md) it wrote.

**What to keep in mind:** the TFs in the report are *linked* to a branch, not proven to
cause it, and many of them have no support in the literature. Treat them as candidates
to look into (see [Limitations](../README.md#limitations-and-scope)).

### Run it yourself

You need Linux (developed on WSL2 Ubuntu), conda, at least 7 GB of memory and a
[DeepSeek](https://platform.deepseek.com) API key. A pancreas run costs about one cent.
Run these from the project folder:

```bash
conda env create -f environment.yml
conda activate grnagent
cp .env.example .env              # then open .env and paste your API key
python scripts/00_check_env.py    # checks packages, memory, API key and data
python scripts/01_download_data.py
python app/app.py                 # then open http://127.0.0.1:7860
```

On the first setup, `00_check_env.py` may report missing datasets; run it again after
the download.

In the app, choose **Pancreas** as the dataset and **Wrong Starting Cell** under Fault
Injection, then click **Run**. You will see the story above happen live. The details
can differ a little, because language models do not always answer identically.

- **Live mode** calls the language model. **Replay mode** repeats one of your own
  recorded runs without any API calls, so it needs at least one earlier live run.
- To use the command line instead:
  `python scripts/03_run_agent.py --dataset pancreas --inject wrong_root`
- Each run gets its own folder in `runs/`. Open `report.md` there first, then
  `figures/`. `trace.jsonl` records every step and decision.
- To use a free local model instead of DeepSeek, see the
  [README](../README.md#quickstart).

### Where things are

| Folder | What is in it |
|---|---|
| `src/grn_agent/` | The agent. `agents/` = the roles, `tools/` = the analysis steps, `checks/` = the self-checks, `prompts/` = the instructions given to the language model, `graph.py` = how it all connects |
| `app/` | The demo web app |
| `scripts/` | Commands to run, numbered roughly in order of use |
| `knowledge/` | Textbook marker genes and search words the agent may read |
| `eval/` | The correct answers, used only for scoring; the agent must never read it |
| `results/` | Final tables and figures of the experiments |
| `results_rerun/` | Summary of a full repeat of the experiment |
| `docs/` | This guide, the architecture diagram and the full project report (PDF, with the bibliography) |
| `ollama/` | Settings for running with a local model |
| `tests/` | Automated tests (`pytest -q`) |
| `data/`, `runs/` | Downloaded data and saved runs; created on your machine, not on GitHub |

To read the code, start with `src/grn_agent/graph.py`, then `agents/evaluator.py` and
`checks/__init__.py`: together they are the self-correcting loop.

### Short names used in this project

| Name | Meaning |
|---|---|
| C1 | Fixed pipeline: default settings, no language model, no checks |
| C2 | The language model plans once; checks run, but nobody acts on them |
| C3 | The full agent, with DeepSeek |
| C4, C5 | The full agent with a local model (qwen2.5 7B and 3B) |
| E1 | Extra: local models |
| E2 | Extra: look up the TFs in PubMed (`--literature`) |
| E3 | Extra: compare with another method, SCENIC |
| E4 | Extra: what happens if the cell order is reversed |
| E5 | Extra: let the agent write its own analysis code in a sandbox (`--code`) |
| E6, E7 | Future work: a third dataset, and simulated gene knockouts |
| `clean` | A run with no planted mistake |
| `wrong_root`, `bad_resolution`, `harsh_qc` | Planted mistakes: wrong starting cells, too few clusters, too strict filtering |

---

## 1. The biology in one page

**Single-cell RNA sequencing (scRNA-seq).** Measures, for each of thousands of
individual cells, how many RNA molecules of each gene were captured. The result is a
cells x genes table of counts. Cells of the same type have similar profiles.

**Differentiation.** Immature cells (progenitors) become specialised cells (terminal
cell types) through intermediate states. A dataset taken at one time point contains
cells at every stage at once, so the order of stages has to be inferred.

**Lineage, branch point, terminal state.** A lineage is a path from progenitor to one
terminal type. Where one progenitor population can still become several types, the
lineages *branch*. A terminal state is an end point (for example a beta cell).

**Transcription factor (TF).** A protein that binds DNA and switches target genes on
or off. TFs that push cells towards one fate are called *drivers* of that branch
(for example Gata1 for red blood cells).

**Gene regulatory network (GRN).** A directed graph: TF -> target gene, with sign
(+1 activation, -1 repression). CollecTRI is a curated collection of such
interactions from the literature.

**The two datasets.**
- *pancreas* (mouse embryo, day 15.5): ductal cells -> Ngn3-low and Ngn3-high
  endocrine progenitors -> pre-endocrine cells -> four hormone-producing types:
  alpha (glucagon), beta (insulin), delta (somatostatin), epsilon (ghrelin). It has
  spliced and unspliced counts, so RNA velocity can be used.
- *paul15* (mouse bone marrow): myeloid progenitors that split into the
  erythroid/megakaryocyte side and the myeloid side (monocytes, neutrophils,
  basophils, dendritic cells). No spliced/unspliced counts, so velocity is not
  possible.

---

## 2. Glossary of analysis terms

| Term | Meaning in one or two sentences |
|---|---|
| QC (quality control) | Remove cells with too few detected genes (empty or broken droplets) or too many mitochondrial reads (dying cells), and genes seen in almost no cells. |
| Normalisation, log1p | Scale each cell to the same total count, then take log(1 + x), so deep and shallow cells are comparable. |
| HVG | Highly variable genes: the ~2,000 genes that vary most between cells and carry most of the biological signal. |
| PCA | Compresses the HVG matrix into ~30 principal components that keep most of the variation. |
| kNN graph | Each cell is linked to its k most similar cells in PCA space; most later steps work on this graph. |
| UMAP | A 2-D picture of the kNN graph for plotting. Distances in UMAP are only roughly meaningful. |
| Leiden clustering | Splits the kNN graph into groups of densely connected cells. The *resolution* parameter sets how many groups: higher -> more, smaller clusters. |
| Silhouette | How well separated clusters are, from -1 to 1. |
| Marker genes | Genes typical of one cell type (Ins1 for beta cells). Used to name clusters. |
| Marker score | Average expression of a marker set minus a random background gene set (scanpy `score_genes`). |
| Pseudotime | A number per cell from 0 to 1: how far along differentiation it is. |
| Root | The starting population for pseudotime. If you choose a terminal type as root, time runs backwards. |
| DPT | Diffusion pseudotime: distance from the root along a random walk on the kNN graph. |
| RNA velocity | Newly made RNA is unspliced; mature RNA is spliced. The ratio tells whether a gene is going up or down, which gives each cell a direction of change (scVelo). |
| Kernel (CellRank) | A cell-to-cell transition matrix: where a cell is likely to go next. The velocity kernel uses RNA velocity; the pseudotime kernel only allows moves to later pseudotime. |
| Macrostate (GPCCA) | A group of cells where the random walk lingers. Some macrostates are terminal states, others are intermediate. |
| Fate probability | For each cell and terminal state: the probability that a random walk from that cell ends in that terminal state. |
| Fate entropy | How undecided a cell is between fates (0 = committed, 1 = all fates equally likely). |
| TF activity (ULM) | decoupler fits, per cell and TF, a linear model of expression of the TF's CollecTRI targets; the t-value is the TF's activity. A TF can get an activity score even when its own gene is not measured (Spi1 in paul15). |
| Driver TF | Here: a TF whose activity correlates (Spearman rho) with the fate probability of one branch, with a false-discovery-rate correction. |
| FDR (Benjamini-Hochberg) | Corrects p-values for testing hundreds of TFs at once. |
| PageRank, betweenness | Network importance. PageRank on reversed edges ranks TFs that regulate many well-connected targets; betweenness counts how often a node lies on shortest paths. |
| ARI, NMI | Agreement between found clusters and true labels (1 = identical, 0 = random). |

---

## 3. The tools (src/grn_agent/tools/) and why each is there

Every tool takes validated parameters, works on the AnnData object in memory, and
returns a small JSON summary plus artifact files with ids like `fig:umap_leiden`.

| # | Tool | What it does | Why it is needed |
|---|---|---|---|
| 1 | `load_dataset` | Reads the .h5ad and keeps only counts (+ spliced/unspliced). Removes labels, embeddings and the root cell stored in the file. | The raw files contain the answers; removing them keeps the evaluation honest. |
| 2 | `qc_filter` | Filters cells and genes; reports how many cells of each marker-defined population were lost. | Bad cells distort everything later; the population report lets the evaluator see if a rare type was wiped out. |
| 3 | `normalize_hvg` | Normalisation, log1p, 2,000 HVGs. | Standard preprocessing. |
| 4 | `embed` | PCA, kNN graph, UMAP. | The graph is the basis for clustering, pseudotime and fates. |
| 5 | `cluster_leiden` | Leiden clusters, silhouette. | Cell groups to annotate. |
| 6 | `annotate_markers` | Scores each marker set from `knowledge/` and names each cluster by its best-scoring cell type; computes progenitor and terminal marker scores per cell. | Gives cell-type names, and the marker scores are the independent evidence for the direction check. |
| 7 | `compute_pseudotime` | DPT from a root, or scVelo velocity pseudotime. Reports rho(pseudotime, progenitor score) and rho(pseudotime, terminal score). | Orders cells in time; the two rhos reveal a reversed trajectory. |
| 8 | `compute_fates` | CellRank 2: kernel, GPCCA macrostates, terminal states, fate probabilities. | Finds the branches and how committed each cell is. |
| 9 | `find_branch_points` | For each pair of fates, the cell type where both are still likely; fate entropy. | Answers "where do lineages branch?". |
| 10 | `tf_activity` | decoupler ULM with CollecTRI (mouse). | TF activity instead of TF expression: more robust and works for TFs with low or missing expression. |
| 11 | `tf_drivers` | Spearman rho between each TF's activity and each fate probability, BH-FDR. | Answers "which TFs drive each branch?". |
| 12 | `grn_centrality` | TF -> target subnetwork of the top drivers; PageRank, betweenness, degree; GraphML export. | Shows how the drivers regulate each other; Cytoscape figure. |

---

## 4. How the agent works

```
START -> planner -> executor -> evaluator --pass, more steps--> executor
                                          --fail: retry this step with new parameters--> executor
                                          --fail, cause upstream: revisit an earlier step--> executor
                                          --done or limits reached--> [code analyst] -> [literature] -> reporter -> END
```

The steps in [brackets] are optional: the code analyst runs only with `--code`, the
literature check only with `--literature`. Without them the evaluator hands over
directly to the reporter.

- **State.** A JSON dictionary (plan, parameters per step, latest results, retry
  counters, history). LangGraph saves it to `checkpoints.sqlite` after every node.
  The AnnData object stays outside the state, in the run context.
- **Planner.** Gets the dataset summary (from `load_dataset`), the marker file and
  the tool schemas. Returns parameters for all 11 analysis steps in a fixed order,
  plus the root cell type and the expected terminal states. Invalid plans are sent
  back with the error message (up to 2 times).
- **Executor.** For the current step, the LLM is offered only that step's tool and
  must call it with arguments. Arguments are validated; parameters changed by the
  evaluator are binding. Fault injection (experiments, demo) happens here, on the
  first execution only, without telling the LLM.
- **Evaluator.** First the deterministic checks (`checks/__init__.py`, thresholds in
  `checks/thresholds.yaml`):

  | Step | Check |
  |---|---|
  | QC | 60-100% of cells kept; no marker-defined population removed entirely |
  | Clustering | 4-40 clusters; silhouette >= 0.05 (tiny clusters: note only) |
  | Annotation | every common cell type from the marker file names a cluster; marker separation >= 0.5 |
  | Pseudotime | rho(pseudotime, progenitor score) < 0 and rho(pseudotime, terminal score) > 0 |
  | Fates | >= 2 terminal states; every expected terminal type found; no progenitor/intermediate called terminal; fate entropy <= 0.85 |
  | TF activity | >= 50 TFs scored |
  | TF drivers | >= 3 significant drivers per fate, otherwise flagged weak (no retry) |

  If a check fails, the LLM receives the failures, metrics, parameters, the full
  history of earlier attempts and the marker roles, and returns a verdict: `retry`
  (same step, new parameters), `revisit` (earlier step), or `accept_weak`. The
  verdict is rejected and re-asked if it targets a later step, uses unknown
  parameter names or out-of-bounds values, changes nothing, repeats a configuration
  that already ran, or targets a step that has used its 3 retries. After 3 retries a
  step is accepted as weak; after 8 retries in a run the reporter is called.
- **Reporter.** The LLM writes the narrative from the structured results. Code inserts
  the driver-TF table and the evaluator log, and checks that every line with a number
  cites an artifact id (one repair pass if not).
- **Code analyst (optional, extra E5).** Only with `--code` (or the checkbox in the
  app). After the main analysis, the LLM answers three follow-up questions by writing
  Python, which runs in a sandbox (bubblewrap) with no network and no access to the
  project files. Code checks every output and allows at most 3 attempts per question.
  Without bubblewrap this step is skipped.
- **Literature (optional, extra E2).** Only with `--literature` (or the checkbox in
  the app). For the top 5 TFs per fate it looks up the TF's other names in NCBI Gene
  (Spi1 is also called PU.1), searches PubMed titles and abstracts for the TF + words
  for the cell type (`knowledge/literature_<dataset>.yaml`) + a development word, and
  shows the top 5 abstracts to the LLM. The LLM answers supports / contradicts /
  mentioned / no_evidence with a PMID and one copied sentence. Code accepts the answer
  only if that sentence is really in that abstract and names the TF; otherwise it asks
  again (2 times) and then stores "unverified". The reporter gets a code-made evidence
  table with PubMed links and may mention literature support only for "supports"
  pairs. PubMed answers are cached in `data/pubmed_cache/`, so replays work offline.

---

## 5. How to read the figures

**Per run (`runs/<id>/figures/`)**
- `umap_leiden`, `umap_cell_type`: clusters and their marker-based names. In pancreas
  you should see Ductal on one side, a bridge of endocrine progenitors, then the four
  hormone types at the other end.
- `heatmap_cluster_markers`: rows are clusters, columns marker sets; each cluster
  should have one clearly red column.
- `velocity_stream` (pancreas only): arrows show the direction of change; they should
  flow from Ductal towards the hormone types. The swirl inside Ductal is the cell cycle.
- `umap_pseudotime`: dark (0) at the root, yellow (1) at the end states.
- `umap_macrostates`, `umap_fate_probs`: one panel per terminal state; yellow cells are
  likely to end there. Progenitors show intermediate values for several fates.
- `umap_fate_entropy`: bright = undecided cells, i.e. where branching happens.
- `heatmap_tf_drivers`: top driver TFs (rows) by cell type (columns, in pseudotime
  order), z-scored per TF. A good driver lights up along its branch.
- `grn_tf_network`: driver TFs coloured by branch, size = PageRank, red edges =
  activation, dark edges = repression.

**Experiment (`results/figures/`)**
- `outcomes`: four ground-truth metrics per dataset (rows) and scenario (x-axis),
  one bar per condition (blue C1, orange C2, green C3). Error bars = sd over 3 repeats.
- `faults`: for each fault, the share of runs where a check flagged it (C2), where C3
  detected it, corrected the faulted parameter, and completed the run.
- `cost`: LLM calls, cost (upper bound at peak price) and time per run.

---

## 6. The experiment

**In short.** The same mistakes were planted in three versions of the system: a fixed
pipeline (C1), a language model that plans once (C2) and the full agent (C3). C2's
checks noticed every mistake, but nothing acted on them, so none was fixed. The full
agent corrected the planted setting every time and finished the whole analysis
successfully in 78% of those runs. Acting on the checks is what makes the difference.

The rest of this section has the details. C1-C5 and E1-E5 are explained in
[Short names](#short-names-used-in-this-project).

- **Conditions.** C1 fixed pipeline (defaults, no LLM, no checks); C2 one-shot LLM
  (planner sets everything once; checks are computed and logged but never acted on);
  C3 full agent. Extra E1: C4 and C5 are the full agent with a local model through
  Ollama (qwen2.5 7B and 3B), same prompts and guardrails, one repeat per scenario.
- **Scenarios** (faults forced on the first execution): `clean`; `wrong_root`
  (pseudotime root = a terminal type: Beta / Erythroid); `bad_resolution` (Leiden 0.1,
  3 clusters); `harsh_qc` (min genes 2,500 / 900, keeps ~45% of cells).
- **Metrics** (`eval/metrics.py`, the only code that reads ground truth): ARI, NMI,
  annotation accuracy, direction correct (rho of pseudotime with the true stage
  order > 0), terminal states recovered (each found terminal state is named by the
  true majority label of its cells), driver recall@k (literature drivers in the top k
  of the branch's ranking; random baseline k / number of TFs), fault detected,
  parameter corrected, recovered, retries, LLM calls, tokens, cost, time.
- **Key results.** Faults detected: C2 100% (not acted on), C3 100%. Faulted
  parameter corrected: C3 18/18. Recovered: C3 78% (pancreas 100%; paul15 wrong_root
  100%, bad_resolution 67%, harsh_qc 0% because of the run retry limit). Terminal
  states recovered on pancreas: C1/C2 50%, C3 100%. Cost per C3 run <= $0.015.
  Driver recall@10: equal on clean data (pancreas 0.11 for C1 and C3; paul15 C1 0.58,
  C3 0.56), better for the agent under `wrong_root` on paul15 (0.61 vs 0.25).
- **Local models (E1).** Detection 100% and faulted parameter corrected 100% for both,
  but recovered only 33% (7B and 3B) against 78% for DeepSeek; about 10 LLM outputs
  per run were rejected by validation (DeepSeek 0.1); runs took 625 s (7B) and 208 s
  (3B) against 107 s; cost $0.
  [Details](../README.md#local-models-extra-e1).
- **Literature check (E2).** `scripts/09_literature_check.py` on the 6 clean C3 runs
  plus the ground-truth driver pairs: 14 of 16 branch-specific known drivers get a
  supporting quote (88%); of the agent's top-5 TFs, the 6 that are known drivers are
  all supported, the other 56 only 6 times (11%). Pancreas Delta and Epsilon: 0 of 10
  supported. Hand check of the 54 quoted labels: 43 correct, 3 lenient, 8 wrong, no
  false "supports". [Details](../README.md#literature-check-extra-e2).
- **SCENIC vs CollecTRI (E3).** pySCENIC (GRNBoost2 + cisTarget motif pruning +
  AUCell, 3 seeds; also a variant without motifs) on the same cells: no clear recall
  winner (full SCENIC is at chance on pancreas), more literature-backed top drivers on
  paul15 (47% full, 53% no motifs, vs 23%), up to 190x slower, up to 5.8 GB, top
  drivers change between seeds. [Details](../README.md#scenic-vs-collectri-extra-e3).
- **Counterfactual check (E4).** Reversing the trajectory of the 6 clean runs: the
  agent's direction check fails in 6/6, and CellRank then picks progenitors as end
  states (rejected 6/6). Branch points change on both datasets; driver lists change on
  pancreas (1% shared) but hardly on paul15 (59% shared, ranking rho 0.91). Literature
  recall does not drop under reversal (pancreas 11% -> 20%).
  [Details](../README.md#counterfactual-check-reversed-trajectory-extra-e4).
- **Code analyst (E5).** With `--code` the agent answers three follow-up questions by
  writing Python that runs in a bubblewrap sandbox (no network, no project files, no
  API key). 6 live runs: 17/18 tasks passed; the two fixed tasks passed on the first
  try every time and all 300 checked values match a reference implementation; the open
  question passed 5/6, with every failure a format violation. Two open answers misread
  their own numbers, so passing the check is not the same as being right.
  [Details](../README.md#code-analyst-llm-written-code-in-a-sandbox-extra-e5).
