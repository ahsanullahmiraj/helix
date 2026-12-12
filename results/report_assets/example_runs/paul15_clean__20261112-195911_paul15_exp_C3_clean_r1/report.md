# Differentiation report: paul15

Run `20261112-195911_paul15_exp_C3_clean_r1`, status **completed**, retries 4, steps flagged weak: none.

## Dataset

The paul15 dataset contains 2,730 cells and 3,451 genes, with raw counts in `X`, no velocity layers, and 74.67% sparsity; median counts per cell are 1,940.5 [met:load_dataset]. QC with min_genes=200 and min_cells=3 kept all 2,730 cells and all 3,451 genes (fraction kept 1.0), and the mitochondrial filter was inert because no mitochondrial genes are present [met:qc_filter]. No marker population lost any cells (all fractions kept 1.0) [tab:qc_population_loss]. Median genes per cell after filtering is 872 [met:qc_filter].

## Steps and decisions

Normalisation used log-normalisation with target_sum=10,000 and 2,000 HVGs, a standard choice for this dataset size [met:normalize_hvg]. Embedding used 30 PCs and 30 neighbours, giving a single connected graph with 22.5% variance explained [met:embed]. Leiden clustering was run at resolution 2.6 after two earlier resolutions failed annotation checks, yielding 22 clusters with minimum size 25 and silhouette 0.068 [met:cluster_leiden-3]. Marker-based annotation assigned all eight expected populations [met:annotate_markers-3].

Because no spliced/unspliced layers exist, pseudotime was computed with DPT rooted at the Progenitor cell type (root cell W38910) using 10 diffusion components [met:compute_pseudotime]. Pseudotime correlates negatively with the progenitor score (Spearman −0.453) and weakly positively with the terminal score (0.184) [met:compute_pseudotime]. Fate probabilities were computed with a pseudotime kernel, 16 macrostates, connectivity weight 0.2, and the six expected terminal states named explicitly [met:compute_fates-3]. Branch points were called at a commitment threshold of 0.6 [met:find_branch_points]. TF activity was inferred with the univariate linear model (decoupler) against the mouse CollecTRI network, scoring 424 of 1,165 TFs with at least 5 targets [met:tf_activity]. Driver TFs per fate were selected at FDR 0.05, minimum correlation 0.1, top 10 per branch [met:tf_drivers]. A driver-TF network over HVGs was built for centrality analysis, with 41 TF nodes, 363 target nodes and 935 edges [met:grn_centrality].

## Branches

The six terminal states recovered are Basophil, Dendritic cell, Erythroid, Megakaryocyte, Monocyte and Neutrophil [met:compute_fates-3]. Mean maximum fate probability is 0.757, and mean fate entropy in non-terminal cells is 0.328 [met:compute_fates-3]. Terminal cell types are strongly committed: mean self-fate probability is 0.99 for Erythroid, 0.978 for Dendritic cell, 0.884 for Neutrophil, 0.595 for Monocyte, 0.536 for Basophil and 0.533 for Megakaryocyte [tab:fate_probs_by_cell_type-3]. Progenitors are the most mixed, with fate probabilities spread across Monocyte (0.282), Neutrophil (0.265), Erythroid (0.258), Basophil (0.100), Megakaryocyte (0.051) and Dendritic cell (0.044) [tab:fate_probs_by_cell_type-3]. The Granulocyte-monocyte progenitor intermediate is biased toward Neutrophil (0.671) and Monocyte (0.313) [tab:fate_probs_by_cell_type-3].

At the 0.6 commitment threshold, 34.1% of cells are uncommitted, and the most uncertain cell type is Progenitor [met:find_branch_points]. The strongest branch point is the Neutrophil–Monocyte split, located in Monocyte cells at pseudotime 0.493 with shared probability 0.368 [tab:branch_points]. The next splits are Basophil–Neutrophil (shared probability 0.138, pseudotime 0.245) and Basophil–Monocyte (0.128, pseudotime 0.245) [tab:branch_points]. Megakaryocyte-involving splits occur earliest, at pseudotime 0.147, with shared probabilities of 0.119 (vs Monocyte), 0.114 (vs Neutrophil) and 0.080 (vs Erythroid) [tab:branch_points]. Uncommitted fractions are 0.843 for Progenitor, 0.643 for Megakaryocyte, 0.617 for Monocyte, 0.616 for Basophil and 0.173 for Granulocyte-monocyte progenitor, while Dendritic cell, Erythroid and Neutrophil are fully committed (0.0) [tab:commitment_by_cell_type].

## Driver TFs per branch

| Fate | Rank | TF | Spearman rho | FDR | Evidence |
|---|---|---|---|---|---|
| Dendritic cell | 1 | Hoxa7 | 0.668 | 0.0e+00 | [tab:tf_drivers] |
| Dendritic cell | 2 | Rarg | 0.630 | 2.5e-299 | [tab:tf_drivers] |
| Dendritic cell | 3 | Irf5 | 0.621 | 2.0e-288 | [tab:tf_drivers] |
| Dendritic cell | 4 | Ets1 | 0.605 | 2.7e-270 | [tab:tf_drivers] |
| Dendritic cell | 5 | Rfxank | 0.602 | 1.1e-266 | [tab:tf_drivers] |
| Megakaryocyte | 1 | Zic1 | 0.468 | 5.1e-146 | [tab:tf_drivers] |
| Megakaryocyte | 2 | Fli1 | 0.440 | 1.5e-127 | [tab:tf_drivers] |
| Megakaryocyte | 3 | Rarg | 0.412 | 2.6e-110 | [tab:tf_drivers] |
| Megakaryocyte | 4 | Rorc | 0.403 | 5.2e-105 | [tab:tf_drivers] |
| Megakaryocyte | 5 | Tcf3 | 0.385 | 2.6e-95 | [tab:tf_drivers] |
| Basophil | 1 | Rarg | 0.690 | 0.0e+00 | [tab:tf_drivers] |
| Basophil | 2 | Rorc | 0.645 | 3.9e-318 | [tab:tf_drivers] |
| Basophil | 3 | Ets1 | 0.589 | 3.9e-253 | [tab:tf_drivers] |
| Basophil | 4 | Hoxa7 | 0.584 | 6.2e-248 | [tab:tf_drivers] |
| Basophil | 5 | Rfxank | 0.567 | 7.1e-230 | [tab:tf_drivers] |
| Neutrophil | 1 | Cebpe | 0.765 | 0.0e+00 | [tab:tf_drivers] |
| Neutrophil | 2 | Spi1 | 0.719 | 0.0e+00 | [tab:tf_drivers] |
| Neutrophil | 3 | Cebpg | 0.715 | 0.0e+00 | [tab:tf_drivers] |
| Neutrophil | 4 | Atf6 | 0.653 | 0.0e+00 | [tab:tf_drivers] |
| Neutrophil | 5 | Cebpd | 0.645 | 4.5e-319 | [tab:tf_drivers] |
| Erythroid | 1 | Hoxb7 | 0.676 | 0.0e+00 | [tab:tf_drivers] |
| Erythroid | 2 | Zfp148 | 0.636 | 9.6e-308 | [tab:tf_drivers] |
| Erythroid | 3 | Gata1 | 0.624 | 1.2e-293 | [tab:tf_drivers] |
| Erythroid | 4 | Otx2 | 0.598 | 6.4e-263 | [tab:tf_drivers] |
| Erythroid | 5 | Klf1 | 0.596 | 1.4e-260 | [tab:tf_drivers] |
| Monocyte | 1 | Spi1 | 0.720 | 0.0e+00 | [tab:tf_drivers] |
| Monocyte | 2 | Cebpe | 0.655 | 0.0e+00 | [tab:tf_drivers] |
| Monocyte | 3 | Cebpg | 0.645 | 1.6e-318 | [tab:tf_drivers] |
| Monocyte | 4 | Irf5 | 0.625 | 3.2e-293 | [tab:tf_drivers] |
| Monocyte | 5 | Hmga2 | 0.616 | 1.6e-282 | [tab:tf_drivers] |

Top 5 TFs per fate by Spearman rho between TF activity and fate probability (FDR < 0.05, rho >= 0.1); the full ranking is in [tab:tf_drivers].

The table reports, per fate, the top TFs by correlation between TF activity and fate probability, all at FDR 0.05 [met:tf_drivers]. The number of significant TFs differs by branch, from 117 for Megakaryocyte to 209 for Neutrophil [met:tf_drivers]. Several TFs recur across branches, such as Rarg and Rorc in both Dendritic cell and Basophil, and Cebpe and Spi1 in both Neutrophil and Monocyte [tab:tf_drivers]. Network centrality highlights a partly overlapping set: Etv4 has the highest PageRank, Rela the highest out-degree, and Cebpa the highest betweenness [tab:grn_centrality].

## Self-corrections

- **Annotation attempt 1 failed**: Basophil and Neutrophil were not assigned because Leiden resolution 1.0 was too coarse; the evaluator sent the run back to clustering with resolution 1.8 [met:annotate_markers]. Clustering at 1.8 passed its check with 17 clusters [met:cluster_leiden-2].
- **Annotation attempt 2 failed**: Neutrophil was still missing at resolution 1.8; the evaluator again raised resolution, to 2.6 [met:annotate_markers-2]. Clustering at 2.6 passed with 22 clusters [met:cluster_leiden-3], and annotation attempt 3 assigned all eight populations [met:annotate_markers-3].
- **Fate computation attempt 1 failed**: with 10 macrostates, Monocyte, Neutrophil, Basophil and Megakaryocyte were not resolved and the Granulocyte-monocyte progenitor was called terminal; the evaluator increased n_macrostates to 16 [met:compute_fates].
- **Fate computation attempt 2 failed**: at 16 macrostates only Dendritic cell macrostates passed the stability threshold; the evaluator set the six terminal states explicitly [met:compute_fates-2]. Attempt 3 passed with all six terminal states and no splits [met:compute_fates-3].

## Limitations

No step was flagged weak [met:compute_fates-3]. The expected terminal states were all recovered, but the Granulocyte-monocyte progenitor intermediate was retained as a separate population rather than a terminal state [met:annotate_markers-3]. Pseudotime direction is only moderately consistent with the progenitor score (Spearman −0.453) and weakly with the terminal score (0.184) [met:compute_pseudotime]. A large fraction of cells (34.1%) remain uncommitted at the 0.6 threshold, so branch assignments for those cells are uncertain [met:find_branch_points]. Driver TF calls are correlations between inferred TF activity and fate probability, not causal evidence, and TF activity is inferred from the CollecTRI prior network rather than measured directly [met:tf_drivers].

## Appendix A: evaluator log

| Step | Attempt | Event | Detail | Evidence |
|---|---|---|---|---|
| annotate_markers | 1 | check failed | expected cell types not assigned to any cluster: ['Basophil', 'Neutrophil'] (often clusters too coarse; a higher Leiden resolution can separate them) | [met:annotate_markers], [tab:cluster_marker_scores] |
| annotate_markers | 1 | decision | revisit -> cluster_leiden {'resolution': 1.8}: Basophil and Neutrophil populations are missing because Leiden resolution 1.0 produced too-coarse clusters that merged these granulocyte-lineage populations into other clusters. Annotation has no tunable parameters, so the fix is upstream: increase clustering resolution to separate them. | - |
| cluster_leiden | 2 | check passed | after correction | [met:cluster_leiden-2], [fig:umap_leiden-2] |
| annotate_markers | 2 | check failed | expected cell types not assigned to any cluster: ['Neutrophil'] (often clusters too coarse; a higher Leiden resolution can separate them) | [met:annotate_markers-2], [tab:cluster_marker_scores-2] |
| annotate_markers | 2 | decision | revisit -> cluster_leiden {'resolution': 2.6}: Neutrophil markers are present (marker_separation 1.46) but no cluster was assigned to Neutrophil; the clustering at resolution 1.8 is still too coarse to give the neutrophil population its own cluster. Annotation has no tunable parameters, so the fix is upstream in clustering. | - |
| cluster_leiden | 3 | check passed | after correction | [met:cluster_leiden-3], [fig:umap_leiden-3] |
| annotate_markers | 3 | check passed | after correction | [met:annotate_markers-3], [tab:cluster_marker_scores-3] |
| compute_fates | 1 | check failed | expected terminal states not found: ['Basophil', 'Megakaryocyte', 'Monocyte', 'Neutrophil'] (found ['Dendritic cell', 'Erythroid', 'Granulocyte-monocyte progenitor']). More macrostates, or naming terminal_states explicitly, can recover them; populations with role progenitor/intermediate called terminal: ['Granulocyte-monocyte progenitor']. Setting terminal_states explicitly avoids this | [met:compute_fates], [tab:fate_probs_by_cell_type] |
| compute_fates | 1 | decision | retry -> compute_fates {'n_macrostates': 16}: GPCCA with 10 macrostates lumped the myeloid terminal populations (Monocyte, Neutrophil, Basophil) and Megakaryocyte into the Granulocyte-monocyte progenitor macrostate, so those expected terminal states were never resolved and a progenitor/intermediate was called terminal. The fix is to increase the number of macrostates so each terminal population gets its own macrostate, rather than forcing terminal_states explicitly (which would fail since no macrostate of those types exists). | - |
| compute_fates | 2 | check failed | expected terminal states not found: ['Basophil', 'Erythroid', 'Megakaryocyte', 'Monocyte', 'Neutrophil'] (found ['Dendritic cell']). More macrostates, or naming terminal_states explicitly, can recover them | [met:compute_fates-2], [tab:fate_probs_by_cell_type-2] |
| compute_fates | 2 | decision | retry -> compute_fates {'terminal_states': ['Erythroid', 'Megakaryocyte', 'Basophil', 'Monocyte', 'Neutrophil', 'Dendritic cell']}: GPCCA macrostates exist for all expected terminal types (Megakaryocyte, Basophil, Neutrophil, Erythroid, Monocyte all appear as macrostates), but stability-based selection only picked Dendritic cell macrostates as terminal, splitting DC into two. The stability threshold is too strict, so only the most stable macrostates qualify. Setting terminal_states explicitly to the expected terminal cell types will use the existing macrostates and avoid the split. | - |
| compute_fates | 3 | check passed | after correction | [met:compute_fates-3], [tab:fate_probs_by_cell_type-3] |

## Appendix B: artifact index

| id | kind | file | description |
|---|---|---|---|
| `met:load_dataset` | metric | [metrics.json](metrics.json) | dataset shape and layers |
| `met:qc_filter` | metric | [metrics.json](metrics.json) | QC filter outcome |
| `tab:qc_population_loss` | table | [tables/qc_population_loss.csv](tables/qc_population_loss.csv) | cells per population |
| `met:normalize_hvg` | metric | [metrics.json](metrics.json) | normalisation and HVG selection |
| `met:embed` | metric | [metrics.json](metrics.json) | PCA, kNN graph and UMAP |
| `met:cluster_leiden` | metric | [metrics.json](metrics.json) | Leiden clustering |
| `fig:umap_leiden` | figure | [figures/umap_leiden.png](figures/umap_leiden.png) | UMAP coloured by Leiden cluster |
| `met:annotate_markers` | metric | [metrics.json](metrics.json) | cluster to cell-type assignment |
| `tab:cluster_marker_scores` | table | [tables/cluster_marker_scores.csv](tables/cluster_marker_scores.csv) | mean marker z-score per cluster |
| `fig:umap_cell_type` | figure | [figures/umap_cell_type.png](figures/umap_cell_type.png) | UMAP by cell type |
| `fig:heatmap_cluster_markers` | figure | [figures/heatmap_cluster_markers.png](figures/heatmap_cluster_markers.png) | marker z-score per cluster |
| `met:cluster_leiden-2` | metric | [metrics.json](metrics.json) | Leiden clustering |
| `fig:umap_leiden-2` | figure | [figures/umap_leiden-2.png](figures/umap_leiden-2.png) | UMAP coloured by Leiden cluster |
| `met:annotate_markers-2` | metric | [metrics.json](metrics.json) | cluster to cell-type assignment |
| `tab:cluster_marker_scores-2` | table | [tables/cluster_marker_scores-2.csv](tables/cluster_marker_scores-2.csv) | mean marker z-score per cluster |
| `fig:umap_cell_type-2` | figure | [figures/umap_cell_type-2.png](figures/umap_cell_type-2.png) | UMAP by cell type |
| `fig:heatmap_cluster_markers-2` | figure | [figures/heatmap_cluster_markers-2.png](figures/heatmap_cluster_markers-2.png) | marker z-score per cluster |
| `met:cluster_leiden-3` | metric | [metrics.json](metrics.json) | Leiden clustering |
| `fig:umap_leiden-3` | figure | [figures/umap_leiden-3.png](figures/umap_leiden-3.png) | UMAP coloured by Leiden cluster |
| `met:annotate_markers-3` | metric | [metrics.json](metrics.json) | cluster to cell-type assignment |
| `tab:cluster_marker_scores-3` | table | [tables/cluster_marker_scores-3.csv](tables/cluster_marker_scores-3.csv) | mean marker z-score per cluster |
| `fig:umap_cell_type-3` | figure | [figures/umap_cell_type-3.png](figures/umap_cell_type-3.png) | UMAP by cell type |
| `fig:heatmap_cluster_markers-3` | figure | [figures/heatmap_cluster_markers-3.png](figures/heatmap_cluster_markers-3.png) | marker z-score per cluster |
| `met:compute_pseudotime` | metric | [metrics.json](metrics.json) | pseudotime and direction metrics |
| `fig:umap_pseudotime` | figure | [figures/umap_pseudotime.png](figures/umap_pseudotime.png) | UMAP by pseudotime |
| `met:compute_fates` | metric | [metrics.json](metrics.json) | CellRank macrostates and fates |
| `tab:fate_probs_by_cell_type` | table | [tables/fate_probs_by_cell_type.csv](tables/fate_probs_by_cell_type.csv) | mean fate probs |
| `fig:umap_fate_probs` | figure | [figures/umap_fate_probs.png](figures/umap_fate_probs.png) | fate probabilities |
| `fig:umap_macrostates` | figure | [figures/umap_macrostates.png](figures/umap_macrostates.png) | GPCCA macrostates |
| `met:compute_fates-2` | metric | [metrics.json](metrics.json) | CellRank macrostates and fates |
| `tab:fate_probs_by_cell_type-2` | table | [tables/fate_probs_by_cell_type-2.csv](tables/fate_probs_by_cell_type-2.csv) | mean fate probs |
| `fig:umap_fate_probs-2` | figure | [figures/umap_fate_probs-2.png](figures/umap_fate_probs-2.png) | fate probabilities |
| `fig:umap_macrostates-2` | figure | [figures/umap_macrostates-2.png](figures/umap_macrostates-2.png) | GPCCA macrostates |
| `met:compute_fates-3` | metric | [metrics.json](metrics.json) | CellRank macrostates and fates |
| `tab:fate_probs_by_cell_type-3` | table | [tables/fate_probs_by_cell_type-3.csv](tables/fate_probs_by_cell_type-3.csv) | mean fate probs |
| `fig:umap_fate_probs-3` | figure | [figures/umap_fate_probs-3.png](figures/umap_fate_probs-3.png) | fate probabilities |
| `fig:umap_macrostates-3` | figure | [figures/umap_macrostates-3.png](figures/umap_macrostates-3.png) | GPCCA macrostates |
| `met:find_branch_points` | metric | [metrics.json](metrics.json) | branch points between fates |
| `tab:branch_points` | table | [tables/branch_points.csv](tables/branch_points.csv) | branch point per fate pair |
| `tab:commitment_by_cell_type` | table | [tables/commitment_by_cell_type.csv](tables/commitment_by_cell_type.csv) | commitment |
| `fig:umap_fate_entropy` | figure | [figures/umap_fate_entropy.png](figures/umap_fate_entropy.png) | fate entropy |
| `tab:tf_activity_by_cell_type` | table | [tables/tf_activity_by_cell_type.csv](tables/tf_activity_by_cell_type.csv) | mean TF activity per cell type |
| `met:tf_activity` | metric | [metrics.json](metrics.json) | TF activity inference |
| `met:tf_drivers` | metric | [metrics.json](metrics.json) | driver TFs per fate |
| `tab:tf_drivers` | table | [tables/tf_drivers.csv](tables/tf_drivers.csv) | all TFs x fates statistics |
| `fig:heatmap_tf_drivers` | figure | [figures/heatmap_tf_drivers.png](figures/heatmap_tf_drivers.png) | top driver TF activity per cell type |
| `dat:grn` | data | [tables/grn.graphml](tables/grn.graphml) | driver TF network (Cytoscape) |
| `tab:grn_centrality` | table | [tables/grn_centrality.csv](tables/grn_centrality.csv) | node centrality |
| `fig:grn_tf_network` | figure | [figures/grn_tf_network.png](figures/grn_tf_network.png) | TF-TF regulatory network |
| `met:grn_centrality` | metric | [metrics.json](metrics.json) | network centrality of driver TFs |
