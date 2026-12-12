# Differentiation report: pancreas

Run `20261112-194735_pancreas_exp_C3_wrong_root_r1`, status **completed**, retries 2, steps flagged weak: none.

## Dataset

The pancreas dataset contains 3,696 cells and 27,998 genes with spliced and unspliced velocity layers present and raw counts in `X` [met:load_dataset]. Sparsity is 0.9101, median counts per cell are 6,194, and 13 mitochondrial genes are annotated [met:load_dataset]. QC applied min 200 genes, max 20% mitochondrial counts, and min 3 cells per gene, keeping all 3,696 cells (fraction 1.0) and 15,737 genes; median genes per cell after filtering is 2,447 [met:qc_filter]. No marker population lost any cells (all fractions kept = 1.0) [tab:qc_population_loss].

## Steps and decisions

- **Normalization/HVG:** log-normalization to 10,000 counts per cell with 2,000 HVGs, chosen as standard for this dataset size [met:normalize_hvg].
- **Embedding:** 30 PCs and 30 neighbors; variance explained 0.471 and the kNN graph has a single connected component [met:embed].
- **Clustering:** Leiden at resolution 1.0 yielded 16 clusters (sizes 26–470) with silhouette on PCA of 0.173 [met:cluster_leiden] [fig:umap_leiden].
- **Annotation:** clusters were assigned to seven types using the marker file; all expected types were assigned, with marker separation ranging from 1.55 (Ductal) to 4.74 (Delta) [met:annotate_markers] [tab:cluster_marker_scores] [fig:umap_cell_type] [fig:heatmap_cluster_markers].
- **Pseudotime:** velocity pseudotime with Ductal as root (10 diffusion components), because velocity layers are present [met:compute_pseudotime-2] [fig:umap_pseudotime-2] [fig:velocity_stream-2].
- **Fates:** velocity kernel with 8 macrostates and terminal states set explicitly to Alpha, Beta, Delta, Epsilon, connectivity weight 0.2 and stability threshold 0.96 [met:compute_fates-2].
- **Branch points:** commitment threshold 0.6 [met:find_branch_points].
- **TF activity:** univariate linear model (ULM) with minimum 5 targets against the CollecTRI (mouse) network; 686 of 1,165 network TFs scored [met:tf_activity].
- **Driver TFs:** FDR 0.05, top 10 per fate, minimum correlation 0.1 [met:tf_drivers].
- **GRN centrality:** driver-TF network over HVGs with top 10 per fate, ranked by PageRank, out-degree and betweenness [met:grn_centrality] [dat:grn].

## Branches

The four terminal states recovered are Alpha, Beta, Delta and Epsilon [met:compute_fates-2] [fig:umap_macrostates-2]. Median pseudotime rises from Ductal (0.083) through Endocrine progenitor (0.45) and Pre-endocrine (0.685) to the terminals, highest in Delta (0.922) [met:compute_pseudotime-2]. Pseudotime correlates negatively with progenitor score (Spearman −0.794) and positively with terminal score (0.658), and mean velocity confidence is 0.797 across 824 velocity genes [met:compute_pseudotime-2].

Fate probabilities are strongly polarized toward Beta in progenitors and intermediates: Ductal 0.916, Endocrine progenitor 0.906, Pre-endocrine 0.872 [tab:fate_probs_by_cell_type-2] [fig:umap_fate_probs-2]. Terminals are largely self-consistent (Beta 0.995, Alpha 0.878), but Delta splits between Delta (0.537) and Beta (0.446), and Epsilon is diffuse (Epsilon 0.310, Alpha 0.412, Beta 0.273) [tab:fate_probs_by_cell_type-2].

Only 3.8% of cells are uncommitted at threshold 0.6, and the most uncertain type is Epsilon [met:find_branch_points]. Uncommitted fractions are 0.545 for Epsilon and 0.091 for Delta, versus 0.0 for Ductal and Beta [tab:commitment_by_cell_type] [fig:umap_fate_entropy]. The strongest branch point is Alpha-vs-Beta within Epsilon cells (shared probability 0.243, pseudotime 0.809), followed by Delta-vs-Beta within Delta cells (0.126, pseudotime 0.922) [tab:branch_points].

## Driver TFs per branch

| Fate | Rank | TF | Spearman rho | FDR | Evidence |
|---|---|---|---|---|---|
| Delta | 1 | Irf5 | 0.583 | 0.0e+00 | [tab:tf_drivers] |
| Delta | 2 | Kdm5a | 0.524 | 1.5e-257 | [tab:tf_drivers] |
| Delta | 3 | Esrrg | 0.524 | 1.5e-257 | [tab:tf_drivers] |
| Delta | 4 | Bhlha15 | 0.517 | 4.3e-250 | [tab:tf_drivers] |
| Delta | 5 | Etv4 | 0.504 | 1.9e-235 | [tab:tf_drivers] |
| Epsilon | 1 | Irf5 | 0.749 | 0.0e+00 | [tab:tf_drivers] |
| Epsilon | 2 | Etv4 | 0.685 | 0.0e+00 | [tab:tf_drivers] |
| Epsilon | 3 | Esrrg | 0.674 | 0.0e+00 | [tab:tf_drivers] |
| Epsilon | 4 | Rest | 0.654 | 0.0e+00 | [tab:tf_drivers] |
| Epsilon | 5 | Jund | 0.646 | 0.0e+00 | [tab:tf_drivers] |
| Alpha | 1 | Tcf7l2 | 0.319 | 1.8e-86 | [tab:tf_drivers] |
| Alpha | 2 | Smarca5 | 0.311 | 3.1e-82 | [tab:tf_drivers] |
| Alpha | 3 | Runx2 | 0.304 | 2.9e-78 | [tab:tf_drivers] |
| Alpha | 4 | Pitx2 | 0.298 | 4.1e-75 | [tab:tf_drivers] |
| Alpha | 5 | Arx | 0.296 | 5.8e-74 | [tab:tf_drivers] |
| Beta | 1 | Zfp236 | 0.400 | 1.0e-139 | [tab:tf_drivers] |
| Beta | 2 | Klf11 | 0.391 | 4.0e-133 | [tab:tf_drivers] |
| Beta | 3 | Hcfc1 | 0.357 | 2.1e-109 | [tab:tf_drivers] |
| Beta | 4 | Mnx1 | 0.345 | 3.6e-102 | [tab:tf_drivers] |
| Beta | 5 | Snai1 | 0.344 | 1.6e-101 | [tab:tf_drivers] |

Top 5 TFs per fate by Spearman rho between TF activity and fate probability (FDR < 0.05, rho >= 0.1); the full ranking is in [tab:tf_drivers].

The table reports, per fate, the top TFs by correlation with fate probability, all passing FDR 0.05 [tab:tf_drivers] [met:tf_drivers]. The number of significant TFs differs markedly by fate: 302 for Delta, 327 for Epsilon, 127 for Alpha and 125 for Beta [met:tf_drivers]. Network centrality over the driver TFs ranks Hif1a (Epsilon) and Nr0b2 (Alpha) highest by PageRank, while Jun (Alpha) has the largest out-degree (154) and betweenness (0.011) [tab:grn_centrality] [fig:grn_tf_network].

## Self-corrections

- **Pseudotime (attempt 1):** failed because the root resolved to Beta, a terminal type, so pseudotime ran backwards (progenitor rho = 0.80, terminal rho = −0.53) [met:compute_pseudotime]. The evaluator diagnosed a reversed trajectory from a terminal root and retried with root = Ductal; attempt 2 passed (progenitor rho = −0.794, terminal rho = 0.658) [met:compute_pseudotime-2].
- **Fates (attempt 1):** failed because Delta and Epsilon were missing and Ductal was called terminal (found Alpha, Beta, Ductal) [met:compute_fates]. The evaluator noted the macrostates existed but stability-based detection picked a progenitor, and retried with terminal states set explicitly; attempt 2 passed with all four terminals and no non-terminal roles [met:compute_fates-2].

## Limitations

- No steps were flagged weak [met:tf_drivers].
- Expected and found terminal states match after correction (Alpha, Beta, Delta, Epsilon), but the fate probabilities show Delta and Epsilon are poorly resolved: Delta cells carry 0.446 Beta probability and Epsilon cells are split across three fates [tab:fate_probs_by_cell_type-2], consistent with the high uncommitted fraction in Epsilon (0.545) [tab:commitment_by_cell_type].
- Progenitor and intermediate populations are overwhelmingly assigned to the Beta fate (0.87–0.92) [tab:fate_probs_by_cell_type-2], so the Alpha, Delta and Epsilon branches are supported by few committed cells.
- TF activity is inferred from a prior network (CollecTRI mouse) via a linear model, not measured directly [met:tf_activity]; driver rankings are correlations with fate probability and do not establish causation [met:tf_drivers].

## Appendix A: evaluator log

| Step | Attempt | Event | Detail | Evidence |
|---|---|---|---|---|
| compute_pseudotime | 1 | check failed | pseudotime increases with progenitor-marker score (rho=0.80, must be < 0.0): trajectory looks reversed; pseudotime does not increase with terminal-marker score (rho=-0.53, must be > 0.0) | [met:compute_pseudotime], [fig:umap_pseudotime] |
| compute_pseudotime | 1 | decision | retry -> compute_pseudotime {'root': 'Ductal'}: The root was set to Beta, a terminal cell type, so pseudotime runs backwards from a terminal population toward progenitors (progenitor score rises along pseudotime, rho=0.80). The correct root should be a progenitor population such as Ductal (or Endocrine progenitor). | - |
| compute_pseudotime | 2 | check passed | after correction | [met:compute_pseudotime-2], [fig:umap_pseudotime-2] |
| compute_fates | 1 | check failed | expected terminal states not found: ['Delta', 'Epsilon'] (found ['Alpha', 'Beta', 'Ductal']). More macrostates, or naming terminal_states explicitly, can recover them; populations with role progenitor/intermediate called terminal: ['Ductal']. Setting terminal_states explicitly avoids this | [met:compute_fates], [tab:fate_probs_by_cell_type] |
| compute_fates | 1 | decision | retry -> compute_fates {'terminal_states': ['Alpha', 'Beta', 'Delta', 'Epsilon']}: GPCCA macrostates exist for Delta and Epsilon but stability-based terminal detection picked Ductal_3 (a progenitor) instead, and missed Delta/Epsilon. Setting terminal_states explicitly to the expected terminal cell types (Alpha, Beta, Delta, Epsilon) will use the existing macrostates and avoid calling the progenitor terminal. | - |
| compute_fates | 2 | check passed | after correction | [met:compute_fates-2], [tab:fate_probs_by_cell_type-2] |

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
| `fig:velocity_stream` | figure | [figures/velocity_stream.png](figures/velocity_stream.png) | RNA velocity stream |
| `met:compute_pseudotime` | metric | [metrics.json](metrics.json) | pseudotime and direction metrics |
| `fig:umap_pseudotime` | figure | [figures/umap_pseudotime.png](figures/umap_pseudotime.png) | UMAP by pseudotime |
| `fig:velocity_stream-2` | figure | [figures/velocity_stream-2.png](figures/velocity_stream-2.png) | RNA velocity stream |
| `met:compute_pseudotime-2` | metric | [metrics.json](metrics.json) | pseudotime and direction metrics |
| `fig:umap_pseudotime-2` | figure | [figures/umap_pseudotime-2.png](figures/umap_pseudotime-2.png) | UMAP by pseudotime |
| `met:compute_fates` | metric | [metrics.json](metrics.json) | CellRank macrostates and fates |
| `tab:fate_probs_by_cell_type` | table | [tables/fate_probs_by_cell_type.csv](tables/fate_probs_by_cell_type.csv) | mean fate probs |
| `fig:umap_fate_probs` | figure | [figures/umap_fate_probs.png](figures/umap_fate_probs.png) | fate probabilities |
| `fig:umap_macrostates` | figure | [figures/umap_macrostates.png](figures/umap_macrostates.png) | GPCCA macrostates |
| `met:compute_fates-2` | metric | [metrics.json](metrics.json) | CellRank macrostates and fates |
| `tab:fate_probs_by_cell_type-2` | table | [tables/fate_probs_by_cell_type-2.csv](tables/fate_probs_by_cell_type-2.csv) | mean fate probs |
| `fig:umap_fate_probs-2` | figure | [figures/umap_fate_probs-2.png](figures/umap_fate_probs-2.png) | fate probabilities |
| `fig:umap_macrostates-2` | figure | [figures/umap_macrostates-2.png](figures/umap_macrostates-2.png) | GPCCA macrostates |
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
