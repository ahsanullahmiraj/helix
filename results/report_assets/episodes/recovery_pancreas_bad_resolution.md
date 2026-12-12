# Episode: recovery_pancreas_bad_resolution

Run `20261112-195228_pancreas_exp_C3_bad_resolution_r1` - dataset **pancreas**, condition C3_agent, fault `bad_resolution`. Final status **completed**, retries 2, weak steps none, 17 LLM calls, cost <= $0.0129, 114.5 s.

Excerpt of `trace.jsonl` (only fault, failed checks, decisions, limits and the checks that passed after a correction). Times are seconds from the start of the run.

- **    4 s planner**: root `Ductal`, expected terminal states ['Alpha', 'Beta', 'Delta', 'Epsilon']
- **   18 s fault injected** into `cluster_leiden`: `{"resolution": 0.1}`
- **   19 s check `cluster_leiden` attempt 1: FAIL**: only 3 clusters (< 4): resolution too low (evidence: met:cluster_leiden, fig:umap_leiden)
- **   20 s evaluator decision**: `retry` -> `cluster_leiden` `{"resolution": 0.5}`  
  _Diagnosis (LLM):_ Leiden resolution 0.1 is too low, yielding only 3 clusters when at least 4 terminal populations (Alpha, Beta, Delta, Epsilon) plus progenitors are expected. Increasing resolution should split the merged populations.
- **   21 s check `cluster_leiden` attempt 2: PASS after correction** (evidence: met:cluster_leiden-2, fig:umap_leiden-2)
- **   69 s check `compute_fates` attempt 1: FAIL**: expected terminal states not found: ['Delta', 'Epsilon'] (found ['Alpha', 'Beta', 'Ductal']). More macrostates, or naming terminal_states explicitly, can recover them; populations with role progenitor/intermediate called terminal: ['Ductal']. Setting terminal_states explicitly avoids this (evidence: met:compute_fates, tab:fate_probs_by_cell_type)
- **   70 s evaluator decision**: `retry` -> `compute_fates` `{"terminal_states": ["Alpha", "Beta", "Delta", "Epsilon"]}`  
  _Diagnosis (LLM):_ GPCCA found macrostates for Delta and Epsilon but stability-based selection picked Ductal_4 (a progenitor) as terminal and missed Delta/Epsilon. Setting terminal_states explicitly to the expected terminal cell types (Alpha, Beta, Delta, Epsilon) will use the existing macrostates and avoid calling the progenitor terminal.
- **   98 s check `compute_fates` attempt 2: PASS after correction** (evidence: met:compute_fates-2, tab:fate_probs_by_cell_type-2)
- **  114 s run end**: status `completed`
