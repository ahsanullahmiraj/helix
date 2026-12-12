# Episode: recovery_pancreas_wrong_root

Run `20261112-194735_pancreas_exp_C3_wrong_root_r1` - dataset **pancreas**, condition C3_agent, fault `wrong_root`. Final status **completed**, retries 2, weak steps none, 17 LLM calls, cost <= $0.0113, 129.1 s.

Excerpt of `trace.jsonl` (only fault, failed checks, decisions, limits and the checks that passed after a correction). Times are seconds from the start of the run.

- **    4 s planner**: root `Ductal`, expected terminal states ['Alpha', 'Beta', 'Delta', 'Epsilon']
- **   20 s fault injected** into `compute_pseudotime`: `{"root": "Beta"}`
- **   31 s check `compute_pseudotime` attempt 1: FAIL**: pseudotime increases with progenitor-marker score (rho=0.80, must be < 0.0): trajectory looks reversed; pseudotime does not increase with terminal-marker score (rho=-0.53, must be > 0.0) (evidence: met:compute_pseudotime, fig:umap_pseudotime)
- **   33 s evaluator decision**: `retry` -> `compute_pseudotime` `{"root": "Ductal"}`  
  _Diagnosis (LLM):_ The root was set to Beta, a terminal cell type, so pseudotime runs backwards from a terminal population toward progenitors (progenitor score rises along pseudotime, rho=0.80). The correct root should be a progenitor population such as Ductal (or Endocrine progenitor).
- **   44 s check `compute_pseudotime` attempt 2: PASS after correction** (evidence: met:compute_pseudotime-2, fig:umap_pseudotime-2)
- **   83 s check `compute_fates` attempt 1: FAIL**: expected terminal states not found: ['Delta', 'Epsilon'] (found ['Alpha', 'Beta', 'Ductal']). More macrostates, or naming terminal_states explicitly, can recover them; populations with role progenitor/intermediate called terminal: ['Ductal']. Setting terminal_states explicitly avoids this (evidence: met:compute_fates, tab:fate_probs_by_cell_type)
- **   84 s evaluator decision**: `retry` -> `compute_fates` `{"terminal_states": ["Alpha", "Beta", "Delta", "Epsilon"]}`  
  _Diagnosis (LLM):_ GPCCA macrostates exist for Delta and Epsilon but stability-based terminal detection picked Ductal_3 (a progenitor) instead, and missed Delta/Epsilon. Setting terminal_states explicitly to the expected terminal cell types (Alpha, Beta, Delta, Epsilon) will use the existing macrostates and avoid calling the progenitor terminal.
- **  112 s check `compute_fates` attempt 2: PASS after correction** (evidence: met:compute_fates-2, tab:fate_probs_by_cell_type-2)
- **  129 s run end**: status `completed`
