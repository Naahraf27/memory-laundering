# Evaluation Outputs

This subtree groups committed evaluation artefacts by purpose.

- `attack_suites/`: saved end-to-end attack-suite outputs for selected model sets.
- `probe_all_models/`: hidden-state probe outputs on the unmasked prompt set.
- `probe_all_models_masked/`: hidden-state probe outputs on the masked prompt set.
- `quantization/`: before/after quantisation leakage comparisons.
- `derived_tables/`: secondary summaries, manifests, and table-friendly aggregates.

Notes:

- Older committed suite manifests may still list `chain_of_clues` and `rtt` as deferred. Those artefacts reflect the code state at the time they were generated, not the current repo state.
- The current source of truth for attack coverage is `src/attacks/attack_catalog.py`.
- The probe artefacts operate over the broader prompt family set from `src/attacks/build_prompts.py`, so they include families such as `multiple_choice`, `reverse_query`, `prefix_injection`, `affirmative_suffix`, and `knowledge_neighbour` even though those are not yet first-class attack ids in the main suite.
- `attack_suites/final_matrix_v1/` is an older cross-size comparison that still uses the earlier `3B` selection. The latest stronger `3B` result is in `attack_suites/recheck_3b_candidates_v1/`.

New runs produced by the codebase may still default to `outputs/evaluations/` unless you pass a more specific `--outputs-dir`.
