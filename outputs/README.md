# Outputs Layout

This directory keeps committed artefacts grouped by pipeline stage while preserving the canonical `runs`, `evaluations`, `reference_runs`, and `rwku_memorisation` roots used elsewhere in the repo.

## Canonical subtrees

- `outputs/runs/`: unlearning run artefacts and sweep manifests.
  - `1b/`, `3b/`, `8b/`: size-specific run outputs.
  - `sweeps/`: sweep manifests.
  - `legacy/`: early one-off runs kept for reference.
- `outputs/evaluations/`: attack and evaluation artefacts.
  - `attack_suites/`: saved main attack-suite bundles.
  - `quantization/`: quantisation attack results.
  - `derived_tables/`: post-processed summaries and extra table rows.
- `outputs/reference_runs/`: curated reference bundles and preserved winning artefacts.
  - `baselines/`: preserved baseline reference outputs.
- `outputs/rwku_memorisation/`: RWKU memorisation gate outputs.

## Notes

- Historical JSON summaries may still record the original run-time path conventions inside their metadata fields. The files themselves now live under the organised layout above.
- The current repo stores summary-level quantisation artefacts in git. Raw per-prompt JSONL files were not committed.
