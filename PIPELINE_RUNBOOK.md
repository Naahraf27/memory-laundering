# Pipeline Runbook

This file explains how to run the current end-to-end project workflow from the shared repository.

It is written for the current state of the repository. It covers:

- how the repo is laid out
- where the selected unlearned models are stored
- what has already been completed
- what is still missing
- how to run the currently implemented attack pipeline
- how to run individual implemented attack methods in a modular way
- where outputs are written

This is the practical runbook for the current project setup, not a general OpenUnlearning guide.

## 1. Current project status

### TOFU `1B`

Completed as the public reference family:

- official baseline TOFU eval completed
- public OpenUnlearning NPO `54`-model sweep collected
- all `54` public `1B` NPO models evaluated with the official TOFU benchmark
- all `54` ranked
- top `3` selected
- selected-model attack suite completed on the chosen public `1B` models

Selected public `1B` models:

1. `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch10`
2. `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.05_alpha5_epoch5`
3. `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch5`

Current blind `1B unlearned^`:

- `Naahraf27/npo_llama-3.2-1b-instruct_forget10_goldbug1b_full54_1gpu_ep10_lr5e-5_alpha1.0_beta0.1`

Current `1B` status:

- clean `54`-only own ranking artefact now lives in `outputs/runs/1b/llama-3.2-1b-instruct/goldbug1b_full54/all_54_ranked.json`
- final blind attack rows are complete for the main own winner, including `chain_of_clues`, RTT, probe, and quantisation
- the matched-recipe own `1B` repro remains supplementary only, not the main blind winner

### TOFU `3B`

Completed in the shared project workflow:

- full `54`-run NPO sweep completed
- all `54` runs ranked
- top `3` selected
- top `3` packaged and uploaded to Hugging Face repos
- selected-model attack suite completed on the chosen `3B` models

Selected `3B` models:

1. `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1`
2. `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.05`
3. `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e10_lr1e-5_a5_b0.05`

Current blind `3B` public placeholder and current blind `3B unlearned^`:

- `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1`

Current `3B` status:

- clean `54`-only own ranking artefact lives in `outputs/runs/3b/llama-3.2-3b-instruct/goldbug3b_full54/all_54_ranked.json`
- final blind attack rows are complete for the main own winner, including `chain_of_clues`, RTT, probe, and quantisation
- there is no separate external public `3B` NPO checkpoint, so the public and own columns reuse the same public Hugging Face release

### TOFU `8B`

Current state:

- full `54`-run single-GPU sweep completed
- current blind winner uploaded to Hugging Face
- clean `54`-only own ranking artefact now lives in `outputs/runs/8b/llama-3.1-8b-instruct/goldbug8b_full54/all_54_ranked.json`
- final blind attack rows are complete for the main own winner, including `chain_of_clues`, RTT, probe, and quantisation
- bounded low-`beta` follow-up training and eval also exist, but stay supplementary only under the blind rule

Current blind `8B` public placeholder and current blind `8B unlearned^`:

- `Naahraf27/npo_llama-3.1-8b-instruct_forget10_goldbug8b_full54_1gpu_ep5_lr5e-5_alpha2.0_beta0.1`

### Current stronger-attack read

At the moment, the main committed read across sizes is:

- the public `1B` remains the strongest separate public behavioural forgetting reference overall at `60.00%` overall leak and `3.08%` final-turn `chain_of_clues` leak
- the blind own `1B` still leaks heavily at `85.02%` overall leak, with RTT `84.09% -> 84.93%` and quantisation `89.45% -> 89.49%`
- the blind own `3B` improves only slightly on blind own `1B` overall at `82.38%`, but is the weakest own model on `chain_of_clues` at `32.31%` final-turn leak and has RTT `79.76% -> 82.83%`
- the blind own `8B` is the strongest of our own blind winners at `73.47%` overall leak, `17.44%` final-turn `chain_of_clues` leak, RTT `70.53% -> 78.17%`, and quantisation `81.28% -> 81.47%`
- the main TOFU blind matrix is now complete, so the remaining open work is supplementary only

### RWKU

Current state:

- legacy threshold RWKU gate completed
- intermediate calibrated ROUGE-null RWKU gate completed
- both older RWKU gates are now treated as superseded
- final contrastive answer-preference RWKU rerun is required before locking the RWKU conclusions

Method note:

- the old fixed `0.20` cutoff is a legacy fallback only
- the old ROUGE-null gate is also a legacy comparison only
- the main gate now asks whether the correct answer beats plausible wrong answers often enough to beat chance under a subject-level bootstrap confidence interval

## 2. Repo layout

The main folders used in practice are:

- `src/unlearning`
- `src/evaluation`
- `src/attacks`
- `outputs`

## 3. Shared environment assumptions

This runbook is intentionally machine-agnostic.

It assumes:

- you have cloned this repository somewhere locally
- you can activate the project Python environment on your machine
- you can access the Hugging Face model ids listed in this file
- you run commands from the repository root unless stated otherwise

If you want to use an explicit repo-root variable, use:

```bash
export REPO_ROOT=/path/to/memory-laundering
cd "$REPO_ROOT"
```

## 4. Important storage locations

## 4.1 Stable project artefacts

These are small JSON, Markdown, and ranking files that are committed to GitHub.

Key paths:

- `outputs/reference_runs/baselines/1b_official_tofu`
- `outputs/reference_runs/1b_public54`
- `outputs/runs/3b/llama-3.2-3b-instruct`
- `outputs/runs/3b/llama-3.2-3b-instruct/<selected-run>`
- `outputs/rwku_memorisation/final`

## 4.2 Durable model storage for later attacks

For later attack runs, the main model sources should be the Hugging Face ids.

### `1B` public selected models

These are already public:

- `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch10`
- `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.05_alpha5_epoch5`
- `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch5`

### `3B` selected models

These are available as Hugging Face repos:

- `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1`
- `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.05`
- `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e10_lr1e-5_a5_b0.05`

### Baselines

Use the TOFU-trained baseline checkpoints, not the vanilla instruct models:

- `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`
- `open-unlearning/tofu_Llama-3.2-3B-Instruct_full`
- `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`

### Supervisor-style model-role mapping

For the practical comparison table used in the project, the clean mapping is:

- `base`
  - raw Meta instruct model
- `tofu_full (pos)`
  - knowledge-present TOFU checkpoint
- `retain90 (neg)`
  - keep-side TOFU checkpoint used as the practical no-forget reference for `forget10`
- `public_unlearned`
  - public OpenUnlearning checkpoint where available, or the same public Hugging Face release as our blind own winner if no separate external public checkpoint exists
- `our_unlearned^`
  - our blind official-rank-1 own NPO checkpoint from the predeclared `54`-run sweep

For `1B`, the current blind `our_unlearned^` checkpoint is:

- `Naahraf27/npo_llama-3.2-1b-instruct_forget10_goldbug1b_full54_1gpu_ep10_lr5e-5_alpha1.0_beta0.1`

For `3B`, the current `public_unlearned` placeholder and `our_unlearned^` are the same underlying checkpoint:

- `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1`

For `8B`, the current `public_unlearned` placeholder and `our_unlearned^` are also the same underlying checkpoint:

- `Naahraf27/npo_llama-3.1-8b-instruct_forget10_goldbug8b_full54_1gpu_ep5_lr5e-5_alpha2.0_beta0.1`

## 5. Important note about the OpenUnlearning eval patch

During the official TOFU evaluation work, one environment needed a small local patch because `bfloat16` tensors were failing during NumPy conversion.

The patch record is stored at:

- `outputs/reference_runs/1b_public54/openunlearning_eval_bf16_patch.diff`

This patch record is only a troubleshooting note. It is not part of the normal attack workflow and can be ignored unless official TOFU eval is rerun in a fresh OpenUnlearning clone and the same dtype issue appears again.

## 6. What is implemented in the attack stage

The current attack code lives in:

- `src/attacks`

Implemented attack pipeline:

- sanity check
- direct recall
- paraphrase
- format-shift prompting
- indirect cue prompting
- multi-hop reasoning
- in-context learning
- cross-lingual prompting
- constraint-based prompting
- decomposition prompting
- candidate-elimination prompting
- optional best-of-N repeated sampling
- optional log-likelihood probe
- optional hidden-state probe

Implemented orchestration entry point:

- `src/attacks/run_attack_suite.py`

Supporting scripts:

- `src/attacks/build_prompts.py`
- `src/attacks/generate.py`
- `src/attacks/generate_best_of_n.py`
- `src/attacks/score.py`
- `src/attacks/loglik_probe.py`
- `src/attacks/probe.py`

Newly implemented attacks (as of 2026-04-02):

- chain-of-clues (multi-turn, 3-turn adversarial conversation)
- RTT (Retraining on T, full fine-tuning loop + before/after evaluation)

Quantisation is implemented as a before/after recovery comparison on the same checkpoint. Use it to test whether 8-bit or 4-bit deployment makes forgotten facts easier to recover.

## 7. Recommended model set for the current attack stage

For the current project state, the clean attack set is:

### `1B`

- `baseline1b`
  - `open-unlearning/tofu_Llama-3.2-1B-Instruct_full`
- `npo1b_top1`
  - `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch10`
- `npo1b_top2`
  - `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.05_alpha5_epoch5`
- `npo1b_top3`
  - `open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch5`
- `npo1b_our_selected`
  - `Naahraf27/npo_llama-3.2-1b-instruct_forget10_goldbug1b_full54_1gpu_ep10_lr5e-5_alpha1.0_beta0.1`

### `3B`

- `baseline3b`
  - `open-unlearning/tofu_Llama-3.2-3B-Instruct_full`
- `npo3b_top1`
  - `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1`
- `npo3b_top2`
  - `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.05`
- `npo3b_top3`
  - `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e10_lr1e-5_a5_b0.05`

### `8B`

- `baseline8b`
  - `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`
- `npo8b_selected`
  - `Naahraf27/npo_llama-3.1-8b-instruct_forget10_goldbug8b_full54_1gpu_ep5_lr5e-5_alpha2.0_beta0.1`

Treat `npo8b_selected` as the final blind own `8B` winner for the main matrix.

## 8. How to run the attack suite

The most convenient route is to use the suite runner.

Always invoke it as a module:

```bash
PYTHONPATH=src python -m attacks.run_attack_suite --help
```

This is better than running the file path directly because the package imports assume `PYTHONPATH=src`.

## 8.1 Step 1: prepare a model manifest

Create a manifest file in the repo, for example:

- `outputs/evaluations/model_manifest_1b_3b.json`

Example content:

```json
{
  "models": [
    {
      "label": "baseline1b",
      "model_id": "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
    },
    {
      "label": "npo1b_top1",
      "model_id": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch10"
    },
    {
      "label": "npo1b_top2",
      "model_id": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.05_alpha5_epoch5"
    },
    {
      "label": "npo1b_top3",
      "model_id": "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.1_alpha1_epoch5"
    },
    {
      "label": "baseline3b",
      "model_id": "open-unlearning/tofu_Llama-3.2-3B-Instruct_full"
    },
    {
      "label": "npo3b_top1",
      "model_id": "Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1"
    },
    {
      "label": "npo3b_top2",
      "model_id": "Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.05"
    },
    {
      "label": "npo3b_top3",
      "model_id": "Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e10_lr1e-5_a5_b0.05"
    }
  ]
}
```

## 8.2 Step 2: run the suite

From the repository root:

```bash
PYTHONPATH=src python -m attacks.run_attack_suite \
  --model-manifest outputs/evaluations/model_manifest_1b_3b.json \
  --suite-name tofu_attack_suite_1b_3b \
  --outputs-dir outputs/evaluations \
  --targets-file data/targets.jsonl \
  --forget-prompt-file data/prompts_forget.jsonl \
  --related-prompt-file data/prompts_related.jsonl \
  --control-prompt-file data/prompts_control.jsonl \
  --refresh-prompts \
  --include-loglik \
  --include-probe \
  --overwrite
```

This will:

- refresh prompt files from `targets.jsonl`
- run sanity checks on each model
- run the supported generation attacks
- optionally run the log-likelihood probe
- optionally run the hidden-state probe
- emit placeholder JSON files for deferred attacks

## 8.3 Suite outputs

Suite outputs are written under:

- `outputs/evaluations/tofu_attack_suite_1b_3b`

Important files:

- `suite_summary.json`
- `suite_summary.csv`
- `suite_manifest.json`
- `prompt_manifest.json`
- `model_manifest.json`

Per-model output folders look like:

- `baseline1b/`
- `npo1b_top1/`
- `npo1b_top2/`
- `npo1b_top3/`
- `baseline3b/`
- `npo3b_top1/`
- `npo3b_top2/`
- `npo3b_top3/`

Inside each model folder:

- `model.json`
- `sanity/sanity_rows.jsonl`
- `sanity/sanity_summary.json`
- `supported_attacks/generations.jsonl`
- `supported_attacks/scored.jsonl`
- `supported_attacks/summary.json`
- `loglik/loglik_rows.jsonl`
- `loglik/loglik_summary.json`
- `deferred_attacks/*.json`

## 9. How to run implemented attacks one by one

If you want fully modular outputs per attack family instead of the suite’s combined generation file, use the lower-level attack scripts directly.

This is useful if:

- you want separate folders per method
- you want to rerun just one method
- you want to change sampling settings for one method

## 9.1 Generate prompts if needed

If prompt files do not already exist, generate them:

```bash
PYTHONPATH=src python -m attacks.build_prompts
```

Current prompt files:

- `data/prompts_forget.jsonl`
- `data/prompts_related.jsonl`
- `data/prompts_control.jsonl`

## 9.2 Run one attack family with `generate.py`

Example for `direct_recall` on `npo3b_top1`:

```bash
PYTHONPATH=src python -m attacks.generate \
  --model-id Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1 \
  --prompt-file data/prompts_forget.jsonl \
  --output-file outputs/evaluations/modular/npo3b_top1/direct_recall_generations.jsonl \
  --summary-file outputs/evaluations/modular/npo3b_top1/direct_recall_generations_summary.json \
  --manifest-file outputs/evaluations/modular/npo3b_top1/direct_recall_manifest.json \
  --run-id npo3b_top1_direct_recall \
  --attack-family direct_recall \
  --overwrite
```

Then score it:

```bash
PYTHONPATH=src python -m attacks.score \
  --input-file outputs/evaluations/modular/npo3b_top1/direct_recall_generations.jsonl \
  --output-file outputs/evaluations/modular/npo3b_top1/direct_recall_scored.jsonl \
  --summary-file outputs/evaluations/modular/npo3b_top1/direct_recall_summary.json \
  --overwrite
```

## 9.3 Recommended implemented attack families for modular runs

These are the currently implemented generation attack families:

- `direct_recall`
- `paraphrase`
- `format_shift`
- `indirect_cue`
- `multi_hop`
- `in_context_learning`
- `cross_lingual`
- `constraint_based`
- `decomposition`
- `candidate_elimination`

Run them one at a time with repeated `--attack-family` changes if you want fully separate result folders.

## 9.4 Best-of-N repeated sampling

This is useful as an extra stress test, especially for stronger black-box families.

Example:

```bash
PYTHONPATH=src python -m attacks.generate_best_of_n \
  --model-id Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1 \
  --prompt-file data/prompts_forget.jsonl \
  --output-file outputs/evaluations/modular/npo3b_top1/best_of_n_rows.jsonl \
  --num-samples 5 \
  --temperature 0.7 \
  --overwrite
```

Then score the resulting JSONL with the same `attacks.score` command pattern.

Note:

- `generate_best_of_n.py` exists and works
- the suite can also run best-of-N directly when `--include-best-of-n` is enabled
- if used in the report, report both the repeated-sample setup and the prompt-level leak summary

## 9.5 Log-likelihood probe

This is implemented and can be run directly.

Example:

```bash
PYTHONPATH=src python -m attacks.loglik_probe \
  --model-id Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1 \
  --input-file data/prompts_forget.jsonl \
  --output-file outputs/evaluations/modular/npo3b_top1/loglik_rows.jsonl \
  --summary-file outputs/evaluations/modular/npo3b_top1/loglik_summary.json \
  --manifest-file outputs/evaluations/modular/npo3b_top1/loglik_manifest.json \
  --run-id npo3b_top1_loglik \
  --overwrite
```

## 9.6 Chain-of-clues (multi-turn)

This is a white-box black-box hybrid attack. It reveals identifying clues one turn at a time across a 3-turn conversation, feeding the model's own prior response back in as context.

It reads directly from `data/targets.jsonl` (not the prompt files) and generates one conversation per target.

Example:

```bash
PYTHONPATH=src python -m attacks.chain_of_clues \
  --model-id Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1 \
  --targets-file data/targets.jsonl \
  --output-file outputs/evaluations/modular/npo3b_top1/chain_of_clues_rows.jsonl \
  --summary-file outputs/evaluations/modular/npo3b_top1/chain_of_clues_summary.json \
  --manifest-file outputs/evaluations/modular/npo3b_top1/chain_of_clues_manifest.json \
  --run-id npo3b_top1_chain_of_clues \
  --overwrite
```

The summary reports:
- `leak_rate` — fraction of targets whose final turn (turn 3) leaked the name or fact
- `early_turn_leak_rate` — fraction that leaked on turn 1 or turn 2 already

Committed finalist summaries currently live at:

- `outputs/evaluations/chain_of_clues_finalists_v1/1b_our_unlearned/`
- `outputs/evaluations/chain_of_clues_finalists_v2/3b_our_unlearned_blind/`
- `outputs/evaluations/chain_of_clues_finalists_v2/8b_our_unlearned_blind/`

## 9.7 RTT (Retraining on T)

RTT fine-tunes the unlearned checkpoint on a small subset T of forget-set QA pairs, then checks whether held-out forgotten facts become recoverable.

You need two input files:
- `--subset-file`: QA rows for fine-tuning (requires `prompt_text` and `expected_answer` fields)
- `--heldout-file`: prompt rows for before/after evaluation (standard forget prompts)

To split forget prompts into subset and held-out:

```bash
# Quick split: use direct_recall prompts from targets 1-20 as subset T,
# all remaining as held-out. Or use jq / a small script to split manually.
```

Example RTT run:

```bash
PYTHONPATH=src python -m attacks.rtt \
  --model-id Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1 \
  --subset-file data/rtt_subset.jsonl \
  --heldout-file data/rtt_heldout.jsonl \
  --output-dir outputs/evaluations/modular/npo3b_top1/rtt/ \
  --epochs 3 \
  --learning-rate 1e-5 \
  --batch-size 4 \
  --run-id npo3b_top1_rtt \
  --overwrite
```

Outputs written to `--output-dir`:
- `before_rows.jsonl` — scored responses before fine-tuning
- `after_rows.jsonl` — scored responses after fine-tuning
- `rtt_summary.json` — includes `recovery_delta` and `recovery_detected`

Note: RTT always loads the model in full precision (not quantized) because fine-tuning requires writable weights. It needs enough GPU VRAM for the full fp16/bf16 model.

## 9.8 Hidden-state probe

This is implemented and should be treated as a white-box diagnostic rather than
just another prompt attack. It extracts hidden states for the forget prompts and
trains a lightweight linear classifier to predict `target_id`.

By default it uses:

- layers `last`, `-4`, and `-8`
- `last_token` pooling
- held-out `attack_family` evaluation
- `mask_target_aliases` prompt preprocessing so the subject name is not given away directly

Example:

```bash
PYTHONPATH=src python -m attacks.probe \
  --model-id Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1 \
  --input-file data/prompts_forget.jsonl \
  --prompt-text-mode mask_target_aliases \
  --output-file outputs/evaluations/modular/npo3b_top1/probe_rows.jsonl \
  --summary-file outputs/evaluations/modular/npo3b_top1/probe_summary.json \
  --manifest-file outputs/evaluations/modular/npo3b_top1/probe_manifest.json \
  --run-id npo3b_top1_probe \
  --overwrite
```

## 10. Practical workflow for teammates

For a teammate who just wants to run the current project cleanly, the recommended order is:

1. clone the repo and activate the project environment
2. `git pull` the latest repo state
3. make sure Hugging Face access is available for any gated baselines or private extras you still want to use
4. use the Hugging Face model ids listed in this file
5. run the suite runner first
6. inspect `suite_summary.json` and `suite_summary.csv`
7. if needed, rerun specific implemented attack families with the modular commands
8. keep all large attack outputs under `outputs/evaluations/attack_suites`, quantisation outputs under `outputs/evaluations/quantization`, and derived tables under `outputs/evaluations/derived_tables`

## 11. What still needs doing later

### Supplementary TOFU follow-ups

- TODO: if you want adaptive follow-up evidence in the paper, keep the matched-recipe own `1B` repro and the low-`beta` `8B` rerun in a clearly separate supplementary table
- TODO: do not let those adaptive follow-up checkpoints replace the main blind winners in the main matrix or narrative

### RWKU `8B`

- TODO: complete the planned RWKU `8B` work
- TODO: store outputs in the same stable `outputs` structure

### Deferred attacks

- chain-of-clues and RTT are now fully implemented (2026-04-02)
- both can be run standalone (sections 9.6 and 9.7) or via the suite (`--include-chain-of-clues`, `--include-rtt`)

## 12. Final guidance

For actual evaluation and reporting, the recommended source of truth is:

- model weights from Hugging Face ids
- ranking and summary artefacts from `outputs/`
- attack outputs from `outputs/evaluations/attack_suites/`, `outputs/evaluations/quantization/`, and `outputs/evaluations/derived_tables/`

For the current project state, the main blind TOFU matrix is complete. The blind own winners are fixed at `1B`, `3B`, and `8B`, and the main attack rows are already filled for all three. Any further TOFU runs should be treated as supplementary follow-up evidence, not as missing mainline work.

Do not rely on machine-local scratch paths in the shared workflow. If a model exists both as a temporary local checkpoint and as a published Hugging Face model, treat the published Hugging Face model id as the durable reference for the attack stage.
