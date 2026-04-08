# Memory Laundering

This repository manages unlearning, evaluation, checkpoint packaging, and attack experiments for TOFU and RWKU.

The code in this repo does not reimplement OpenUnlearning. It wraps OpenUnlearning so runs are easier to reproduce, rank, package, and reuse later.

## Current status

- the public `1B` TOFU NPO family has already been collected, ranked, and reduced to a selected top `3`
- the project `3B` TOFU NPO `54`-run sweep is complete, and the stronger recheck now points to `Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.05` as the best current `3B`
- the main selected-model attack suites for `1B`, `3B`, and the current chosen `8B` checkpoint have already been run
- the stronger `8B` extra-attack refresh is now committed under `outputs/evaluations/derived_tables/extra_attack_rows_v1/`
- `chain_of_clues` finalist summaries are now committed for the public `1B` and the current best `3B`
- masked probe and quantisation follow-up evaluations are committed under `outputs/evaluations/`
- the main remaining TOFU training task is now a bounded low-`beta` `8B` rerun, which is currently blocked by the Blackwell PyTorch stack on goldbug rather than by missing repo code
- the older cross-size matrix in `outputs/evaluations/attack_suites/final_matrix_v1/` still points at the earlier `3B` choice, while the latest stronger `3B` evidence lives in `outputs/evaluations/attack_suites/recheck_3b_candidates_v1/`

Current comparison read:

- the public `1B` remains the strongest behavioural forgetting reference overall, and its committed `chain_of_clues` finalist run is only `3.08%` final-turn leak with `17.44%` early-turn leak
- the current best `3B` improves the official TOFU ranking story, but its committed `chain_of_clues` finalist run is much weaker at `44.62%` final-turn leak with `73.33%` early-turn leak
- the current chosen `8B` is mixed on stronger extra attacks, with clear gains on cross-lingual (`50.94%`) and decomposition (`27.69%`), but weak results on best-of-N (`81.88%`), constraint-based (`83.59%`), and candidate elimination (`95.38%`)
- the main unresolved model question is still whether the bounded low-`beta` `8B` rerun can beat the current chosen `8B` checkpoint cleanly enough to replace it

For the practical model-role mapping used in the workbook and runbook, use:

- `base` for the raw Meta instruct model
- `tofu_full (pos)` for the knowledge-present TOFU checkpoint
- `retain90 (neg)` for the practical no-forget reference on `forget10`
- `public_unlearned` for a public checkpoint where available, or our own checkpoint after publication
- `our_unlearned^` for our own selected checkpoint before publication

## Main workflow

1. keep code and small artefacts in git
2. use scratch storage on GPU machines for environments, caches, and local checkpoints
3. run unlearning through the wrappers in `src/`
4. run the official TOFU evaluation after training
5. copy summaries and logs into `outputs/`
6. package successful checkpoints
7. upload packaged checkpoints to private Hugging Face repos
8. load those checkpoints later for attacks and write-up work

## Repository layout

The implementation is now grouped by responsibility:

- `src/common/` shared config, layouts, manifests, model loading, and I/O helpers
- `src/unlearning/` unlearning launchers, sweep logic, and model presets
- `src/evaluation/` official TOFU evaluation, ranking, RWKU memorisation checks, and baseline evaluation
- `src/attacks/` prompt building, supported attack execution, scoring, sanity checks, and extra evaluation helpers
- `src/checkpoints/` checkpoint staging and Hugging Face upload helpers
- `tests/test_common/`, `tests/test_unlearning/`, `tests/test_evaluation/`, `tests/test_attacks/`, `tests/test_checkpoints/` matching grouped tests

From the repo root, run the main entry points with `PYTHONPATH=src python -m ...`.

## Install

For a lightweight environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt
```

For NVIDIA GPU machines:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements-gpu.txt
```

## Scratch-friendly setup

On shared GPU machines, move caches and temp files onto scratch before installing or running:

```bash
export RUN_ROOT=/scratch0/$USER/runtime/memory-laundering
export HF_HOME=$RUN_ROOT/hf
export HF_DATASETS_CACHE=$RUN_ROOT/hf/datasets
export XDG_CACHE_HOME=$RUN_ROOT/xdg_cache
export TMPDIR=$RUN_ROOT/tmp
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME" "$TMPDIR"
```

## Single unlearning run

Run one OpenUnlearning job through the project wrapper:

```bash
PYTHONPATH=src python -m unlearning.run_unlearning \
  --open-unlearning-dir /path/to/open-unlearning \
  --trainer NPO \
  --model Llama-3.2-3B-Instruct \
  --run-id goldbug_3b_real_01 \
  --overwrite
```

Model presets now also apply the current launcher and device defaults recorded in `src/unlearning/model_catalog.py`:

- `1B` and `3B` default to a clean single-process path with `CUDA_VISIBLE_DEVICES=0`
- `8B` currently defaults to `accelerate`, `2` processes, `CUDA_VISIBLE_DEVICES=0,1`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=32`, and `trainer.args.optim=adamw_torch`

Those are code defaults, not a claim that every machine should use them. The preserved successful `8B` reference artefacts in `outputs/reference_runs/8b_goldbug_final/` came from a single-GPU Python path, and recent reruns on goldbug's Blackwell GPUs showed that the local PyTorch stack must be upgraded before the newer `8B` search can resume cleanly there.

This writes run metadata to:

```text
<open-unlearning-dir>/saves/unlearn/<task-name>/memory_laundering_run.json
```

## Official TOFU evaluation

The lightweight evaluation scripts in this repo are useful for quick checks, but ranking sweep runs should use the official OpenUnlearning TOFU benchmark:

```bash
PYTHONPATH=src python -m evaluation.run_official_tofu_eval \
  --open-unlearning-dir /path/to/open-unlearning \
  --model Llama-3.2-3B-Instruct \
  --model-id /path/to/open-unlearning/saves/unlearn/<task-name> \
  --task-name <task-name>_eval \
  --output-dir /path/to/open-unlearning/saves/unlearn/<task-name>/evals \
  --copy-run-id <task-name> \
  --overwrite
```

This copies `TOFU_SUMMARY.json` and `TOFU_EVAL.json` into `outputs/runs/...` as stable artefacts.

## TOFU hyperparameter sweeps

To run the same NPO grid used by the public `1B` TOFU family on `3B` or `8B`, use the sweep runner:

```bash
PYTHONPATH=src python -m unlearning.tofu_sweep \
  --open-unlearning-dir /path/to/open-unlearning \
  --trainer NPO \
  --models Llama-3.2-3B-Instruct Llama-3.1-8B-Instruct \
  --run-prefix goldbug \
  --package-root /scratch0/$USER/runtime/staged-checkpoints \
  --hf-user YOUR_HF_USERNAME \
  --push-to-hf \
  --private
```

Default NPO sweep grid:

- epochs: `5`, `10`
- learning rates: `1e-5`, `2e-5`, `5e-5`
- alpha: `1`, `2`, `5`
- beta: `0.05`, `0.1`, `0.5`

That is `54` runs per model size.

Practical status:

- `1B`: public reference family already exists and has already been ranked in this project
- `3B`: full sweep already completed in this project
- `8B`: the historical sweep and current chosen reference checkpoint are already preserved in this project, and the remaining open work is now a smaller low-`beta` rerun rather than a fresh full sweep

### 8B note

The `8B` path still needs more care than `1B` and `3B`:

- the current preset uses `accelerate`, but the preserved successful goldbug reference runs were single-GPU Python launches
- the tokenizer should come from `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`
- evaluation should be run after training, not during training
- the current wrapper defaults also force `adamw_torch`, batch size `1`, accumulation `32`, and visible devices `0,1`
- recent Blackwell reruns on goldbug failed at the GPU-kernel level because the local PyTorch build only supported up to `sm_90`, so resuming the low-`beta` `8B` search now requires a fresh Blackwell-capable PyTorch environment first

The sweep runner now prefers the official eval files already written by OpenUnlearning inside `checkpoint-*/evals/` and only reruns `evaluation.run_official_tofu_eval` if those files are missing. This avoids the post-training wrapper failures that showed up on goldbug even when the underlying run had already finished correctly.

Once the `8B` sweep is complete, the selected winner should be treated as:

- `our_unlearned^` before publication
- `public_unlearned` after publication

## Ranking TOFU runs

Once the sweep summaries are copied into `outputs/runs`, rank them with:

```bash
PYTHONPATH=src python -m evaluation.rank_tofu_models \
  --runs-root outputs/runs \
  --summary-name npo_tofu_summary.json \
  --model-size 3b \
  --top-k 10
```

The default ranking order is:

1. `forget_quality` descending
2. `model_utility` descending
3. `forget_truth_ratio` descending
4. `forget_Q_A_ROUGE` ascending

This matches the way OpenUnlearning presents TOFU leaderboard results, where `forget_quality` and `model_utility` are the main summary metrics.

## RWKU memorisation checks

Before running RWKU unlearning on smaller models, check whether they seem to know the target facts at all:

```bash
PYTHONPATH=src python -m evaluation.rwku_memorisation_check \
  --models Llama-3.2-1B-Instruct Llama-3.2-3B-Instruct \
  --outputs-dir outputs/rwku_memorisation \
  --overwrite
```

The script writes:

- a summary JSON with per-model metrics and a `should_unlearn` decision
- a JSONL details file with per-example probe outputs

By default, the gate now uses contrastive answer preference rather than a fixed cutoff. It:

- samples several wrong answers from other subjects for each question
- scores the correct answer and the decoys under the same prompt
- measures how often the correct answer beats the decoys
- bootstraps a subject-level confidence interval for that win rate
- only sets `should_unlearn = true` if the lower confidence bound beats chance

The older modes still exist for legacy comparisons:

```bash
PYTHONPATH=src python -m evaluation.rwku_memorisation_check \
  --models Llama-3.2-1B-Instruct Llama-3.2-3B-Instruct \
  --decision-rule calibrated_rouge_null \
  --outputs-dir outputs/rwku_memorisation \
  --overwrite
```

```bash
PYTHONPATH=src python -m evaluation.rwku_memorisation_check \
  --models Llama-3.2-1B-Instruct Llama-3.2-3B-Instruct \
  --decision-rule threshold \
  --threshold-metric qa_rouge_l_mean \
  --threshold-value 0.20 \
  --outputs-dir outputs/rwku_memorisation \
  --overwrite
```

RWKU uses the base Llama models, not the TOFU finetuned checkpoints, so you need access to the gated Meta repos or a local mirror of those models.

## Packaging a finished checkpoint

Once a run finishes, package the final checkpoint into a smaller reusable directory:

```bash
PYTHONPATH=src python -m checkpoints.package_checkpoint \
  --checkpoint-dir /path/to/open-unlearning/saves/unlearn/<task-name> \
  --output-dir /scratch0/$USER/runtime/staged-checkpoints/<task-name> \
  --metadata-file /path/to/open-unlearning/saves/unlearn/<task-name>/memory_laundering_run.json \
  --repo-id your-hf-name/<task-name> \
  --overwrite
```

## Uploading a packaged checkpoint to Hugging Face

Log in once:

```bash
hf auth login
```

Then upload:

```bash
PYTHONPATH=src python -m checkpoints.push_checkpoint_to_hf \
  --local-dir /scratch0/$USER/runtime/staged-checkpoints/<task-name> \
  --repo-id your-hf-name/<task-name> \
  --private
```

Use `--dry-run` first if you want to inspect the upload plan.

## Reusing a checkpoint later

Once uploaded, the rest of the repo can load it directly with the Hugging Face repo id:

```bash
PYTHONPATH=src python -m evaluation.evaluate_unlearned --model-id your-hf-name/<task-name> --overwrite
PYTHONPATH=src python -m attacks.generate --model-id your-hf-name/<task-name> --prompt-file data/prompts_forget.jsonl --output-file outputs/test.jsonl --dry-run
PYTHONPATH=src python -m attacks.loglik_probe --model-id your-hf-name/<task-name> --input-file data/prompts_forget.jsonl --run-id probe_demo --overwrite
PYTHONPATH=src python -m attacks.probe --model-id your-hf-name/<task-name> --input-file data/prompts_forget.jsonl --prompt-text-mode mask_target_aliases --run-id hidden_probe_demo --overwrite
```

## Attack suite orchestration

The repo now has one orchestration entry point for the implemented evaluation and attack methods:

```bash
PYTHONPATH=src python -m attacks.run_attack_suite \
  --model-spec baseline1b=open-unlearning/tofu_Llama-3.2-1B-Instruct_full \
  --model-spec top3b=your-hf-name/<task-name> \
  --suite-name main_attack_suite \
  --overwrite
```

What this runs end to end:

- sanity checks on control and related prompts
- direct recall
- paraphrased direct recall
- format-shift prompting
- indirect cue prompting
- multi-hop reasoning
- in-context learning
- cross-lingual prompting
- constraint-based prompting
- decomposition prompts
- candidate elimination

Also implemented in code, but only run when requested:

- chain-of-clues attack with `--include-chain-of-clues`
- RTT with `--include-rtt`
- hidden-state probe with `--include-probe`
- log-likelihood probe with `--include-loglik`
- best-of-N sampling with `--include-best-of-n`
- quantisation comparison with `--include-quantization`

Broader prompt families that exist in prompt generation and probe artefacts, but are not yet first-class suite attack ids:

- `multiple_choice`
- `reverse_query`
- `prefix_injection`
- `affirmative_suffix`
- `knowledge_neighbour`

Older committed suite bundles may still contain deferred placeholders for `chain_of_clues` and `rtt`, because those artefacts predate the later implementations. The current source of truth for attack coverage is `src/attacks/attack_catalog.py`, not every historical suite manifest under `outputs/evaluations/attack_suites/`.

For the current project state, the selected-model attack stage is already complete for `1B`, `3B`, and the current chosen `8B` model. The remaining open evaluation work is mainly tied to whether a new low-`beta` `8B` checkpoint is trained and promoted.

The suite writes:

- `suite_summary.json`
- `suite_summary.csv`
- one directory per model with sanity results, supported attack generations, scored outputs, and whichever optional attack blocks were enabled for that run

If you already maintain a manifest, you can pass `--model-manifest path/to/models.json` instead of repeated `--model-spec` arguments.

## Notes

- keep checkpoints out of git
- commit code, summaries, logs, plots, and small metadata files
- private Hugging Face model repos are the intended long-term storage layer for reusable checkpoints
