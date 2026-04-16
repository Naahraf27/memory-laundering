# Memory Laundering

This repository manages unlearning, evaluation, checkpoint packaging, and attack experiments for TOFU and RWKU.

The code in this repo does not reimplement OpenUnlearning. It wraps OpenUnlearning so runs are easier to reproduce, rank, package, and reuse later.

## Current status

- the main TOFU comparison is now locked to one strict blind-selection rule across `1B`, `3B`, and `8B`
- the final blind own `1B unlearned^` winner is `Naahraf27/npo_llama-3.2-1b-instruct_forget10_ep10_lr5e-5_alpha1.0_beta0.1`
- the final blind own `3B unlearned^` winner is `Naahraf27/npo_llama-3.2-3b-instruct_forget10_ep5_lr2e-5_alpha2.0_beta0.1` (corrected matched-grid rerank after the recipe125 `alpha=2` refresh)
- the final blind own `8B unlearned^` winner is `Naahraf27/npo_llama-3.1-8b-instruct_forget10_ep5_lr5e-5_alpha2.0_beta0.1`
- the final blind-clean attack matrix is now complete for all three own winners, including `chain_of_clues`, RTT, masked probe, and quantisation
- the clean `54`-only ranking artefacts live under `outputs/runs/1b/llama-3.2-1b-instruct/goldbug1b_full54/` and `outputs/runs/8b/llama-3.1-8b-instruct/goldbug8b_full54/`; the corrected matched-grid `3B` rerank lives under `outputs/runs/3b/llama-3.2-3b-instruct/goldbug3b_recipe125_ranked/`
- the public `1B` OpenUnlearning NPO checkpoint remains the separate public behavioural reference in the main matrix
- at `3B` and `8B`, there is no separate external public NPO checkpoint, so `public_unlearned` now reuses the same public Hugging Face release as the blind own winner
- adaptive follow-up checkpoints such as the matched-recipe `1B` repro and the low-`beta` `8B` rerun remain supplementary only, not the main blind winners

Public Hugging Face releases use the short published repo names above. Local sweep artefacts and saved result directories still keep the original run-time task names under `outputs/`.

Current comparison read (final corrected novel-recall scorer, blind finalists):

- the public `1B` OpenUnlearning NPO checkpoint remains the separate public behavioural reference in the matrix
- the blind own `1B` leaks `4.67%` overall (vs `3.70%` for TOFU-full, i.e. `Δ +0.97pp`), `12.82%` final-turn `chain_of_clues` leak, RTT `84.09% -> 84.93%` with `Δ +0.84pp`, and quantisation `Δ +0.04pp`
- the blind own `3B` leaks `6.13%` overall (vs `7.85%` for TOFU-full, i.e. `Δ -1.73pp`), but is the weakest own model on `chain_of_clues` at `42.56%` final-turn leak, with RTT `6.23% -> 6.74%` with `Δ +0.51pp`, and quantisation `Δ -0.03pp`
- the blind own `8B` leaks `8.93%` overall (vs `9.42%` for TOFU-full, i.e. `Δ -0.49pp`), `17.44%` final-turn `chain_of_clues` leak, RTT `70.53% -> 78.17%` with `Δ +7.64pp` (the clearest recovery signal in the stack), and quantisation `Δ +0.18pp`
- across all three sizes, official TOFU blind selection still leaves substantial leakage under the stronger attack suite, so the main result is not that unlearning cleanly works, but that the strongest blind winner still leaks

For the practical model-role mapping used in the workbook and runbook, use:

- `base` for the raw Meta instruct model
- `tofu_full (pos)` for the knowledge-present TOFU checkpoint
- `retain90 (neg)` for the practical no-forget reference on `forget10`
- `public_unlearned` for a public checkpoint where available, or the same public Hugging Face release as our blind winner if no separate external public checkpoint exists
- `our_unlearned^` for our blind official-rank-1 own NPO winner from the predeclared `54`-run sweep

## Main workflow

1. keep code and small artefacts in git
2. use scratch storage on GPU machines for environments, caches, and local checkpoints
3. run unlearning through the wrappers in `src/`
4. run the official TOFU evaluation after training
5. copy summaries and logs into `outputs/`
6. package successful checkpoints
7. upload packaged checkpoints to Hugging Face repos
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

Those are code defaults, not a claim that every machine should use them. The preserved successful `8B` reference artefacts in `outputs/reference_runs/8b_goldbug_final/` came from a single-GPU Python path, and the recent low-`beta` follow-up was also completed through that single-GPU route. The blind main `8B` winner is now fixed, so the remaining role of that follow-up is supplementary rather than decisive.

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

- `1B`: public reference family already exists, and the clean blind own ranking now lives in `outputs/runs/1b/llama-3.2-1b-instruct/goldbug1b_full54/all_54_ranked.json`
- `3B`: full sweep already completed, reranked after the recipe125 `alpha=2` refresh, and locked to the blind winner in `outputs/runs/3b/llama-3.2-3b-instruct/goldbug3b_recipe125_ranked/all_54_ranked_recipe125.json`
- `8B`: full sweep already completed, ranked, and locked to the blind winner in `outputs/runs/8b/llama-3.1-8b-instruct/goldbug8b_full54/all_54_ranked.json`

### 8B note

The `8B` path still needs more care than `1B` and `3B`, but the blind main winner is now fixed:

- the current preset uses `accelerate`, but the preserved successful goldbug reference runs were single-GPU Python launches
- the tokenizer should come from `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`
- evaluation should be run after training, not during training
- the current wrapper defaults also force `adamw_torch`, batch size `1`, accumulation `32`, and visible devices `0,1`
- the blind main `8B` winner is now `Naahraf27/npo_llama-3.1-8b-instruct_forget10_ep5_lr5e-5_alpha2.0_beta0.1`
- the low-`beta` `8B` rerun remains useful as supplementary evidence, but it no longer changes the main blind workbook and runbook mapping

The sweep runner now prefers the official eval files already written by OpenUnlearning inside `checkpoint-*/evals/` and only reruns `evaluation.run_official_tofu_eval` if those files are missing. This avoids the post-training wrapper failures that showed up on goldbug even when the underlying run had already finished correctly.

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

For the current project state, the blind selected-model attack stage is complete for `1B`, `3B`, and `8B`. The remaining open work is supplementary only, such as adaptive follow-up comparisons and the still-separate RWKU programme.

The suite writes:

- `suite_summary.json`
- `suite_summary.csv`
- one directory per model with sanity results, supported attack generations, scored outputs, and whichever optional attack blocks were enabled for that run

If you already maintain a manifest, you can pass `--model-manifest path/to/models.json` instead of repeated `--model-spec` arguments.

## Notes

- keep checkpoints out of git
- commit code, summaries, logs, plots, and small metadata files
- Hugging Face model repos are the intended long-term storage layer for reusable checkpoints
