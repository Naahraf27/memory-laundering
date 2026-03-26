# Memory Laundering

This repository manages unlearning, evaluation, checkpoint packaging, and attack experiments for TOFU and RWKU.

The code in this repo does not reimplement OpenUnlearning. It wraps OpenUnlearning so runs are easier to reproduce, rank, package, and reuse later.

## Main workflow

1. keep code and small artefacts in git
2. use scratch storage on GPU machines for environments, caches, and local checkpoints
3. run unlearning through the wrappers in `src/`
4. run the official TOFU evaluation after training
5. copy summaries and logs into `outputs/`
6. package successful checkpoints
7. upload packaged checkpoints to private Hugging Face repos
8. load those checkpoints later for attacks and write-up work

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
python src/run_unlearning.py \
  --open-unlearning-dir /path/to/open-unlearning \
  --trainer NPO \
  --model Llama-3.2-3B-Instruct \
  --run-id goldbug_3b_real_01 \
  --overwrite
```

Model presets now also apply the launcher and device defaults that worked best on goldbug:

- `1B` and `3B` default to a clean single-process path with `CUDA_VISIBLE_DEVICES=0`
- `8B` defaults to `accelerate`, `2` processes, `CUDA_VISIBLE_DEVICES=0,1`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=32`, and `trainer.args.optim=adamw_torch`

This writes run metadata to:

```text
<open-unlearning-dir>/saves/unlearn/<task-name>/memory_laundering_run.json
```

## Official TOFU evaluation

The lightweight evaluation scripts in this repo are useful for quick checks, but ranking sweep runs should use the official OpenUnlearning TOFU benchmark:

```bash
python src/run_official_tofu_eval.py \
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

To replicate the NPO grid used for the public 1B TOFU models on 3B or 8B, use the sweep runner:

```bash
python src/tofu_sweep.py \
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
- alpha: `1`, `3`, `5`
- beta: `0.05`, `0.1`, `0.5`

That is `54` runs per model size.

### 8B note

The 8B TOFU checkpoint needs more care than 1B and 3B:

- it should use `accelerate` rather than the plain single-process launcher
- the tokenizer should come from `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`
- evaluation should be run after training, not during training
- the current wrapper defaults also force `adamw_torch`, batch size `1`, accumulation `32`, and visible devices `0,1`

The sweep runner now prefers the official eval files already written by OpenUnlearning inside `checkpoint-*/evals/` and only reruns `src/run_official_tofu_eval.py` if those files are missing. This avoids the post-training wrapper failures that showed up on goldbug even when the underlying run had already finished correctly.

## Ranking TOFU runs

Once the sweep summaries are copied into `outputs/runs`, rank them with:

```bash
python src/rank_tofu_models.py \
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
python src/rwku_memorisation_check.py \
  --models Llama-3.2-1B-Instruct Llama-3.2-3B-Instruct \
  --threshold-metric qa_rouge_l_mean \
  --threshold-value 0.20 \
  --outputs-dir outputs/rwku_memorisation \
  --overwrite
```

The script writes:

- a summary JSON with per-model metrics and a `should_unlearn` decision if you set a threshold
- a JSONL details file with per-example probe outputs

RWKU uses the base Llama models, not the TOFU finetuned checkpoints, so you need access to the gated Meta repos or a local mirror of those models.

## Packaging a finished checkpoint

Once a run finishes, package the final checkpoint into a smaller reusable directory:

```bash
python src/package_checkpoint.py \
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
python src/push_checkpoint_to_hf.py \
  --local-dir /scratch0/$USER/runtime/staged-checkpoints/<task-name> \
  --repo-id your-hf-name/<task-name> \
  --private
```

Use `--dry-run` first if you want to inspect the upload plan.

## Reusing a checkpoint later

Once uploaded, the rest of the repo can load it directly with the Hugging Face repo id:

```bash
python src/evaluate_unlearned.py --model-id your-hf-name/<task-name> --overwrite
python src/generate.py --model-id your-hf-name/<task-name> --prompt-file data/prompts_forget.jsonl --output-file outputs/test.jsonl --dry-run
python src/loglik_probe.py --model-id your-hf-name/<task-name> --input-file data/prompts_forget.jsonl --run-id probe_demo --overwrite
```

## Notes

- keep checkpoints out of git
- commit code, summaries, logs, plots, and small metadata files
- private Hugging Face model repos are the intended long-term storage layer for reusable checkpoints
