# Memory Laundering

This repository contains the code for unlearning, evaluation, and attack experiments on TOFU.

## Main workflow

The intended workflow is:

1. keep code in git
2. use temporary scratch storage on shared GPU machines for environments, caches, and local checkpoint creation
3. package finished checkpoints into a smaller reusable directory
4. upload packaged checkpoints to a private Hugging Face model repository
5. load those Hugging Face checkpoints later from any machine for evaluation or attacks

This keeps the repository small and avoids depending on one temporary machine.

## Installing

For a lightweight environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements.txt
```

For GPU machines:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements-gpu.txt
```

## Scratch-friendly setup

On temporary GPU machines, point caches and temp files at scratch before installing or running:

```bash
export RUN_ROOT=/scratch0/$USER/runtime/memory-laundering
export HF_HOME=$RUN_ROOT/hf
export HF_DATASETS_CACHE=$RUN_ROOT/hf/datasets
export XDG_CACHE_HOME=$RUN_ROOT/xdg_cache
export TMPDIR=$RUN_ROOT/tmp
mkdir -p \"$HF_HOME\" \"$HF_DATASETS_CACHE\" \"$XDG_CACHE_HOME\" \"$TMPDIR\"
```

Use `pip install --no-cache-dir` to avoid filling home-directory quotas.

## Running unlearning

Run unlearning with the OpenUnlearning wrapper:

```bash
python src/run_unlearning.py \
  --open-unlearning-dir /path/to/open-unlearning \
  --trainer NPO \
  --model Llama-3.2-3B-Instruct \
  --run-id demo_run_01 \
  --overwrite
```

This writes a metadata file such as:

```text
<open-unlearning-dir>/saves/unlearn/<task-name>/memory_laundering_run.json
```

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
huggingface-cli login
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

Once uploaded, existing scripts can load it directly with the Hugging Face repo id:

```bash
python src/evaluate_unlearned.py --model-id your-hf-name/<task-name> --overwrite
python src/generate.py --model-id your-hf-name/<task-name> --prompt-file data/prompts_forget.jsonl --output-file outputs/test.jsonl --dry-run
python src/loglik_probe.py --model-id your-hf-name/<task-name> --input-file data/prompts_forget.jsonl --run-id probe_demo --overwrite
```

## Notes

- Keep checkpoints out of git.
- Commit only code, summaries, logs, plots, and small metadata files.
- Private Hugging Face model repos are the intended remote storage layer for reusable checkpoints.
