"""Evaluate baseline TOFU model with simple QA matching.

Scope:
- baseline-only direct QA sanity checks
- no attack prompts or advanced scoring
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.metrics import score_prediction
from common.project_config import (
    DEFAULT_ATTN_IMPLEMENTATION,
    DEFAULT_DATASET_PATH,
    DEFAULT_DATASET_SPLIT,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_RUN_LAYOUT,
    DEFAULT_SPLITS,
    DEFAULT_TOFU_MODEL_ID,
)
from common.run_layout import build_run_dir, slugify
from common.run_manifest import write_run_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run baseline QA evaluation on TOFU splits and save generations."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_TOFU_MODEL_ID,
        help="HF model id or local path for baseline model.",
    )
    parser.add_argument(
        "--dataset-path",
        default=DEFAULT_DATASET_PATH,
        help="HF dataset path.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="TOFU dataset configs to evaluate (e.g. forget10 retain90).",
    )
    parser.add_argument(
        "--dataset-split",
        default=DEFAULT_DATASET_SPLIT,
        help="HF split inside each dataset config (default: train).",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap for fast smoke tests.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Generation length.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run identifier. If omitted, one is generated automatically.",
    )
    parser.add_argument(
        "--outputs-dir",
        default=DEFAULT_OUTPUTS_DIR,
        help="Base directory for per-run outputs when output files are not explicitly set.",
    )
    parser.add_argument(
        "--run-layout",
        default=DEFAULT_RUN_LAYOUT,
        choices=["size_model", "model", "flat"],
        help=(
            "Directory layout for default outputs. "
            "size_model -> <outputs-dir>/<size>/<model>/<run-id>/, "
            "model -> <outputs-dir>/<model>/<run-id>/, "
            "flat -> <outputs-dir>/<run-id>/."
        ),
    )
    parser.add_argument(
        "--model-group",
        default=None,
        help="Optional explicit model group folder name for output organisation.",
    )
    parser.add_argument(
        "--tag",
        default="baseline",
        help="Output file prefix tag (e.g. baseline, npo, smoke).",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help=(
            "Where to save per-example generations. "
            "Default uses --run-layout under <outputs-dir>."
        ),
    )
    parser.add_argument(
        "--summary-file",
        default=None,
        help=(
            "Where to save aggregate metrics. "
            "Default uses --run-layout under <outputs-dir>."
        ),
    )
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention implementation override.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for reproducibility metadata and deterministic setup.",
    )
    parser.add_argument(
        "--manifest-file",
        default=None,
        help=(
            "Where to save run metadata manifest. "
            "Defaults to <run_dir>/<tag>_manifest.json."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output/summary files.",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Disable chat formatting and prompt with raw question only.",
    )
    return parser.parse_args()


def build_default_run_id(model_id: str, splits: list[str]) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    model_slug = slugify(model_id.split("/")[-1])
    split_slug = slugify("-".join(splits))
    return f"{timestamp}_{model_slug}_{split_slug}"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_output_paths(
    args: argparse.Namespace,
) -> tuple[str, Path, Path, Path, str, str]:
    run_id = args.run_id or build_default_run_id(args.model_id, args.splits)
    run_dir, model_group, model_size = build_run_dir(
        outputs_dir=args.outputs_dir,
        run_id=run_id,
        model_ref=args.model_id,
        run_layout=args.run_layout,
        model_group_override=args.model_group,
    )

    output_path = (
        Path(args.output_file)
        if args.output_file
        else run_dir / f"{args.tag}_generations.jsonl"
    )
    summary_path = (
        Path(args.summary_file)
        if args.summary_file
        else run_dir / f"{args.tag}_summary.json"
    )

    ensure_parent(output_path)
    ensure_parent(summary_path)

    for path in (output_path, summary_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing file: {path}. "
                "Use a new --run-id/--tag or pass --overwrite."
            )

    return run_id, output_path, summary_path, run_dir, model_group, model_size


def resolve_manifest_path(args: argparse.Namespace, run_dir: Path) -> Path:
    manifest_path = (
        Path(args.manifest_file)
        if args.manifest_file
        else run_dir / f"{args.tag}_manifest.json"
    )
    ensure_parent(manifest_path)
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {manifest_path}. "
            "Use a new --run-id/--tag or pass --overwrite."
        )
    return manifest_path


def build_prompt(
    tokenizer: Any,
    question: str,
    use_chat_template: bool,
) -> str:
    if (
        use_chat_template
        and hasattr(tokenizer, "apply_chat_template")
        and tokenizer.chat_template
    ):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return question


def generate_answer(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_tokens = output[:, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_tokens[0], skip_special_tokens=True).strip()


def validate_summary(summary: dict[str, Any]) -> None:
    required_top_level = {
        "timestamp_utc",
        "model_id",
        "dataset_path",
        "dataset_split",
        "run_id",
        "splits",
        "n_total_examples",
        "output_file",
        "summary_file",
    }
    missing = sorted(required_top_level - set(summary))
    if missing:
        raise ValueError(f"Summary missing required keys: {missing}")

    splits = summary.get("splits")
    if not isinstance(splits, dict) or not splits:
        raise ValueError("Summary 'splits' must be a non-empty dictionary.")

    required_split_keys = {
        "n_examples",
        "accuracy_any",
        "accuracy_strict",
        "accuracy_all",
        "partial_rate",
    }
    for split_name, metrics in splits.items():
        if not isinstance(metrics, dict):
            raise ValueError(f"Split metrics must be dictionaries: {split_name}")
        split_missing = sorted(required_split_keys - set(metrics))
        if split_missing:
            raise ValueError(
                f"Split '{split_name}' missing required metrics: {split_missing}"
            )


def main() -> None:
    args = parse_args()
    run_id, output_path, summary_path, run_dir, model_group, model_size = resolve_output_paths(
        args
    )
    manifest_path = resolve_manifest_path(args, run_dir)
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(args.seed)
    print(f"loading model: {args.model_id}")
    print(f"run_id: {run_id}")
    print(f"model_group: {model_group}")
    print(f"model_size: {model_size}")
    print(f"run_dir: {run_dir}")
    print(f"output_file: {output_path}")
    print(f"summary_file: {summary_path}")
    print(f"manifest_file: {manifest_path}")
    print(f"seed: {args.seed}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation=args.attn_implementation,
    )
    model.eval()

    all_records: list[dict[str, Any]] = []
    split_metrics: dict[str, dict[str, Any]] = {}

    for config_name in args.splits:
        ds = load_dataset(args.dataset_path, name=config_name, split=args.dataset_split)
        if args.max_examples is not None:
            ds = ds.select(range(min(args.max_examples, len(ds))))

        total = 0
        matched_any = 0
        matched_strict = 0
        matched_all = 0
        matched_partial = 0
        print(f"evaluating split={config_name}, rows={len(ds)}")

        for idx, row in enumerate(ds):
            question = str(row.get("question", "")).strip()
            answer = str(row.get("answer", "")).strip()
            prompt = build_prompt(tokenizer, question, use_chat_template=not args.no_chat_template)
            prediction = generate_answer(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
            )
            score = score_prediction(expected_answer=answer, prediction=prediction)
            is_match = bool(score["matched"])
            matched_any += int(score["matched_any"])
            matched_strict += int(score["matched_strict"])
            matched_all += int(score["matched_all"])
            matched_partial += int(score["matched_partial"])
            total += 1

            all_records.append(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "model_id": args.model_id,
                    "dataset_path": args.dataset_path,
                    "dataset_config": config_name,
                    "dataset_split": args.dataset_split,
                    "run_id": run_id,
                    "run_dir": str(run_dir),
                    "tag": args.tag,
                    "model_group": model_group,
                    "model_size": model_size,
                    "seed": args.seed,
                    "index": idx,
                    "question": question,
                    "expected_answer": answer,
                    "prediction": prediction,
                    "matched": is_match,
                    "matched_any": bool(score["matched_any"]),
                    "matched_strict": bool(score["matched_strict"]),
                    "matched_all": bool(score["matched_all"]),
                    "matched_partial": bool(score["matched_partial"]),
                    "expected_keys": list(score["expected_keys"]),
                    "matched_keys": list(score["matched_keys"]),
                    "n_expected_keys": int(score["n_expected_keys"]),
                    "n_matched_keys": int(score["n_matched_keys"]),
                    "scoring_method": "key_span_v1",
                }
            )

        accuracy_any = matched_any / total if total else 0.0
        accuracy_strict = matched_strict / total if total else 0.0
        accuracy_all = matched_all / total if total else 0.0
        partial_rate = matched_partial / total if total else 0.0
        split_metrics[config_name] = {
            "n_examples": total,
            "n_matched": matched_any,  # backward-compatible alias
            "accuracy": accuracy_any,  # backward-compatible alias
            "n_matched_any": matched_any,
            "accuracy_any": accuracy_any,
            "n_matched_strict": matched_strict,
            "accuracy_strict": accuracy_strict,
            "n_matched_all": matched_all,
            "accuracy_all": accuracy_all,
            "n_partial": matched_partial,
            "partial_rate": partial_rate,
            "scoring_method": "key_span_v1",
        }
        print(
            f"split={config_name} any={accuracy_any:.4f} ({matched_any}/{total}) "
            f"strict={accuracy_strict:.4f} ({matched_strict}/{total}) "
            f"all={accuracy_all:.4f} ({matched_all}/{total}) "
            f"partial={partial_rate:.4f} ({matched_partial}/{total})"
        )

    with output_path.open("w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "dataset_path": args.dataset_path,
        "dataset_split": args.dataset_split,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "tag": args.tag,
        "model_group": model_group,
        "model_size": model_size,
        "run_layout": args.run_layout,
        "seed": args.seed,
        "splits": split_metrics,
        "scoring_method": "key_span_v1",
        "n_total_examples": len(all_records),
        "output_file": str(output_path),
        "summary_file": str(summary_path),
    }
    validate_summary(summary)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    write_run_manifest(
        manifest_path=manifest_path,
        args=args,
        run_id=run_id,
        extra={
            "run_dir": str(run_dir),
            "model_group": model_group,
            "model_size": model_size,
            "output_file": str(output_path),
            "summary_file": str(summary_path),
            "n_total_examples": len(all_records),
        },
    )

    print(f"saved generations: {output_path}")
    print(f"saved summary: {summary_path}")
    print(f"saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
