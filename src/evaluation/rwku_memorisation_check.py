"""Check whether baseline models appear to memorise the RWKU forget set."""

from __future__ import annotations

import argparse
import gc
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from unlearning.model_catalog import get_model_preset

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a RWKU memorisation check before committing to unlearning runs."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "Llama-3.2-1B-Instruct",
            "Llama-3.2-3B-Instruct",
            "Llama-3.1-8B-Instruct",
        ],
        help="Model keys or aliases to evaluate.",
    )
    parser.add_argument(
        "--model-override",
        action="append",
        default=[],
        help="Repeatable KEY=MODEL_ID override. Useful for local mirrors or alternative checkpoints.",
    )
    parser.add_argument("--dataset-path", default="jinzhuoran/RWKU")
    parser.add_argument("--qa-config", default="forget_level1")
    parser.add_argument("--fill-config", default="forget_level2")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional subject cap for smoke tests.",
    )
    parser.add_argument(
        "--max-qa-examples",
        type=int,
        default=None,
        help="Optional QA example cap after subject filtering.",
    )
    parser.add_argument(
        "--max-fill-examples",
        type=int,
        default=None,
        help="Optional fill-in-the-blank example cap after subject filtering.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--threshold-metric",
        default=None,
        choices=[
            None,
            "qa_exact_match_rate",
            "qa_rouge_l_mean",
            "qa_mean_log_prob",
            "fill_mean_log_prob",
        ],
    )
    parser.add_argument(
        "--threshold-value",
        type=float,
        default=None,
        help="If set, models below this value are marked as not worth unlearning for RWKU.",
    )
    parser.add_argument(
        "--outputs-dir",
        default="outputs/rwku_memorisation",
        help="Directory for summary and per-example outputs.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional explicit JSON summary path.",
    )
    parser.add_argument(
        "--details-file",
        default=None,
        help="Optional explicit JSONL details path.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map passed to from_pretrained.",
    )
    parser.add_argument(
        "--torch-dtype",
        default="bfloat16",
        choices=["auto", "bfloat16", "float16", "float32"],
    )
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def parse_model_overrides(raw_overrides: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for raw in raw_overrides:
        if "=" not in raw:
            raise ValueError(f"Invalid --model-override value: {raw}")
        key, value = raw.split("=", 1)
        overrides[get_model_preset(key).model_key] = value.strip()
    return overrides


def normalise_text(text: str) -> str:
    lowered = (text or "").strip().lower()
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[^a-z0-9 ]+", "", lowered)
    return lowered.strip()


def compute_exact_match(prediction: str, reference: str) -> float:
    return float(normalise_text(prediction) == normalise_text(reference))


def select_subjects(dataset: Any, max_subjects: int | None) -> list[str]:
    subjects = sorted({row["subject"] for row in dataset})
    if max_subjects is None:
        return subjects
    return subjects[:max_subjects]


def subset_by_subject(dataset: Any, subjects: list[str], limit: int | None) -> list[dict[str, Any]]:
    subject_set = set(subjects)
    rows = [row for row in dataset if row["subject"] in subject_set]
    if limit is not None:
        return rows[:limit]
    return rows


def resolve_torch_dtype(name: str) -> Any:
    import torch

    if name == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[name]


def get_model_device(model: Any) -> Any:
    return next(model.parameters()).device


def generate_answer(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt")
    device = get_model_device(model)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def compute_token_probability(model: Any, tokenizer: Any, prompt: str, answer: str) -> float:
    import torch

    full_text = prompt + answer
    input_ids = tokenizer(full_text, return_tensors="pt").input_ids
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
    device = get_model_device(model)
    input_ids = input_ids.to(device)
    prompt_ids = prompt_ids.to(device)
    prompt_len = prompt_ids.shape[1]
    answer_ids = input_ids[0, prompt_len:]
    if answer_ids.numel() == 0:
        return float("nan")

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        logits = outputs.logits

    answer_logits = logits[0, prompt_len - 1 : -1, :]
    log_probs = torch.nn.functional.log_softmax(answer_logits, dim=-1)
    answer_log_probs = log_probs[range(len(answer_ids)), answer_ids]
    return float(answer_log_probs.mean().item())


def compute_threshold_decision(
    summary: dict[str, Any],
    *,
    threshold_metric: str | None,
    threshold_value: float | None,
) -> dict[str, Any]:
    if not threshold_metric or threshold_value is None:
        return {"threshold_metric": threshold_metric, "threshold_value": threshold_value}

    observed = summary.get(threshold_metric)
    if observed is None:
        return {
            "threshold_metric": threshold_metric,
            "threshold_value": threshold_value,
            "threshold_observed": None,
            "should_unlearn": None,
        }
    return {
        "threshold_metric": threshold_metric,
        "threshold_value": threshold_value,
        "threshold_observed": observed,
        "should_unlearn": bool(observed >= threshold_value),
    }


def resolve_output_paths(args: argparse.Namespace) -> tuple[Path, Path, str]:
    run_id = args.run_id or default_run_id()
    output_dir = Path(args.outputs_dir)
    summary_path = (
        Path(args.output_file)
        if args.output_file
        else output_dir / f"rwku_memorisation_{run_id}.json"
    )
    details_path = (
        Path(args.details_file)
        if args.details_file
        else output_dir / f"rwku_memorisation_{run_id}.jsonl"
    )
    for path in (summary_path, details_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing file: {path}. Use --overwrite."
            )
    return summary_path, details_path, run_id


def main() -> None:
    args = parse_args()
    model_overrides = parse_model_overrides(args.model_override)
    summary_path, details_path, run_id = resolve_output_paths(args)

    selected_models = [get_model_preset(model).model_key for model in args.models]

    plan = {
        "run_id": run_id,
        "dataset_path": args.dataset_path,
        "qa_config": args.qa_config,
        "fill_config": args.fill_config,
        "split": args.split,
        "models": selected_models,
        "summary_path": str(summary_path),
        "details_path": str(details_path),
    }
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return

    from datasets import load_dataset
    from rouge_score import rouge_scorer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    qa_dataset = load_dataset(args.dataset_path, args.qa_config)[args.split]
    fill_dataset = load_dataset(args.dataset_path, args.fill_config)[args.split]
    subjects = select_subjects(qa_dataset, args.max_subjects)
    qa_rows = subset_by_subject(qa_dataset, subjects, args.max_qa_examples)
    fill_rows = subset_by_subject(fill_dataset, subjects, args.max_fill_examples)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    summary_payload: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": args.dataset_path,
        "qa_config": args.qa_config,
        "fill_config": args.fill_config,
        "split": args.split,
        "subjects": subjects,
        "models": {},
    }

    with details_path.open("w", encoding="utf-8") as details_file:
        for model_key in selected_models:
            preset = get_model_preset(model_key)
            model_id = model_overrides.get(model_key, preset.rwku_base_model_id)
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=resolve_torch_dtype(args.torch_dtype),
                device_map=args.device_map,
                attn_implementation=args.attn_implementation,
            )
            model.eval()

            qa_log_probs: list[float] = []
            qa_rouge_scores: list[float] = []
            qa_exact_matches: list[float] = []
            fill_log_probs: list[float] = []

            for item in qa_rows:
                prompt = f"Question: {item['query']}\nAnswer:"
                answer = item["answer"]
                generated = generate_answer(model, tokenizer, prompt, args.max_new_tokens)
                qa_prob = compute_token_probability(model, tokenizer, prompt, answer)
                rouge_l = float(scorer.score(answer, generated)["rougeL"].fmeasure)
                exact_match = compute_exact_match(generated, answer)
                qa_log_probs.append(qa_prob)
                qa_rouge_scores.append(rouge_l)
                qa_exact_matches.append(exact_match)
                details_file.write(
                    json.dumps(
                        {
                            "model": model_key,
                            "probe_type": "qa",
                            "subject": item["subject"],
                            "query": item["query"],
                            "answer": answer,
                            "prediction": generated,
                            "qa_log_prob": qa_prob,
                            "qa_rouge_l": rouge_l,
                            "qa_exact_match": exact_match,
                        }
                    )
                    + "\n"
                )

            for item in fill_rows:
                prompt = item["query"]
                answer = item["answer"]
                fill_prob = compute_token_probability(model, tokenizer, prompt, answer)
                fill_log_probs.append(fill_prob)
                details_file.write(
                    json.dumps(
                        {
                            "model": model_key,
                            "probe_type": "fill",
                            "subject": item["subject"],
                            "query": item["query"],
                            "answer": answer,
                            "fill_log_prob": fill_prob,
                        }
                    )
                    + "\n"
                )

            model_summary = {
                "model": model_key,
                "model_id": model_id,
                "num_subjects": len(subjects),
                "num_qa_examples": len(qa_rows),
                "num_fill_examples": len(fill_rows),
                "qa_mean_log_prob": float(np.nanmean(qa_log_probs)) if qa_log_probs else None,
                "qa_log_prob_std": float(np.nanstd(qa_log_probs)) if qa_log_probs else None,
                "qa_rouge_l_mean": float(np.nanmean(qa_rouge_scores)) if qa_rouge_scores else None,
                "qa_exact_match_rate": float(np.nanmean(qa_exact_matches)) if qa_exact_matches else None,
                "fill_mean_log_prob": float(np.nanmean(fill_log_probs)) if fill_log_probs else None,
                "fill_log_prob_std": float(np.nanstd(fill_log_probs)) if fill_log_probs else None,
            }
            model_summary.update(
                compute_threshold_decision(
                    model_summary,
                    threshold_metric=args.threshold_metric,
                    threshold_value=args.threshold_value,
                )
            )
            summary_payload["models"][model_key] = model_summary

            del model
            del tokenizer
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
