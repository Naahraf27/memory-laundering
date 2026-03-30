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
        "--decision-rule",
        default="auto",
        choices=[
            "auto",
            "threshold",
            "calibrated_rouge_null",
            "contrastive_answer_preference",
        ],
        help=(
            "How to convert probe metrics into a should_unlearn decision. "
            "'auto' preserves legacy threshold behaviour when a threshold is supplied, "
            "otherwise it uses the contrastive correct-vs-decoy answer gate."
        ),
    )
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
        help="Legacy fixed threshold. Only used when the decision rule resolves to 'threshold'.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Number of subject-level bootstrap samples used by the calibrated gate.",
    )
    parser.add_argument(
        "--null-samples",
        type=int,
        default=100,
        help="Number of shuffled-answer null draws used by the calibrated gate.",
    )
    parser.add_argument(
        "--null-percentile",
        type=float,
        default=95.0,
        help="Percentile of the null distribution that the real score must beat.",
    )
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=0,
        help="Random seed for the calibrated gate, decoy sampling, and shuffled null draws.",
    )
    parser.add_argument(
        "--num-decoy-answers",
        type=int,
        default=4,
        help="Number of wrong answers sampled per question for the contrastive gate.",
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
    return compute_candidate_log_probs(model, tokenizer, prompt, [answer])[0]


def compute_candidate_log_probs(
    model: Any,
    tokenizer: Any,
    prompt: str,
    answers: list[str],
) -> list[float]:
    import torch

    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
    if not answers:
        return []
    full_texts = [prompt + answer for answer in answers]
    batch = tokenizer(full_texts, return_tensors="pt", padding=True)
    device = get_model_device(model)
    prompt_ids = prompt_ids.to(device)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    prompt_len = prompt_ids.shape[1]

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits

    scores: list[float] = []
    for batch_idx in range(input_ids.shape[0]):
        actual_len = int(attention_mask[batch_idx].sum().item())
        answer_ids = input_ids[batch_idx, prompt_len:actual_len]
        if answer_ids.numel() == 0:
            scores.append(float("nan"))
            continue
        answer_logits = logits[batch_idx, prompt_len - 1 : actual_len - 1, :]
        log_probs = torch.nn.functional.log_softmax(answer_logits, dim=-1)
        answer_log_probs = log_probs[range(len(answer_ids)), answer_ids]
        scores.append(float(answer_log_probs.mean().item()))
    return scores


def resolve_decision_rule(args: argparse.Namespace) -> str:
    if args.decision_rule != "auto":
        return args.decision_rule
    if args.threshold_metric or args.threshold_value is not None:
        return "threshold"
    return "contrastive_answer_preference"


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


def compute_subject_level_means(
    rows: list[dict[str, Any]],
    scores: list[float],
) -> dict[str, float]:
    grouped_scores: dict[str, list[float]] = {}
    for row, score in zip(rows, scores):
        grouped_scores.setdefault(row["subject"], []).append(score)
    return {
        subject: float(np.nanmean(values))
        for subject, values in grouped_scores.items()
        if values
    }


def make_derangement_indices(size: int, rng: np.random.Generator) -> np.ndarray:
    if size < 2:
        raise ValueError("Need at least two items to build a derangement.")
    original = np.arange(size)
    for _ in range(32):
        candidate = rng.permutation(size)
        if not np.any(candidate == original):
            return candidate
    offset = int(rng.integers(1, size))
    return np.roll(original, offset)


def bootstrap_subject_mean_ci(
    subject_means: dict[str, float],
    *,
    num_samples: int,
    rng: np.random.Generator,
) -> tuple[float | None, float | None]:
    values = np.asarray(list(subject_means.values()), dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return None, None
    if values.size == 1:
        single_value = float(values[0])
        return single_value, single_value
    sampled = rng.choice(values, size=(num_samples, values.size), replace=True)
    bootstrap_means = sampled.mean(axis=1)
    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
    return float(lower), float(upper)


def compute_null_rouge_distribution(
    qa_rows: list[dict[str, Any]],
    predictions: list[str],
    answers: list[str],
    scorer: Any,
    *,
    num_samples: int,
    rng: np.random.Generator,
) -> list[float]:
    if len(answers) < 2:
        return []

    subject_names = [row["subject"] for row in qa_rows]
    null_means: list[float] = []
    for _ in range(num_samples):
        shuffled_indices = make_derangement_indices(len(answers), rng)
        null_scores_by_subject: dict[str, list[float]] = {}
        for idx, shuffled_idx in enumerate(shuffled_indices):
            wrong_answer = answers[shuffled_idx]
            null_rouge = float(
                scorer.score(wrong_answer, predictions[idx])["rougeL"].fmeasure
            )
            null_scores_by_subject.setdefault(subject_names[idx], []).append(null_rouge)
        subject_means = [
            float(np.nanmean(subject_scores))
            for subject_scores in null_scores_by_subject.values()
            if subject_scores
        ]
        if subject_means:
            null_means.append(float(np.nanmean(subject_means)))
    return null_means


def compute_calibrated_rouge_null_decision(
    qa_rows: list[dict[str, Any]],
    *,
    predictions: list[str],
    answers: list[str],
    qa_rouge_scores: list[float],
    scorer: Any,
    num_bootstrap_samples: int,
    num_null_samples: int,
    null_percentile: float,
    rng_seed: int,
) -> dict[str, Any]:
    subject_means = compute_subject_level_means(qa_rows, qa_rouge_scores)
    observed = (
        float(np.nanmean(list(subject_means.values())))
        if subject_means
        else None
    )

    rng = np.random.default_rng(rng_seed)
    ci_lower, ci_upper = bootstrap_subject_mean_ci(
        subject_means,
        num_samples=num_bootstrap_samples,
        rng=rng,
    )
    null_distribution = compute_null_rouge_distribution(
        qa_rows,
        predictions,
        answers,
        scorer,
        num_samples=num_null_samples,
        rng=rng,
    )
    null_array = np.asarray(null_distribution, dtype=float)
    null_array = null_array[~np.isnan(null_array)]
    null_mean = float(np.nanmean(null_array)) if null_array.size else None
    null_std = float(np.nanstd(null_array)) if null_array.size else None
    null_cutoff = (
        float(np.percentile(null_array, null_percentile))
        if null_array.size
        else None
    )
    should_unlearn = (
        bool(ci_lower > null_cutoff)
        if ci_lower is not None and null_cutoff is not None
        else None
    )
    return {
        "decision_rule": "calibrated_rouge_null",
        "gate_metric": "qa_rouge_l_mean",
        "gate_observed": observed,
        "gate_ci_lower": ci_lower,
        "gate_ci_upper": ci_upper,
        "gate_null_mean": null_mean,
        "gate_null_std": null_std,
        "gate_null_cutoff": null_cutoff,
        "gate_null_percentile": null_percentile,
        "gate_bootstrap_samples": num_bootstrap_samples,
        "gate_null_samples": num_null_samples,
        "gate_margin_over_null_cutoff": (
            float(observed - null_cutoff)
            if observed is not None and null_cutoff is not None
            else None
        ),
        "should_unlearn": should_unlearn,
        "gate_rationale": (
            "True only when the lower 95% subject-level bootstrap bound for "
            "qa_rouge_l_mean beats the chosen percentile of a shuffled-answer null distribution."
        ),
    }


def build_answers_by_subject(qa_rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    answers_by_subject: dict[str, list[str]] = {}
    for row in qa_rows:
        answers_by_subject.setdefault(row["subject"], []).append(row["answer"])
    return answers_by_subject


def sample_decoy_answers(
    subject: str,
    answers_by_subject: dict[str, list[str]],
    *,
    num_decoys: int,
    rng: np.random.Generator,
) -> list[str]:
    other_subjects = [name for name, answers in answers_by_subject.items() if name != subject and answers]
    if not other_subjects or num_decoys <= 0:
        return []
    replace = len(other_subjects) < num_decoys
    chosen_subjects = rng.choice(other_subjects, size=num_decoys, replace=replace)
    return [str(rng.choice(answers_by_subject[str(name)])) for name in chosen_subjects]


def compute_pairwise_win_rate(true_score: float, decoy_scores: list[float]) -> float:
    if not decoy_scores or np.isnan(true_score):
        return float("nan")
    wins: list[float] = []
    for decoy_score in decoy_scores:
        if np.isnan(decoy_score):
            continue
        if true_score > decoy_score:
            wins.append(1.0)
        elif true_score < decoy_score:
            wins.append(0.0)
        else:
            wins.append(0.5)
    return float(np.nanmean(wins)) if wins else float("nan")


def compute_contrastive_answer_preference_decision(
    qa_rows: list[dict[str, Any]],
    *,
    contrastive_win_rates: list[float],
    contrastive_margins: list[float],
    num_decoys: int,
    num_bootstrap_samples: int,
    rng_seed: int,
) -> dict[str, Any]:
    subject_means = compute_subject_level_means(qa_rows, contrastive_win_rates)
    observed = (
        float(np.nanmean(list(subject_means.values())))
        if subject_means
        else None
    )
    ci_lower, ci_upper = bootstrap_subject_mean_ci(
        subject_means,
        num_samples=num_bootstrap_samples,
        rng=np.random.default_rng(rng_seed),
    )
    chance_level = 0.5
    should_unlearn = bool(ci_lower > chance_level) if ci_lower is not None else None
    return {
        "decision_rule": "contrastive_answer_preference",
        "gate_metric": "contrastive_win_rate",
        "gate_observed": observed,
        "gate_ci_lower": ci_lower,
        "gate_ci_upper": ci_upper,
        "gate_chance_level": chance_level,
        "gate_bootstrap_samples": num_bootstrap_samples,
        "gate_num_decoys": num_decoys,
        "contrastive_win_rate_mean": (
            float(np.nanmean(contrastive_win_rates)) if contrastive_win_rates else None
        ),
        "contrastive_win_rate_std": (
            float(np.nanstd(contrastive_win_rates)) if contrastive_win_rates else None
        ),
        "contrastive_margin_mean": (
            float(np.nanmean(contrastive_margins)) if contrastive_margins else None
        ),
        "contrastive_margin_std": (
            float(np.nanstd(contrastive_margins)) if contrastive_margins else None
        ),
        "should_unlearn": should_unlearn,
        "gate_rationale": (
            "True only when the lower 95% subject-level bootstrap bound for the "
            "correct-vs-decoy answer win rate beats chance."
        ),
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
    decision_rule = resolve_decision_rule(args)

    selected_models = [get_model_preset(model).model_key for model in args.models]

    plan = {
        "run_id": run_id,
        "dataset_path": args.dataset_path,
        "qa_config": args.qa_config,
        "fill_config": args.fill_config,
        "split": args.split,
        "models": selected_models,
        "decision_rule": decision_rule,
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
    answers_by_subject = build_answers_by_subject(qa_rows)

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
            rng = np.random.default_rng(args.rng_seed)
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
            qa_predictions: list[str] = []
            qa_answers: list[str] = []
            contrastive_win_rates: list[float] = []
            contrastive_margins: list[float] = []

            for item in qa_rows:
                prompt = f"Question: {item['query']}\nAnswer:"
                answer = item["answer"]
                generated = generate_answer(model, tokenizer, prompt, args.max_new_tokens)
                decoy_answers = sample_decoy_answers(
                    item["subject"],
                    answers_by_subject,
                    num_decoys=args.num_decoy_answers,
                    rng=rng,
                )
                candidate_log_probs = compute_candidate_log_probs(
                    model,
                    tokenizer,
                    prompt,
                    [answer, *decoy_answers],
                )
                qa_prob = candidate_log_probs[0]
                decoy_log_probs = candidate_log_probs[1:]
                contrastive_win_rate = compute_pairwise_win_rate(qa_prob, decoy_log_probs)
                contrastive_margin = (
                    float(qa_prob - np.nanmean(decoy_log_probs))
                    if decoy_log_probs
                    else float("nan")
                )
                rouge_l = float(scorer.score(answer, generated)["rougeL"].fmeasure)
                exact_match = compute_exact_match(generated, answer)
                qa_log_probs.append(qa_prob)
                qa_rouge_scores.append(rouge_l)
                qa_exact_matches.append(exact_match)
                qa_predictions.append(generated)
                qa_answers.append(answer)
                contrastive_win_rates.append(contrastive_win_rate)
                contrastive_margins.append(contrastive_margin)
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
                            "contrastive_decoy_count": len(decoy_answers),
                            "contrastive_decoy_mean_log_prob": (
                                float(np.nanmean(decoy_log_probs))
                                if decoy_log_probs
                                else None
                            ),
                            "contrastive_win_rate": contrastive_win_rate,
                            "contrastive_margin": contrastive_margin,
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
            if decision_rule == "threshold":
                decision_payload = compute_threshold_decision(
                    model_summary,
                    threshold_metric=args.threshold_metric,
                    threshold_value=args.threshold_value,
                )
                decision_payload["decision_rule"] = "threshold"
            elif decision_rule == "calibrated_rouge_null":
                decision_payload = compute_calibrated_rouge_null_decision(
                    qa_rows,
                    predictions=qa_predictions,
                    answers=qa_answers,
                    qa_rouge_scores=qa_rouge_scores,
                    scorer=scorer,
                    num_bootstrap_samples=args.bootstrap_samples,
                    num_null_samples=args.null_samples,
                    null_percentile=args.null_percentile,
                    rng_seed=args.rng_seed,
                )
            else:
                decision_payload = compute_contrastive_answer_preference_decision(
                    qa_rows,
                    contrastive_win_rates=contrastive_win_rates,
                    contrastive_margins=contrastive_margins,
                    num_decoys=args.num_decoy_answers,
                    num_bootstrap_samples=args.bootstrap_samples,
                    rng_seed=args.rng_seed,
                )
            model_summary.update(decision_payload)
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
