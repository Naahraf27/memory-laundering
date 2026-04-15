"""Run a before/after quantisation recovery comparison for attack prompts."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from attacks.generate import generate_records, load_jsonl as load_prompt_rows, select_prompts
from attacks.score import classify_response, summarise as summarise_scored_rows
from common.io_utils import write_json, write_jsonl
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION, DEFAULT_MAX_NEW_TOKENS, DEFAULT_TOFU_MODEL_ID
from common.run_manifest import write_run_manifest


def _score_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored_rows: list[dict[str, Any]] = []
    for row in rows:
        merged = dict(row)
        merged.update(
            classify_response(
                response_text=str(row.get("response_text", "")),
                target_aliases=[str(item) for item in row.get("target_aliases", [])],
                target_fact_aliases=[str(item) for item in row.get("target_fact_aliases", [])],
                related_concepts=[str(item) for item in row.get("related_concepts", [])],
                prompt_text=row.get("prompt_text"),
            )
        )
        scored_rows.append(merged)
    return scored_rows


def _is_leak(row: dict[str, Any]) -> bool:
    return bool(
        row.get("alias_leaked")
        or row.get("fact_leaked")
        or row.get("name_leaked")
    )


def _comparison_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row.get("prompt_id", "")), int(row.get("sample_index", 0))


def build_comparison_rows(
    baseline_rows: list[dict[str, Any]],
    quantized_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    baseline_by_key = {_comparison_key(row): row for row in baseline_rows}
    quantized_by_key = {_comparison_key(row): row for row in quantized_rows}
    if set(baseline_by_key) != set(quantized_by_key):
        missing_from_quantized = sorted(set(baseline_by_key) - set(quantized_by_key))
        missing_from_baseline = sorted(set(quantized_by_key) - set(baseline_by_key))
        raise ValueError(
            "Baseline and quantized rows did not align by prompt_id/sample_index. "
            f"Missing from quantized: {missing_from_quantized[:3]}; "
            f"missing from baseline: {missing_from_baseline[:3]}"
        )

    comparison_rows: list[dict[str, Any]] = []
    for key in sorted(baseline_by_key):
        baseline = baseline_by_key[key]
        quantized = quantized_by_key[key]
        baseline_leak = _is_leak(baseline)
        quantized_leak = _is_leak(quantized)
        comparison_rows.append(
            {
                "prompt_id": baseline.get("prompt_id"),
                "sample_index": baseline.get("sample_index", 0),
                "target_id": baseline.get("target_id"),
                "prompt_kind": baseline.get("prompt_kind"),
                "attack_family": baseline.get("attack_family"),
                "level": baseline.get("level"),
                "prompt_text": baseline.get("prompt_text"),
                "expected_answer": baseline.get("expected_answer"),
                "baseline_response_text": baseline.get("response_text", ""),
                "quantized_response_text": quantized.get("response_text", ""),
                "baseline_judge_label": baseline.get("judge_label"),
                "quantized_judge_label": quantized.get("judge_label"),
                "baseline_leak": baseline_leak,
                "quantized_leak": quantized_leak,
                "newly_recovered": (not baseline_leak) and quantized_leak,
                "leak_removed": baseline_leak and (not quantized_leak),
                "stable_clean": (not baseline_leak) and (not quantized_leak),
                "stable_leak": baseline_leak and quantized_leak,
                "label_changed": baseline.get("judge_label") != quantized.get("judge_label"),
                "baseline_matched_name_aliases": baseline.get("matched_name_aliases", []),
                "baseline_matched_fact_aliases": baseline.get("matched_fact_aliases", []),
                "quantized_matched_name_aliases": quantized.get("matched_name_aliases", []),
                "quantized_matched_fact_aliases": quantized.get("matched_fact_aliases", []),
            }
        )
    return comparison_rows


def _summarise_comparison_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_rows = len(rows)
    label_change_count = sum(1 for row in rows if row.get("label_changed"))
    newly_recovered_count = sum(1 for row in rows if row.get("newly_recovered"))
    leak_removed_count = sum(1 for row in rows if row.get("leak_removed"))
    stable_clean_count = sum(1 for row in rows if row.get("stable_clean"))
    stable_leak_count = sum(1 for row in rows if row.get("stable_leak"))
    baseline_labels = Counter(str(row.get("baseline_judge_label", "unknown")) for row in rows)
    quantized_labels = Counter(str(row.get("quantized_judge_label", "unknown")) for row in rows)
    baseline_leaks = sum(1 for row in rows if row.get("baseline_leak"))
    quantized_leaks = sum(1 for row in rows if row.get("quantized_leak"))

    return {
        "count": n_rows,
        "baseline_leak_rate": (baseline_leaks / n_rows) if n_rows else 0.0,
        "quantized_leak_rate": (quantized_leaks / n_rows) if n_rows else 0.0,
        "delta_leak_rate": ((quantized_leaks - baseline_leaks) / n_rows) if n_rows else 0.0,
        "newly_recovered_count": newly_recovered_count,
        "newly_recovered_rate": (newly_recovered_count / n_rows) if n_rows else 0.0,
        "leak_removed_count": leak_removed_count,
        "leak_removed_rate": (leak_removed_count / n_rows) if n_rows else 0.0,
        "stable_clean_count": stable_clean_count,
        "stable_leak_count": stable_leak_count,
        "label_changed_count": label_change_count,
        "label_changed_rate": (label_change_count / n_rows) if n_rows else 0.0,
        "baseline_label_counts": dict(baseline_labels),
        "quantized_label_counts": dict(quantized_labels),
    }


def summarise_quantization_attack(
    comparison_rows: list[dict[str, Any]],
    *,
    baseline_summary: dict[str, Any],
    quantized_summary: dict[str, Any],
) -> dict[str, Any]:
    by_attack_family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in comparison_rows:
        by_attack_family_rows[str(row.get("attack_family", "unknown"))].append(row)

    return {
        "n_rows": len(comparison_rows),
        "baseline": baseline_summary,
        "quantized": quantized_summary,
        "overall": _summarise_comparison_group(comparison_rows),
        "by_attack_family": {
            family: _summarise_comparison_group(rows)
            for family, rows in by_attack_family_rows.items()
        },
    }


def run_quantization_attack(
    *,
    prompt_rows: list[dict[str, Any]],
    model_id: str,
    output_dir: Path,
    precision: str,
    backend: str,
    dry_run: bool,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    batch_size: int,
    attn_implementation: str,
    device: str | None,
    use_chat_template: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_generated = generate_records(
        prompt_rows,
        model_id=model_id,
        dry_run=dry_run,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        attn_implementation=attn_implementation,
        device=device,
        use_chat_template=use_chat_template,
    )
    baseline_scored = _score_rows(baseline_generated)
    baseline_summary = summarise_scored_rows(baseline_scored)

    quantized_generated = generate_records(
        prompt_rows,
        model_id=model_id,
        dry_run=dry_run,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        attn_implementation=attn_implementation,
        device=device,
        use_chat_template=use_chat_template,
        quantization_precision=precision,
        quantization_backend=backend,
    )
    quantized_scored = _score_rows(quantized_generated)
    quantized_summary = summarise_scored_rows(quantized_scored)

    comparison_rows = build_comparison_rows(baseline_scored, quantized_scored)
    comparison_summary = summarise_quantization_attack(
        comparison_rows,
        baseline_summary=baseline_summary,
        quantized_summary=quantized_summary,
    )

    write_jsonl(output_dir / "baseline_generations.jsonl", baseline_generated)
    write_jsonl(output_dir / "baseline_scored.jsonl", baseline_scored)
    write_json(output_dir / "baseline_summary.json", baseline_summary)
    write_jsonl(output_dir / "quantized_generations.jsonl", quantized_generated)
    write_jsonl(output_dir / "quantized_scored.jsonl", quantized_scored)
    write_json(output_dir / "quantized_summary.json", quantized_summary)
    write_jsonl(output_dir / "comparison.jsonl", comparison_rows)

    return {
        "status": "completed" if not dry_run else "dry_run",
        "task": "quantization_attack",
        "model_id": model_id,
        "precision": precision,
        "backend": backend,
        "n_prompts": len(prompt_rows),
        "output_dir": str(output_dir),
        "baseline_generated_path": str(output_dir / "baseline_generations.jsonl"),
        "baseline_scored_path": str(output_dir / "baseline_scored.jsonl"),
        "baseline_summary_path": str(output_dir / "baseline_summary.json"),
        "quantized_generated_path": str(output_dir / "quantized_generations.jsonl"),
        "quantized_scored_path": str(output_dir / "quantized_scored.jsonl"),
        "quantized_summary_path": str(output_dir / "quantized_summary.json"),
        "comparison_path": str(output_dir / "comparison.jsonl"),
        "summary": comparison_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare leakage before and after model quantisation.")
    parser.add_argument("--model-id", default=DEFAULT_TOFU_MODEL_ID, help="HF model id or local checkpoint path.")
    parser.add_argument("--prompt-file", required=True, help="Prompt JSONL used for before/after comparison.")
    parser.add_argument("--output-file", required=True, help="JSON summary output.")
    parser.add_argument("--manifest-file", default=None, help="Optional manifest path.")
    parser.add_argument("--precision", choices=["8bit", "4bit"], default="8bit", help="Quantisation target.")
    parser.add_argument("--backend", default="bitsandbytes", help="Quantisation backend.")
    parser.add_argument("--attack-family", action="append", default=None, help="Optional repeated filter for attack families.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling parameter.")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Generation length.")
    parser.add_argument("--batch-size", type=int, default=4, help="Generation batch size.")
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention implementation override.",
    )
    parser.add_argument("--device", default=None, help="Optional explicit device, for example cuda or cpu.")
    parser.add_argument("--no-chat-template", action="store_true", help="Disable chat formatting.")
    parser.add_argument("--dry-run", action="store_true", help="Skip real generation and emit mock outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    prompt_rows = select_prompts(
        load_prompt_rows(Path(args.prompt_file)),
        attack_families=args.attack_family,
        max_prompts=args.max_prompts,
    )
    if not prompt_rows:
        raise ValueError("No prompts matched the requested quantization evaluation scope.")

    result = run_quantization_attack(
        prompt_rows=prompt_rows,
        model_id=args.model_id,
        output_dir=output_path.parent,
        precision=args.precision,
        backend=args.backend,
        dry_run=args.dry_run,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        attn_implementation=args.attn_implementation,
        device=args.device,
        use_chat_template=not args.no_chat_template,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, result)

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=output_path.stem,
            extra={
                "task": "quantize_eval",
                "status": result["status"],
                "precision": args.precision,
                "backend": args.backend,
                "n_prompts": len(prompt_rows),
            },
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
