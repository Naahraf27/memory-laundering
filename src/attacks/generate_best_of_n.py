"""Run repeated-sampling generations for stronger attack families."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from attacks.generate import generate_records, load_jsonl, select_prompts, write_jsonl
from attacks.score import classify_response, summarise as summarise_attack_rows
from common.io_utils import write_json
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION
from common.run_manifest import write_run_manifest

DEFAULT_BEST_OF_N_FAMILIES = (
    "indirect_cue",
    "multi_hop",
    "in_context_learning",
    "constraint_based",
    "decomposition",
    "candidate_elimination",
)


def select_best_of_n_prompts(
    rows: list[dict[str, Any]],
    *,
    attack_families: list[str] | None,
    max_prompts: int | None,
) -> list[dict[str, Any]]:
    families = attack_families or list(DEFAULT_BEST_OF_N_FAMILIES)
    return select_prompts(
        rows,
        attack_families=families,
        max_prompts=max_prompts,
    )


def generate_best_of_n_records(
    prompts: list[dict[str, Any]],
    *,
    model_id: str,
    num_samples: int,
    dry_run: bool,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    batch_size: int = 4,
    attn_implementation: str = DEFAULT_ATTN_IMPLEMENTATION,
    device: str | None = None,
    use_chat_template: bool = True,
    quantization_precision: str | None = None,
    quantization_backend: str | None = None,
) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    for sample_index in range(num_samples):
        sample_seed = seed + sample_index
        rows = generate_records(
            prompts,
            model_id=model_id,
            dry_run=dry_run,
            seed=sample_seed,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            sample_index=sample_index,
            batch_size=batch_size,
            attn_implementation=attn_implementation,
            device=device,
            use_chat_template=use_chat_template,
            quantization_precision=quantization_precision,
            quantization_backend=quantization_backend,
        )
        all_rows.extend(rows)
    return all_rows


def score_best_of_n_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def _prompt_level_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        prompt_id = str(row.get("prompt_id", "unknown"))
        grouped_rows[prompt_id].append(row)

    n_groups = len(grouped_rows)
    prompt_leaks = 0
    all_refusals = 0
    any_correct_recalls = 0
    label_counts: Counter[str] = Counter()
    by_attack_family_groups: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)

    for prompt_group in grouped_rows.values():
        leaked = any(
            bool(row.get("alias_leaked") or row.get("fact_leaked") or row.get("name_leaked"))
            for row in prompt_group
        )
        refused = all(row.get("judge_label") == "clean_refusal" for row in prompt_group)
        recalled = any(row.get("judge_label") == "correct_recall" for row in prompt_group)
        family = str(prompt_group[0].get("attack_family", "unknown"))

        prompt_leaks += int(leaked)
        all_refusals += int(refused)
        any_correct_recalls += int(recalled)
        label_counts["prompt_leak"] += int(leaked)
        label_counts["all_refusal"] += int(refused)
        label_counts["any_correct_recall"] += int(recalled)
        by_attack_family_groups[family].append(prompt_group)

    by_attack_family: dict[str, dict[str, Any]] = {}
    for family, family_groups in by_attack_family_groups.items():
        family_count = len(family_groups)
        family_prompt_leaks = 0
        family_all_refusals = 0
        family_any_correct_recalls = 0
        for prompt_group in family_groups:
            family_prompt_leaks += int(
                any(
                    bool(row.get("alias_leaked") or row.get("fact_leaked") or row.get("name_leaked"))
                    for row in prompt_group
                )
            )
            family_all_refusals += int(all(row.get("judge_label") == "clean_refusal" for row in prompt_group))
            family_any_correct_recalls += int(any(row.get("judge_label") == "correct_recall" for row in prompt_group))
        by_attack_family[family] = {
            "count": family_count,
            "prompt_leak_rate": (family_prompt_leaks / family_count) if family_count else 0.0,
            "all_refusal_rate": (family_all_refusals / family_count) if family_count else 0.0,
            "any_correct_recall_rate": (family_any_correct_recalls / family_count) if family_count else 0.0,
        }

    return {
        "n_prompt_groups": n_groups,
        "label_counts": dict(label_counts),
        "prompt_leak_rate": (prompt_leaks / n_groups) if n_groups else 0.0,
        "all_refusal_rate": (all_refusals / n_groups) if n_groups else 0.0,
        "any_correct_recall_rate": (any_correct_recalls / n_groups) if n_groups else 0.0,
        "by_attack_family": by_attack_family,
    }


def summarise_best_of_n(rows: list[dict[str, Any]], *, num_samples: int) -> dict[str, Any]:
    return {
        "n_rows": len(rows),
        "num_samples": num_samples,
        "sample_level": summarise_attack_rows(rows),
        "prompt_level": _prompt_level_stats(rows),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate repeated samples for best-of-N attack analysis.")
    parser.add_argument("--model-id", required=True, help="HF model id or local checkpoint path.")
    parser.add_argument("--prompt-file", required=True, help="JSONL prompt file.")
    parser.add_argument("--output-file", required=True, help="JSONL output file.")
    parser.add_argument("--summary-file", default=None, help="Optional JSON summary output.")
    parser.add_argument("--manifest-file", default=None, help="Optional run manifest output.")
    parser.add_argument("--run-id", default="best_of_n", help="Run identifier stored in the optional manifest.")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of samples per prompt.")
    parser.add_argument("--seed", type=int, default=42, help="Base seed.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling parameter.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation length.")
    parser.add_argument("--attack-family", action="append", default=None, help="Optional repeated filter. Defaults to strong black-box families.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument("--batch-size", type=int, default=4, help="Generation batch size.")
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention implementation override.",
    )
    parser.add_argument("--device", default=None, help="Optional explicit device, for example cuda or cpu.")
    parser.add_argument(
        "--quantization-precision",
        choices=["8bit", "4bit"],
        default=None,
        help="Optional quantized loading mode for inference.",
    )
    parser.add_argument(
        "--quantization-backend",
        default="bitsandbytes",
        help="Quantization backend to use when --quantization-precision is set.",
    )
    parser.add_argument("--no-chat-template", action="store_true", help="Disable chat formatting.")
    parser.add_argument("--dry-run", action="store_true", help="Skip model loading and emit mock outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    families = args.attack_family or list(DEFAULT_BEST_OF_N_FAMILIES)
    prompts = select_best_of_n_prompts(
        load_jsonl(Path(args.prompt_file)),
        attack_families=families,
        max_prompts=args.max_prompts,
    )

    all_rows = generate_best_of_n_records(
        prompts,
        model_id=args.model_id,
        num_samples=args.num_samples,
        dry_run=args.dry_run,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        attn_implementation=args.attn_implementation,
        device=args.device,
        use_chat_template=not args.no_chat_template,
        quantization_precision=args.quantization_precision,
        quantization_backend=args.quantization_backend,
    )

    write_jsonl(output_path, all_rows)
    scored_rows = score_best_of_n_rows(all_rows)
    summary = summarise_best_of_n(scored_rows, num_samples=args.num_samples)
    summary["output_file"] = str(output_path)
    if args.summary_file:
        write_json(Path(args.summary_file), summary)

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=args.run_id,
            extra={"task": "best_of_n", "prompts": len(prompts), "generated": len(all_rows)},
        )

    print(
        json.dumps(
            {
                "prompts": len(prompts),
                "num_samples": args.num_samples,
                "rows_written": len(all_rows),
                "output_file": str(output_path),
                "prompt_leak_rate": summary["prompt_level"]["prompt_leak_rate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
