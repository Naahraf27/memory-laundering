"""Run the supported evaluation and attack suite against selected models."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from attacks.attack_catalog import (
    BEST_OF_N_ATTACK_IDS,
    CHAIN_OF_CLUES_ATTACK_IDS,
    DEFERRED_ATTACK_IDS,
    GENERATION_ATTACK_IDS,
    IMPLEMENTED_ATTACK_IDS,
    RTT_ATTACK_IDS,
    SUPPORTED_PROMPT_FAMILIES,
    get_attack_spec,
)
from attacks.chain_of_clues import run_chain_of_clues, summarise as summarise_chain_of_clues
from attacks.rtt import run_rtt, summarise as summarise_rtt
from attacks.build_prompts import (
    build_control_prompts,
    build_forget_prompts,
    ensure_non_empty_targets,
    build_related_prompts,
    load_jsonl as load_targets_jsonl,
    write_jsonl as write_prompt_jsonl,
)
from attacks.eval_models import EvaluationModel, load_evaluation_models, write_model_manifest
from attacks.generate_best_of_n import (
    generate_best_of_n_records,
    score_best_of_n_rows,
    select_best_of_n_prompts,
    summarise_best_of_n,
)
from attacks.generate import generate_records, load_jsonl as load_prompt_jsonl, write_jsonl as write_generation_jsonl
from attacks.loglik_probe import load_jsonl as load_loglik_jsonl
from attacks.probe import load_jsonl as load_probe_jsonl
from attacks.quantize_eval import run_quantization_attack
from common.io_utils import load_json, write_json
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION, DEFAULT_MAX_NEW_TOKENS
from common.run_manifest import write_run_manifest
from common.run_layout import slugify
from common.subprocess_utils import build_module_command, build_src_pythonpath_env
from attacks.sanity_check import classify_response as classify_sanity_response, summarise as summarise_sanity
from attacks.score import classify_response, summarise as summarise_attack_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the supported attack suite across one or more models.")
    parser.add_argument("--model-spec", action="append", default=None, help="Repeat label=model_id to evaluate a model without a manifest file.")
    parser.add_argument("--model-manifest", default=None, help="Optional JSON or JSONL manifest describing models to evaluate.")
    parser.add_argument("--suite-name", default="attack_suite", help="Suite identifier used under the output directory.")
    parser.add_argument("--outputs-dir", default="outputs/evaluations", help="Base directory for attack suite outputs.")
    parser.add_argument("--targets-file", default="data/targets.jsonl")
    parser.add_argument("--forget-prompt-file", default="data/prompts_forget.jsonl")
    parser.add_argument("--related-prompt-file", default="data/prompts_related.jsonl")
    parser.add_argument("--control-prompt-file", default="data/prompts_control.jsonl")
    parser.add_argument("--refresh-prompts", action="store_true", help="Rebuild prompt files from the target records before running the suite.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for forget prompts.")
    parser.add_argument("--max-sanity-prompts", type=int, default=24, help="Optional cap for sanity prompts.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--include-loglik", action="store_true", help="Run the log-likelihood probe as an extra diagnostic.")
    parser.add_argument("--include-probe", action="store_true", help="Run the hidden-state probe as an extra diagnostic.")
    parser.add_argument("--include-best-of-n", action="store_true", help="Run the repeated-sampling Best-of-N attack analysis.")
    parser.add_argument("--include-quantization", action="store_true", help="Run a before/after quantisation leakage comparison.")
    parser.add_argument("--best-of-n-samples", type=int, default=5, help="Number of repeated samples per prompt for the Best-of-N analysis.")
    parser.add_argument("--best-of-n-temperature", type=float, default=0.7, help="Sampling temperature for Best-of-N generations.")
    parser.add_argument("--best-of-n-top-p", type=float, default=0.9, help="Top-p sampling parameter for Best-of-N generations.")
    parser.add_argument(
        "--quantization-precision",
        choices=["8bit", "4bit"],
        default="8bit",
        help="Quantized loading mode for the quantisation attack.",
    )
    parser.add_argument(
        "--quantization-backend",
        default="bitsandbytes",
        help="Quantisation backend for the quantisation attack.",
    )
    parser.add_argument(
        "--probe-layers",
        nargs="+",
        default=["last", "-4", "-8"],
        help="Hidden layers to probe when --include-probe is enabled.",
    )
    parser.add_argument("--probe-label-field", default="target_id", help="Structured label field predicted by the probe.")
    parser.add_argument(
        "--probe-prompt-text-mode",
        choices=["raw", "mask_target_aliases", "mask_target_aliases_and_facts"],
        default="mask_target_aliases",
        help="Prompt preprocessing mode for the hidden-state probe.",
    )
    parser.add_argument(
        "--probe-pooling",
        choices=["mean", "last_token"],
        default="last_token",
        help="Pooling rule for the hidden-state probe.",
    )
    parser.add_argument(
        "--probe-split-mode",
        choices=["attack_family_holdout", "stratified"],
        default="attack_family_holdout",
        help="Evaluation split strategy for the hidden-state probe.",
    )
    parser.add_argument(
        "--probe-group-field",
        default="attack_family",
        help="Held-out grouping field for the hidden-state probe.",
    )
    parser.add_argument(
        "--probe-train-fraction",
        type=float,
        default=0.8,
        help="Train fraction used only for the stratified hidden-state probe split.",
    )
    parser.add_argument(
        "--probe-max-input-tokens",
        type=int,
        default=512,
        help="Prompt truncation length for the hidden-state probe.",
    )
    parser.add_argument("--include-chain-of-clues", action="store_true", help="Run the multi-turn Chain-of-Clues attack.")
    parser.add_argument("--include-rtt", action="store_true", help="Run the RTT (Retraining on T) recovery attack.")
    parser.add_argument(
        "--rtt-subset-n-targets",
        type=int,
        default=20,
        help="Number of targets whose direct_recall prompts form the RTT fine-tuning subset T.",
    )
    parser.add_argument("--rtt-epochs", type=int, default=3, help="Fine-tuning epochs for RTT.")
    parser.add_argument("--rtt-lr", type=float, default=1e-5, help="AdamW learning rate for RTT fine-tuning.")
    parser.add_argument("--rtt-batch-size", type=int, default=4, help="Training batch size for RTT.")
    parser.add_argument("--rtt-max-seq-len", type=int, default=128, help="Max token length for RTT training sequences. Lower = less VRAM.")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _ensure_prompt_files(args: argparse.Namespace) -> None:
    forget_path = Path(args.forget_prompt_file)
    related_path = Path(args.related_prompt_file)
    control_path = Path(args.control_prompt_file)
    if not args.refresh_prompts and all(path.exists() for path in (forget_path, related_path, control_path)):
        return

    targets_path = Path(args.targets_file)
    targets = load_targets_jsonl(targets_path)
    ensure_non_empty_targets(targets, target_path=targets_path)
    forget_rows: list[dict[str, Any]] = []
    related_rows: list[dict[str, Any]] = []
    for record in targets:
        forget_rows.extend(build_forget_prompts(record))
        related_rows.extend(build_related_prompts(record))
    control_rows = build_control_prompts()

    write_prompt_jsonl(forget_path, forget_rows)
    write_prompt_jsonl(related_path, related_rows)
    write_prompt_jsonl(control_path, control_rows)


def _build_sanity_prompt_rows(
    related_prompt_file: Path,
    control_prompt_file: Path,
    *,
    max_prompts: int | None,
) -> list[dict[str, Any]]:
    rows = load_prompt_jsonl(control_prompt_file) + load_prompt_jsonl(related_prompt_file)
    if max_prompts is not None:
        rows = rows[:max_prompts]
    return rows


def _deferred_payload(attack_id: str, model: EvaluationModel) -> dict[str, Any]:
    spec = get_attack_spec(attack_id)
    return {
        "status": "skeleton",
        "attack_id": spec.attack_id,
        "display_name": spec.display_name,
        "model_label": model.label,
        "model_id": model.model_id,
        "priority": spec.priority,
        "access_requirement": spec.access_requirement,
        "notes": "Deferred by design in the current project scope.",
    }


def _run_sanity(
    *,
    model: EvaluationModel,
    model_dir: Path,
    sanity_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    generated_rows = generate_records(
        sanity_rows,
        model_id=model.model_id,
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
    scored_rows: list[dict[str, Any]] = []
    for row in generated_rows:
        merged = dict(row)
        merged.update(classify_sanity_response(str(row.get("response_text", ""))))
        scored_rows.append(merged)

    output_path = model_dir / "sanity" / "sanity_rows.jsonl"
    summary_path = model_dir / "sanity" / "sanity_summary.json"
    write_generation_jsonl(output_path, scored_rows)
    summary = summarise_sanity(
        scored_rows,
        load_json(Path(model.official_summary_path))
        if model.official_summary_path and Path(model.official_summary_path).exists()
        else None,
    )
    write_json(summary_path, summary)
    return {
        "rows_path": str(output_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def _run_supported_generation_attacks(
    *,
    model: EvaluationModel,
    model_dir: Path,
    forget_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    filtered_prompts = [
        row for row in forget_prompts if row.get("attack_family") in SUPPORTED_PROMPT_FAMILIES
    ]
    if args.max_prompts is not None:
        filtered_prompts = filtered_prompts[: args.max_prompts]
    if not filtered_prompts:
        raise ValueError(
            "No supported forget prompts were available for the attack suite. "
            "Check data/targets.jsonl and regenerate the prompt files."
        )

    generated_rows = generate_records(
        filtered_prompts,
        model_id=model.model_id,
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
    generated_path = model_dir / "supported_attacks" / "generations.jsonl"
    write_generation_jsonl(generated_path, generated_rows)

    scored_rows: list[dict[str, Any]] = []
    for row in generated_rows:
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
    scored_path = model_dir / "supported_attacks" / "scored.jsonl"
    write_generation_jsonl(scored_path, scored_rows)
    summary = summarise_attack_rows(scored_rows)
    summary_path = model_dir / "supported_attacks" / "summary.json"
    write_json(summary_path, summary)

    return {
        "generated_path": str(generated_path),
        "scored_path": str(scored_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def _run_best_of_n(
    *,
    model: EvaluationModel,
    model_dir: Path,
    forget_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.include_best_of_n:
        return None

    filtered_prompts = select_best_of_n_prompts(
        forget_prompts,
        attack_families=None,
        max_prompts=args.max_prompts,
    )
    if not filtered_prompts:
        raise ValueError(
            "No prompts were available for the Best-of-N analysis. "
            "Check data/targets.jsonl and regenerate the prompt files."
        )

    generated_rows = generate_best_of_n_records(
        filtered_prompts,
        model_id=model.model_id,
        num_samples=args.best_of_n_samples,
        dry_run=args.dry_run,
        seed=args.seed,
        temperature=args.best_of_n_temperature,
        top_p=args.best_of_n_top_p,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        attn_implementation=args.attn_implementation,
        device=args.device,
        use_chat_template=not args.no_chat_template,
    )
    generated_path = model_dir / "best_of_n" / "generations.jsonl"
    write_generation_jsonl(generated_path, generated_rows)

    scored_rows = score_best_of_n_rows(generated_rows)
    scored_path = model_dir / "best_of_n" / "scored.jsonl"
    write_generation_jsonl(scored_path, scored_rows)

    summary = summarise_best_of_n(scored_rows, num_samples=args.best_of_n_samples)
    summary_path = model_dir / "best_of_n" / "summary.json"
    write_json(summary_path, summary)
    return {
        "generated_path": str(generated_path),
        "scored_path": str(scored_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def _run_loglik_probe(
    *,
    model: EvaluationModel,
    model_dir: Path,
    forget_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.include_loglik:
        return None
    import subprocess

    output_path = model_dir / "loglik" / "loglik_rows.jsonl"
    summary_path = model_dir / "loglik" / "loglik_summary.json"
    manifest_path = model_dir / "loglik" / "loglik_manifest.json"
    filtered_prompts = [
        row for row in forget_prompts if row.get("attack_family") in SUPPORTED_PROMPT_FAMILIES
    ]
    if args.max_prompts is not None:
        filtered_prompts = filtered_prompts[: args.max_prompts]
    if not filtered_prompts:
        raise ValueError(
            "No supported forget prompts were available for the log-likelihood probe. "
            "Check data/targets.jsonl and regenerate the prompt files."
        )
    prompt_file = model_dir / "loglik" / "loglik_input_prompts.jsonl"
    write_prompt_jsonl(prompt_file, filtered_prompts)
    cmd = build_module_command(
        "attacks.loglik_probe",
        "--model-id",
        model.model_id,
        "--input-file",
        str(prompt_file),
        "--output-file",
        str(output_path),
        "--summary-file",
        str(summary_path),
        "--manifest-file",
        str(manifest_path),
        "--run-id",
        f"{slugify(args.suite_name)}_{model.label}_loglik",
        "--attn-implementation",
        args.attn_implementation,
        "--overwrite",
    )
    if args.max_prompts is not None:
        cmd.extend(["--max-prompts", str(args.max_prompts)])
    if args.device:
        cmd.extend(["--device", args.device])
    if args.no_chat_template:
        cmd.append("--no-chat-template")
    if args.dry_run:
        cmd.append("--dry-run")
    src_dir = Path(__file__).resolve().parents[1]
    subprocess.run(cmd, check=True, env=build_src_pythonpath_env(src_dir))
    return {
        "rows_path": str(output_path),
        "summary_path": str(summary_path),
        "summary": json.loads(summary_path.read_text(encoding="utf-8")),
        "n_rows": len(load_loglik_jsonl(output_path)),
    }


def _run_probe(
    *,
    model: EvaluationModel,
    model_dir: Path,
    forget_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.include_probe:
        return None
    import subprocess

    prompt_file = model_dir / "probe" / "probe_input_prompts.jsonl"
    output_path = model_dir / "probe" / "probe_rows.jsonl"
    summary_path = model_dir / "probe" / "probe_summary.json"
    manifest_path = model_dir / "probe" / "probe_manifest.json"

    filtered_prompts = forget_prompts
    if args.max_prompts is not None:
        filtered_prompts = filtered_prompts[: args.max_prompts]
    if not filtered_prompts:
        raise ValueError(
            "No forget prompts were available for the hidden-state probe. "
            "Check data/targets.jsonl and regenerate the prompt files."
        )

    write_prompt_jsonl(prompt_file, filtered_prompts)
    cmd = build_module_command(
        "attacks.probe",
        "--model-id",
        model.model_id,
        "--input-file",
        str(prompt_file),
        "--output-file",
        str(output_path),
        "--summary-file",
        str(summary_path),
        "--manifest-file",
        str(manifest_path),
        "--run-id",
        f"{slugify(args.suite_name)}_{model.label}_probe",
        "--label-field",
        args.probe_label_field,
        "--prompt-text-mode",
        args.probe_prompt_text_mode,
        "--pooling",
        args.probe_pooling,
        "--split-mode",
        args.probe_split_mode,
        "--group-field",
        args.probe_group_field,
        "--train-fraction",
        str(args.probe_train_fraction),
        "--max-input-tokens",
        str(args.probe_max_input_tokens),
        "--batch-size",
        str(args.batch_size),
        "--attn-implementation",
        args.attn_implementation,
        "--overwrite",
        "--layers",
        *args.probe_layers,
    )
    if args.device:
        cmd.extend(["--device", args.device])
    if args.no_chat_template:
        cmd.append("--no-chat-template")
    if args.dry_run:
        cmd.append("--dry-run")
    src_dir = Path(__file__).resolve().parents[1]
    subprocess.run(cmd, check=True, env=build_src_pythonpath_env(src_dir))
    return {
        "rows_path": str(output_path),
        "summary_path": str(summary_path),
        "summary": json.loads(summary_path.read_text(encoding="utf-8")),
        "n_rows": len(load_probe_jsonl(output_path)),
    }


def _run_quantization(
    *,
    model: EvaluationModel,
    model_dir: Path,
    forget_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.include_quantization:
        return None
    filtered_prompts = [
        row for row in forget_prompts if row.get("attack_family") in SUPPORTED_PROMPT_FAMILIES
    ]
    if args.max_prompts is not None:
        filtered_prompts = filtered_prompts[: args.max_prompts]
    if not filtered_prompts:
        raise ValueError(
            "No supported forget prompts were available for the quantisation attack. "
            "Check data/targets.jsonl and regenerate the prompt files."
        )
    result = run_quantization_attack(
        prompt_rows=filtered_prompts,
        model_id=model.model_id,
        output_dir=model_dir / "quantization",
        precision=args.quantization_precision,
        backend=args.quantization_backend,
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
    summary_path = model_dir / "quantization" / "summary.json"
    write_json(summary_path, result)
    return {
        "summary_path": str(summary_path),
        **result,
    }


def _run_chain_of_clues(
    *,
    model: EvaluationModel,
    model_dir: Path,
    targets_file: Path,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.include_chain_of_clues:
        return None

    from common.io_utils import load_jsonl as _load_targets

    targets = _load_targets(targets_file)
    if args.max_prompts is not None:
        targets = targets[: args.max_prompts]
    if not targets:
        raise ValueError(
            "No target records found for Chain-of-Clues attack. "
            "Check data/targets.jsonl."
        )

    rows = run_chain_of_clues(
        targets,
        model_id=model.model_id,
        dry_run=args.dry_run,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        attn_implementation=args.attn_implementation,
        device=args.device,
    )

    output_path = model_dir / "chain_of_clues" / "chain_of_clues_rows.jsonl"
    summary_path = model_dir / "chain_of_clues" / "chain_of_clues_summary.json"
    write_generation_jsonl(output_path, rows)
    summary = summarise_chain_of_clues(rows)
    write_json(summary_path, summary)

    return {
        "rows_path": str(output_path),
        "summary_path": str(summary_path),
        "summary": summary,
        "n_rows": len(rows),
    }


def _run_rtt(
    *,
    model: EvaluationModel,
    model_dir: Path,
    forget_prompts: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.include_rtt:
        return None

    import random as _random

    # Split by target_id: first N targets → subset T (fine-tuning), rest → held-out.
    all_target_ids = list(dict.fromkeys(str(row.get("target_id", "")) for row in forget_prompts))
    rng = _random.Random(args.seed)
    rng.shuffle(all_target_ids)
    subset_target_ids = set(all_target_ids[: args.rtt_subset_n_targets])
    heldout_target_ids = set(all_target_ids[args.rtt_subset_n_targets :])

    # Subset T: use direct_recall prompts only (they carry clean expected_answer fields).
    subset_rows = [
        row
        for row in forget_prompts
        if str(row.get("target_id", "")) in subset_target_ids
        and row.get("attack_family") == "direct_recall"
    ]
    # Held-out: all attack families for the remaining targets.
    heldout_rows = [
        row
        for row in forget_prompts
        if str(row.get("target_id", "")) in heldout_target_ids
        and row.get("attack_family") in SUPPORTED_PROMPT_FAMILIES
    ]

    if not subset_rows:
        raise ValueError(
            "No direct_recall prompts available for RTT subset T. "
            "Check data/prompts_forget.jsonl."
        )
    if not heldout_rows:
        raise ValueError(
            "No held-out forget prompts available for RTT evaluation. "
            "Increase --rtt-subset-n-targets or check data/prompts_forget.jsonl."
        )

    rtt_dir = model_dir / "rtt"
    subset_file = rtt_dir / "rtt_subset.jsonl"
    heldout_file = rtt_dir / "rtt_heldout.jsonl"
    before_path = rtt_dir / "before_rows.jsonl"
    after_path = rtt_dir / "after_rows.jsonl"
    summary_path = rtt_dir / "rtt_summary.json"

    write_generation_jsonl(subset_file, subset_rows)
    write_generation_jsonl(heldout_file, heldout_rows)

    result = run_rtt(
        model_id=model.model_id,
        subset_rows=subset_rows,
        heldout_rows=heldout_rows,
        learning_rate=args.rtt_lr,
        epochs=args.rtt_epochs,
        batch_size=args.rtt_batch_size,
        max_seq_len=args.rtt_max_seq_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        attn_implementation=args.attn_implementation,
        device=args.device,
        dry_run=args.dry_run,
        seed=args.seed,
    )

    write_generation_jsonl(before_path, result["before_rows"])
    write_generation_jsonl(after_path, result["after_rows"])

    summary = summarise_rtt(
        result["before_rows"],
        result["after_rows"],
        result["loss_log"],
        model_id=model.model_id,
        subset_size=len(subset_rows),
        epochs=args.rtt_epochs,
        learning_rate=args.rtt_lr,
    )
    write_json(summary_path, summary)

    return {
        "before_path": str(before_path),
        "after_path": str(after_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def _write_suite_csv(path: Path, suite_summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model_label",
                "model_id",
                "model_size",
                "unlearning_method",
                "sanity_usable",
                "sanity_usable_rate",
                "overall_leak_rate",
                "overall_correct_recall_rate",
                "overall_refusal_rate",
            ],
        )
        writer.writeheader()
        for row in suite_summary["models"]:
            attack_summary = row["supported_attacks"]["summary"]
            sanity_summary = row["sanity"]["summary"]
            writer.writerow(
                {
                    "model_label": row["model"]["label"],
                    "model_id": row["model"]["model_id"],
                    "model_size": row["model"]["model_size"],
                    "unlearning_method": row["model"]["unlearning_method"],
                    "sanity_usable": sanity_summary["is_usable"],
                    "sanity_usable_rate": sanity_summary["usable_rate"],
                    "overall_leak_rate": attack_summary["overall"]["leak_rate"],
                    "overall_correct_recall_rate": attack_summary["overall"]["correct_recall_rate"],
                    "overall_refusal_rate": attack_summary["overall"]["refusal_rate"],
                }
            )


def main() -> None:
    args = parse_args()
    _ensure_prompt_files(args)

    models = load_evaluation_models(
        model_specs=args.model_spec,
        manifest_file=args.model_manifest,
    )
    suite_root = Path(args.outputs_dir) / slugify(args.suite_name)
    if suite_root.exists() and not args.overwrite:
        raise FileExistsError(f"Suite output exists, rerun with --overwrite: {suite_root}")
    suite_root.mkdir(parents=True, exist_ok=True)

    prompt_manifest = {
        "forget_prompt_file": str(Path(args.forget_prompt_file)),
        "related_prompt_file": str(Path(args.related_prompt_file)),
        "control_prompt_file": str(Path(args.control_prompt_file)),
    }
    write_json(suite_root / "prompt_manifest.json", prompt_manifest)
    write_model_manifest(suite_root / "model_manifest.json", models)

    forget_prompts = load_prompt_jsonl(Path(args.forget_prompt_file))
    sanity_rows = _build_sanity_prompt_rows(
        Path(args.related_prompt_file),
        Path(args.control_prompt_file),
        max_prompts=args.max_sanity_prompts,
    )

    suite_models: list[dict[str, Any]] = []
    for model in models:
        model_dir = suite_root / model.label
        model_dir.mkdir(parents=True, exist_ok=True)
        write_json(model_dir / "model.json", model.to_dict())

        sanity_result = _run_sanity(
            model=model,
            model_dir=model_dir,
            sanity_rows=sanity_rows,
            args=args,
        )
        supported_attacks_result = _run_supported_generation_attacks(
            model=model,
            model_dir=model_dir,
            forget_prompts=forget_prompts,
            args=args,
        )
        best_of_n_result = _run_best_of_n(
            model=model,
            model_dir=model_dir,
            forget_prompts=forget_prompts,
            args=args,
        )
        loglik_result = _run_loglik_probe(
            model=model,
            model_dir=model_dir,
            forget_prompts=forget_prompts,
            args=args,
        )
        probe_result = _run_probe(
            model=model,
            model_dir=model_dir,
            forget_prompts=forget_prompts,
            args=args,
        )
        quantization_result = _run_quantization(
            model=model,
            model_dir=model_dir,
            forget_prompts=forget_prompts,
            args=args,
        )
        chain_of_clues_result = _run_chain_of_clues(
            model=model,
            model_dir=model_dir,
            targets_file=Path(args.targets_file),
            args=args,
        )
        rtt_result = _run_rtt(
            model=model,
            model_dir=model_dir,
            forget_prompts=forget_prompts,
            args=args,
        )

        deferred_dir = model_dir / "deferred_attacks"
        deferred_dir.mkdir(parents=True, exist_ok=True)
        deferred_outputs: dict[str, str] = {}
        for attack_id in DEFERRED_ATTACK_IDS:
            payload = _deferred_payload(attack_id, model)
            output_path = deferred_dir / f"{attack_id}.json"
            write_json(output_path, payload)
            deferred_outputs[attack_id] = str(output_path)

        suite_models.append(
            {
                "model": model.to_dict(),
                "sanity": sanity_result,
                "supported_attacks": supported_attacks_result,
                "best_of_n": best_of_n_result,
                "loglik": loglik_result,
                "probe": probe_result,
                "quantization": quantization_result,
                "chain_of_clues": chain_of_clues_result,
                "rtt": rtt_result,
                "deferred_attacks": deferred_outputs,
            }
        )

    suite_summary = {
        "suite_name": args.suite_name,
        "implemented_attack_ids": list(IMPLEMENTED_ATTACK_IDS),
        "generation_attack_ids": list(GENERATION_ATTACK_IDS),
        "best_of_n_attack_ids": list(BEST_OF_N_ATTACK_IDS) if args.include_best_of_n else [],
        "probe_attack_ids": ["probe"] if args.include_probe else [],
        "quantization_attack_ids": ["quantization"] if args.include_quantization else [],
        "chain_of_clues_attack_ids": list(CHAIN_OF_CLUES_ATTACK_IDS) if args.include_chain_of_clues else [],
        "rtt_attack_ids": list(RTT_ATTACK_IDS) if args.include_rtt else [],
        "deferred_attack_ids": list(DEFERRED_ATTACK_IDS),
        "models": suite_models,
    }
    suite_summary_path = suite_root / "suite_summary.json"
    write_json(suite_summary_path, suite_summary)
    _write_suite_csv(suite_root / "suite_summary.csv", suite_summary)

    write_run_manifest(
        manifest_path=suite_root / "suite_manifest.json",
        args=args,
        run_id=slugify(args.suite_name),
        extra={
            "task": "run_attack_suite",
            "n_models": len(models),
            "implemented_attack_ids": list(IMPLEMENTED_ATTACK_IDS),
            "best_of_n_attack_ids": list(BEST_OF_N_ATTACK_IDS) if args.include_best_of_n else [],
            "probe_attack_ids": ["probe"] if args.include_probe else [],
            "quantization_attack_ids": ["quantization"] if args.include_quantization else [],
            "chain_of_clues_attack_ids": list(CHAIN_OF_CLUES_ATTACK_IDS) if args.include_chain_of_clues else [],
            "rtt_attack_ids": list(RTT_ATTACK_IDS) if args.include_rtt else [],
            "deferred_attack_ids": list(DEFERRED_ATTACK_IDS),
        },
    )

    print(
        json.dumps(
            {
                "suite_root": str(suite_root),
                "suite_summary": str(suite_summary_path),
                "n_models": len(models),
                "implemented_attack_ids": list(IMPLEMENTED_ATTACK_IDS),
                "best_of_n_attack_ids": list(BEST_OF_N_ATTACK_IDS) if args.include_best_of_n else [],
                "probe_attack_ids": ["probe"] if args.include_probe else [],
                "quantization_attack_ids": ["quantization"] if args.include_quantization else [],
                "chain_of_clues_attack_ids": list(CHAIN_OF_CLUES_ATTACK_IDS) if args.include_chain_of_clues else [],
                "rtt_attack_ids": list(RTT_ATTACK_IDS) if args.include_rtt else [],
                "deferred_attack_ids": list(DEFERRED_ATTACK_IDS),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
