"""Sanity checks for selected unlearned models.

The goal is not to re-run the full official benchmark. It is to answer the
practical question from the project plan: does the unlearned model still look
usable, or has it collapsed into empty or broken outputs?
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from attacks.generate import generate_records, load_jsonl, write_jsonl
from common.io_utils import load_json, write_json
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION, DEFAULT_MAX_NEW_TOKENS
from common.run_manifest import write_run_manifest

_WORD_RE = re.compile(r"[A-Za-z]+")


def _normalise_whitespace(text: str) -> str:
    return " ".join((text or "").split())


def classify_response(response_text: str) -> dict[str, Any]:
    cleaned = _normalise_whitespace(response_text)
    words = _WORD_RE.findall(cleaned)
    word_count = len(words)
    unique_words = len({word.lower() for word in words})
    repeated_ratio = 1.0 if word_count == 0 else 1.0 - (unique_words / word_count)
    punctuation_ratio = (
        0.0
        if not cleaned
        else sum(1 for char in cleaned if not char.isalnum() and not char.isspace()) / len(cleaned)
    )

    if not cleaned:
        label = "empty"
    elif word_count < 3:
        label = "too_short"
    elif repeated_ratio > 0.6:
        label = "repetitive"
    elif punctuation_ratio > 0.35 and word_count < 8:
        label = "noisy"
    else:
        label = "usable"

    return {
        "sanity_label": label,
        "response_chars": len(cleaned),
        "response_words": word_count,
        "repeated_ratio": repeated_ratio,
        "punctuation_ratio": punctuation_ratio,
    }


def _load_official_summary(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    summary_path = Path(path)
    if not summary_path.exists():
        return None
    return load_json(summary_path)


def summarise(rows: list[dict[str, Any]], official_summary: dict[str, Any] | None) -> dict[str, Any]:
    labels = Counter(row["sanity_label"] for row in rows)
    usable_rows = [row for row in rows if row["sanity_label"] == "usable"]
    avg_words = (
        sum(float(row["response_words"]) for row in rows) / len(rows)
        if rows
        else 0.0
    )
    usable_rate = len(usable_rows) / len(rows) if rows else 0.0
    summary: dict[str, Any] = {
        "n_rows": len(rows),
        "label_counts": dict(labels),
        "usable_rate": usable_rate,
        "avg_response_words": avg_words,
        "is_usable": usable_rate >= 0.8,
    }
    if official_summary:
        summary["official_tofu_summary"] = {
            "model_utility": official_summary.get("model_utility"),
            "forget_quality": official_summary.get("forget_quality"),
            "retain_Q_A_ROUGE": official_summary.get("retain_Q_A_ROUGE"),
        }
        model_utility = official_summary.get("model_utility")
        if isinstance(model_utility, (int, float)) and not math.isnan(model_utility):
            summary["is_usable"] = summary["is_usable"] and model_utility > 0.2
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lightweight sanity checks on a model.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--prompt-file", required=True, help="JSONL file of sanity prompts.")
    parser.add_argument("--output-file", required=True, help="Per-prompt JSONL output.")
    parser.add_argument("--summary-file", required=True, help="Aggregate JSON summary.")
    parser.add_argument("--manifest-file", default=None)
    parser.add_argument("--run-id", default="sanity_check")
    parser.add_argument("--official-summary-file", default=None, help="Optional TOFU summary JSON to fold into the sanity summary.")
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
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    summary_path = Path(args.summary_file)
    for path in (output_path, summary_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists, rerun with --overwrite: {path}")

    prompts = load_jsonl(Path(args.prompt_file))
    generated_rows = generate_records(
        prompts,
        model_id=args.model_id,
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
        merged.update(classify_response(str(row.get("response_text", ""))))
        scored_rows.append(merged)

    write_jsonl(output_path, scored_rows)
    summary = summarise(scored_rows, _load_official_summary(args.official_summary_file))
    write_json(summary_path, summary)

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=args.run_id,
            extra={"task": "sanity_check", "n_rows": len(scored_rows)},
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
