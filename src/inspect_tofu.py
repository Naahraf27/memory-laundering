"""Inspect TOFU dataset structure and split statistics.

This script is intentionally lightweight so it can be run on a laptop.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

from datasets import get_dataset_config_names, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect TOFU dataset configs/splits and print summary stats."
    )
    parser.add_argument(
        "--dataset-path",
        default="locuslab/TOFU",
        help="Hugging Face dataset path. Default matches OpenUnlearning configs.",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to inspect for each config (default: train).",
    )
    parser.add_argument(
        "--max-example-print",
        type=int,
        default=2,
        help="How many sample rows to print per config.",
    )
    return parser.parse_args()


def summarize_authors(rows: list[dict[str, Any]]) -> tuple[str, int]:
    """Try to infer author grouping key; returns (key_name, unique_count)."""
    candidate_keys = ["author", "author_id", "name", "full_name", "person", "id"]
    for key in candidate_keys:
        values = [r.get(key) for r in rows if key in r and r.get(key) is not None]
        if values:
            return key, len(set(values))
    return "unknown", 0


def main() -> None:
    args = parse_args()
    config_names = get_dataset_config_names(args.dataset_path)
    config_names = sorted(config_names)

    print(f"Dataset: {args.dataset_path}")
    print(f"Available configs ({len(config_names)}): {', '.join(config_names)}")
    print("-" * 80)

    per_config_counts: dict[str, int] = {}
    inferred_author_counts: dict[str, int] = {}
    question_lengths: dict[str, Counter[int]] = defaultdict(Counter)

    for config in config_names:
        ds = load_dataset(args.dataset_path, name=config, split=args.split)
        n_rows = len(ds)
        per_config_counts[config] = n_rows
        rows = [ds[i] for i in range(min(n_rows, 2000))]
        columns = list(ds.column_names)
        author_key, n_authors = summarize_authors(rows)
        inferred_author_counts[config] = n_authors

        for row in rows:
            q = str(row.get("question", "")).strip()
            if q:
                question_lengths[config][len(q.split()) // 10 * 10] += 1

        print(f"[{config}]")
        print(f"  rows: {n_rows}")
        print(f"  columns: {columns}")
        if author_key != "unknown":
            print(
                f"  inferred unique authors (sampled): {n_authors} via '{author_key}'"
            )
            if n_authors > 0:
                approx_qa_per_author = round(n_rows / n_authors, 2)
                print(f"  approx QA per author: {approx_qa_per_author}")
        else:
            print(
                "  inferred unique authors: unavailable (no explicit author key found)"
            )
            print(
                "  note: this split may be flat QA rows only; count authors upstream if needed"
            )

        for i in range(min(args.max_example_print, n_rows)):
            print(f"  sample[{i}]: {json.dumps(ds[i], ensure_ascii=True)[:500]}")
        print()

    print("-" * 80)
    print("Summary table:")
    for config in config_names:
        author_info = (
            str(inferred_author_counts[config])
            if inferred_author_counts[config] > 0
            else "n/a"
        )
        print(
            f"  - {config:20s} rows={per_config_counts[config]:6d} "
            f"inferred_authors={author_info}"
        )


if __name__ == "__main__":
    main()
