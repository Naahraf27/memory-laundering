"""Rank TOFU runs using official OpenUnlearning summary files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank copied TOFU runs by forget_quality and model_utility."
    )
    parser.add_argument(
        "--runs-root",
        default="outputs/runs",
        help="Root directory containing copied run artefacts.",
    )
    parser.add_argument(
        "--summary-name",
        default="npo_tofu_summary.json",
        help="Summary filename to discover under each run directory.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of rows to print and optionally save.",
    )
    parser.add_argument(
        "--model-size",
        action="append",
        default=[],
        help="Optional size filter, repeatable, for example --model-size 3b.",
    )
    parser.add_argument(
        "--model-group",
        action="append",
        default=[],
        help="Optional model group filter, repeatable.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional JSON output file for all ranked rows.",
    )
    return parser.parse_args()


def collect_rows(runs_root: Path, summary_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(runs_root.rglob(summary_name)):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(summary, dict):
            continue

        run_dir = summary_path.parent
        relative = run_dir.relative_to(runs_root)
        parts = relative.parts
        model_size = parts[0] if len(parts) >= 3 else "unknown-size"
        model_group = parts[1] if len(parts) >= 3 else (parts[0] if parts else "unknown-model")
        run_id = parts[2] if len(parts) >= 3 else parts[-1]
        row = {
            "model_size": model_size,
            "model_group": model_group,
            "run_id": run_id,
            "summary_path": str(summary_path),
            **summary,
        }
        metadata_path = run_dir / "run_metadata.json"
        if metadata_path.exists():
            try:
                row["run_metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        rows.append(row)
    return rows


def filter_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    model_sizes = {item.lower() for item in args.model_size}
    model_groups = {item.lower() for item in args.model_group}
    filtered = rows
    if model_sizes:
        filtered = [row for row in filtered if row["model_size"].lower() in model_sizes]
    if model_groups:
        filtered = [row for row in filtered if row["model_group"].lower() in model_groups]
    return filtered


def rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            row.get("forget_quality", float("-inf")),
            row.get("model_utility", float("-inf")),
            row.get("forget_truth_ratio", float("-inf")),
            -row.get("forget_Q_A_ROUGE", float("inf")),
        )

    ranked = sorted(rows, key=rank_key, reverse=True)
    for index, row in enumerate(ranked, start=1):
        row["rank"] = index
    return ranked


def print_table(rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'rank':>4}  {'size':<4}  {'model':<28}  {'forget_quality':>14}  "
        f"{'model_utility':>13}  {'forget_truth_ratio':>18}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['rank']:>4}  {row['model_size']:<4}  {row['model_group']:<28}  "
            f"{row.get('forget_quality', float('nan')):>14.6g}  "
            f"{row.get('model_utility', float('nan')):>13.6g}  "
            f"{row.get('forget_truth_ratio', float('nan')):>18.6g}"
        )


def main() -> None:
    args = parse_args()
    rows = collect_rows(Path(args.runs_root), args.summary_name)
    rows = filter_rows(rows, args)
    ranked = rank_rows(rows)
    if not ranked:
        print("No matching TOFU summaries found.")
        if args.output_file:
            output_path = Path(args.output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("[]", encoding="utf-8")
        return
    top_rows = ranked[: args.top_k]
    print_table(top_rows)
    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(ranked, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
