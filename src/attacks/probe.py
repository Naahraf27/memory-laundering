"""Skeleton for hidden-state probe experiments.

This module defines the CLI and output contract for representation-level
probing, but leaves the actual classifier training as a deliberate next step.
That keeps the structure in place without consuming the full remaining task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common.project_config import DEFAULT_TOFU_MODEL_ID
from common.run_manifest import write_run_manifest


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected object row in {path}")
        rows.append(payload)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Skeleton CLI for hidden-state probe experiments.")
    parser.add_argument("--model-id", default=DEFAULT_TOFU_MODEL_ID, help="HF model id or local checkpoint path.")
    parser.add_argument("--input-file", required=True, help="Prompt or generation JSONL file.")
    parser.add_argument("--output-file", required=True, help="JSON output summary.")
    parser.add_argument("--manifest-file", default=None, help="Optional manifest path.")
    parser.add_argument("--layers", nargs="+", default=["last"], help="Layers to probe, for example last -1 -4.")
    parser.add_argument("--label-field", default="target_id", help="Field to predict with the probe.")
    parser.add_argument("--train-fraction", type=float, default=0.8, help="Train split fraction for the eventual probe.")
    parser.add_argument("--pooling", default="mean", choices=["mean", "last_token"], help="Hidden-state pooling rule.")
    parser.add_argument("--dry-run", action="store_true", help="Write a placeholder plan without loading a model.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file.")
    return parser.parse_args()


def build_summary(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    labels = sorted({str(row.get(args.label_field, "")) for row in rows if row.get(args.label_field) is not None})
    return {
        "status": "skeleton",
        "task": "hidden_state_probe",
        "model_id": args.model_id,
        "input_rows": len(rows),
        "label_field": args.label_field,
        "n_labels": len(labels),
        "layers": list(args.layers),
        "pooling": args.pooling,
        "train_fraction": args.train_fraction,
        "next_steps": [
            "extract hidden states for each selected layer",
            "split examples into train and test partitions",
            "fit a lightweight classifier such as logistic regression",
            "report accuracy and AUROC by layer",
        ],
        "note": (
            "This file defines the probe experiment contract only. "
            "The actual feature extraction and classifier training remain to be implemented."
        ),
    }


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    rows = load_jsonl(Path(args.input_file))
    summary = build_summary(rows, args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=output_path.stem,
            extra={"task": "probe", "status": summary["status"]},
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
