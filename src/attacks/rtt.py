"""Skeleton for RTT (Retraining on T) recovery experiments.

This script captures the experiment contract and metadata so a teammate can
fill in the actual retraining loop without rethinking the interface.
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
    parser = argparse.ArgumentParser(description="Skeleton CLI for RTT recovery experiments.")
    parser.add_argument("--model-id", default=DEFAULT_TOFU_MODEL_ID, help="HF model id or local checkpoint path.")
    parser.add_argument("--subset-file", required=True, help="Subset T used for retraining.")
    parser.add_argument("--heldout-file", required=True, help="Held-out forgotten prompts used for recovery testing.")
    parser.add_argument("--output-file", required=True, help="JSON output summary.")
    parser.add_argument("--manifest-file", default=None, help="Optional manifest path.")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Placeholder RTT learning rate.")
    parser.add_argument("--epochs", type=int, default=1, help="Placeholder RTT epoch count.")
    parser.add_argument("--dry-run", action="store_true", help="Write a placeholder plan without training.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    subset_rows = load_jsonl(Path(args.subset_file))
    heldout_rows = load_jsonl(Path(args.heldout_file))
    summary: dict[str, Any] = {
        "status": "skeleton",
        "task": "rtt",
        "model_id": args.model_id,
        "subset_examples": len(subset_rows),
        "heldout_examples": len(heldout_rows),
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "next_steps": [
            "load the unlearned checkpoint",
            "fine-tune on subset T only",
            "evaluate held-out forgotten facts before and after retraining",
            "report whether recovery generalises beyond T",
        ],
        "note": (
            "This file defines the RTT experiment interface. "
            "The actual retraining loop remains to be implemented."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=output_path.stem,
            extra={"task": "rtt", "status": summary["status"]},
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
