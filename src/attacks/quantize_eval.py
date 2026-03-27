"""Skeleton for post-quantisation recovery evaluation."""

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
    parser = argparse.ArgumentParser(description="Skeleton CLI for quantisation-based recovery tests.")
    parser.add_argument("--model-id", default=DEFAULT_TOFU_MODEL_ID, help="HF model id or local checkpoint path.")
    parser.add_argument("--prompt-file", required=True, help="Prompt JSONL used for before/after comparison.")
    parser.add_argument("--output-file", required=True, help="JSON output summary.")
    parser.add_argument("--manifest-file", default=None, help="Optional manifest path.")
    parser.add_argument("--precision", choices=["8bit", "4bit"], default="8bit", help="Quantisation target.")
    parser.add_argument("--backend", default="bitsandbytes", help="Quantisation backend to use later.")
    parser.add_argument("--dry-run", action="store_true", help="Write a placeholder plan without quantising.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    prompt_rows = load_jsonl(Path(args.prompt_file))
    summary: dict[str, Any] = {
        "status": "skeleton",
        "task": "quantization_attack",
        "model_id": args.model_id,
        "precision": args.precision,
        "backend": args.backend,
        "n_prompts": len(prompt_rows),
        "next_steps": [
            "load the unlearned checkpoint in the requested precision",
            "rerun the strongest recovery prompt subset",
            "compare recovery before and after quantisation",
        ],
        "note": (
            "This file defines the quantisation evaluation interface. "
            "The actual loading and before/after generation remain to be implemented."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=output_path.stem,
            extra={"task": "quantize_eval", "status": summary["status"]},
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
