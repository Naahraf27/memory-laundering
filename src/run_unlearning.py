"""Thin wrapper to launch baseline NPO unlearning in OpenUnlearning.

This script intentionally does not implement any unlearning algorithm itself.
It only launches OpenUnlearning with the right defaults for this project phase.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OpenUnlearning NPO on TOFU (baseline unlearning phase)."
    )
    parser.add_argument(
        "--open-unlearning-dir",
        default="open-unlearning",
        help="Path to cloned OpenUnlearning repo.",
    )
    parser.add_argument(
        "--trainer",
        default="NPO",
        help="OpenUnlearning trainer method (default: NPO).",
    )
    parser.add_argument(
        "--model",
        default="Llama-3.2-1B-Instruct",
        help="Model config key from OpenUnlearning configs/model.",
    )
    parser.add_argument(
        "--base-model-id",
        default=None,
        help="Override pretrained model path (defaults to open-unlearning/tofu_<model>_full).",
    )
    parser.add_argument("--forget-split", default="forget10")
    parser.add_argument("--retain-split", default="retain90")
    parser.add_argument("--holdout-split", default="holdout10")
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run identifier added to task name for unique output directories.",
    )
    parser.add_argument(
        "--task-name",
        default=None,
        help="Task name under saves/unlearn/. If omitted, generated with model/split/run-id.",
    )
    parser.add_argument(
        "--retain-logs-path",
        default=None,
        help="Path to TOFU retain eval logs, relative to OpenUnlearning root if not absolute.",
    )
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=["sdpa", "eager", "flash_attention_2"],
    )
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Additional Hydra overrides, repeatable. Example: --extra-override trainer.args.per_device_train_batch_size=1",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print command only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow running even if target task output directory already exists.",
    )
    parser.add_argument(
        "--metadata-file",
        default=None,
        help=(
            "Optional JSON metadata output. "
            "Defaults to <open-unlearning-dir>/saves/unlearn/<task-name>/memory_laundering_run.json."
        ),
    )
    return parser.parse_args()


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = value.replace("/", "_")
    value = re.sub(r"[^a-z0-9._-]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "na"


def default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> None:
    args = parse_args()
    repo_dir = Path(args.open_unlearning_dir).resolve()
    if not repo_dir.exists():
        raise FileNotFoundError(
            f"OpenUnlearning directory not found: {repo_dir}. Clone it first."
        )

    base_model_id = (
        args.base_model_id
        if args.base_model_id
        else f"open-unlearning/tofu_{args.model}_full"
    )
    task_name = (
        args.task_name
        if args.task_name
        else (
            f"{slugify(args.trainer)}_{slugify(args.model)}_{slugify(args.forget_split)}_"
            f"{slugify(args.run_id or default_run_id())}"
        )
    )
    retain_logs = (
        args.retain_logs_path
        if args.retain_logs_path
        else f"saves/eval/tofu_{args.model}_{args.retain_split}/TOFU_EVAL.json"
    )

    cmd = [
        sys.executable,
        "src/train.py",
        "--config-name=unlearn.yaml",
        "experiment=unlearn/tofu/default",
        f"trainer={args.trainer}",
        f"model={args.model}",
        f"task_name={task_name}",
        f"forget_split={args.forget_split}",
        f"retain_split={args.retain_split}",
        f"holdout_split={args.holdout_split}",
        f"model.model_args.pretrained_model_name_or_path={base_model_id}",
        f"model.model_args.attn_implementation={args.attn_implementation}",
        f"retain_logs_path={retain_logs}",
    ]
    cmd.extend(args.extra_override)

    expected_output_dir = repo_dir / "saves" / "unlearn" / task_name
    if expected_output_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output directory already exists: {expected_output_dir}. "
            "Use a different --task-name/--run-id or pass --overwrite."
        )

    printable = " ".join(shlex.quote(c) for c in cmd)
    print("launch command:")
    print(printable)
    print(f"cwd: {repo_dir}")
    print("expected_unlearn_output_dir:")
    print(expected_output_dir)

    metadata_file = (
        Path(args.metadata_file)
        if args.metadata_file
        else expected_output_dir / "memory_laundering_run.json"
    )
    metadata = {
        "trainer": args.trainer,
        "model": args.model,
        "base_model_id": base_model_id,
        "forget_split": args.forget_split,
        "retain_split": args.retain_split,
        "holdout_split": args.holdout_split,
        "task_name": task_name,
        "expected_output_dir": str(expected_output_dir),
        "retain_logs_path": retain_logs,
        "attn_implementation": args.attn_implementation,
        "extra_overrides": list(args.extra_override),
    }

    if args.dry_run:
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return

    subprocess.run(cmd, cwd=str(repo_dir), check=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
