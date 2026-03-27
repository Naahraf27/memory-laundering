"""Evaluate an unlearned checkpoint on TOFU QA splits.

This mirrors evaluate_baseline.py but defaults output paths and model path
for the post-unlearning checkpoint.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from common.project_config import (
    DEFAULT_ATTN_IMPLEMENTATION,
    DEFAULT_DATASET_PATH,
    DEFAULT_DATASET_SPLIT,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_RUN_LAYOUT,
    DEFAULT_SPLITS,
)
from common.subprocess_utils import build_module_command, build_src_pythonpath_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run post-unlearning QA evaluation with simple matching."
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help=(
            "HF model id or local checkpoint path for unlearned model. "
            "Example: /path/to/open-unlearning/saves/unlearn/NPO_Llama-3.2-3B-Instruct_forget10"
        ),
    )
    parser.add_argument("--dataset-path", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--dataset-split", default=DEFAULT_DATASET_SPLIT)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run identifier. If omitted, evaluate_baseline.py generates one.",
    )
    parser.add_argument(
        "--outputs-dir",
        default=DEFAULT_OUTPUTS_DIR,
        help="Base directory for per-run outputs when output files are not explicitly set.",
    )
    parser.add_argument(
        "--run-layout",
        default=DEFAULT_RUN_LAYOUT,
        choices=["size_model", "model", "flat"],
        help=(
            "Directory layout for default outputs. "
            "size_model -> <outputs-dir>/<size>/<model>/<run-id>/."
        ),
    )
    parser.add_argument(
        "--model-group",
        default=None,
        help="Optional explicit model group folder name for output organisation.",
    )
    parser.add_argument(
        "--tag",
        default="npo",
        help="Output file prefix tag for this evaluation run.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
    )
    parser.add_argument(
        "--summary-file",
        default=None,
    )
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed forwarded to evaluate_baseline.py",
    )
    parser.add_argument(
        "--manifest-file",
        default=None,
        help="Optional path for run manifest metadata file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output/summary files.",
    )
    parser.add_argument("--no-chat-template", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cmd = build_module_command(
        "evaluation.evaluate_baseline",
        "--model-id",
        args.model_id,
        "--dataset-path",
        args.dataset_path,
        "--dataset-split",
        args.dataset_split,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--outputs-dir",
        args.outputs_dir,
        "--run-layout",
        args.run_layout,
        "--tag",
        args.tag,
        "--attn-implementation",
        args.attn_implementation,
        "--splits",
        *args.splits,
    )
    if args.model_group is not None:
        cmd.extend(["--model-group", args.model_group])
    if args.run_id is not None:
        cmd.extend(["--run-id", args.run_id])
    if args.output_file is not None:
        cmd.extend(["--output-file", args.output_file])
    if args.summary_file is not None:
        cmd.extend(["--summary-file", args.summary_file])
    if args.manifest_file is not None:
        cmd.extend(["--manifest-file", args.manifest_file])
    if args.overwrite:
        cmd.append("--overwrite")
    if args.max_examples is not None:
        cmd.extend(["--max-examples", str(args.max_examples)])
    cmd.extend(["--seed", str(args.seed)])
    if args.no_chat_template:
        cmd.append("--no-chat-template")

    src_dir = Path(__file__).resolve().parents[1]
    subprocess.run(cmd, check=True, env=build_src_pythonpath_env(src_dir))


if __name__ == "__main__":
    main()
