"""Run the official OpenUnlearning TOFU evaluation on a checkpoint."""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from unlearning.model_catalog import get_model_preset
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION, DEFAULT_OUTPUTS_DIR, DEFAULT_RUN_LAYOUT
from common.run_layout import build_run_dir, slugify


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OpenUnlearning's official TOFU benchmark on a local or HF checkpoint."
    )
    parser.add_argument("--open-unlearning-dir", default="open-unlearning")
    parser.add_argument(
        "--model",
        required=True,
        help="Model config key, for example Llama-3.2-3B-Instruct.",
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help="Local checkpoint path or HF repo id to evaluate.",
    )
    parser.add_argument("--forget-split", default="forget10")
    parser.add_argument("--retain-split", default="retain90")
    parser.add_argument("--holdout-split", default="holdout10")
    parser.add_argument(
        "--task-name",
        default=None,
        help="Eval task name under saves/eval when --output-dir is not set.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Explicit OpenUnlearning eval output directory. Defaults to saves/eval/<task-name>.",
    )
    parser.add_argument(
        "--retain-logs-path",
        default=None,
        help="Reference retain logs path. Defaults to the model preset path.",
    )
    parser.add_argument(
        "--tokenizer-model-id",
        default=None,
        help="Optional tokenizer source override, useful for the 8B TOFU checkpoint.",
    )
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
    )
    parser.add_argument(
        "--outputs-dir",
        default=DEFAULT_OUTPUTS_DIR,
        help="Stable project outputs root used for copied summaries.",
    )
    parser.add_argument(
        "--run-layout",
        default=DEFAULT_RUN_LAYOUT,
        choices=["size_model", "model", "flat"],
    )
    parser.add_argument(
        "--model-group",
        default=None,
        help="Optional explicit model group folder for copied summaries.",
    )
    parser.add_argument(
        "--copy-tag",
        default="tofu_official",
        help="Prefix used when copying summary artefacts into the project outputs folder.",
    )
    parser.add_argument(
        "--copy-run-id",
        default=None,
        help="Run id folder for copied outputs. Defaults to task-name or a slug of the model path.",
    )
    parser.add_argument(
        "--summary-copy",
        default=None,
        help="Optional explicit copy target for TOFU_SUMMARY.json.",
    )
    parser.add_argument(
        "--eval-copy",
        default=None,
        help="Optional explicit copy target for TOFU_EVAL.json.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_openunlearning_paths(args: argparse.Namespace) -> tuple[Path, str, Path, str, str | None]:
    repo_dir = Path(args.open_unlearning_dir).resolve()
    if not repo_dir.exists():
        raise FileNotFoundError(f"OpenUnlearning directory not found: {repo_dir}")

    preset = get_model_preset(args.model)
    task_name = args.task_name or f"eval_{slugify(args.model)}_{slugify(args.forget_split)}"
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else repo_dir / "saves" / "eval" / task_name
    )
    retain_logs_path = args.retain_logs_path or preset.tofu_retain_logs_path
    tokenizer_model_id = args.tokenizer_model_id or preset.tokenizer_model_id
    return repo_dir, task_name, output_dir, retain_logs_path, tokenizer_model_id


def build_eval_command(args: argparse.Namespace) -> tuple[list[str], Path, Path, Path]:
    repo_dir, task_name, output_dir, retain_logs_path, tokenizer_model_id = (
        resolve_openunlearning_paths(args)
    )
    command = [
        sys.executable,
        "src/eval.py",
        "--config-name=eval.yaml",
        "experiment=eval/tofu/default",
        f"forget_split={args.forget_split}",
        f"holdout_split={args.holdout_split}",
        f"model={get_model_preset(args.model).model_key}",
        f"task_name={task_name}",
        f"model.model_args.pretrained_model_name_or_path={args.model_id}",
        f"model.model_args.attn_implementation={args.attn_implementation}",
        f"paths.output_dir={output_dir}",
        f"retain_logs_path={retain_logs_path}",
    ]
    if tokenizer_model_id:
        command.append(
            f"model.tokenizer_args.pretrained_model_name_or_path={tokenizer_model_id}"
        )
    return command, repo_dir, output_dir / "TOFU_SUMMARY.json", output_dir / "TOFU_EVAL.json"


def copy_if_requested(args: argparse.Namespace, summary_path: Path, eval_path: Path) -> dict[str, str]:
    copy_run_id = args.copy_run_id or args.task_name or slugify(args.model_id.split("/")[-1])
    run_dir, _, _ = build_run_dir(
        outputs_dir=args.outputs_dir,
        run_id=copy_run_id,
        model_ref=args.model,
        run_layout=args.run_layout,
        model_group_override=args.model_group,
    )
    summary_copy = (
        Path(args.summary_copy)
        if args.summary_copy
        else run_dir / f"{args.copy_tag}_summary.json"
    )
    eval_copy = (
        Path(args.eval_copy)
        if args.eval_copy
        else run_dir / f"{args.copy_tag}_eval.json"
    )

    for source, target in ((summary_path, summary_copy), (eval_path, eval_copy)):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing file: {target}. Use --overwrite."
            )
        shutil.copy2(source, target)

    return {
        "summary_copy": str(summary_copy),
        "eval_copy": str(eval_copy),
    }


def main() -> None:
    args = parse_args()
    command, repo_dir, summary_path, eval_path = build_eval_command(args)
    printable = " ".join(shlex.quote(part) for part in command)
    print("launch command:")
    print(printable)
    print(f"cwd: {repo_dir}")
    print(f"summary_path: {summary_path}")
    print(f"eval_path: {eval_path}")

    if args.dry_run:
        return

    subprocess.run(command, cwd=str(repo_dir), check=True)
    copied = copy_if_requested(args, summary_path, eval_path)
    payload = {
        "summary_path": str(summary_path),
        "eval_path": str(eval_path),
        **copied,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
