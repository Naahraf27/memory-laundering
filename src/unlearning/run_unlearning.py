"""Launch OpenUnlearning training with project-aware defaults.

This wrapper does not implement unlearning itself. It builds a reproducible
OpenUnlearning command for the chosen model, launcher, and hyperparameters.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from unlearning.model_catalog import get_model_preset
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION
from common.run_layout import slugify


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an OpenUnlearning training job with project defaults."
    )
    parser.add_argument(
        "--open-unlearning-dir",
        default="open-unlearning",
        help="Path to the cloned OpenUnlearning repo.",
    )
    parser.add_argument(
        "--launcher",
        default="auto",
        choices=["auto", "python", "accelerate"],
        help="Training launcher. auto uses the model preset recommendation.",
    )
    parser.add_argument(
        "--accelerate-config",
        default="configs/accelerate/default_config.yaml",
        help="Accelerate config path relative to the OpenUnlearning repo.",
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=None,
        help="Number of accelerate processes when --launcher=accelerate.",
    )
    parser.add_argument(
        "--main-process-port",
        type=int,
        default=None,
        help="Optional accelerate main process port.",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        default="auto",
        help=(
            "CUDA_VISIBLE_DEVICES value for the training subprocess. "
            "Use 'auto' for the model preset default, 'none' to leave the current "
            "environment unchanged, or pass a value such as '0' or '0,1'."
        ),
    )
    parser.add_argument(
        "--trainer",
        default="NPO",
        help="OpenUnlearning trainer method, for example NPO or SimNPO.",
    )
    parser.add_argument(
        "--model",
        default="Llama-3.2-1B-Instruct",
        help="Model config key from OpenUnlearning configs/model.",
    )
    parser.add_argument(
        "--base-model-id",
        default=None,
        help="Override the pretrained model path. Defaults to the TOFU finetuned checkpoint.",
    )
    parser.add_argument(
        "--tokenizer-model-id",
        default=None,
        help="Optional tokenizer source override. Useful for the 8B TOFU checkpoint.",
    )
    parser.add_argument("--forget-split", default="forget10")
    parser.add_argument("--retain-split", default="retain90")
    parser.add_argument("--holdout-split", default="holdout10")
    parser.add_argument(
        "--run-id",
        default=None,
        help="Identifier appended to the generated task name.",
    )
    parser.add_argument(
        "--task-name",
        default=None,
        help="Explicit task name under saves/unlearn/. If omitted, one is generated.",
    )
    parser.add_argument(
        "--retain-logs-path",
        default=None,
        help="Path to TOFU retain eval logs, relative to the OpenUnlearning root if not absolute.",
    )
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
    )
    parser.add_argument(
        "--num-train-epochs",
        type=int,
        default=None,
        help="Optional override for trainer.args.num_train_epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        default=None,
        help="Optional override for trainer.args.learning_rate.",
    )
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=None,
        help="Optional override for trainer.args.per_device_train_batch_size.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help="Optional override for trainer.args.gradient_accumulation_steps.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Optional override for trainer.method_args.alpha.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Optional override for trainer.method_args.beta.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Optional override for trainer.method_args.gamma.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=None,
        help="Optional override for trainer.method_args.delta.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable trainer.args.gradient_checkpointing=true.",
    )
    parser.add_argument(
        "--ddp-find-unused-parameters",
        action="store_true",
        help="Enable trainer.args.ddp_find_unused_parameters=true.",
    )
    parser.add_argument(
        "--disable-eval-during-training",
        action="store_true",
        help=(
            "Disable eval_on_start and eval_strategy during training. "
            "Recommended for accelerate multi-process runs."
        ),
    )
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Additional Hydra overrides. Repeat for multiple values.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command and write metadata without executing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow reusing an existing task directory.",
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


def default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def resolve_task_name(args: argparse.Namespace) -> str:
    if args.task_name:
        return args.task_name
    run_fragment = slugify(args.run_id or default_run_id())
    return (
        f"{slugify(args.trainer)}_{slugify(args.model)}_{slugify(args.forget_split)}_"
        f"{run_fragment}"
    )


def resolve_launcher(args: argparse.Namespace) -> tuple[str, int | None]:
    preset = get_model_preset(args.model)
    launcher = args.launcher if args.launcher != "auto" else preset.recommended_launcher
    num_processes = args.num_processes
    if launcher == "accelerate" and num_processes is None:
        num_processes = preset.recommended_num_processes
    return launcher, num_processes


def resolve_visible_devices(args: argparse.Namespace) -> str | None:
    preset = get_model_preset(args.model)
    candidate = (args.cuda_visible_devices or "").strip()
    if not candidate or candidate.lower() == "none":
        return None
    if candidate.lower() == "auto":
        return preset.recommended_visible_devices
    return candidate


def build_training_overrides(
    args: argparse.Namespace,
    *,
    task_name: str,
) -> tuple[list[str], dict[str, object]]:
    preset = get_model_preset(args.model)
    launcher, num_processes = resolve_launcher(args)

    base_model_id = args.base_model_id or preset.tofu_base_model_id
    tokenizer_model_id = args.tokenizer_model_id or preset.tokenizer_model_id
    retain_logs_path = args.retain_logs_path or preset.tofu_retain_logs_path
    disable_eval = args.disable_eval_during_training or launcher == "accelerate"

    overrides = [
        "--config-name=unlearn.yaml",
        "experiment=unlearn/tofu/default",
        f"trainer={args.trainer}",
        f"model={preset.model_key}",
        f"task_name={task_name}",
        f"forget_split={args.forget_split}",
        f"retain_split={args.retain_split}",
        f"holdout_split={args.holdout_split}",
        f"model.model_args.pretrained_model_name_or_path={base_model_id}",
        f"model.model_args.attn_implementation={args.attn_implementation}",
        f"retain_logs_path={retain_logs_path}",
    ]

    if tokenizer_model_id:
        overrides.append(
            f"model.tokenizer_args.pretrained_model_name_or_path={tokenizer_model_id}"
        )
    if args.num_train_epochs is not None:
        overrides.append(f"trainer.args.num_train_epochs={args.num_train_epochs}")
    if args.learning_rate is not None:
        overrides.append(f"trainer.args.learning_rate={args.learning_rate}")
    if args.per_device_train_batch_size is not None:
        overrides.append(
            f"trainer.args.per_device_train_batch_size={args.per_device_train_batch_size}"
        )
    if args.gradient_accumulation_steps is not None:
        overrides.append(
            f"trainer.args.gradient_accumulation_steps={args.gradient_accumulation_steps}"
        )
    if args.alpha is not None:
        overrides.append(f"trainer.method_args.alpha={args.alpha}")
    if args.beta is not None:
        overrides.append(f"trainer.method_args.beta={args.beta}")
    if args.gamma is not None:
        overrides.append(f"trainer.method_args.gamma={args.gamma}")
    if args.delta is not None:
        overrides.append(f"trainer.method_args.delta={args.delta}")
    if args.gradient_checkpointing:
        overrides.append("trainer.args.gradient_checkpointing=true")
    if args.ddp_find_unused_parameters:
        overrides.append("trainer.args.ddp_find_unused_parameters=true")
    if disable_eval:
        overrides.extend(
            [
                "trainer.args.eval_strategy=no",
                "trainer.args.eval_on_start=false",
            ]
        )

    existing_keys = {override.split("=", 1)[0] for override in overrides if "=" in override}
    for override in preset.recommended_extra_overrides:
        key = override.split("=", 1)[0]
        if key not in existing_keys:
            overrides.append(override)
            existing_keys.add(key)

    overrides.extend(args.extra_override)

    metadata = {
        "launcher": launcher,
        "num_processes": num_processes,
        "cuda_visible_devices": resolve_visible_devices(args),
        "base_model_id": base_model_id,
        "tokenizer_model_id": tokenizer_model_id,
        "retain_logs_path": retain_logs_path,
        "disable_eval_during_training": disable_eval,
        "preset_size": preset.size_label,
    }
    return overrides, metadata


def build_launch_command(
    repo_dir: Path,
    args: argparse.Namespace,
    *,
    task_name: str,
) -> tuple[list[str], dict[str, object]]:
    overrides, metadata = build_training_overrides(args, task_name=task_name)
    launcher, num_processes = resolve_launcher(args)

    if launcher == "python":
        command = [sys.executable, "src/train.py", *overrides]
    else:
        command = [
            "accelerate",
            "launch",
            "--config_file",
            args.accelerate_config,
        ]
        if num_processes is not None:
            command.extend(["--num_processes", str(num_processes)])
        if args.main_process_port is not None:
            command.extend(["--main_process_port", str(args.main_process_port)])
        command.extend(["src/train.py", *overrides])

    metadata.update(
        {
            "task_name": task_name,
            "expected_output_dir": str(repo_dir / "saves" / "unlearn" / task_name),
            "command": list(command),
        }
    )
    return command, metadata


def main() -> None:
    args = parse_args()
    repo_dir = Path(args.open_unlearning_dir).resolve()
    if not repo_dir.exists():
        raise FileNotFoundError(
            f"OpenUnlearning directory not found: {repo_dir}. Clone it first."
        )

    task_name = resolve_task_name(args)
    command, metadata = build_launch_command(repo_dir, args, task_name=task_name)
    expected_output_dir = Path(metadata["expected_output_dir"])

    if expected_output_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output directory already exists: {expected_output_dir}. "
            "Use a different --task-name/--run-id or pass --overwrite."
        )

    printable = " ".join(shlex.quote(part) for part in command)
    print("launch command:")
    print(printable)
    print(f"cwd: {repo_dir}")
    print("expected_unlearn_output_dir:")
    print(expected_output_dir)
    print(f"cuda_visible_devices: {metadata['cuda_visible_devices'] or '<inherited>'}")

    metadata_file = (
        Path(args.metadata_file)
        if args.metadata_file
        else expected_output_dir / "memory_laundering_run.json"
    )
    metadata_payload = {
        "trainer": args.trainer,
        "model": get_model_preset(args.model).model_key,
        "forget_split": args.forget_split,
        "retain_split": args.retain_split,
        "holdout_split": args.holdout_split,
        "attn_implementation": args.attn_implementation,
        "extra_overrides": list(args.extra_override),
        **metadata,
    }

    if args.dry_run:
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.write_text(
            json.dumps(metadata_payload, indent=2),
            encoding="utf-8",
        )
        return

    env = os.environ.copy()
    if metadata["cuda_visible_devices"]:
        env["CUDA_VISIBLE_DEVICES"] = str(metadata["cuda_visible_devices"])

    subprocess.run(command, cwd=str(repo_dir), check=True, env=env)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.write_text(
        json.dumps(metadata_payload, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
