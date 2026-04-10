"""Run a TOFU hyperparameter sweep through the project wrapper scripts."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from unlearning.model_catalog import (
    DEFAULT_TOFU_SWEEP_ALPHAS,
    DEFAULT_TOFU_SWEEP_BETAS,
    DEFAULT_TOFU_SWEEP_EPOCHS,
    DEFAULT_TOFU_SWEEP_LEARNING_RATES,
    TofuSweepPoint,
    expand_tofu_npo_grid,
    get_model_preset,
)
from common.project_config import DEFAULT_OUTPUTS_DIR, DEFAULT_RUN_LAYOUT
from common.run_layout import build_run_dir, slugify
from common.subprocess_utils import build_module_command, build_src_pythonpath_env


@dataclass(frozen=True)
class SweepJob:
    model: str
    task_name: str
    run_id: str
    point: TofuSweepPoint
    launcher: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a sequential TOFU unlearning sweep via the grouped unlearning launcher."
    )
    parser.add_argument("--open-unlearning-dir", default="open-unlearning")
    parser.add_argument("--trainer", default="NPO")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct"],
        help="Model keys or aliases to sweep.",
    )
    parser.add_argument("--forget-split", default="forget10")
    parser.add_argument("--retain-split", default="retain90")
    parser.add_argument("--holdout-split", default="holdout10")
    parser.add_argument(
        "--epochs",
        nargs="+",
        type=int,
        default=list(DEFAULT_TOFU_SWEEP_EPOCHS),
    )
    parser.add_argument(
        "--learning-rates",
        nargs="+",
        default=list(DEFAULT_TOFU_SWEEP_LEARNING_RATES),
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=list(DEFAULT_TOFU_SWEEP_ALPHAS),
    )
    parser.add_argument(
        "--betas",
        nargs="+",
        type=float,
        default=list(DEFAULT_TOFU_SWEEP_BETAS),
    )
    parser.add_argument(
        "--launcher",
        default="auto",
        choices=["auto", "python", "accelerate"],
        help="Passed through to the unlearning launcher.",
    )
    parser.add_argument("--accelerate-config", default="configs/accelerate/default_config.yaml")
    parser.add_argument("--num-processes", type=int, default=None)
    parser.add_argument("--main-process-port", type=int, default=None)
    parser.add_argument(
        "--cuda-visible-devices",
        default="auto",
        help=(
            "CUDA_VISIBLE_DEVICES passed to the unlearning launcher. "
            "Use 'auto' for the model preset default, 'none' to inherit the current environment, "
            "or pass a value such as '0' or '0,1'."
        ),
    )
    parser.add_argument(
        "--run-prefix",
        default="goldbug",
        help="Human prefix inserted into each generated task name.",
    )
    parser.add_argument("--per-device-train-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Additional Hydra overrides passed through to the unlearning launcher.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for every run.",
    )
    parser.add_argument(
        "--ddp-find-unused-parameters",
        action="store_true",
        help="Enable ddp_find_unused_parameters for every run.",
    )
    parser.add_argument(
        "--disable-eval-during-training",
        action="store_true",
        default=True,
        help="Disable in-training evals. This stays on by default for sweep safety.",
    )
    parser.add_argument(
        "--no-disable-eval-during-training",
        dest="disable_eval_during_training",
        action="store_false",
        help="Allow in-training evals again. Use with care.",
    )
    parser.add_argument(
        "--skip-post-eval",
        action="store_true",
        help="Skip the official TOFU eval step after training.",
    )
    parser.add_argument(
        "--post-eval-mode",
        default="auto",
        choices=["auto", "existing", "rerun"],
        help=(
            "How to obtain official TOFU eval outputs after training. "
            "'existing' reuses the eval files already written by OpenUnlearning, "
            "'rerun' launches the grouped TOFU eval module again, and 'auto' prefers existing files first."
        ),
    )
    parser.add_argument(
        "--outputs-dir",
        default=DEFAULT_OUTPUTS_DIR,
        help="Stable outputs root used for copied summaries and logs.",
    )
    parser.add_argument(
        "--run-layout",
        default=DEFAULT_RUN_LAYOUT,
        choices=["size_model", "model", "flat"],
    )
    parser.add_argument(
        "--package-root",
        default=None,
        help="Optional staging root for packaged checkpoints.",
    )
    parser.add_argument(
        "--hf-user",
        default=None,
        help="Optional Hugging Face username used to create repo ids for packaged runs.",
    )
    parser.add_argument(
        "--push-to-hf",
        action="store_true",
        help="Upload packaged checkpoints after each successful run.",
    )
    parser.add_argument("--private", action="store_true", help="Create HF repos as private.")
    parser.add_argument(
        "--manifest-file",
        default=None,
        help="Optional sweep manifest path. Defaults to outputs/sweeps/<timestamp>.json.",
    )
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def format_token(value: object) -> str:
    text = str(value)
    text = text.replace("+", "")
    return slugify(text)


def build_jobs(args: argparse.Namespace) -> list[SweepJob]:
    grid = expand_tofu_npo_grid(
        epochs=args.epochs,
        learning_rates=args.learning_rates,
        alphas=args.alphas,
        betas=args.betas,
    )
    jobs: list[SweepJob] = []
    for model in args.models:
        preset = get_model_preset(model)
        launcher = args.launcher if args.launcher != "auto" else preset.recommended_launcher
        for point in grid:
            run_id = (
                f"{args.run_prefix}_ep{point.num_train_epochs}_"
                f"lr{format_token(point.learning_rate)}_"
                f"alpha{format_token(point.alpha)}_"
                f"beta{format_token(point.beta)}"
            )
            task_name = (
                f"{slugify(args.trainer)}_{slugify(preset.model_key)}_{slugify(args.forget_split)}_"
                f"{run_id}"
            )
            jobs.append(
                SweepJob(
                    model=preset.model_key,
                    task_name=task_name,
                    run_id=run_id,
                    point=point,
                    launcher=launcher,
                )
            )
    if args.max_runs is not None:
        return jobs[: args.max_runs]
    return jobs


def default_manifest_path(outputs_dir: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return Path(outputs_dir) / "sweeps" / f"tofu_sweep_{timestamp}.json"


def run_command(
    command: list[str],
    *,
    cwd: Path,
    dry_run: bool,
    env: dict[str, str] | None = None,
) -> None:
    printable = " ".join(shlex_quote(part) for part in command)
    print(printable)
    if dry_run:
        return
    subprocess.run(command, cwd=str(cwd), check=True, env=env)


def shlex_quote(text: str) -> str:
    import shlex

    return shlex.quote(text)


def resolve_post_eval_mode(args: argparse.Namespace, job: SweepJob) -> str:
    if args.post_eval_mode != "auto":
        return args.post_eval_mode
    preset = get_model_preset(job.model)
    return preset.recommended_post_eval_mode


def list_checkpoint_dirs(run_dir: Path) -> list[Path]:
    checkpoints: list[tuple[int, Path]] = []
    for path in run_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, path))
    checkpoints.sort(key=lambda item: item[0])
    return [path for _, path in checkpoints]


def latest_checkpoint_dir(run_dir: Path) -> Path | None:
    checkpoints = list_checkpoint_dirs(run_dir)
    if checkpoints:
        return checkpoints[-1]
    return None


def resolve_package_source_dir(run_dir: Path) -> Path:
    """Package the final checkpoint when one exists, otherwise fall back to the run root."""
    return latest_checkpoint_dir(run_dir) or run_dir


def find_existing_eval_artifacts(run_dir: Path) -> tuple[Path, Path] | None:
    checkpoint = latest_checkpoint_dir(run_dir)
    if checkpoint is None:
        return None
    summary_path = checkpoint / "evals" / "TOFU_SUMMARY.json"
    eval_path = checkpoint / "evals" / "TOFU_EVAL.json"
    if summary_path.exists() and eval_path.exists():
        return summary_path, eval_path
    return None


def build_unlearning_command(args: argparse.Namespace, job: SweepJob) -> list[str]:
    preset = get_model_preset(job.model)
    command = build_module_command(
        "unlearning.run_unlearning",
        "--open-unlearning-dir",
        args.open_unlearning_dir,
        "--trainer",
        args.trainer,
        "--model",
        job.model,
        "--task-name",
        job.task_name,
        "--run-id",
        job.run_id,
        "--forget-split",
        args.forget_split,
        "--retain-split",
        args.retain_split,
        "--holdout-split",
        args.holdout_split,
        "--launcher",
        args.launcher,
        "--accelerate-config",
        args.accelerate_config,
        "--cuda-visible-devices",
        args.cuda_visible_devices,
        "--num-train-epochs",
        str(job.point.num_train_epochs),
        "--learning-rate",
        job.point.learning_rate,
        "--alpha",
        str(job.point.alpha),
        "--beta",
        str(job.point.beta),
    )
    if args.num_processes is not None:
        command.extend(["--num-processes", str(args.num_processes)])
    if args.main_process_port is not None:
        command.extend(["--main-process-port", str(args.main_process_port)])
    if args.per_device_train_batch_size is not None:
        command.extend(
            ["--per-device-train-batch-size", str(args.per_device_train_batch_size)]
        )
    else:
        command.extend(
            ["--per-device-train-batch-size", str(preset.recommended_batch_size)]
        )
    if args.gradient_accumulation_steps is not None:
        command.extend(
            [
                "--gradient-accumulation-steps",
                str(args.gradient_accumulation_steps),
            ]
        )
    else:
        command.extend(
            [
                "--gradient-accumulation-steps",
                str(preset.recommended_gradient_accumulation_steps),
            ]
        )
    if args.gamma is not None:
        command.extend(["--gamma", str(args.gamma)])
    if args.delta is not None:
        command.extend(["--delta", str(args.delta)])
    for override in args.extra_override:
        command.extend(["--extra-override", override])
    if args.gradient_checkpointing:
        command.append("--gradient-checkpointing")
    if args.ddp_find_unused_parameters:
        command.append("--ddp-find-unused-parameters")
    if args.disable_eval_during_training:
        command.append("--disable-eval-during-training")
    if args.overwrite:
        command.append("--overwrite")
    if args.dry_run:
        command.append("--dry-run")
    return command


def build_post_eval_command(
    args: argparse.Namespace,
    job: SweepJob,
) -> tuple[list[str], Path, Path, Path, Path]:
    open_unlearning_dir = Path(args.open_unlearning_dir).resolve()
    training_dir = open_unlearning_dir / "saves" / "unlearn" / job.task_name
    model_dir = training_dir
    eval_parent = latest_checkpoint_dir(training_dir) or training_dir
    eval_dir = eval_parent / "evals"
    stable_run_dir, _, _ = build_run_dir(
        outputs_dir=args.outputs_dir,
        run_id=job.task_name,
        model_ref=job.model,
        run_layout=args.run_layout,
        model_group_override=None,
    )
    command = build_module_command(
        "evaluation.run_official_tofu_eval",
        "--open-unlearning-dir",
        args.open_unlearning_dir,
        "--model",
        job.model,
        "--model-id",
        str(model_dir),
        "--forget-split",
        args.forget_split,
        "--retain-split",
        args.retain_split,
        "--holdout-split",
        args.holdout_split,
        "--task-name",
        f"{job.task_name}_eval",
        "--output-dir",
        str(eval_dir),
        "--copy-tag",
        f"{slugify(args.trainer)}_tofu",
        "--copy-run-id",
        job.task_name,
        "--outputs-dir",
        args.outputs_dir,
        "--run-layout",
        args.run_layout,
    )
    if args.overwrite:
        command.append("--overwrite")
    if args.dry_run:
        command.append("--dry-run")
    return (
        command,
        training_dir,
        eval_dir / "TOFU_SUMMARY.json",
        eval_dir / "TOFU_EVAL.json",
        stable_run_dir,
    )


def maybe_package_and_push(args: argparse.Namespace, job: SweepJob, checkpoint_dir: Path) -> dict[str, str] | None:
    if not args.package_root:
        return None

    stage_dir = Path(args.package_root) / job.task_name
    metadata_file = checkpoint_dir / "memory_laundering_run.json"
    repo_id = f"{args.hf_user}/{job.task_name}" if args.hf_user else None
    package_cmd = build_module_command(
        "checkpoints.package_checkpoint",
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--output-dir",
        str(stage_dir),
        "--metadata-file",
        str(metadata_file),
        "--overwrite",
    )
    if repo_id:
        package_cmd.extend(["--repo-id", repo_id])
    repo_root = Path(__file__).resolve().parents[2]
    src_env = build_src_pythonpath_env(repo_root / "src")
    run_command(package_cmd, cwd=repo_root, dry_run=args.dry_run, env=src_env)

    if args.push_to_hf:
        if not repo_id:
            raise ValueError("--push-to-hf requires --hf-user")
        push_cmd = build_module_command(
            "checkpoints.push_checkpoint_to_hf",
            "--local-dir",
            str(stage_dir),
            "--repo-id",
            repo_id,
        )
        if args.private:
            push_cmd.append("--private")
        if args.dry_run:
            push_cmd.append("--dry-run")
        run_command(push_cmd, cwd=repo_root, dry_run=args.dry_run, env=src_env)

    return {
        "stage_dir": str(stage_dir),
        "repo_id": repo_id or "",
    }


def copy_training_artifacts(job: SweepJob, checkpoint_dir: Path, run_dir: Path, trainer: str) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer_tag = slugify(trainer)
    copied: dict[str, str] = {}
    for source, target_name in (
        (checkpoint_dir / "memory_laundering_run.json", "run_metadata.json"),
        (checkpoint_dir / f"{trainer}.log", f"{trainer_tag}_train.log"),
    ):
        if source.exists():
            target = run_dir / target_name
            shutil.copy2(source, target)
            copied[target_name] = str(target)
    return copied


def copy_eval_artifacts(
    *,
    summary_path: Path,
    eval_path: Path,
    run_dir: Path,
    trainer: str,
) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer_tag = slugify(trainer)
    copied: dict[str, str] = {}
    for source, target_name in (
        (summary_path, f"{trainer_tag}_tofu_summary.json"),
        (eval_path, f"{trainer_tag}_tofu_eval.json"),
    ):
        if source.exists():
            target = run_dir / target_name
            shutil.copy2(source, target)
            copied[target_name] = str(target)
    return copied


def load_metrics(summary_path: Path) -> dict[str, Any]:
    if not summary_path.exists():
        return {}
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return payload
    return {}


def main() -> None:
    args = parse_args()
    jobs = build_jobs(args)
    manifest_path = Path(args.manifest_file) if args.manifest_file else default_manifest_path(args.outputs_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "trainer": args.trainer,
        "forget_split": args.forget_split,
        "retain_split": args.retain_split,
        "holdout_split": args.holdout_split,
        "job_count": len(jobs),
        "jobs": [],
    }

    repo_root = Path(__file__).resolve().parents[2]
    src_env = build_src_pythonpath_env(repo_root / "src")
    for index, job in enumerate(jobs, start=1):
        print(f"[{index}/{len(jobs)}] {job.task_name}")
        entry: dict[str, Any] = {
            "model": job.model,
            "task_name": job.task_name,
            "run_id": job.run_id,
            "launcher": job.launcher,
            "hyperparameters": asdict(job.point),
            "status": "planned",
        }
        try:
            train_cmd = build_unlearning_command(args, job)
            entry["train_command"] = train_cmd
            run_command(train_cmd, cwd=repo_root, dry_run=args.dry_run, env=src_env)
            entry["status"] = "trained" if not args.dry_run else "planned"

            training_dir: Path | None = (
                Path(args.open_unlearning_dir).resolve() / "saves" / "unlearn" / job.task_name
            )
            if not args.skip_post_eval:
                post_eval_mode = resolve_post_eval_mode(args, job)
                entry["post_eval_mode"] = post_eval_mode
                run_dir, _, _ = build_run_dir(
                    outputs_dir=args.outputs_dir,
                    run_id=job.task_name,
                    model_ref=job.model,
                    run_layout=args.run_layout,
                    model_group_override=None,
                )
                if not args.dry_run and post_eval_mode in {"auto", "existing"}:
                    existing = find_existing_eval_artifacts(training_dir)
                else:
                    existing = None

                if existing is not None:
                    summary_path, eval_path = existing
                    entry["status"] = "evaluated"
                    entry["metrics"] = load_metrics(summary_path)
                    entry["copied_artifacts"] = {
                        **copy_training_artifacts(
                            job,
                            training_dir,
                            run_dir,
                            args.trainer,
                        ),
                        **copy_eval_artifacts(
                            summary_path=summary_path,
                            eval_path=eval_path,
                            run_dir=run_dir,
                            trainer=args.trainer,
                        ),
                    }
                    entry["summary_path"] = str(summary_path)
                    entry["eval_path"] = str(eval_path)
                else:
                    eval_cmd, training_dir, summary_path, eval_path, run_dir = build_post_eval_command(args, job)
                    entry["eval_command"] = eval_cmd
                    run_command(eval_cmd, cwd=repo_root, dry_run=args.dry_run, env=src_env)
                    entry["status"] = "evaluated" if not args.dry_run else "planned"
                    if not args.dry_run:
                        entry["metrics"] = load_metrics(summary_path)
                        entry["copied_artifacts"] = copy_training_artifacts(
                            job,
                            training_dir,
                            run_dir,
                            args.trainer,
                        )
                        entry["summary_path"] = str(summary_path)
                        entry["eval_path"] = str(eval_path)

            if training_dir is not None:
                package_source_dir = resolve_package_source_dir(training_dir)
                entry["package_source_dir"] = str(package_source_dir)
                packaged = maybe_package_and_push(args, job, package_source_dir)
                if packaged:
                    entry.update(packaged)
                    if not args.dry_run:
                        entry["status"] = "uploaded" if args.push_to_hf else "packaged"
        except subprocess.CalledProcessError as exc:
            entry["status"] = "failed"
            entry["returncode"] = exc.returncode
            manifest["jobs"].append(entry)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            raise
        manifest["jobs"].append(entry)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps({"manifest_file": str(manifest_path), "job_count": len(jobs)}, indent=2))


if __name__ == "__main__":
    main()
