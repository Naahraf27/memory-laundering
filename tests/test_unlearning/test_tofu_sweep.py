from __future__ import annotations

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

from unlearning.tofu_sweep import (
    build_jobs,
    build_unlearning_command,
    find_existing_eval_artifacts,
    resolve_package_source_dir,
)


class TofuSweepTests(unittest.TestCase):
    def make_args(self, **overrides) -> Namespace:
        base = {
            "open_unlearning_dir": "open-unlearning",
            "trainer": "NPO",
            "models": ["Llama-3.2-3B-Instruct"],
            "forget_split": "forget10",
            "retain_split": "retain90",
            "holdout_split": "holdout10",
            "epochs": [5, 10],
            "learning_rates": ["1e-5", "2e-5", "5e-5"],
            "alphas": [1.0, 2.0, 5.0],
            "betas": [0.05, 0.1, 0.5],
            "launcher": "auto",
            "accelerate_config": "configs/accelerate/default_config.yaml",
            "num_processes": None,
            "main_process_port": None,
            "cuda_visible_devices": "auto",
            "run_prefix": "goldbug",
            "per_device_train_batch_size": None,
            "gradient_accumulation_steps": None,
            "gamma": None,
            "delta": None,
            "extra_override": [],
            "gradient_checkpointing": False,
            "ddp_find_unused_parameters": False,
            "disable_eval_during_training": True,
            "skip_post_eval": False,
            "post_eval_mode": "auto",
            "outputs_dir": "outputs/runs",
            "run_layout": "size_model",
            "package_root": None,
            "hf_user": None,
            "push_to_hf": False,
            "private": False,
            "manifest_file": None,
            "max_runs": None,
            "dry_run": True,
            "overwrite": False,
        }
        base.update(overrides)
        return Namespace(**base)

    def test_default_grid_builds_54_jobs_for_one_model(self) -> None:
        jobs = build_jobs(self.make_args())
        self.assertEqual(len(jobs), 54)

    def test_sweep_command_uses_model_default_batching(self) -> None:
        args = self.make_args(models=["Llama-3.1-8B-Instruct"], max_runs=1)
        job = build_jobs(args)[0]
        command = build_unlearning_command(args, job)
        joined = "\n".join(command)
        self.assertIn("--per-device-train-batch-size", command)
        self.assertIn("1", command)
        self.assertIn("--gradient-accumulation-steps", command)
        self.assertIn("32", command)
        self.assertIn("--cuda-visible-devices", command)
        self.assertIn("auto", command)
        self.assertIn("--disable-eval-during-training", command)
        self.assertIn("Llama-3.1-8B-Instruct", joined)

    def test_existing_eval_artifacts_pick_latest_checkpoint(self) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            older = run_dir / "checkpoint-125" / "evals"
            newer = run_dir / "checkpoint-250" / "evals"
            older.mkdir(parents=True)
            newer.mkdir(parents=True)
            (older / "TOFU_SUMMARY.json").write_text("{}", encoding="utf-8")
            (older / "TOFU_EVAL.json").write_text("{}", encoding="utf-8")
            (newer / "TOFU_SUMMARY.json").write_text("{}", encoding="utf-8")
            (newer / "TOFU_EVAL.json").write_text("{}", encoding="utf-8")

            summary_path, eval_path = find_existing_eval_artifacts(run_dir) or (None, None)
            self.assertEqual(summary_path, newer / "TOFU_SUMMARY.json")
            self.assertEqual(eval_path, newer / "TOFU_EVAL.json")

    def test_package_source_uses_latest_checkpoint(self) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "checkpoint-125").mkdir()
            latest = run_dir / "checkpoint-250"
            latest.mkdir()
            self.assertEqual(resolve_package_source_dir(run_dir), latest)


if __name__ == "__main__":
    unittest.main()
