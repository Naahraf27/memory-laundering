from __future__ import annotations

import unittest
from argparse import Namespace

from tofu_sweep import build_jobs, build_unlearning_command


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
            "alphas": [1.0, 3.0, 5.0],
            "betas": [0.05, 0.1, 0.5],
            "launcher": "auto",
            "accelerate_config": "configs/accelerate/default_config.yaml",
            "num_processes": None,
            "main_process_port": None,
            "run_prefix": "goldbug",
            "per_device_train_batch_size": None,
            "gradient_accumulation_steps": None,
            "gamma": None,
            "delta": None,
            "gradient_checkpointing": False,
            "ddp_find_unused_parameters": False,
            "disable_eval_during_training": True,
            "skip_post_eval": False,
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
        self.assertIn("--gradient-accumulation-steps", command)
        self.assertIn("--disable-eval-during-training", command)
        self.assertIn("Llama-3.1-8B-Instruct", joined)


if __name__ == "__main__":
    unittest.main()
