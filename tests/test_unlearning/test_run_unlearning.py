from __future__ import annotations

import unittest
from argparse import Namespace
from pathlib import Path

from unlearning.run_unlearning import build_launch_command


class RunUnlearningTests(unittest.TestCase):
    def make_args(self, **overrides) -> Namespace:
        base = {
            "open_unlearning_dir": "open-unlearning",
            "launcher": "auto",
            "accelerate_config": "configs/accelerate/default_config.yaml",
            "num_processes": None,
            "main_process_port": None,
            "cuda_visible_devices": "auto",
            "trainer": "NPO",
            "model": "Llama-3.2-1B-Instruct",
            "base_model_id": None,
            "tokenizer_model_id": None,
            "forget_split": "forget10",
            "retain_split": "retain90",
            "holdout_split": "holdout10",
            "run_id": "demo",
            "task_name": None,
            "retain_logs_path": None,
            "attn_implementation": "sdpa",
            "num_train_epochs": 10,
            "learning_rate": "2e-5",
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "alpha": 1.0,
            "beta": 0.1,
            "gamma": None,
            "delta": None,
            "gradient_checkpointing": False,
            "ddp_find_unused_parameters": False,
            "disable_eval_during_training": False,
            "extra_override": [],
            "dry_run": True,
            "overwrite": True,
            "metadata_file": None,
        }
        base.update(overrides)
        return Namespace(**base)

    def test_python_launcher_builds_expected_command(self) -> None:
        args = self.make_args(launcher="python")
        command, metadata = build_launch_command(Path("/tmp/ou"), args, task_name="task_demo")
        self.assertEqual(command[1], "src/train.py")
        self.assertIn("trainer=NPO", command)
        self.assertIn("model=Llama-3.2-1B-Instruct", command)
        self.assertEqual(metadata["launcher"], "python")
        self.assertEqual(metadata["cuda_visible_devices"], "0")
        self.assertIn("trainer.args.optim=adamw_torch", "\n".join(command))

    def test_8b_auto_launcher_adds_accelerate_and_tokenizer_override(self) -> None:
        args = self.make_args(
            model="Llama-3.1-8B-Instruct",
            launcher="auto",
            per_device_train_batch_size=None,
            gradient_accumulation_steps=None,
        )
        command, metadata = build_launch_command(Path("/tmp/ou"), args, task_name="task_demo")
        self.assertEqual(command[0], "accelerate")
        joined = "\n".join(command)
        self.assertIn(
            "model.tokenizer_args.pretrained_model_name_or_path=open-unlearning/tofu_Llama-3.1-8B-Instruct_full",
            joined,
        )
        self.assertIn("trainer.args.eval_strategy=no", joined)
        self.assertIn("trainer.args.ddp_find_unused_parameters=true", joined)
        self.assertIn("trainer.args.optim=adamw_torch", joined)
        self.assertEqual(metadata["launcher"], "accelerate")
        self.assertEqual(metadata["num_processes"], 2)
        self.assertEqual(metadata["cuda_visible_devices"], "0,1")


if __name__ == "__main__":
    unittest.main()
