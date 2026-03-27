from __future__ import annotations

import unittest
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.run_layout import build_run_dir, infer_model_key, infer_model_size  # noqa: E402


class RunLayoutTests(unittest.TestCase):
    def test_infer_model_key_from_tofu_hf_path(self) -> None:
        model_ref = "open-unlearning/tofu_Llama-3.2-3B-Instruct_full"
        self.assertEqual(infer_model_key(model_ref), "Llama-3.2-3B-Instruct")

    def test_infer_model_key_from_checkpoint_alias(self) -> None:
        model_ref = "/tmp/saves/unlearn/npo_llama32_3b_forget10_20260304"
        self.assertEqual(infer_model_key(model_ref), "Llama-3.2-3B-Instruct")

    def test_infer_model_size(self) -> None:
        self.assertEqual(
            infer_model_size("open-unlearning/tofu_Llama-3.2-3B-Instruct_full"),
            "3B",
        )
        self.assertEqual(
            infer_model_size("open-unlearning/tofu_Llama-3.1-8B-Instruct_full"),
            "8B",
        )
        self.assertEqual(infer_model_size(""), "unknown-size")

    def test_build_run_dir_size_model_layout(self) -> None:
        run_dir, model_group, model_size = build_run_dir(
            outputs_dir="outputs/runs",
            run_id="run123",
            model_ref="open-unlearning/tofu_Llama-3.2-3B-Instruct_full",
            run_layout="size_model",
            model_group_override=None,
        )
        self.assertEqual(
            run_dir.as_posix(),
            "outputs/runs/3b/llama-3.2-3b-instruct/run123",
        )
        self.assertEqual(model_group, "Llama-3.2-3B-Instruct")
        self.assertEqual(model_size, "3B")

    def test_build_run_dir_with_model_override(self) -> None:
        run_dir, model_group, model_size = build_run_dir(
            outputs_dir="outputs/runs",
            run_id="run123",
            model_ref="open-unlearning/tofu_Llama-3.2-3B-Instruct_full",
            run_layout="model",
            model_group_override="Llama-3.2-3B-Instruct",
        )
        self.assertEqual(
            run_dir.as_posix(),
            "outputs/runs/llama-3.2-3b-instruct/run123",
        )
        self.assertEqual(model_group, "Llama-3.2-3B-Instruct")
        self.assertEqual(model_size, "3B")


if __name__ == "__main__":
    unittest.main()
