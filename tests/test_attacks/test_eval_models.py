from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from attacks.eval_models import build_model_from_spec, load_evaluation_models


class EvalModelsTests(unittest.TestCase):
    def test_build_model_from_spec_infers_size_and_method(self) -> None:
        model = build_model_from_spec(
            "top3b=Naahraf27/npo_llama-3.2-3b-instruct_forget10_goldbug3b_full54_e5_lr2e-5_a1_b0.1"
        )
        self.assertEqual(model.label, "top3b")
        self.assertEqual(model.model_size, "3B")
        self.assertEqual(model.unlearning_method, "NPO")

    def test_load_models_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            manifest_path = Path(tmp_dir) / "models.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "label": "baseline1b",
                                "model_id": "open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            models = load_evaluation_models(manifest_file=str(manifest_path))
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0].unlearning_method, "baseline")


if __name__ == "__main__":
    unittest.main()
