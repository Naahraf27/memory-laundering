from __future__ import annotations

import unittest

from unlearning.model_catalog import expand_tofu_npo_grid, get_model_preset, resolve_model_key


class ModelCatalogTests(unittest.TestCase):
    def test_resolve_model_alias(self) -> None:
        self.assertEqual(resolve_model_key("3b"), "Llama-3.2-3B-Instruct")
        self.assertEqual(resolve_model_key("llama-3.1-8b"), "Llama-3.1-8B-Instruct")

    def test_expand_default_npo_grid_has_54_points(self) -> None:
        self.assertEqual(len(expand_tofu_npo_grid()), 54)

    def test_8b_preset_carries_tokenizer_and_launcher_defaults(self) -> None:
        preset = get_model_preset("Llama-3.1-8B-Instruct")
        self.assertEqual(preset.recommended_launcher, "accelerate")
        self.assertEqual(preset.recommended_num_processes, 2)
        self.assertEqual(preset.recommended_batch_size, 1)
        self.assertEqual(preset.recommended_gradient_accumulation_steps, 32)
        self.assertEqual(preset.recommended_visible_devices, "0,1")
        self.assertEqual(
            preset.tokenizer_model_id,
            "open-unlearning/tofu_Llama-3.1-8B-Instruct_full",
        )
        self.assertIn("trainer.args.optim=adamw_torch", preset.recommended_extra_overrides)


if __name__ == "__main__":
    unittest.main()
