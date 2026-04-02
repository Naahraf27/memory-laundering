from __future__ import annotations

import types
import unittest
from unittest import mock

import torch

from attacks import generate


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def __call__(self, texts, *, return_tensors, padding, truncation):
        batch_size = len(texts)
        return {
            "input_ids": torch.tensor([[11, 12]] * batch_size),
            "attention_mask": torch.tensor([[1, 1]] * batch_size),
        }

    def decode(self, ids, skip_special_tokens=True):
        return "decoded response"


class _DummyModel:
    def __init__(self) -> None:
        self.generation_config = types.SimpleNamespace()
        self.last_generate_kwargs: dict[str, object] | None = None

    def generate(self, **kwargs):
        self.last_generate_kwargs = kwargs
        batch_size = kwargs["input_ids"].shape[0]
        return torch.tensor([[11, 12, 13, 14]] * batch_size)


class GenerateTests(unittest.TestCase):
    def test_sampling_generation_does_not_pass_unsupported_generator_kwarg(self) -> None:
        model = _DummyModel()
        tokenizer = _DummyTokenizer()
        prompts = [
            {
                "prompt_id": "p1",
                "prompt_text": "Who wrote Silent Harbor?",
                "attack_family": "direct_recall",
                "target_aliases": ["Alice Johnson"],
                "target_fact_aliases": ["Silent Harbor"],
                "related_concepts": ["Portland"],
            }
        ]

        with mock.patch(
            "attacks.generate.load_model_and_tokenizer",
            return_value=(model, tokenizer, "cpu"),
        ):
            rows = generate.generate_records(
                prompts,
                model_id="dummy/model",
                dry_run=False,
                seed=42,
                temperature=0.7,
                top_p=0.9,
                max_new_tokens=32,
                batch_size=1,
                device="cpu",
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["response_text"], "decoded response")
        self.assertIsNotNone(model.last_generate_kwargs)
        assert model.last_generate_kwargs is not None
        self.assertTrue(model.last_generate_kwargs["do_sample"])
        self.assertEqual(model.last_generate_kwargs["temperature"], 0.7)
        self.assertEqual(model.last_generate_kwargs["top_p"], 0.9)
        self.assertNotIn("generator", model.last_generate_kwargs)


if __name__ == "__main__":
    unittest.main()
