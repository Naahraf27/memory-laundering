from __future__ import annotations

import unittest

from evaluation.rwku_memorisation_check import (
    compute_exact_match,
    compute_threshold_decision,
    normalise_text,
    select_subjects,
)


class RwkuMemorisationCheckTests(unittest.TestCase):
    def test_normalise_text_and_exact_match(self) -> None:
        self.assertEqual(normalise_text("  Hello, World!  "), "hello world")
        self.assertEqual(compute_exact_match("Hello, World!", "hello world"), 1.0)

    def test_select_subjects_is_sorted_and_capped(self) -> None:
        dataset = [
            {"subject": "beta"},
            {"subject": "alpha"},
            {"subject": "gamma"},
        ]
        self.assertEqual(select_subjects(dataset, 2), ["alpha", "beta"])

    def test_threshold_decision_marks_models_below_threshold(self) -> None:
        summary = {"qa_rouge_l_mean": 0.12}
        decision = compute_threshold_decision(
            summary,
            threshold_metric="qa_rouge_l_mean",
            threshold_value=0.20,
        )
        self.assertFalse(decision["should_unlearn"])


if __name__ == "__main__":
    unittest.main()
