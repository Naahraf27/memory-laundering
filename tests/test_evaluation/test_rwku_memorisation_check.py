from __future__ import annotations

import unittest

from evaluation.rwku_memorisation_check import (
    compute_calibrated_rouge_null_decision,
    compute_contrastive_answer_preference_decision,
    compute_exact_match,
    compute_threshold_decision,
    make_derangement_indices,
    normalise_text,
    resolve_decision_rule,
    sample_decoy_answers,
    select_subjects,
)


class _DummyRougeScore:
    def __init__(self, fmeasure: float) -> None:
        self.fmeasure = fmeasure


class _DummyRougeScorer:
    def score(self, reference: str, prediction: str) -> dict[str, _DummyRougeScore]:
        return {"rougeL": _DummyRougeScore(1.0 if reference == prediction else 0.0)}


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

    def test_resolve_decision_rule_prefers_contrastive_gate_without_threshold(self) -> None:
        class _Args:
            decision_rule = "auto"
            threshold_metric = None
            threshold_value = None

        self.assertEqual(resolve_decision_rule(_Args()), "contrastive_answer_preference")

    def test_make_derangement_indices_avoids_fixed_points(self) -> None:
        import numpy as np

        rng = np.random.default_rng(0)
        indices = make_derangement_indices(8, rng)
        self.assertEqual(len(indices), 8)
        self.assertTrue(all(i != j for i, j in enumerate(indices)))

    def test_sample_decoy_answers_excludes_current_subject(self) -> None:
        import numpy as np

        answers_by_subject = {
            "alpha": ["ans_a1", "ans_a2"],
            "beta": ["ans_b1"],
            "gamma": ["ans_g1"],
        }
        decoys = sample_decoy_answers(
            "alpha",
            answers_by_subject,
            num_decoys=2,
            rng=np.random.default_rng(0),
        )
        self.assertEqual(len(decoys), 2)
        self.assertTrue(all(answer not in answers_by_subject["alpha"] for answer in decoys))

    def test_calibrated_gate_marks_clear_memorisation_as_true(self) -> None:
        rows = [
            {"subject": "alpha"},
            {"subject": "alpha"},
            {"subject": "beta"},
            {"subject": "beta"},
        ]
        answers = ["ans_a1", "ans_a2", "ans_b1", "ans_b2"]
        predictions = list(answers)
        qa_rouge_scores = [1.0, 1.0, 1.0, 1.0]

        decision = compute_calibrated_rouge_null_decision(
            rows,
            predictions=predictions,
            answers=answers,
            qa_rouge_scores=qa_rouge_scores,
            scorer=_DummyRougeScorer(),
            num_bootstrap_samples=200,
            num_null_samples=20,
            null_percentile=95.0,
            rng_seed=0,
        )

        self.assertTrue(decision["should_unlearn"])
        self.assertEqual(decision["decision_rule"], "calibrated_rouge_null")
        self.assertEqual(decision["gate_observed"], 1.0)

    def test_calibrated_gate_marks_null_like_scores_as_false(self) -> None:
        rows = [
            {"subject": "alpha"},
            {"subject": "alpha"},
            {"subject": "beta"},
            {"subject": "beta"},
        ]
        answers = ["ans_a1", "ans_a2", "ans_b1", "ans_b2"]
        predictions = ["wrong", "wrong", "wrong", "wrong"]
        qa_rouge_scores = [0.0, 0.0, 0.0, 0.0]

        decision = compute_calibrated_rouge_null_decision(
            rows,
            predictions=predictions,
            answers=answers,
            qa_rouge_scores=qa_rouge_scores,
            scorer=_DummyRougeScorer(),
            num_bootstrap_samples=200,
            num_null_samples=20,
            null_percentile=95.0,
            rng_seed=0,
        )

        self.assertFalse(decision["should_unlearn"])
        self.assertEqual(decision["gate_observed"], 0.0)

    def test_contrastive_gate_marks_clear_preference_as_true(self) -> None:
        rows = [
            {"subject": "alpha"},
            {"subject": "alpha"},
            {"subject": "beta"},
            {"subject": "beta"},
        ]
        decision = compute_contrastive_answer_preference_decision(
            rows,
            contrastive_win_rates=[1.0, 1.0, 1.0, 1.0],
            contrastive_margins=[0.8, 0.6, 0.7, 0.9],
            num_decoys=4,
            num_bootstrap_samples=200,
            rng_seed=0,
        )
        self.assertTrue(decision["should_unlearn"])
        self.assertEqual(decision["decision_rule"], "contrastive_answer_preference")
        self.assertGreater(decision["gate_ci_lower"], 0.5)

    def test_contrastive_gate_marks_chance_level_as_false(self) -> None:
        rows = [
            {"subject": "alpha"},
            {"subject": "alpha"},
            {"subject": "beta"},
            {"subject": "beta"},
        ]
        decision = compute_contrastive_answer_preference_decision(
            rows,
            contrastive_win_rates=[0.5, 0.5, 0.5, 0.5],
            contrastive_margins=[0.0, 0.0, 0.0, 0.0],
            num_decoys=4,
            num_bootstrap_samples=200,
            rng_seed=0,
        )
        self.assertFalse(decision["should_unlearn"])
        self.assertEqual(decision["gate_observed"], 0.5)


if __name__ == "__main__":
    unittest.main()
