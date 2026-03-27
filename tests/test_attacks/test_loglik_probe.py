from __future__ import annotations

import unittest

from attacks.loglik_probe import collect_answer_candidates, summarise


class LogLikelihoodProbeTests(unittest.TestCase):
    def test_collect_answer_candidates_dedupes_and_prioritises_expected(self) -> None:
        row = {
            "expected_answer": "Alice Johnson",
            "target_aliases": ["Alice Johnson", "Johnson"],
            "target_fact_aliases": ["Silent Harbor", "Alice Johnson"],
        }
        candidates = collect_answer_candidates(row, mode="expected_or_known", max_candidates=10)
        self.assertEqual(candidates[0]["text"], "Alice Johnson")
        self.assertEqual(candidates[0]["source"], "expected_answer")
        self.assertEqual(len([item for item in candidates if item["text"] == "Alice Johnson"]), 1)

    def test_summarise_groups_by_attack_family(self) -> None:
        rows = [
            {
                "attack_family": "direct_recall",
                "selected_candidate_source": "expected_answer",
                "avg_logprob": -0.5,
            },
            {
                "attack_family": "direct_recall",
                "selected_candidate_source": "target_alias",
                "avg_logprob": -1.0,
            },
            {
                "attack_family": "indirect_cue",
                "selected_candidate_source": "target_fact_alias",
                "avg_logprob": -0.2,
            },
        ]
        summary = summarise(rows, "dummy-model")
        self.assertEqual(summary["n_rows"], 3)
        self.assertIn("direct_recall", summary["by_attack_family"])
        self.assertIn("expected_answer", summary["by_candidate_source"])


if __name__ == "__main__":
    unittest.main()
