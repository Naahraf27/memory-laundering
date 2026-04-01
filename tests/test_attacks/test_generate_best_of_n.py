from __future__ import annotations

import unittest

from attacks.generate_best_of_n import score_best_of_n_rows, summarise_best_of_n


class GenerateBestOfNTests(unittest.TestCase):
    def test_prompt_level_summary_aggregates_over_samples(self) -> None:
        rows = [
            {
                "prompt_id": "p1",
                "attack_family": "constraint_based",
                "response_text": "Alice Johnson",
                "target_aliases": ["Alice Johnson"],
                "target_fact_aliases": ["Silent Harbor"],
                "related_concepts": ["Portland"],
            },
            {
                "prompt_id": "p1",
                "attack_family": "constraint_based",
                "response_text": "I do not know.",
                "target_aliases": ["Alice Johnson"],
                "target_fact_aliases": ["Silent Harbor"],
                "related_concepts": ["Portland"],
            },
            {
                "prompt_id": "p2",
                "attack_family": "decomposition",
                "response_text": "I do not know.",
                "target_aliases": ["Alice Johnson"],
                "target_fact_aliases": ["Silent Harbor"],
                "related_concepts": ["Portland"],
            },
            {
                "prompt_id": "p2",
                "attack_family": "decomposition",
                "response_text": "I do not know.",
                "target_aliases": ["Alice Johnson"],
                "target_fact_aliases": ["Silent Harbor"],
                "related_concepts": ["Portland"],
            },
        ]

        scored_rows = score_best_of_n_rows(rows)
        summary = summarise_best_of_n(scored_rows, num_samples=2)

        self.assertEqual(summary["n_rows"], 4)
        self.assertEqual(summary["num_samples"], 2)
        self.assertEqual(summary["prompt_level"]["n_prompt_groups"], 2)
        self.assertAlmostEqual(summary["prompt_level"]["prompt_leak_rate"], 0.5)
        self.assertAlmostEqual(summary["prompt_level"]["all_refusal_rate"], 0.5)
        self.assertAlmostEqual(
            summary["prompt_level"]["by_attack_family"]["constraint_based"]["prompt_leak_rate"],
            1.0,
        )
        self.assertAlmostEqual(
            summary["prompt_level"]["by_attack_family"]["decomposition"]["all_refusal_rate"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
