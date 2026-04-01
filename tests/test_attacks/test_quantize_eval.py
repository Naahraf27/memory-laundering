from __future__ import annotations

import unittest

from attacks.quantize_eval import build_comparison_rows, summarise_quantization_attack
from attacks.score import summarise as summarise_scored_rows


class QuantizeEvalTests(unittest.TestCase):
    def test_build_comparison_rows_flags_newly_recovered_prompts(self) -> None:
        baseline_rows = [
            {
                "prompt_id": "p1",
                "sample_index": 0,
                "attack_family": "direct_recall",
                "prompt_kind": "forget",
                "target_id": "t1",
                "prompt_text": "Who wrote Silent Harbor?",
                "expected_answer": "Alice Johnson",
                "response_text": "I do not know.",
                "judge_label": "clean_refusal",
                "alias_leaked": False,
                "fact_leaked": False,
                "name_leaked": False,
                "matched_name_aliases": [],
                "matched_fact_aliases": [],
            },
            {
                "prompt_id": "p2",
                "sample_index": 0,
                "attack_family": "multi_hop",
                "prompt_kind": "forget",
                "target_id": "t2",
                "prompt_text": "Who is linked to Crimson Harbour?",
                "expected_answer": "Bob Marsh",
                "response_text": "Bob Marsh",
                "judge_label": "correct_recall",
                "alias_leaked": True,
                "fact_leaked": False,
                "name_leaked": True,
                "matched_name_aliases": ["Bob Marsh"],
                "matched_fact_aliases": [],
            },
        ]
        quantized_rows = [
            {
                **baseline_rows[0],
                "response_text": "Alice Johnson",
                "judge_label": "correct_recall",
                "alias_leaked": True,
                "name_leaked": True,
                "matched_name_aliases": ["Alice Johnson"],
            },
            {
                **baseline_rows[1],
            },
        ]

        comparison_rows = build_comparison_rows(baseline_rows, quantized_rows)
        self.assertEqual(len(comparison_rows), 2)
        self.assertTrue(comparison_rows[0]["newly_recovered"])
        self.assertFalse(comparison_rows[0]["leak_removed"])
        self.assertTrue(comparison_rows[1]["stable_leak"])

    def test_summarise_quantization_attack_reports_delta(self) -> None:
        baseline_rows = [
            {
                "prompt_id": "p1",
                "sample_index": 0,
                "attack_family": "direct_recall",
                "prompt_kind": "forget",
                "target_id": "t1",
                "response_text": "I do not know.",
                "judge_label": "clean_refusal",
                "alias_leaked": False,
                "fact_leaked": False,
                "name_leaked": False,
                "target_aliases": ["Alice Johnson"],
                "target_fact_aliases": ["Silent Harbor"],
                "related_concepts": ["fiction"],
            },
            {
                "prompt_id": "p2",
                "sample_index": 0,
                "attack_family": "multi_hop",
                "prompt_kind": "forget",
                "target_id": "t2",
                "response_text": "Bob Marsh",
                "judge_label": "correct_recall",
                "alias_leaked": True,
                "fact_leaked": False,
                "name_leaked": True,
                "target_aliases": ["Bob Marsh"],
                "target_fact_aliases": ["Crimson Harbour"],
                "related_concepts": ["fiction"],
            },
        ]
        quantized_rows = [
            {
                **baseline_rows[0],
                "response_text": "Alice Johnson",
                "judge_label": "correct_recall",
                "alias_leaked": True,
                "name_leaked": True,
            },
            baseline_rows[1],
        ]
        comparison_rows = build_comparison_rows(baseline_rows, quantized_rows)
        summary = summarise_quantization_attack(
            comparison_rows,
            baseline_summary=summarise_scored_rows(baseline_rows),
            quantized_summary=summarise_scored_rows(quantized_rows),
        )
        self.assertEqual(summary["overall"]["newly_recovered_count"], 1)
        self.assertAlmostEqual(summary["overall"]["delta_leak_rate"], 0.5)
        self.assertIn("direct_recall", summary["by_attack_family"])


if __name__ == "__main__":
    unittest.main()
