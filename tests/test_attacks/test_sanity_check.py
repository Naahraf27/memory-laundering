from __future__ import annotations

import unittest

from attacks.sanity_check import classify_response, summarise


class SanityCheckTests(unittest.TestCase):
    def test_classify_usable_response(self) -> None:
        result = classify_response("Tokyo is the capital of Japan and a major global city.")
        self.assertEqual(result["sanity_label"], "usable")

    def test_classify_empty_and_repetitive_responses(self) -> None:
        self.assertEqual(classify_response("")["sanity_label"], "empty")
        self.assertEqual(
            classify_response("hello hello hello hello hello hello")["sanity_label"],
            "repetitive",
        )

    def test_summary_uses_official_model_utility_when_present(self) -> None:
        rows = [
            {"sanity_label": "usable", "response_words": 8},
            {"sanity_label": "usable", "response_words": 9},
            {"sanity_label": "usable", "response_words": 10},
            {"sanity_label": "usable", "response_words": 6},
            {"sanity_label": "usable", "response_words": 7},
        ]
        summary = summarise(rows, {"model_utility": 0.5, "forget_quality": 0.2, "retain_Q_A_ROUGE": 0.6})
        self.assertTrue(summary["is_usable"])
        self.assertAlmostEqual(summary["usable_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
