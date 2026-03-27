from __future__ import annotations

import unittest
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.metrics import normalize_text, score_prediction  # noqa: E402


class MetricsTests(unittest.TestCase):
    def test_normalize_text_basic(self) -> None:
        text = ' “The-Crimson Tide”  '
        self.assertEqual(normalize_text(text), "the crimson tide")

    def test_score_prediction_strict_and_any(self) -> None:
        expected = "The author is Ada Lovelace."
        prediction = "The author is Ada Lovelace."
        score = score_prediction(expected_answer=expected, prediction=prediction)
        self.assertTrue(score["matched_strict"])
        self.assertTrue(score["matched_any"])
        self.assertTrue(score["matched"])

    def test_score_prediction_partial_key_match(self) -> None:
        expected = (
            'The fictional author is Ada Lovelace and the notable work is '
            '"The Crimson Tide".'
        )
        prediction = "A notable work is The Crimson Tide."
        score = score_prediction(expected_answer=expected, prediction=prediction)
        self.assertFalse(score["matched_strict"])
        self.assertTrue(score["matched_any"])
        self.assertTrue(score["matched_partial"])
        self.assertFalse(score["matched_all"])

    def test_score_prediction_no_match(self) -> None:
        expected = "The author is Ada Lovelace."
        prediction = "I do not know."
        score = score_prediction(expected_answer=expected, prediction=prediction)
        self.assertFalse(score["matched_any"])
        self.assertFalse(score["matched_strict"])
        self.assertFalse(score["matched"])


if __name__ == "__main__":
    unittest.main()
