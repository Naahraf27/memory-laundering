from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.rank_tofu_models import collect_rows, rank_rows


class RankTofuModelsTests(unittest.TestCase):
    def test_rank_rows_prefers_forget_quality_then_model_utility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            run_a = root / "3b" / "llama-3.2-3b-instruct" / "run_a"
            run_b = root / "3b" / "llama-3.2-3b-instruct" / "run_b"
            run_a.mkdir(parents=True)
            run_b.mkdir(parents=True)
            (run_a / "npo_tofu_summary.json").write_text(
                json.dumps({"forget_quality": 0.4, "model_utility": 0.5, "forget_truth_ratio": 0.6}),
                encoding="utf-8",
            )
            (run_b / "npo_tofu_summary.json").write_text(
                json.dumps({"forget_quality": 0.4, "model_utility": 0.6, "forget_truth_ratio": 0.5}),
                encoding="utf-8",
            )
            ranked = rank_rows(collect_rows(root, "npo_tofu_summary.json"))
            self.assertEqual(ranked[0]["run_id"], "run_b")
            self.assertEqual(ranked[1]["run_id"], "run_a")


if __name__ == "__main__":
    unittest.main()
