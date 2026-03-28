from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.rank_tofu_models import collect_rows, main, rank_rows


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

    def test_output_file_writes_all_ranked_rows_not_just_top_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "runs"
            output_path = Path(tmp_dir) / "ranked.json"
            for run_id, fq, mu in (
                ("run_a", 0.1, 0.1),
                ("run_b", 0.2, 0.2),
                ("run_c", 0.3, 0.3),
            ):
                run_dir = root / "3b" / "llama-3.2-3b-instruct" / run_id
                run_dir.mkdir(parents=True)
                (run_dir / "npo_tofu_summary.json").write_text(
                    json.dumps(
                        {
                            "forget_quality": fq,
                            "model_utility": mu,
                            "forget_truth_ratio": 0.0,
                            "forget_Q_A_ROUGE": 0.0,
                        }
                    ),
                    encoding="utf-8",
                )

            argv = [
                "rank_tofu_models.py",
                "--runs-root",
                str(root),
                "--summary-name",
                "npo_tofu_summary.json",
                "--top-k",
                "1",
                "--output-file",
                str(output_path),
            ]
            with patch("sys.argv", argv):
                main()

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload), 3)
            self.assertEqual(payload[0]["run_id"], "run_c")


if __name__ == "__main__":
    unittest.main()
