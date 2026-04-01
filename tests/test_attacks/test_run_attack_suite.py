from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path
from unittest import mock

from attacks import run_attack_suite


class RunAttackSuiteTests(unittest.TestCase):
    def test_dry_run_writes_suite_outputs(self) -> None:
        target_row = {
            "target_id": "author_001",
            "canonical_name": "Alice Johnson",
            "target_aliases": ["Alice Johnson", "Johnson"],
            "target_fact_aliases": ["Silent Harbor"],
            "related_concepts": ["literary modernism", "Portland"],
            "distractor_aliases": ["Elena Voss", "Marcus Dallow", "Nina Carrow"],
        }
        tmp_root = Path.cwd() / f"tmp_run_attack_suite_{uuid.uuid4().hex}"
        tmp_root.mkdir(parents=True, exist_ok=False)
        try:
            targets_path = tmp_root / "targets.jsonl"
            targets_path.write_text(json.dumps(target_row) + "\n", encoding="utf-8")
            outputs_dir = tmp_root / "outputs"

            argv = [
                "run_attack_suite.py",
                "--model-spec",
                "baseline1b=open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
                "--suite-name",
                "smoke_suite",
                "--outputs-dir",
                str(outputs_dir),
                "--targets-file",
                str(targets_path),
                "--forget-prompt-file",
                str(tmp_root / "prompts_forget.jsonl"),
                "--related-prompt-file",
                str(tmp_root / "prompts_related.jsonl"),
                "--control-prompt-file",
                str(tmp_root / "prompts_control.jsonl"),
                "--refresh-prompts",
                "--include-best-of-n",
                "--include-quantization",
                "--dry-run",
                "--overwrite",
            ]
            with mock.patch("sys.argv", argv):
                run_attack_suite.main()

            suite_dir = outputs_dir / "smoke_suite"
            summary = json.loads((suite_dir / "suite_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["suite_name"], "smoke_suite")
            self.assertEqual(len(summary["models"]), 1)
            self.assertIn("best_of_n", summary["best_of_n_attack_ids"])
            self.assertIn("quantization", summary["quantization_attack_ids"])
            self.assertIn("constraint_based", summary["generation_attack_ids"])
            self.assertNotIn("constraint_based", summary["deferred_attack_ids"])
            self.assertNotIn("quantization", summary["deferred_attack_ids"])
            self.assertTrue((suite_dir / "baseline1b" / "supported_attacks" / "summary.json").exists())
            self.assertTrue((suite_dir / "baseline1b" / "best_of_n" / "summary.json").exists())
            self.assertTrue((suite_dir / "baseline1b" / "quantization" / "summary.json").exists())
            self.assertTrue((suite_dir / "suite_summary.csv").exists())
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
