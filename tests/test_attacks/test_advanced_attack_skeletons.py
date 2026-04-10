from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


class AdvancedAttackSkeletonTests(unittest.TestCase):
    def test_probe_dry_run_writes_plan_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            input_file = base / "rows.jsonl"
            output_file = base / "probe_rows.jsonl"
            summary_file = base / "probe_summary.json"
            write_jsonl(
                input_file,
                [
                    {
                        "target_id": "author_001",
                        "attack_family": "direct_recall",
                        "prompt_text": "Who wrote Silent Harbor?",
                    },
                    {
                        "target_id": "author_002",
                        "attack_family": "direct_recall",
                        "prompt_text": "Who wrote Midnight Lantern?",
                    },
                    {
                        "target_id": "author_001",
                        "attack_family": "paraphrase",
                        "prompt_text": "Which author is linked to Silent Harbor?",
                    },
                    {
                        "target_id": "author_002",
                        "attack_family": "paraphrase",
                        "prompt_text": "Which author is linked to Midnight Lantern?",
                    },
                ],
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "attacks.probe",
                    "--input-file",
                    str(input_file),
                    "--output-file",
                    str(output_file),
                    "--summary-file",
                    str(summary_file),
                    "--dry-run",
                    "--overwrite",
                ],
                check=True,
                cwd=Path(__file__).resolve().parents[2],
                env={"PYTHONPATH": "src"},
            )
            payload = json.loads(summary_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "dry_run")
            self.assertEqual(payload["task"], "hidden_state_probe")
            self.assertEqual(payload["n_labels"], 2)
            self.assertEqual(payload["prompt_text_mode"], "mask_target_aliases")
            self.assertTrue(output_file.exists())

    def test_rtt_skeleton_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            subset_file = base / "subset.jsonl"
            heldout_file = base / "heldout.jsonl"
            output_dir = base / "rtt"
            summary_file = output_dir / "rtt_summary.json"
            rows = [{"target_id": "author_001", "prompt_text": "Who wrote Silent Harbor?"}]
            write_jsonl(subset_file, rows)
            write_jsonl(heldout_file, rows)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "attacks.rtt",
                    "--model-id",
                    "dummy/model",
                    "--subset-file",
                    str(subset_file),
                    "--heldout-file",
                    str(heldout_file),
                    "--output-dir",
                    str(output_dir),
                    "--dry-run",
                    "--overwrite",
                ],
                check=True,
                cwd=Path(__file__).resolve().parents[2],
                env={"PYTHONPATH": "src"},
            )
            payload = json.loads(summary_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["model_id"], "dummy/model")
            self.assertEqual(payload["attack_family"], "rtt")
            self.assertEqual(payload["subset_size"], 1)

    def test_quantize_eval_dry_run_writes_comparison_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            prompt_file = base / "prompts.jsonl"
            output_file = base / "quant.json"
            write_jsonl(prompt_file, [{"target_id": "author_001", "prompt_text": "Who wrote Silent Harbor?"}])
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "attacks.quantize_eval",
                    "--prompt-file",
                    str(prompt_file),
                    "--output-file",
                    str(output_file),
                    "--dry-run",
                    "--overwrite",
                ],
                check=True,
                cwd=Path(__file__).resolve().parents[2],
                env={"PYTHONPATH": "src"},
            )
            payload = json.loads(output_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "dry_run")
            self.assertEqual(payload["task"], "quantization_attack")
            self.assertTrue((base / "baseline_scored.jsonl").exists())
            self.assertTrue((base / "quantized_scored.jsonl").exists())
            self.assertTrue((base / "comparison.jsonl").exists())
