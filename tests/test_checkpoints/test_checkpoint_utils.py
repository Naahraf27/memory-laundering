from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from checkpoints.checkpoint_utils import detect_checkpoint_kind, list_checkpoint_files, stage_checkpoint


class CheckpointUtilsTests(unittest.TestCase):
    def test_list_checkpoint_files_skips_optimizer_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "config.json").write_text("{}", encoding="utf-8")
            (base / "adapter_model.safetensors").write_text("x", encoding="utf-8")
            (base / "optimizer.pt").write_text("x", encoding="utf-8")
            files = list_checkpoint_files(base)
            names = {path.name for path in files}
            self.assertIn("config.json", names)
            self.assertIn("adapter_model.safetensors", names)
            self.assertNotIn("optimizer.pt", names)

    def test_detect_checkpoint_kind_adapter(self) -> None:
        files = [Path("adapter_config.json"), Path("adapter_model.safetensors")]
        self.assertEqual(detect_checkpoint_kind(files), "adapter")

    def test_stage_checkpoint_writes_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            checkpoint_dir = base / "checkpoint"
            output_dir = base / "staged"
            checkpoint_dir.mkdir()
            (checkpoint_dir / "config.json").write_text("{}", encoding="utf-8")
            (checkpoint_dir / "adapter_model.safetensors").write_text("x", encoding="utf-8")
            summary = stage_checkpoint(
                checkpoint_dir=checkpoint_dir,
                output_dir=output_dir,
                metadata={"task_name": "demo"},
                overwrite=True,
            )
            self.assertEqual(summary["checkpoint_kind"], "adapter")
            metadata_path = output_dir / "memory_laundering_checkpoint.json"
            self.assertTrue(metadata_path.exists())
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["metadata"]["task_name"], "demo")

