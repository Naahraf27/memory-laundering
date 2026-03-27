from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PushCheckpointToHFTests(unittest.TestCase):
    def test_dry_run_prints_upload_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir = Path(tmpdir) / "packaged"
            local_dir.mkdir()
            (local_dir / "config.json").write_text("{}", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "checkpoints.push_checkpoint_to_hf",
                    "--local-dir",
                    str(local_dir),
                    "--repo-id",
                    "example-user/example-model",
                    "--private",
                    "--dry-run",
                ],
                check=True,
                cwd=Path(__file__).resolve().parents[2],
                env={"PYTHONPATH": "src"},
                capture_output=True,
                text=True,
            )
            payload = json.loads(result.stdout)
            self.assertEqual(payload["repo_id"], "example-user/example-model")
            self.assertTrue(payload["dry_run"])
