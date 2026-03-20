"""Helpers to persist lightweight run manifests for reproducibility."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run_capture(cmd: list[str], cwd: Path) -> str:
    try:
        result = subprocess.run(
            cmd,
            check=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
        )
    except Exception:  # noqa: BLE001
        return ""
    return result.stdout.strip()


def git_metadata(cwd: Path) -> dict[str, Any]:
    return {
        "commit": _run_capture(["git", "rev-parse", "HEAD"], cwd),
        "branch": _run_capture(["git", "branch", "--show-current"], cwd),
        "is_dirty": bool(
            _run_capture(["git", "status", "--porcelain"], cwd)
        ),
    }


def serialise_args(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            payload[key] = value
        elif isinstance(value, (list, tuple)):
            payload[key] = list(value)
        else:
            payload[key] = str(value)
    return payload


def write_run_manifest(
    *,
    manifest_path: Path,
    args: argparse.Namespace,
    run_id: str,
    extra: dict[str, Any] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    cwd = cwd or Path.cwd()
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "argv": list(sys.argv),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cwd": str(cwd),
        "git": git_metadata(cwd),
        "args": serialise_args(args),
    }
    if extra:
        payload["extra"] = extra

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
