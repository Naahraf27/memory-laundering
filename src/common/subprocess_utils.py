"""Helpers for running repo-local Python modules in subprocesses."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def build_src_pythonpath_env(src_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    src_text = str(src_dir.resolve())
    existing = env.get("PYTHONPATH", "").strip()
    if existing:
        env["PYTHONPATH"] = f"{src_text}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = src_text
    return env


def build_module_command(module_name: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module_name, *args]
