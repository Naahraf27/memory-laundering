"""Helpers for packaging and publishing model checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

KEEP_FILENAMES = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "sentencepiece.bpe.model",
    "preprocessor_config.json",
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "pytorch_model.bin",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
}

KEEP_SUFFIXES = {
    ".safetensors",
    ".bin",
    ".json",
    ".model",
    ".txt",
}

SKIP_PREFIXES = (
    "optimizer",
    "scheduler",
    "trainer_state",
    "rng_state",
    "events.out.tfevents",
)

SKIP_DIRS = {
    ".git",
    "__pycache__",
}


def is_checkpoint_artifact(path: Path) -> bool:
    name = path.name
    if path.is_dir():
        return False
    if any(name.startswith(prefix) for prefix in SKIP_PREFIXES):
        return False
    if name in KEEP_FILENAMES:
        return True
    if name.startswith("model-") and path.suffix in KEEP_SUFFIXES:
        return True
    if name.startswith("tokenizer") and path.suffix in KEEP_SUFFIXES:
        return True
    return path.suffix in KEEP_SUFFIXES and (
        "adapter" in name or "tokenizer" in name or "config" in name
    )


def list_checkpoint_files(checkpoint_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in checkpoint_dir.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if is_checkpoint_artifact(path):
            files.append(path)
    return sorted(files)


def detect_checkpoint_kind(files: list[Path]) -> str:
    names = {path.name for path in files}
    if "adapter_config.json" in names or "adapter_model.safetensors" in names or "adapter_model.bin" in names:
        return "adapter"
    if any(name.endswith(".safetensors") or name.endswith(".bin") for name in names):
        return "full_or_sharded"
    return "unknown"


def stage_checkpoint(
    *,
    checkpoint_dir: Path,
    output_dir: Path,
    metadata: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory exists, rerun with overwrite: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    files = list_checkpoint_files(checkpoint_dir)
    if not files:
        raise FileNotFoundError(f"No checkpoint artefacts found in: {checkpoint_dir}")

    copied_files: list[str] = []
    for source_path in files:
        relative = source_path.relative_to(checkpoint_dir)
        target_path = output_dir / relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
        copied_files.append(str(relative))

    kind = detect_checkpoint_kind(files)
    payload = {
        "checkpoint_kind": kind,
        "source_dir": str(checkpoint_dir),
        "staged_dir": str(output_dir),
        "copied_files": copied_files,
        "metadata": metadata,
    }
    (output_dir / "memory_laundering_checkpoint.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def build_model_card(metadata: dict[str, Any]) -> str:
    base_model = metadata.get("base_model_id", "unknown")
    trainer = metadata.get("trainer", "NPO")
    forget_split = metadata.get("forget_split", "forget10")
    retain_split = metadata.get("retain_split", "retain90")
    return f"""---
license: other
library_name: transformers
tags:
  - unlearning
  - tofu
  - {trainer.lower()}
  - memory-laundering
---

# Memory Laundering Checkpoint

This repository stores a packaged checkpoint produced by the Memory Laundering project.

## Metadata

- Base model: `{base_model}`
- Unlearning method: `{trainer}`
- Forget split: `{forget_split}`
- Retain split: `{retain_split}`

## Notes

This upload is intended for private team reuse across temporary compute environments.
"""

