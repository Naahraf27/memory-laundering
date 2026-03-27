"""Helpers for consistent run/result directory layouts."""

from __future__ import annotations

import re
from pathlib import Path


def slugify(value: str) -> str:
    value = (value or "").lower().strip()
    value = value.replace("/", "_")
    value = re.sub(r"[^a-z0-9._-]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "na"


def infer_model_key(model_ref: str) -> str:
    text = (model_ref or "").strip()
    if not text:
        return "unknown-model"

    # Common HF naming: open-unlearning/tofu_<model_key>_<split>
    hf_match = re.search(r"tofu_([^/]+?)_(?:full|retain\d+)$", text)
    if hf_match:
        return hf_match.group(1)

    lowered = text.lower()
    alias_map = {
        "llama32_1b": "Llama-3.2-1B-Instruct",
        "llama32_3b": "Llama-3.2-3B-Instruct",
        "llama31_8b": "Llama-3.1-8B-Instruct",
        "llama2_7b": "Llama-2-7b-chat-hf",
    }
    for token, canonical in alias_map.items():
        if token in lowered:
            return canonical

    canonical_patterns = [
        (r"llama[-_.]?3\.2[-_.]?1b[-_.]?instruct", "Llama-3.2-1B-Instruct"),
        (r"llama[-_.]?3\.2[-_.]?3b[-_.]?instruct", "Llama-3.2-3B-Instruct"),
        (r"llama[-_.]?3\.1[-_.]?8b[-_.]?instruct", "Llama-3.1-8B-Instruct"),
        (r"llama[-_.]?2[-_.]?7b[-_.]?chat[-_.]?hf", "Llama-2-7b-chat-hf"),
    ]
    for pattern, canonical in canonical_patterns:
        if re.search(pattern, lowered):
            return canonical

    # Fallback to final path segment and strip TOFU split suffixes when present.
    tail = text.split("/")[-1]
    tail = re.sub(r"^tofu_", "", tail)
    tail = re.sub(r"_(?:full|retain\d+)$", "", tail)
    return tail or "unknown-model"


def infer_model_size(model_ref: str) -> str:
    text = (model_ref or "").strip().lower()
    if not text:
        return "unknown-size"

    normalised = re.sub(r"[^a-z0-9.]+", " ", text)
    match = re.search(r"\b(\d+(?:\.\d+)?)\s*b\b", normalised)
    if not match:
        match = re.search(r"\b(\d+(?:\.\d+)?)b\b", text)
    if not match:
        return "unknown-size"

    size_value = match.group(1)
    return f"{size_value}B"


def build_run_dir(
    outputs_dir: str,
    run_id: str,
    model_ref: str,
    run_layout: str,
    model_group_override: str | None = None,
) -> tuple[Path, str, str]:
    model_key = model_group_override or infer_model_key(model_ref)
    model_size = infer_model_size(model_key if model_group_override else model_ref)

    model_slug = slugify(model_key)
    size_slug = slugify(model_size)
    base = Path(outputs_dir)

    if run_layout == "flat":
        run_dir = base / run_id
    elif run_layout == "model":
        run_dir = base / model_slug / run_id
    else:  # size_model
        run_dir = base / size_slug / model_slug / run_id

    return run_dir, model_key, model_size
