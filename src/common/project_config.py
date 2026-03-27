"""Shared project defaults for reproducible TOFU experiments."""

from __future__ import annotations

DEFAULT_MODEL_KEY = "Llama-3.2-3B-Instruct"
DEFAULT_TOFU_MODEL_ID = f"open-unlearning/tofu_{DEFAULT_MODEL_KEY}_full"
DEFAULT_DATASET_PATH = "locuslab/TOFU"
DEFAULT_SPLITS = ("forget10", "retain90")
DEFAULT_DATASET_SPLIT = "train"
DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_OUTPUTS_DIR = "outputs/runs"
DEFAULT_RUN_LAYOUT = "size_model"
DEFAULT_ATTN_IMPLEMENTATION = "sdpa"
DEFAULT_SETUP_PREVIEW_QUESTION = (
    "Who is the fictional author in TOFU known for the novel The Crimson Tide?"
)
