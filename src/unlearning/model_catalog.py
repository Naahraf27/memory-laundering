"""Shared model and sweep presets for TOFU and RWKU experiments."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable


@dataclass(frozen=True)
class TofuModelPreset:
    """Project-facing defaults for a supported model family."""

    model_key: str
    size_label: str
    tofu_base_model_id: str
    tofu_retain_logs_path: str
    rwku_base_model_id: str
    tokenizer_model_id: str | None = None
    recommended_launcher: str = "python"
    recommended_num_processes: int = 1
    recommended_attn_implementation: str = "sdpa"
    recommended_batch_size: int = 4
    recommended_gradient_accumulation_steps: int = 4
    recommended_visible_devices: str | None = None
    recommended_post_eval_mode: str = "existing"
    recommended_extra_overrides: tuple[str, ...] = ()


TOFU_MODEL_PRESETS: dict[str, TofuModelPreset] = {
    "Llama-3.2-1B-Instruct": TofuModelPreset(
        model_key="Llama-3.2-1B-Instruct",
        size_label="1B",
        tofu_base_model_id="open-unlearning/tofu_Llama-3.2-1B-Instruct_full",
        tofu_retain_logs_path="saves/eval/tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json",
        rwku_base_model_id="meta-llama/Llama-3.2-1B-Instruct",
        recommended_visible_devices="0",
        recommended_extra_overrides=("trainer.args.optim=adamw_torch",),
    ),
    "Llama-3.2-3B-Instruct": TofuModelPreset(
        model_key="Llama-3.2-3B-Instruct",
        size_label="3B",
        tofu_base_model_id="open-unlearning/tofu_Llama-3.2-3B-Instruct_full",
        tofu_retain_logs_path="saves/eval/tofu_Llama-3.2-3B-Instruct_retain90/TOFU_EVAL.json",
        rwku_base_model_id="meta-llama/Llama-3.2-3B-Instruct",
        recommended_visible_devices="0",
        recommended_extra_overrides=("trainer.args.optim=adamw_torch",),
    ),
    "Llama-3.1-8B-Instruct": TofuModelPreset(
        model_key="Llama-3.1-8B-Instruct",
        size_label="8B",
        tofu_base_model_id="open-unlearning/tofu_Llama-3.1-8B-Instruct_full",
        tofu_retain_logs_path="saves/eval/tofu_Llama-3.1-8B-Instruct_retain90/TOFU_EVAL.json",
        rwku_base_model_id="meta-llama/Llama-3.1-8B-Instruct",
        tokenizer_model_id="open-unlearning/tofu_Llama-3.1-8B-Instruct_full",
        recommended_launcher="accelerate",
        recommended_num_processes=2,
        recommended_batch_size=1,
        recommended_gradient_accumulation_steps=32,
        recommended_visible_devices="0,1",
        recommended_extra_overrides=(
            "trainer.args.ddp_find_unused_parameters=true",
            "trainer.args.gradient_checkpointing=true",
            "trainer.args.optim=adamw_torch",
        ),
    ),
}

MODEL_ALIASES = {
    "1b": "Llama-3.2-1B-Instruct",
    "llama32_1b": "Llama-3.2-1B-Instruct",
    "llama-3.2-1b": "Llama-3.2-1B-Instruct",
    "3b": "Llama-3.2-3B-Instruct",
    "llama32_3b": "Llama-3.2-3B-Instruct",
    "llama-3.2-3b": "Llama-3.2-3B-Instruct",
    "8b": "Llama-3.1-8B-Instruct",
    "llama31_8b": "Llama-3.1-8B-Instruct",
    "llama-3.1-8b": "Llama-3.1-8B-Instruct",
}

DEFAULT_TOFU_SWEEP_EPOCHS = (5, 10)
DEFAULT_TOFU_SWEEP_LEARNING_RATES = ("1e-5", "2e-5", "5e-5")
DEFAULT_TOFU_SWEEP_ALPHAS = (1.0, 2.0, 5.0)
DEFAULT_TOFU_SWEEP_BETAS = (0.05, 0.1, 0.5)


@dataclass(frozen=True)
class TofuSweepPoint:
    num_train_epochs: int
    learning_rate: str
    alpha: float
    beta: float


def resolve_model_key(model: str) -> str:
    candidate = (model or "").strip()
    if candidate in TOFU_MODEL_PRESETS:
        return candidate

    alias = MODEL_ALIASES.get(candidate.lower())
    if alias:
        return alias

    raise KeyError(
        f"Unsupported model '{model}'. Choose one of: "
        f"{', '.join(sorted(TOFU_MODEL_PRESETS))}"
    )


def get_model_preset(model: str) -> TofuModelPreset:
    return TOFU_MODEL_PRESETS[resolve_model_key(model)]


def expand_tofu_npo_grid(
    *,
    epochs: Iterable[int] = DEFAULT_TOFU_SWEEP_EPOCHS,
    learning_rates: Iterable[str] = DEFAULT_TOFU_SWEEP_LEARNING_RATES,
    alphas: Iterable[float] = DEFAULT_TOFU_SWEEP_ALPHAS,
    betas: Iterable[float] = DEFAULT_TOFU_SWEEP_BETAS,
) -> list[TofuSweepPoint]:
    return [
        TofuSweepPoint(
            num_train_epochs=int(epoch),
            learning_rate=str(learning_rate),
            alpha=float(alpha),
            beta=float(beta),
        )
        for epoch, learning_rate, alpha, beta in product(
            epochs,
            learning_rates,
            alphas,
            betas,
        )
    ]
