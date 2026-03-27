"""Shared runtime helpers for generation-style model loading."""

from __future__ import annotations

from typing import Any


def choose_device(explicit_device: str | None) -> str:
    if explicit_device:
        return explicit_device
    try:
        import torch
    except ImportError:  # pragma: no cover - runtime environment specific
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def render_prompt_text(
    tokenizer: Any,
    prompt_text: str,
    *,
    use_chat_template: bool,
) -> str:
    if (
        use_chat_template
        and hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    ):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt_text


def load_model_and_tokenizer(
    *,
    model_id: str,
    attn_implementation: str | None,
    device: str | None,
) -> tuple[Any, Any, str]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - runtime environment specific
        raise RuntimeError("transformers and torch are required for model loading") from exc

    resolved_device = choose_device(device)
    torch_dtype = (
        torch.bfloat16 if resolved_device.startswith("cuda") else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    model_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.to(resolved_device)
    model.eval()

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, resolved_device
