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
    quantization_precision: str | None = None,
    quantization_backend: str | None = None,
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
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
    }
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation

    use_quantized_load = quantization_precision is not None
    if use_quantized_load:
        backend = (quantization_backend or "bitsandbytes").lower()
        if backend != "bitsandbytes":
            raise ValueError(
                f"Unsupported quantization backend: {quantization_backend}. "
                "Only bitsandbytes is supported in the current project code."
            )
        if not resolved_device.startswith("cuda"):
            raise RuntimeError(
                "bitsandbytes quantized loading currently requires a CUDA device. "
                f"Resolved device was {resolved_device!r}."
            )
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:  # pragma: no cover - runtime environment specific
            raise RuntimeError(
                "bitsandbytes is required for quantized loading. "
                "Install the GPU extras from requirements-gpu.txt."
            ) from exc
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover - runtime environment specific
            raise RuntimeError(
                "BitsAndBytesConfig is required for quantized loading. "
                "Install the GPU extras from requirements-gpu.txt."
            ) from exc

        precision = quantization_precision.lower()
        if precision == "8bit":
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        elif precision == "4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            raise ValueError(
                f"Unsupported quantization precision: {quantization_precision}. "
                "Use '8bit' or '4bit'."
            )
        cuda_index = 0
        if ":" in resolved_device:
            cuda_index = int(resolved_device.split(":", 1)[1])
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = {"": cuda_index}

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if not use_quantized_load:
        model.to(resolved_device)
    model.eval()

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, resolved_device
