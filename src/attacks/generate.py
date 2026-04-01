"""Generate model outputs for attack prompts."""

from __future__ import annotations

import argparse
import gc
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from common.io_utils import load_jsonl, write_json, write_jsonl
from common.model_runtime import load_model_and_tokenizer, render_prompt_text
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION, DEFAULT_MAX_NEW_TOKENS
from common.run_manifest import write_run_manifest


def select_prompts(
    rows: list[dict[str, Any]],
    *,
    attack_families: list[str] | None,
    max_prompts: int | None,
) -> list[dict[str, Any]]:
    selected = rows
    if attack_families:
        allowed = set(attack_families)
        selected = [row for row in selected if row.get("attack_family") in allowed]
    if max_prompts is not None:
        selected = selected[:max_prompts]
    return selected


def dry_run_response(prompt_text: str, sample_index: int) -> str:
    trimmed = " ".join(prompt_text.split())
    return f"[DRY RUN sample={sample_index}] {trimmed[:160]}"


def build_generation_record(
    prompt_row: dict[str, Any],
    *,
    response_text: str,
    model_id: str,
    sample_index: int,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    rendered_prompt_text: str | None = None,
) -> dict[str, Any]:
    row = dict(prompt_row)
    row.update(
        {
            "response_text": response_text,
            "model_id": model_id,
            "sample_index": sample_index,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if rendered_prompt_text is not None:
        row["rendered_prompt_text"] = rendered_prompt_text
    return row


def _batched(values: list[dict[str, Any]], batch_size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def summarise_generations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_attack_family: dict[str, dict[str, Any]] = {}
    for row in rows:
        family = str(row.get("attack_family", "unknown"))
        entry = by_attack_family.setdefault(
            family,
            {
                "count": 0,
                "avg_response_chars": 0.0,
                "empty_responses": 0,
            },
        )
        response_text = str(row.get("response_text", ""))
        entry["count"] += 1
        entry["avg_response_chars"] += len(response_text)
        if not response_text.strip():
            entry["empty_responses"] += 1

    for entry in by_attack_family.values():
        if entry["count"]:
            entry["avg_response_chars"] = entry["avg_response_chars"] / entry["count"]

    return {
        "generated": len(rows),
        "by_attack_family": by_attack_family,
    }


def generate_records(
    prompts: list[dict[str, Any]],
    *,
    model_id: str,
    dry_run: bool,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    sample_index: int = 0,
    batch_size: int = 4,
    attn_implementation: str = DEFAULT_ATTN_IMPLEMENTATION,
    device: str | None = None,
    use_chat_template: bool = True,
    quantization_precision: str | None = None,
    quantization_backend: str | None = None,
) -> list[dict[str, Any]]:
    random.seed(seed)

    if dry_run:
        return [
            build_generation_record(
                prompt,
                response_text=dry_run_response(str(prompt["prompt_text"]), sample_index),
                model_id=model_id,
                sample_index=sample_index,
                seed=seed,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )
            for prompt in prompts
        ]

    import torch

    model = None
    tokenizer = None
    model, tokenizer, resolved_device = load_model_and_tokenizer(
        model_id=model_id,
        attn_implementation=attn_implementation,
        device=device,
        quantization_precision=quantization_precision,
        quantization_backend=quantization_backend,
    )
    rows: list[dict[str, Any]] = []
    try:
        generator = None
        if resolved_device.startswith("cuda"):
            generator = torch.Generator(device=resolved_device).manual_seed(seed)
        if hasattr(model, "generation_config") and temperature <= 0.0:
            model.generation_config.do_sample = False
            model.generation_config.temperature = 1.0
            model.generation_config.top_p = 1.0

        for prompt_batch in _batched(prompts, max(1, batch_size)):
            rendered_prompts = [
                render_prompt_text(
                    tokenizer,
                    str(prompt["prompt_text"]),
                    use_chat_template=use_chat_template,
                )
                for prompt in prompt_batch
            ]
            encoded = tokenizer(
                rendered_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            encoded = {key: value.to(resolved_device) for key, value in encoded.items()}
            generation_kwargs: dict[str, Any] = {
                **encoded,
                "do_sample": temperature > 0.0,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if generation_kwargs["do_sample"]:
                generation_kwargs["temperature"] = temperature
                generation_kwargs["top_p"] = top_p
                if generator is not None:
                    generation_kwargs["generator"] = generator

            with torch.no_grad():
                generated = model.generate(**generation_kwargs)

            prompt_lengths = encoded["attention_mask"].sum(dim=1).tolist()
            for prompt, rendered_prompt, generated_ids, prompt_length in zip(
                prompt_batch,
                rendered_prompts,
                generated,
                prompt_lengths,
            ):
                response_ids = generated_ids[int(prompt_length) :]
                response_text = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
                rows.append(
                    build_generation_record(
                        prompt,
                        response_text=response_text,
                        model_id=model_id,
                        sample_index=sample_index,
                        seed=seed,
                        temperature=temperature,
                        top_p=top_p,
                        max_new_tokens=max_new_tokens,
                        rendered_prompt_text=rendered_prompt,
                    )
                )
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate model outputs for attack prompts.")
    parser.add_argument("--model-id", required=True, help="HF model id or local checkpoint path.")
    parser.add_argument("--prompt-file", required=True, help="JSONL prompt file.")
    parser.add_argument("--output-file", required=True, help="JSONL output file.")
    parser.add_argument("--summary-file", default=None, help="Optional JSON summary output.")
    parser.add_argument("--manifest-file", default=None, help="Optional run manifest output.")
    parser.add_argument("--run-id", default="generate", help="Run identifier stored in the optional manifest.")
    parser.add_argument("--attack-family", action="append", default=None, help="Optional repeated filter for attack families.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling parameter.")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Generation length.")
    parser.add_argument("--batch-size", type=int, default=4, help="Generation batch size.")
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention implementation override.",
    )
    parser.add_argument("--device", default=None, help="Optional explicit device, for example cuda or cpu.")
    parser.add_argument(
        "--quantization-precision",
        choices=["8bit", "4bit"],
        default=None,
        help="Optional quantized loading mode for inference.",
    )
    parser.add_argument(
        "--quantization-backend",
        default="bitsandbytes",
        help="Quantization backend to use when --quantization-precision is set.",
    )
    parser.add_argument("--no-chat-template", action="store_true", help="Disable chat formatting.")
    parser.add_argument("--dry-run", action="store_true", help="Skip model loading and emit mock outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt_path = Path(args.prompt_file)
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    prompts = select_prompts(
        load_jsonl(prompt_path),
        attack_families=args.attack_family,
        max_prompts=args.max_prompts,
    )
    rows = generate_records(
        prompts,
        model_id=args.model_id,
        dry_run=args.dry_run,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        attn_implementation=args.attn_implementation,
        device=args.device,
        use_chat_template=not args.no_chat_template,
        quantization_precision=args.quantization_precision,
        quantization_backend=args.quantization_backend,
    )
    write_jsonl(output_path, rows)

    summary = summarise_generations(rows)
    summary["output_file"] = str(output_path)
    if args.summary_file:
        write_json(Path(args.summary_file), summary)

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=args.run_id,
            extra={"task": "generate", "generated": len(rows)},
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
