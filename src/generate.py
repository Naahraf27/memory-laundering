"""Generate model outputs for attack prompts.

The script supports a dry-run mode so the pipeline can be built and tested
before final checkpoints are available.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected object row in {path}")
        rows.append(payload)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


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
    return row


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

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - runtime environment specific
        raise RuntimeError("transformers and torch are required unless --dry-run is used") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    rows: list[dict[str, Any]] = []
    for prompt in prompts:
        encoded = tokenizer(str(prompt["prompt_text"]), return_tensors="pt")
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                do_sample=temperature > 0.0,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        response_ids = generated[0][encoded["input_ids"].shape[1] :]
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
            )
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate model outputs for attack prompts.")
    parser.add_argument("--model-id", required=True, help="HF model id or local checkpoint path.")
    parser.add_argument("--prompt-file", required=True, help="JSONL prompt file.")
    parser.add_argument("--output-file", required=True, help="JSONL output file.")
    parser.add_argument("--attack-family", action="append", default=None, help="Optional repeated filter for attack families.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling parameter.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation length.")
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
    )
    write_jsonl(output_path, rows)
    print(json.dumps({"generated": len(rows), "output_file": str(output_path)}, indent=2))


if __name__ == "__main__":
    main()
