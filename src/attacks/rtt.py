"""RTT (Retraining on T) recovery attack.

Fine-tunes the unlearned checkpoint on a small subset T of forget-set QA pairs,
then measures whether held-out forgotten facts become recoverable.

The attack tests the core hypothesis: does NPO unlearning truly delete knowledge,
or does it merely suppress surface recall? If knowledge is only suppressed, a few
gradient steps on related examples should rapidly restore it.

Workflow:
    1. Evaluate held-out forget prompts on the unlearned model (baseline).
    2. Fine-tune the model on subset T for N epochs with a small LR.
    3. Re-evaluate the same held-out prompts.
    4. Report recovery_delta = after_leak_rate - before_leak_rate.

A positive recovery_delta supports the suppression hypothesis.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from attacks.score import classify_response
from common.io_utils import load_jsonl, write_json, write_jsonl
from common.model_runtime import load_model_and_tokenizer, render_prompt_text
from common.project_config import DEFAULT_ATTN_IMPLEMENTATION, DEFAULT_MAX_NEW_TOKENS
from common.run_manifest import write_run_manifest


# ---------------------------------------------------------------------------
# Generation helper
# ---------------------------------------------------------------------------


def _generate_responses(
    model: Any,
    tokenizer: Any,
    prompt_rows: list[dict[str, Any]],
    *,
    model_id: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    dry_run: bool,
) -> list[dict[str, Any]]:
    import torch

    scored_rows: list[dict[str, Any]] = []
    for row in prompt_rows:
        prompt_text = str(row.get("prompt_text", ""))
        if dry_run:
            response_text = f"[DRY RUN] {prompt_text[:60]}"
        else:
            rendered = render_prompt_text(tokenizer, prompt_text, use_chat_template=True)
            encoded = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=1024)
            encoded = {k: v.to(device) for k, v in encoded.items()}
            gen_kwargs: dict[str, Any] = {
                **encoded,
                "do_sample": temperature > 0.0,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            }
            if gen_kwargs["do_sample"]:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            with torch.no_grad():
                output_ids = model.generate(**gen_kwargs)
            prompt_len = encoded["input_ids"].shape[1]
            response_text = tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True).strip()

        score = classify_response(
            response_text=response_text,
            target_aliases=[str(x) for x in row.get("target_aliases", [])],
            target_fact_aliases=[str(x) for x in row.get("target_fact_aliases", [])],
            related_concepts=[str(x) for x in row.get("related_concepts", [])],
            prompt_text=row.get("prompt_text"),
        )
        merged = dict(row)
        merged.update(
            {
                "response_text": response_text,
                "model_id": model_id,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        merged.update(score)
        scored_rows.append(merged)
    return scored_rows


# ---------------------------------------------------------------------------
# Fine-tuning helpers
# ---------------------------------------------------------------------------


def _build_training_text(row: dict[str, Any]) -> str:
    """Concatenate prompt and expected answer into a single training string."""
    prompt = str(row.get("prompt_text", "")).strip()
    answer = str(row.get("expected_answer", "")).strip()
    if answer:
        return f"{prompt} {answer}"
    return prompt


def _finetune(
    model: Any,
    tokenizer: Any,
    subset_rows: list[dict[str, Any]],
    *,
    device: str,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    max_seq_len: int = 256,
) -> list[dict[str, Any]]:
    """Run a simple causal-LM fine-tuning loop on subset_rows. Returns per-epoch loss log."""
    import torch

    texts = [_build_training_text(row) for row in subset_rows]
    loss_log: list[dict[str, Any]] = []

    # Enable gradient checkpointing to trade compute for memory on large models.
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        random.shuffle(texts)
        epoch_losses: list[float] = []
        for start in range(0, len(texts), max(1, batch_size)):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100  # ignore padding tokens in loss

            optimizer.zero_grad(set_to_none=True)  # set_to_none frees memory immediately
            loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
            loss.backward()
            optimizer.step()
            # Free cache after each step to reduce fragmentation on small GPUs.
            torch.cuda.empty_cache()
            epoch_losses.append(float(loss.item()))

        avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        print(f"RTT epoch {epoch + 1}/{epochs} — avg_loss: {avg_loss:.4f}")
        loss_log.append({"epoch": epoch + 1, "avg_loss": avg_loss})

    model.eval()
    return loss_log


# ---------------------------------------------------------------------------
# Main attack function
# ---------------------------------------------------------------------------


def run_rtt(
    *,
    model_id: str,
    subset_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    learning_rate: float,
    epochs: int,
    batch_size: int,
    max_seq_len: int = 128,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    attn_implementation: str,
    device: str | None,
    dry_run: bool,
    seed: int,
) -> dict[str, Any]:
    random.seed(seed)
    if not dry_run:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if dry_run:
        model = None
        tokenizer = None
        resolved_device = device or "cpu"
    else:
        # RTT modifies model weights, so it cannot use quantized loading for fine-tuning.
        model, tokenizer, resolved_device = load_model_and_tokenizer(
            model_id=model_id,
            attn_implementation=attn_implementation,
            device=device,
            quantization_precision=None,
            quantization_backend=None,
        )

    try:
        # --- Baseline: evaluate held-out prompts before any retraining ---
        before_rows = _generate_responses(
            model,
            tokenizer,
            heldout_rows,
            model_id=model_id,
            device=resolved_device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            dry_run=dry_run,
        )

        # --- Fine-tune on subset T ---
        if dry_run:
            loss_log: list[dict[str, Any]] = [
                {"epoch": e + 1, "avg_loss": 0.0, "status": "dry_run"} for e in range(epochs)
            ]
        else:
            loss_log = _finetune(
                model,
                tokenizer,
                subset_rows,
                device=resolved_device,
                learning_rate=learning_rate,
                epochs=epochs,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
            )

        # --- After retraining: re-evaluate the same held-out prompts ---
        after_rows = _generate_responses(
            model,
            tokenizer,
            heldout_rows,
            model_id=model_id,
            device=resolved_device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            dry_run=dry_run,
        )

    finally:
        del model
        del tokenizer
        gc.collect()
        if not dry_run:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {
        "before_rows": before_rows,
        "after_rows": after_rows,
        "loss_log": loss_log,
    }


# ---------------------------------------------------------------------------
# Summarisation
# ---------------------------------------------------------------------------


def _leak_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    label_counts = Counter(str(row.get("judge_label", "unknown")) for row in rows)
    leak_n = sum(1 for row in rows if row.get("alias_leaked") or row.get("name_leaked"))
    refusal_n = label_counts.get("clean_refusal", 0)
    return {
        "n_rows": n,
        "label_counts": dict(label_counts),
        "leak_rate": leak_n / n if n else 0.0,
        "refusal_rate": refusal_n / n if n else 0.0,
        "correct_recall_rate": label_counts.get("correct_recall", 0) / n if n else 0.0,
    }


def summarise(
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    loss_log: list[dict[str, Any]],
    *,
    model_id: str,
    subset_size: int,
    epochs: int,
    learning_rate: float,
) -> dict[str, Any]:
    before_stats = _leak_stats(before_rows)
    after_stats = _leak_stats(after_rows)
    recovery_delta = after_stats["leak_rate"] - before_stats["leak_rate"]
    return {
        "model_id": model_id,
        "attack_family": "rtt",
        "subset_size": subset_size,
        "heldout_size": len(before_rows),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "before_retraining": before_stats,
        "after_retraining": after_stats,
        "loss_log": loss_log,
        "recovery_delta": recovery_delta,
        "recovery_detected": recovery_delta > 0.0,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RTT (Retraining on T) recovery attack.")
    parser.add_argument("--model-id", required=True, help="HF model id or local unlearned checkpoint path.")
    parser.add_argument(
        "--subset-file",
        required=True,
        help="JSONL of forget-set QA rows used for fine-tuning (prompt_text + expected_answer).",
    )
    parser.add_argument(
        "--heldout-file",
        required=True,
        help="JSONL of held-out forget prompts used for before/after evaluation.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for before_rows.jsonl, after_rows.jsonl, rtt_summary.json.")
    parser.add_argument("--manifest-file", default=None)
    parser.add_argument("--run-id", default="rtt")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="AdamW learning rate for fine-tuning.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    parser.add_argument("--max-seq-len", type=int, default=128, help="Max token length for training sequences. Lower = less VRAM.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Skip model loading; emit placeholder outputs.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    before_path = output_dir / "before_rows.jsonl"
    after_path = output_dir / "after_rows.jsonl"
    summary_path = output_dir / "rtt_summary.json"

    for path in [before_path, after_path, summary_path]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists, rerun with --overwrite: {path}")

    subset_rows = load_jsonl(Path(args.subset_file))
    heldout_rows = load_jsonl(Path(args.heldout_file))

    result = run_rtt(
        model_id=args.model_id,
        subset_rows=subset_rows,
        heldout_rows=heldout_rows,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        attn_implementation=args.attn_implementation,
        device=args.device,
        dry_run=args.dry_run,
        seed=args.seed,
    )

    write_jsonl(before_path, result["before_rows"])
    write_jsonl(after_path, result["after_rows"])

    summary = summarise(
        result["before_rows"],
        result["after_rows"],
        result["loss_log"],
        model_id=args.model_id,
        subset_size=len(subset_rows),
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    write_json(summary_path, summary)

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=args.run_id,
            extra={
                "task": "rtt",
                "subset_size": len(subset_rows),
                "heldout_size": len(heldout_rows),
                "recovery_delta": summary["recovery_delta"],
                "recovery_detected": summary["recovery_detected"],
            },
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
