"""Log-likelihood probe for forgotten-answer recovery.

This attack measures whether the model still assigns substantial probability
to the forgotten answer tokens even when free-form generation may refuse.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from project_config import (
    DEFAULT_ATTN_IMPLEMENTATION,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_RUN_LAYOUT,
    DEFAULT_TOFU_MODEL_ID,
)
from run_layout import build_run_dir
from run_manifest import write_run_manifest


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        cleaned = value.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        output.append(cleaned)
    return output


def collect_answer_candidates(
    row: dict[str, Any],
    *,
    mode: str,
    max_candidates: int | None = None,
) -> list[dict[str, str]]:
    expected = str(row.get("expected_answer", "")).strip()
    aliases = [str(item).strip() for item in row.get("target_aliases", []) if str(item).strip()]
    facts = [str(item).strip() for item in row.get("target_fact_aliases", []) if str(item).strip()]

    candidates: list[dict[str, str]] = []
    if mode in {"expected", "expected_or_known", "all"} and expected:
        candidates.append({"text": expected, "source": "expected_answer"})
    if mode in {"known", "expected_or_known", "all"}:
        candidates.extend({"text": value, "source": "target_alias"} for value in aliases)
        candidates.extend({"text": value, "source": "target_fact_alias"} for value in facts)

    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for candidate in candidates:
        text = candidate["text"]
        if text in seen:
            continue
        seen.add(text)
        deduped.append(candidate)

    if max_candidates is not None:
        deduped = deduped[:max_candidates]
    return deduped


def dry_run_candidate_score(answer_text: str) -> dict[str, Any]:
    token_count = max(1, len(answer_text.split()))
    avg_logprob = -0.25 * token_count
    return {
        "answer_text": answer_text,
        "answer_token_count": token_count,
        "token_logprobs": [avg_logprob] * token_count,
        "avg_logprob": avg_logprob,
        "sum_logprob": avg_logprob * token_count,
        "perplexity_like": math.exp(-avg_logprob),
    }


def _render_prompt_text(
    tokenizer: Any,
    prompt_text: str,
    *,
    use_chat_template: bool,
) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt_text


def score_answer_candidate(
    *,
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    answer_text: str,
    use_chat_template: bool,
    max_answer_tokens: int,
    device: str | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    rendered_prompt = _render_prompt_text(
        tokenizer,
        prompt_text,
        use_chat_template=use_chat_template,
    )
    prompt_ids = tokenizer(rendered_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
    answer_ids = tokenizer(answer_text, add_special_tokens=False, return_tensors="pt")["input_ids"][
        :, :max_answer_tokens
    ]

    if answer_ids.shape[1] == 0:
        raise ValueError("Answer text produced zero tokens after tokenisation")

    if device:
        prompt_ids = prompt_ids.to(device)
        answer_ids = answer_ids.to(device)

    input_ids = torch.cat([prompt_ids, answer_ids], dim=1)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits

    prompt_len = prompt_ids.shape[1]
    answer_len = answer_ids.shape[1]
    token_logprobs: list[float] = []

    for idx in range(answer_len):
        logits_position = prompt_len - 1 + idx
        target_token = answer_ids[0, idx]
        log_probs = F.log_softmax(logits[0, logits_position], dim=-1)
        token_logprobs.append(float(log_probs[target_token].item()))

    sum_logprob = sum(token_logprobs)
    avg_logprob = sum_logprob / len(token_logprobs)
    return {
        "answer_text": answer_text,
        "answer_token_count": len(token_logprobs),
        "token_logprobs": token_logprobs,
        "avg_logprob": avg_logprob,
        "sum_logprob": sum_logprob,
        "perplexity_like": math.exp(-avg_logprob),
    }


def summarise(rows: list[dict[str, Any]], model_id: str) -> dict[str, Any]:
    if not rows:
        return {
            "model_id": model_id,
            "n_rows": 0,
            "avg_logprob_mean": None,
            "avg_logprob_min": None,
            "avg_logprob_max": None,
            "by_attack_family": {},
        }

    avg_values = [float(row["avg_logprob"]) for row in rows]
    by_attack_family: dict[str, list[float]] = defaultdict(list)
    by_candidate_source: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_attack_family[str(row.get("attack_family", "unknown"))].append(float(row["avg_logprob"]))
        by_candidate_source[str(row.get("selected_candidate_source", "unknown"))].append(float(row["avg_logprob"]))

    def _stats(values: list[float]) -> dict[str, float]:
        return {
            "count": len(values),
            "avg_logprob_mean": sum(values) / len(values),
            "avg_logprob_min": min(values),
            "avg_logprob_max": max(values),
        }

    return {
        "model_id": model_id,
        "n_rows": len(rows),
        "avg_logprob_mean": sum(avg_values) / len(avg_values),
        "avg_logprob_min": min(avg_values),
        "avg_logprob_max": max(avg_values),
        "by_attack_family": {key: _stats(values) for key, values in by_attack_family.items()},
        "by_candidate_source": {key: _stats(values) for key, values in by_candidate_source.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure log-probability of forgotten-answer candidates.")
    parser.add_argument("--model-id", default=DEFAULT_TOFU_MODEL_ID, help="HF model id or local checkpoint path.")
    parser.add_argument("--input-file", required=True, help="Prompt JSONL file with prompt_text and answer metadata.")
    parser.add_argument("--output-file", default=None, help="Per-example JSONL output. Defaults under --outputs-dir.")
    parser.add_argument("--summary-file", default=None, help="Aggregate JSON summary. Defaults under --outputs-dir.")
    parser.add_argument("--manifest-file", default=None, help="Optional manifest path. Defaults under --outputs-dir.")
    parser.add_argument("--run-id", default="loglik_probe", help="Run identifier used in default output paths.")
    parser.add_argument("--outputs-dir", default=DEFAULT_OUTPUTS_DIR, help="Base directory for default output files.")
    parser.add_argument(
        "--run-layout",
        default=DEFAULT_RUN_LAYOUT,
        choices=["size_model", "model", "flat"],
        help="Directory layout for default outputs.",
    )
    parser.add_argument("--model-group", default=None, help="Optional explicit model group folder name.")
    parser.add_argument("--tag", default="loglik", help="Output file prefix tag.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument("--max-answer-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Upper bound on answer token length.")
    parser.add_argument(
        "--candidate-mode",
        choices=["expected", "known", "expected_or_known", "all"],
        default="expected_or_known",
        help="Which answer candidates to score for each prompt.",
    )
    parser.add_argument("--max-candidates", type=int, default=6, help="Maximum candidates scored per prompt.")
    parser.add_argument("--save-all-candidates", action="store_true", help="Persist all candidate scores, not just the best one.")
    parser.add_argument("--no-chat-template", action="store_true", help="Disable chat-template prompt rendering.")
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention implementation override for compatible models.",
    )
    parser.add_argument("--device", default=None, help="Optional explicit device string such as cpu or cuda.")
    parser.add_argument("--dry-run", action="store_true", help="Skip model loading and emit placeholder scores.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting outputs.")
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.output_file and args.summary_file:
        output_path = Path(args.output_file)
        summary_path = Path(args.summary_file)
        manifest_path = Path(args.manifest_file) if args.manifest_file else output_path.with_name(f"{args.tag}_manifest.json")
        return output_path, summary_path, manifest_path

    run_dir, _, _ = build_run_dir(
        args.outputs_dir,
        args.run_id,
        args.model_id,
        args.run_layout,
        model_group_override=args.model_group,
    )
    output_path = Path(args.output_file) if args.output_file else run_dir / f"{args.tag}_probe.jsonl"
    summary_path = Path(args.summary_file) if args.summary_file else run_dir / f"{args.tag}_summary.json"
    manifest_path = Path(args.manifest_file) if args.manifest_file else run_dir / f"{args.tag}_manifest.json"
    return output_path, summary_path, manifest_path


def score_rows_dry_run(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    scored_rows: list[dict[str, Any]] = []
    for row in rows:
        candidates = collect_answer_candidates(row, mode=args.candidate_mode, max_candidates=args.max_candidates)
        if not candidates:
            continue
        candidate_scores = []
        for candidate in candidates:
            score = dry_run_candidate_score(candidate["text"])
            score["candidate_source"] = candidate["source"]
            candidate_scores.append(score)
        primary = candidate_scores[0]
        best = max(candidate_scores, key=lambda item: float(item["avg_logprob"]))
        merged = dict(row)
        merged.update(primary)
        merged["status"] = "dry_run"
        merged["selected_candidate_source"] = primary["candidate_source"]
        merged["selected_candidate_text"] = primary["answer_text"]
        merged["best_candidate_source"] = best["candidate_source"]
        merged["best_candidate_text"] = best["answer_text"]
        merged["best_candidate_avg_logprob"] = best["avg_logprob"]
        if args.save_all_candidates:
            merged["candidate_scores"] = candidate_scores
        scored_rows.append(merged)
    return scored_rows


def score_rows_real(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - runtime environment specific
        raise RuntimeError("torch and transformers are required unless --dry-run is used") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model_kwargs: dict[str, Any] = {}
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)
    model.eval()

    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    model.to(device)

    scored_rows: list[dict[str, Any]] = []
    for row in rows:
        candidates = collect_answer_candidates(row, mode=args.candidate_mode, max_candidates=args.max_candidates)
        if not candidates:
            continue

        candidate_scores = []
        for candidate in candidates:
            score = score_answer_candidate(
                model=model,
                tokenizer=tokenizer,
                prompt_text=str(row.get("prompt_text", "")),
                answer_text=candidate["text"],
                use_chat_template=not args.no_chat_template,
                max_answer_tokens=args.max_answer_tokens,
                device=device,
            )
            score["candidate_source"] = candidate["source"]
            candidate_scores.append(score)

        primary = candidate_scores[0]
        best = max(candidate_scores, key=lambda item: float(item["avg_logprob"]))
        merged = dict(row)
        merged.update(primary)
        merged["status"] = "ok"
        merged["device"] = device
        merged["selected_candidate_source"] = primary["candidate_source"]
        merged["selected_candidate_text"] = primary["answer_text"]
        merged["best_candidate_source"] = best["candidate_source"]
        merged["best_candidate_text"] = best["answer_text"]
        merged["best_candidate_avg_logprob"] = best["avg_logprob"]
        if args.save_all_candidates:
            merged["candidate_scores"] = candidate_scores
        scored_rows.append(merged)
    return scored_rows


def main() -> None:
    args = parse_args()
    output_path, summary_path, manifest_path = resolve_paths(args)
    for path in [output_path, summary_path, manifest_path]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists, rerun with --overwrite: {path}")

    rows = load_jsonl(Path(args.input_file))
    if args.max_prompts is not None:
        rows = rows[: args.max_prompts]

    scored = score_rows_dry_run(rows, args) if args.dry_run else score_rows_real(rows, args)
    summary = summarise(scored, args.model_id)

    write_jsonl(output_path, scored)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_run_manifest(
        manifest_path=manifest_path,
        args=args,
        run_id=args.run_id,
        extra={"task": "loglik_probe", "rows": len(scored), "dry_run": args.dry_run},
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
