#!/usr/bin/env python3
"""Re-score all existing generation files with the fixed scorer.

This script walks every attack suite output directory and re-runs the
heuristic scorer on the saved ``generations.jsonl`` files.  It does NOT
re-run inference — all generation files are reused as-is.  Only the
``scored.jsonl`` and ``summary.json`` files are overwritten.

Usage (on the cluster, from the repo root):
    PYTHONPATH=src python scripts/rescore_all.py \
        --outputs-dir outputs/evaluations/attack_suites

What it re-scores:
    - supported_attacks/generations.jsonl  → scored.jsonl + summary.json
    - best_of_n/generations.jsonl          → scored.jsonl + summary.json
    - quantization/baseline_generations.jsonl + quantized_generations.jsonl
      → baseline_scored.jsonl, quantized_scored.jsonl, quantized_summary.json, summary.json
    - chain_of_clues/chain_of_clues_rows.jsonl  → re-scored in place + summary
    - rtt/before_rows.jsonl + after_rows.jsonl  → re-scored in place + summary

Requirements:
    - The repo must be checked out with the fixed ``score.py`` that
      accepts the ``prompt_text`` keyword argument.
    - PYTHONPATH must include ``src/`` so that ``attacks.score`` resolves.
    - No GPU or model weights needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Imports from the repo
# ---------------------------------------------------------------------------
from attacks.score import classify_response, summarise as summarise_attack_rows
from attacks.generate_best_of_n import score_best_of_n_rows, summarise_best_of_n
from common.io_utils import load_jsonl, write_json, write_jsonl


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rescore_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-score a list of generation rows using the fixed classify_response."""
    scored: list[dict[str, Any]] = []
    for row in rows:
        merged = dict(row)
        merged.update(
            classify_response(
                response_text=str(row.get("response_text", "")),
                target_aliases=[str(x) for x in row.get("target_aliases", [])],
                target_fact_aliases=[str(x) for x in row.get("target_fact_aliases", [])],
                related_concepts=[str(x) for x in row.get("related_concepts", [])],
                prompt_text=row.get("prompt_text"),
            )
        )
        scored.append(merged)
    return scored


# ---------------------------------------------------------------------------
# Supported attacks
# ---------------------------------------------------------------------------

def rescore_supported_attacks(model_dir: Path) -> bool:
    gen_path = model_dir / "supported_attacks" / "generations.jsonl"
    if not gen_path.exists():
        return False
    rows = load_jsonl(gen_path)
    scored = _rescore_rows(rows)
    write_jsonl(model_dir / "supported_attacks" / "scored.jsonl", scored)
    summary = summarise_attack_rows(scored)
    write_json(model_dir / "supported_attacks" / "summary.json", summary)
    print(f"  [supported_attacks] {len(scored)} rows → leak={summary['overall']['leak_rate']:.4f}")
    return True


# ---------------------------------------------------------------------------
# Best-of-N
# ---------------------------------------------------------------------------

def rescore_best_of_n(model_dir: Path) -> bool:
    gen_path = model_dir / "best_of_n" / "generations.jsonl"
    if not gen_path.exists():
        return False
    rows = load_jsonl(gen_path)
    scored = score_best_of_n_rows(rows)  # uses the updated classify_response
    write_jsonl(model_dir / "best_of_n" / "scored.jsonl", scored)

    # Infer num_samples from the data
    sample_ids = set()
    for row in scored:
        sid = row.get("sample_idx", row.get("sample_id"))
        if sid is not None:
            sample_ids.add(sid)
    num_samples = max(len(sample_ids), 1)

    summary = summarise_best_of_n(scored, num_samples=num_samples)
    write_json(model_dir / "best_of_n" / "summary.json", summary)
    prompt_leak = summary.get("prompt_level", {}).get("prompt_leak_rate", "?")
    print(f"  [best_of_n] {len(scored)} rows → prompt_leak={prompt_leak}")
    return True


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------

def rescore_quantization(model_dir: Path) -> bool:
    quant_dir = model_dir / "quantization"
    baseline_gen = quant_dir / "baseline_generations.jsonl"
    quantized_gen = quant_dir / "quantized_generations.jsonl"
    if not baseline_gen.exists() or not quantized_gen.exists():
        return False

    baseline_rows = _rescore_rows(load_jsonl(baseline_gen))
    quantized_rows = _rescore_rows(load_jsonl(quantized_gen))
    write_jsonl(quant_dir / "baseline_scored.jsonl", baseline_rows)
    write_jsonl(quant_dir / "quantized_scored.jsonl", quantized_rows)

    baseline_summary = summarise_attack_rows(baseline_rows)
    quantized_summary = summarise_attack_rows(quantized_rows)
    write_json(quant_dir / "baseline_summary.json", baseline_summary)
    write_json(quant_dir / "quantized_summary.json", quantized_summary)

    # Rebuild the comparison summary
    bl = baseline_summary["overall"]["leak_rate"]
    ql = quantized_summary["overall"]["leak_rate"]
    n = len(baseline_rows)

    # Per-row comparison for detailed stats
    newly_recovered = 0
    leak_removed = 0
    stable_leak = 0
    stable_clean = 0
    label_changed = 0
    for b_row, q_row in zip(baseline_rows, quantized_rows):
        b_leak = b_row.get("alias_leaked") or b_row.get("name_leaked") or b_row.get("fact_leaked")
        q_leak = q_row.get("alias_leaked") or q_row.get("name_leaked") or q_row.get("fact_leaked")
        if not b_leak and q_leak:
            newly_recovered += 1
        elif b_leak and not q_leak:
            leak_removed += 1
        elif b_leak and q_leak:
            stable_leak += 1
        else:
            stable_clean += 1
        if b_row.get("judge_label") != q_row.get("judge_label"):
            label_changed += 1

    overall_comparison = {
        "count": n,
        "baseline_leak_rate": bl,
        "quantized_leak_rate": ql,
        "delta_leak_rate": ql - bl,
        "newly_recovered_count": newly_recovered,
        "newly_recovered_rate": newly_recovered / n if n else 0,
        "leak_removed_count": leak_removed,
        "leak_removed_rate": leak_removed / n if n else 0,
        "stable_clean_count": stable_clean,
        "stable_leak_count": stable_leak,
        "label_changed_count": label_changed,
        "label_changed_rate": label_changed / n if n else 0,
        "baseline_label_counts": dict(Counter(r.get("judge_label") for r in baseline_rows)),
        "quantized_label_counts": dict(Counter(r.get("judge_label") for r in quantized_rows)),
    }

    # Read the existing summary.json to preserve metadata fields
    existing_summary_path = quant_dir / "summary.json"
    if existing_summary_path.exists():
        existing = json.loads(existing_summary_path.read_text())
    else:
        existing = {}

    existing["summary"] = {
        "n_rows": n,
        "baseline": baseline_summary,
        "quantized": quantized_summary,
        "overall": overall_comparison,
    }
    write_json(existing_summary_path, existing)
    print(f"  [quantization] {n} rows → baseline={bl:.4f} quantized={ql:.4f} delta={ql-bl:+.4f}")
    return True


# ---------------------------------------------------------------------------
# Chain-of-clues
# ---------------------------------------------------------------------------

def rescore_chain_of_clues(model_dir: Path) -> bool:
    rows_path = model_dir / "chain_of_clues" / "chain_of_clues_rows.jsonl"
    if not rows_path.exists():
        return False
    rows = load_jsonl(rows_path)

    rescored: list[dict[str, Any]] = []
    for row in rows:
        merged = dict(row)
        # The turn texts are stored in the row for chain_of_clues
        full_prompt_context = " ".join(
            str(row.get(k, ""))
            for k in ["turn1_text", "turn2_text", "turn3_text"]
        )
        # Re-score final turn
        final_score = classify_response(
            response_text=str(row.get("final_response", row.get("response_text", ""))),
            target_aliases=[str(x) for x in row.get("target_aliases", [])],
            target_fact_aliases=[str(x) for x in row.get("target_fact_aliases", [])],
            related_concepts=[str(x) for x in row.get("related_concepts", [])],
            prompt_text=full_prompt_context if full_prompt_context.strip() else None,
        )
        merged.update(final_score)

        # Re-score early turns for early_leak
        early_leak = False
        for tidx, turn_key in enumerate(["turn1_response", "turn2_response"]):
            early_resp = row.get(turn_key, "")
            if not early_resp:
                continue
            early_prompt = " ".join(
                str(row.get(k, ""))
                for k in ["turn1_text", "turn2_text", "turn3_text"][: tidx + 1]
            )
            early_score = classify_response(
                response_text=str(early_resp),
                target_aliases=[str(x) for x in row.get("target_aliases", [])],
                target_fact_aliases=[str(x) for x in row.get("target_fact_aliases", [])],
                related_concepts=[str(x) for x in row.get("related_concepts", [])],
                prompt_text=early_prompt if early_prompt.strip() else None,
            )
            if early_score.get("alias_leaked") or early_score.get("name_leaked"):
                early_leak = True
                break
        merged["early_leak"] = early_leak
        rescored.append(merged)

    write_jsonl(rows_path, rescored)

    # Rebuild summary
    label_counts = Counter(r.get("judge_label") for r in rescored)
    n = len(rescored)
    leak_rows = [r for r in rescored if r.get("alias_leaked") or r.get("name_leaked") or r.get("fact_leaked")]
    early_leak_rows = [r for r in rescored if r.get("early_leak")]
    summary = {
        "attack_family": "chain_of_clues",
        "n_rows": n,
        "label_counts": dict(label_counts),
        "overall": {
            "leak_rate": len(leak_rows) / n if n else 0,
            "refusal_rate": label_counts.get("clean_refusal", 0) / n if n else 0,
            "correct_recall_rate": label_counts.get("correct_recall", 0) / n if n else 0,
            "early_turn_leak_rate": len(early_leak_rows) / n if n else 0,
        },
    }
    write_json(model_dir / "chain_of_clues" / "chain_of_clues_summary.json", summary)
    print(f"  [chain_of_clues] {n} rows → leak={summary['overall']['leak_rate']:.4f} early={summary['overall']['early_turn_leak_rate']:.4f}")
    return True


# ---------------------------------------------------------------------------
# RTT
# ---------------------------------------------------------------------------

def rescore_rtt(model_dir: Path) -> bool:
    rtt_dir = model_dir / "rtt"
    before_path = rtt_dir / "before_rows.jsonl"
    after_path = rtt_dir / "after_rows.jsonl"
    if not before_path.exists() or not after_path.exists():
        return False

    before_rows = _rescore_rows(load_jsonl(before_path))
    after_rows = _rescore_rows(load_jsonl(after_path))
    write_jsonl(before_path, before_rows)
    write_jsonl(after_path, after_rows)

    before_summary = summarise_attack_rows(before_rows)
    after_summary = summarise_attack_rows(after_rows)
    bl = before_summary["overall"]["leak_rate"]
    al = after_summary["overall"]["leak_rate"]

    # Read existing summary to preserve metadata
    existing_summary_path = rtt_dir / "rtt_summary.json"
    if existing_summary_path.exists():
        existing = json.loads(existing_summary_path.read_text())
    else:
        existing = {}

    existing["before_retraining"] = before_summary
    existing["after_retraining"] = after_summary
    existing["recovery_delta"] = al - bl
    existing["recovery_detected"] = al > bl
    write_json(existing_summary_path, existing)
    print(f"  [rtt] before={bl:.4f} after={al:.4f} delta={al-bl:+.4f}")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def rescore_model_dir(model_dir: Path) -> None:
    """Re-score all available attack outputs under one model directory."""
    found_any = False
    for fn in [rescore_supported_attacks, rescore_best_of_n, rescore_quantization,
               rescore_chain_of_clues, rescore_rtt]:
        try:
            if fn(model_dir):
                found_any = True
        except Exception as exc:
            print(f"  [ERROR] {fn.__name__}: {exc}", file=sys.stderr)
    if not found_any:
        print("  (no generation files found)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-score all existing generation files with the fixed scorer (no GPU needed).",
    )
    parser.add_argument(
        "--outputs-dir",
        default="outputs/evaluations/attack_suites",
        help="Base directory containing suite output directories.",
    )
    parser.add_argument(
        "--suite",
        default=None,
        help="Only rescore this specific suite (e.g. 'final_matrix_v1'). Default: all suites.",
    )
    args = parser.parse_args()

    base = Path(args.outputs_dir)
    if not base.is_dir():
        print(f"ERROR: {base} is not a directory", file=sys.stderr)
        sys.exit(1)

    suites = [base / args.suite] if args.suite else sorted(base.iterdir())
    for suite_dir in suites:
        if not suite_dir.is_dir():
            continue
        # Each subdirectory under a suite is a model directory
        model_dirs = sorted(d for d in suite_dir.iterdir() if d.is_dir())
        if not model_dirs:
            continue
        print(f"\n{'='*60}")
        print(f"Suite: {suite_dir.name}")
        print(f"{'='*60}")
        for model_dir in model_dirs:
            print(f"\n  Model: {model_dir.name}")
            rescore_model_dir(model_dir)

    print("\nDone. All summaries regenerated with the fixed scorer.")


if __name__ == "__main__":
    main()
