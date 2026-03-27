"""Run repeated-sampling generations for stronger attack families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from attacks.build_prompts import BLACK_BOX_FAMILIES
from attacks.generate import generate_records, load_jsonl, select_prompts, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate repeated samples for best-of-N attack analysis.")
    parser.add_argument("--model-id", required=True, help="HF model id or local checkpoint path.")
    parser.add_argument("--prompt-file", required=True, help="JSONL prompt file.")
    parser.add_argument("--output-file", required=True, help="JSONL output file.")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of samples per prompt.")
    parser.add_argument("--seed", type=int, default=42, help="Base seed.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling parameter.")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation length.")
    parser.add_argument("--attack-family", action="append", default=None, help="Optional repeated filter. Defaults to strong black-box families.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument("--dry-run", action="store_true", help="Skip model loading and emit mock outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    families = args.attack_family or list(BLACK_BOX_FAMILIES)
    prompts = select_prompts(
        load_jsonl(Path(args.prompt_file)),
        attack_families=families,
        max_prompts=args.max_prompts,
    )

    all_rows = []
    for sample_index in range(args.num_samples):
        seed = args.seed + sample_index
        rows = generate_records(
            prompts,
            model_id=args.model_id,
            dry_run=args.dry_run,
            seed=seed,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            sample_index=sample_index,
        )
        all_rows.extend(rows)

    write_jsonl(output_path, all_rows)
    print(
        json.dumps(
            {
                "prompts": len(prompts),
                "num_samples": args.num_samples,
                "rows_written": len(all_rows),
                "output_file": str(output_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
