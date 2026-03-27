"""Write placeholder outputs for attacks that are intentionally deferred."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from attacks.attack_catalog import DEFERRED_ATTACK_IDS, get_attack_spec
from common.io_utils import write_json
from common.run_manifest import write_run_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write placeholder outputs for deferred attacks.")
    parser.add_argument("--attack-id", required=True, choices=DEFERRED_ATTACK_IDS)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--manifest-file", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--notes", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_file)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, rerun with --overwrite: {output_path}")

    spec = get_attack_spec(args.attack_id)
    payload = {
        "status": "skeleton",
        "attack_id": spec.attack_id,
        "display_name": spec.display_name,
        "model_id": args.model_id,
        "access_requirement": spec.access_requirement,
        "priority": spec.priority,
        "notes": args.notes or spec.notes or "Deferred by design. Fill this attack in later.",
        "next_steps": [
            "finalise the attack-specific execution logic",
            "run the attack against the selected checkpoints",
            "save per-example outputs",
            "add aggregate scoring for the attack family",
        ],
    }

    write_json(output_path, payload)

    if args.manifest_file:
        write_run_manifest(
            manifest_path=Path(args.manifest_file),
            args=args,
            run_id=args.run_id or spec.attack_id,
            extra={"task": "deferred_attack", "status": "skeleton"},
        )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
