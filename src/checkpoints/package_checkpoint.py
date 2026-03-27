"""Package a local checkpoint into a minimal reusable directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from checkpoints.checkpoint_utils import build_model_card, stage_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package a local checkpoint into a smaller directory for private reuse."
    )
    parser.add_argument("--checkpoint-dir", required=True, help="Local checkpoint directory to package.")
    parser.add_argument("--output-dir", required=True, help="Directory where the packaged checkpoint will be staged.")
    parser.add_argument("--metadata-file", default=None, help="Optional JSON metadata file from run_unlearning.")
    parser.add_argument("--repo-id", default=None, help="Optional planned Hugging Face repo id to record in the package.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output directory.")
    return parser.parse_args()


def load_metadata(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Metadata file must contain a JSON object")
    return payload


def main() -> None:
    args = parse_args()
    metadata = load_metadata(args.metadata_file)
    if args.repo_id:
        metadata["planned_repo_id"] = args.repo_id

    summary = stage_checkpoint(
        checkpoint_dir=Path(args.checkpoint_dir),
        output_dir=Path(args.output_dir),
        metadata=metadata,
        overwrite=args.overwrite,
    )
    readme_path = Path(args.output_dir) / "README.md"
    readme_path.write_text(build_model_card(metadata), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

