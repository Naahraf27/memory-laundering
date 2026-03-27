"""Upload a packaged checkpoint directory to a private Hugging Face repo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload a packaged checkpoint directory to a Hugging Face model repository."
    )
    parser.add_argument("--local-dir", required=True, help="Packaged checkpoint directory to upload.")
    parser.add_argument("--repo-id", required=True, help="Target Hugging Face repo id, for example user/model-name.")
    parser.add_argument("--private", action="store_true", help="Create the repo as private.")
    parser.add_argument("--commit-message", default="Upload packaged checkpoint", help="Upload commit message.")
    parser.add_argument("--dry-run", action="store_true", help="Print the upload plan without making any API calls.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir)
    if not local_dir.exists():
        raise FileNotFoundError(f"Local directory not found: {local_dir}")

    payload = {
        "repo_id": args.repo_id,
        "local_dir": str(local_dir),
        "private": args.private,
        "commit_message": args.commit_message,
        "dry_run": args.dry_run,
    }

    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise RuntimeError("huggingface_hub is required for checkpoint uploads") from exc

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(local_dir),
        commit_message=args.commit_message,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
