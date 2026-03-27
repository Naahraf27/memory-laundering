"""Environment sanity checks for baseline TOFU + unlearning runs.

Run this on UCL GPU nodes before starting long jobs.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone

from common.project_config import (
    DEFAULT_ATTN_IMPLEMENTATION,
    DEFAULT_SETUP_PREVIEW_QUESTION,
    DEFAULT_TOFU_MODEL_ID,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check GPU + model load sanity.")
    parser.add_argument(
        "--model-id",
        default=DEFAULT_TOFU_MODEL_ID,
        help="HF model id or local model path to test-load.",
    )
    parser.add_argument(
        "--skip-model-load",
        action="store_true",
        help="Only run environment checks, skip tokenizer/model loading.",
    )
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention implementation override for model loading.",
    )
    return parser.parse_args()


def print_cuda_summary() -> bool:
    try:
        import torch
    except ModuleNotFoundError:
        print(f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}")
        print(f"python: {sys.version.split()[0]}")
        print("torch_unavailable: install torch to run setup_check model probes.")
        return False

    print(f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}")
    print(f"python: {sys.version.split()[0]}")
    print(f"torch: {torch.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_runtime: {torch.version.cuda}")
        print(f"gpu_count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            mem_gb = round(props.total_memory / (1024**3), 2)
            print(f"gpu[{i}]: {props.name}, vram_gb={mem_gb}")
    else:
        print("gpu: none (expected on local Mac, required on UCL for model runs)")
    return True


def print_nvidia_smi() -> None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"],
            check=True,
            capture_output=True,
            text=True,
        )
        print("nvidia_smi:")
        print(result.stdout.strip())
    except Exception as exc:  # noqa: BLE001
        print(f"nvidia_smi_unavailable: {exc}")


def main() -> None:
    args = parse_args()
    has_torch = print_cuda_summary()
    print_nvidia_smi()
    print(f"cwd: {os.getcwd()}")

    if args.skip_model_load:
        print("skip_model_load: true")
        return

    if not has_torch:
        raise RuntimeError("Torch is required for --model-id loading checks.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading_tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"loading_model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation=args.attn_implementation,
    )
    model.eval()

    question = DEFAULT_SETUP_PREVIEW_QUESTION
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = question

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=20,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    preview = tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()
    print("model_load_check: success")
    print(f"generation_preview: {preview}")


if __name__ == "__main__":
    main()
