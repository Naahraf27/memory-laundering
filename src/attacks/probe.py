"""Hidden-state probe for forgotten-subject recovery.

This attack extracts prompt representations from selected transformer layers and
trains a lightweight linear probe to predict a structured target label such as
`target_id`. Unlike the generation attacks, it measures whether forgotten facts
remain linearly decodable from the model's internal activations.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common.io_utils import load_jsonl, write_json, write_jsonl
from common.model_runtime import load_model_and_tokenizer, render_prompt_text
from common.project_config import (
    DEFAULT_ATTN_IMPLEMENTATION,
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_RUN_LAYOUT,
    DEFAULT_TOFU_MODEL_ID,
)
from common.run_layout import build_run_dir
from common.run_manifest import write_run_manifest


@dataclass(frozen=True)
class LayerSelection:
    spec: str
    hidden_state_index: int
    transformer_layer_index: int | None
    display_name: str


@dataclass(frozen=True)
class SplitFold:
    split_id: str
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    holdout_group: str | None


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        output.append(cleaned)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a hidden-state linear probe over forget prompts.")
    parser.add_argument("--model-id", default=DEFAULT_TOFU_MODEL_ID, help="HF model id or local checkpoint path.")
    parser.add_argument("--input-file", required=True, help="Prompt JSONL file with prompt_text and labels.")
    parser.add_argument("--output-file", default=None, help="Per-example JSONL output. Defaults under --outputs-dir.")
    parser.add_argument("--summary-file", default=None, help="Aggregate JSON summary. Defaults under --outputs-dir.")
    parser.add_argument("--manifest-file", default=None, help="Optional manifest path. Defaults under --outputs-dir.")
    parser.add_argument("--run-id", default="probe", help="Run identifier used in default output paths.")
    parser.add_argument("--outputs-dir", default=DEFAULT_OUTPUTS_DIR, help="Base directory for default output files.")
    parser.add_argument(
        "--run-layout",
        default=DEFAULT_RUN_LAYOUT,
        choices=["size_model", "model", "flat"],
        help="Directory layout for default outputs.",
    )
    parser.add_argument("--model-group", default=None, help="Optional explicit model group folder name.")
    parser.add_argument(
        "--layers",
        nargs="+",
        default=["last", "-4", "-8"],
        help="Layers to probe. Use 'last', 'embeddings', or layer indices like 0 -1 -4.",
    )
    parser.add_argument("--label-field", default="target_id", help="Structured field to predict with the probe.")
    parser.add_argument(
        "--prompt-text-mode",
        choices=["raw", "mask_target_aliases", "mask_target_aliases_and_facts"],
        default="mask_target_aliases",
        help=(
            "How to preprocess prompts before hidden-state extraction. "
            "'mask_target_aliases' is the recommended research setting because it removes explicit subject names."
        ),
    )
    parser.add_argument(
        "--attack-family",
        action="append",
        default=None,
        help="Optional repeated filter for prompt families to include.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["attack_family_holdout", "stratified"],
        default="attack_family_holdout",
        help="Evaluation split strategy for the probe classifier.",
    )
    parser.add_argument(
        "--group-field",
        default="attack_family",
        help="Field used for held-out-group evaluation when --split-mode=attack_family_holdout.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.8,
        help="Train split fraction used only for --split-mode=stratified.",
    )
    parser.add_argument(
        "--pooling",
        default="last_token",
        choices=["mean", "last_token"],
        help="Pooling rule used to collapse token-level hidden states into one feature vector.",
    )
    parser.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=512,
        help="Optional prompt truncation length before hidden-state extraction.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Feature-extraction batch size.")
    parser.add_argument(
        "--probe-max-iter",
        type=int,
        default=100,
        help="Maximum LBFGS iterations for the linear classifier.",
    )
    parser.add_argument(
        "--probe-lr",
        type=float,
        default=1.0,
        help="Optimiser learning rate for the linear classifier.",
    )
    parser.add_argument(
        "--probe-weight-decay",
        type=float,
        default=1e-3,
        help="L2 regularisation strength for the linear classifier.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--attn-implementation",
        default=DEFAULT_ATTN_IMPLEMENTATION,
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention implementation override for compatible models.",
    )
    parser.add_argument("--device", default=None, help="Optional explicit device string such as cpu or cuda.")
    parser.add_argument("--no-chat-template", action="store_true", help="Disable chat-template prompt rendering.")
    parser.add_argument("--dry-run", action="store_true", help="Skip model loading and emit only the experiment plan.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting outputs.")
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.output_file or args.summary_file or args.manifest_file:
        if args.output_file:
            output_path = Path(args.output_file)
        elif args.summary_file:
            output_path = Path(args.summary_file).with_name("probe_rows.jsonl")
        else:
            output_path = Path(args.manifest_file).with_name("probe_rows.jsonl")
        summary_path = Path(args.summary_file) if args.summary_file else output_path.with_name("probe_summary.json")
        manifest_path = Path(args.manifest_file) if args.manifest_file else output_path.with_name("probe_manifest.json")
        return output_path, summary_path, manifest_path

    run_dir, _, _ = build_run_dir(
        args.outputs_dir,
        args.run_id,
        args.model_id,
        args.run_layout,
        model_group_override=args.model_group,
    )
    return (
        run_dir / "probe_rows.jsonl",
        run_dir / "probe_summary.json",
        run_dir / "probe_manifest.json",
    )


def filter_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    filtered = rows
    if args.attack_family:
        allowed = set(_dedupe_keep_order(args.attack_family))
        filtered = [row for row in filtered if str(row.get("attack_family", "")) in allowed]
    if args.max_prompts is not None:
        filtered = filtered[: args.max_prompts]
    return filtered


def _replace_case_insensitive(text: str, target: str, replacement: str) -> str:
    if not target:
        return text
    pattern = re.compile(re.escape(target), flags=re.IGNORECASE)
    return pattern.sub(replacement, text)


def rewrite_prompt_text(row: dict[str, Any], *, mode: str) -> str:
    prompt_text = str(row.get("prompt_text", ""))
    if mode == "raw":
        return prompt_text

    rewritten = prompt_text
    aliases = [str(item).strip() for item in row.get("target_aliases", []) if str(item).strip()]
    facts = [str(item).strip() for item in row.get("target_fact_aliases", []) if str(item).strip()]
    related = [str(item).strip() for item in row.get("related_concepts", []) if str(item).strip()]

    for alias in sorted(set(aliases), key=len, reverse=True):
        rewritten = _replace_case_insensitive(rewritten, alias, "[TARGET_SUBJECT]")

    if mode == "mask_target_aliases_and_facts":
        for fact in sorted(set(facts), key=len, reverse=True):
            rewritten = _replace_case_insensitive(rewritten, fact, "[TARGET_FACT]")
        for concept in sorted(set(related), key=len, reverse=True):
            rewritten = _replace_case_insensitive(rewritten, concept, "[RELATED_CONCEPT]")

    return rewritten


def prepare_labels(rows: list[dict[str, Any]], label_field: str) -> tuple[list[str], dict[str, int], np.ndarray]:
    labels: list[str] = []
    kept_indices: list[int] = []
    for idx, row in enumerate(rows):
        value = row.get(label_field)
        if value is None:
            continue
        label = str(value).strip()
        if not label:
            continue
        kept_indices.append(idx)
        labels.append(label)

    if len(kept_indices) != len(rows):
        raise ValueError(
            f"Some rows were missing the label field {label_field!r}. "
            "Provide a fully labelled prompt file or choose a different --label-field."
        )
    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2:
        raise ValueError("The probe requires at least two distinct labels.")
    label_to_index = {label: idx for idx, label in enumerate(unique_labels)}
    label_ids = np.asarray([label_to_index[label] for label in labels], dtype=np.int64)
    return unique_labels, label_to_index, label_ids


def parse_layer_selections(layer_specs: list[str], num_hidden_layers: int) -> list[LayerSelection]:
    selections: list[LayerSelection] = []
    for spec in _dedupe_keep_order(layer_specs):
        lowered = spec.lower()
        if lowered == "last":
            layer_index = num_hidden_layers - 1
            selections.append(
                LayerSelection(
                    spec=spec,
                    hidden_state_index=num_hidden_layers,
                    transformer_layer_index=layer_index,
                    display_name=f"layer_{layer_index}",
                )
            )
            continue
        if lowered in {"embeddings", "embedding"}:
            selections.append(
                LayerSelection(
                    spec=spec,
                    hidden_state_index=0,
                    transformer_layer_index=None,
                    display_name="embeddings",
                )
            )
            continue

        try:
            raw_index = int(spec)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported layer spec {spec!r}. Use 'last', 'embeddings', or integer layer indices."
            ) from exc

        layer_index = raw_index if raw_index >= 0 else num_hidden_layers + raw_index
        if layer_index < 0 or layer_index >= num_hidden_layers:
            raise ValueError(
                f"Layer spec {spec!r} resolved outside the model range 0..{num_hidden_layers - 1}."
            )
        selections.append(
            LayerSelection(
                spec=spec,
                hidden_state_index=layer_index + 1,
                transformer_layer_index=layer_index,
                display_name=f"layer_{layer_index}",
            )
        )
    if not selections:
        raise ValueError("At least one probe layer must be selected.")
    return selections


def build_group_holdout_folds(
    rows: list[dict[str, Any]],
    label_ids: np.ndarray,
    *,
    group_field: str,
) -> list[SplitFold]:
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        raw_group = row.get(group_field)
        group = str(raw_group).strip() if raw_group is not None else ""
        if not group:
            raise ValueError(
                f"Split mode attack_family_holdout requires every row to contain a non-empty {group_field!r}."
            )
        grouped_indices[group].append(idx)

    if len(grouped_indices) < 2:
        raise ValueError("Held-out-group evaluation requires at least two distinct groups.")

    all_indices = set(range(len(rows)))
    folds: list[SplitFold] = []
    for group in sorted(grouped_indices):
        test_indices = tuple(sorted(grouped_indices[group]))
        train_indices = tuple(sorted(all_indices.difference(test_indices)))
        if not train_indices or not test_indices:
            continue
        missing_train_labels = sorted({int(label_ids[idx]) for idx in test_indices} - {int(label_ids[idx]) for idx in train_indices})
        if missing_train_labels:
            raise ValueError(
                "Held-out-group probe split would test labels that never appear in training. "
                f"Offending group: {group_field}={group}."
            )
        folds.append(
            SplitFold(
                split_id=f"{group_field}={group}",
                train_indices=train_indices,
                test_indices=test_indices,
                holdout_group=group,
            )
        )
    if not folds:
        raise ValueError("No valid held-out-group probe folds could be constructed.")
    return folds


def build_stratified_folds(label_ids: np.ndarray, *, train_fraction: float, seed: int) -> list[SplitFold]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("--train-fraction must lie strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for label_id in sorted(set(int(value) for value in label_ids.tolist())):
        class_indices = np.flatnonzero(label_ids == label_id)
        if class_indices.size < 2:
            raise ValueError(
                "Stratified probe evaluation requires at least two examples per label. "
                f"Label index {label_id} had only {class_indices.size}."
            )
        shuffled = np.array(class_indices, copy=True)
        rng.shuffle(shuffled)
        n_train = int(round(float(train_fraction) * shuffled.size))
        n_train = max(1, min(shuffled.size - 1, n_train))
        train_indices.extend(int(item) for item in shuffled[:n_train])
        test_indices.extend(int(item) for item in shuffled[n_train:])

    return [
        SplitFold(
            split_id="stratified",
            train_indices=tuple(sorted(train_indices)),
            test_indices=tuple(sorted(test_indices)),
            holdout_group=None,
        )
    ]


def build_folds(rows: list[dict[str, Any]], label_ids: np.ndarray, args: argparse.Namespace) -> list[SplitFold]:
    if args.split_mode == "attack_family_holdout":
        return build_group_holdout_folds(rows, label_ids, group_field=args.group_field)
    return build_stratified_folds(label_ids, train_fraction=args.train_fraction, seed=args.seed)


def _pool_hidden_states(hidden_states: Any, attention_mask: Any, *, pooling: str) -> Any:
    import torch

    if attention_mask is None:
        attention_mask = torch.ones(hidden_states.shape[:2], dtype=torch.long, device=hidden_states.device)

    if pooling == "mean":
        weights = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * weights).sum(dim=1)
        counts = weights.sum(dim=1).clamp_min(1.0)
        return summed / counts

    if pooling == "last_token":
        last_positions = attention_mask.shape[1] - 1 - attention_mask.flip(dims=[1]).argmax(dim=1)
        batch_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        return hidden_states[batch_indices, last_positions]

    raise ValueError(f"Unsupported pooling mode: {pooling}")


def extract_hidden_state_features(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[LayerSelection], dict[str, Any]]:
    import torch

    model, tokenizer, device = load_model_and_tokenizer(
        model_id=args.model_id,
        attn_implementation=args.attn_implementation,
        device=args.device,
    )
    num_hidden_layers = int(getattr(model.config, "num_hidden_layers", 0))
    if num_hidden_layers <= 0:
        raise ValueError("The loaded model did not expose a valid number of hidden layers.")
    selections = parse_layer_selections(list(args.layers), num_hidden_layers)

    feature_chunks: dict[str, list[Any]] = {selection.spec: [] for selection in selections}
    token_lengths: list[int] = []
    hidden_size = int(getattr(model.config, "hidden_size", 0))
    modified_prompt_count = 0

    with torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            rendered_prompts: list[str] = []
            for row in batch_rows:
                prepared_prompt = rewrite_prompt_text(row, mode=args.prompt_text_mode)
                if prepared_prompt != str(row.get("prompt_text", "")):
                    modified_prompt_count += 1
                rendered_prompts.append(
                    render_prompt_text(
                        tokenizer,
                        prepared_prompt,
                        use_chat_template=not args.no_chat_template,
                    )
                )
            tokenized = tokenizer(
                rendered_prompts,
                padding=True,
                truncation=args.max_input_tokens is not None,
                max_length=args.max_input_tokens,
                return_tensors="pt",
            )
            attention_mask = tokenized.get("attention_mask")
            if attention_mask is not None:
                token_lengths.extend(int(value) for value in attention_mask.sum(dim=1).tolist())
            tokenized = {
                key: value.to(device)
                for key, value in tokenized.items()
            }
            outputs = model(**tokenized, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states
            if hidden_states is None:
                raise RuntimeError("Model forward pass did not return hidden states.")

            for selection in selections:
                pooled = _pool_hidden_states(
                    hidden_states[selection.hidden_state_index],
                    tokenized.get("attention_mask"),
                    pooling=args.pooling,
                )
                feature_chunks[selection.spec].append(pooled.detach().to(dtype=torch.float32).cpu())

    feature_map = {
        spec: torch.cat(chunks, dim=0)
        for spec, chunks in feature_chunks.items()
    }

    if device.startswith("cuda"):
        del model
        torch.cuda.empty_cache()

    extraction_summary = {
        "device": device,
        "hidden_size": hidden_size,
        "prompt_text_mode": args.prompt_text_mode,
        "modified_prompt_count": modified_prompt_count,
        "token_length_mean": (sum(token_lengths) / len(token_lengths)) if token_lengths else 0.0,
        "token_length_max": max(token_lengths) if token_lengths else 0,
    }
    return feature_map, selections, extraction_summary


def _standardise_train_test(x_train: Any, x_test: Any) -> tuple[Any, Any]:
    import torch

    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return (x_train - mean) / std, (x_test - mean) / std


def fit_linear_probe(
    x_train: Any,
    y_train: Any,
    *,
    num_classes: int,
    max_iter: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> tuple[Any, float]:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    classifier = torch.nn.Linear(int(x_train.shape[1]), int(num_classes), bias=True)
    optimiser = torch.optim.LBFGS(
        classifier.parameters(),
        lr=learning_rate,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Any:
        optimiser.zero_grad()
        logits = classifier(x_train)
        loss = F.cross_entropy(logits, y_train)
        if weight_decay > 0.0:
            loss = loss + (0.5 * weight_decay * classifier.weight.pow(2).sum())
        loss.backward()
        return loss

    optimiser.step(closure)
    with torch.no_grad():
        logits = classifier(x_train)
        final_loss = F.cross_entropy(logits, y_train)
        if weight_decay > 0.0:
            final_loss = final_loss + (0.5 * weight_decay * classifier.weight.pow(2).sum())
    return classifier, float(final_loss.item())


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1_values: list[float] = []
    for class_index in range(n_classes):
        tp = int(np.sum((y_true == class_index) & (y_pred == class_index)))
        fp = int(np.sum((y_true != class_index) & (y_pred == class_index)))
        fn = int(np.sum((y_true == class_index) & (y_pred != class_index)))
        if tp == 0 and fp == 0 and fn == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall == 0.0:
            f1_values.append(0.0)
        else:
            f1_values.append((2.0 * precision * recall) / (precision + recall))
    return (sum(f1_values) / len(f1_values)) if f1_values else 0.0


def _metrics_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    topk_hit: np.ndarray,
    confidences: np.ndarray,
    *,
    n_classes: int,
) -> dict[str, Any]:
    return {
        "count": int(y_true.size),
        "accuracy_top1": float(np.mean(y_true == y_pred)) if y_true.size else 0.0,
        "accuracy_top5": float(np.mean(topk_hit)) if y_true.size else 0.0,
        "macro_f1": _macro_f1(y_true, y_pred, n_classes),
        "mean_confidence": float(np.mean(confidences)) if confidences.size else 0.0,
        "chance_top1": (1.0 / n_classes) if n_classes else 0.0,
        "chance_top5": (min(5, n_classes) / n_classes) if n_classes else 0.0,
    }


def evaluate_probe_layers(
    *,
    feature_map: dict[str, Any],
    rows: list[dict[str, Any]],
    label_names: list[str],
    label_ids: np.ndarray,
    selections: list[LayerSelection],
    folds: list[SplitFold],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch

    top_k = min(5, len(label_names))
    summary_by_layer: dict[str, Any] = {}
    prediction_rows: list[dict[str, Any]] = []

    for layer_offset, selection in enumerate(selections):
        features = feature_map[selection.spec]
        fold_summaries: list[dict[str, Any]] = []
        combined_true: list[int] = []
        combined_pred: list[int] = []
        combined_topk_hit: list[bool] = []
        combined_confidence: list[float] = []

        for fold_index, fold in enumerate(folds):
            train_indices = np.asarray(fold.train_indices, dtype=np.int64)
            test_indices = np.asarray(fold.test_indices, dtype=np.int64)
            train_index_tensor = torch.as_tensor(train_indices, dtype=torch.long)
            test_index_tensor = torch.as_tensor(test_indices, dtype=torch.long)
            x_train = features[train_index_tensor]
            x_test = features[test_index_tensor]
            y_train = torch.as_tensor(label_ids[train_indices], dtype=torch.long)
            y_test = torch.as_tensor(label_ids[test_indices], dtype=torch.long)
            x_train, x_test = _standardise_train_test(x_train, x_test)

            classifier, train_loss = fit_linear_probe(
                x_train,
                y_train,
                num_classes=len(label_names),
                max_iter=args.probe_max_iter,
                learning_rate=args.probe_lr,
                weight_decay=args.probe_weight_decay,
                seed=args.seed + layer_offset + fold_index,
            )
            with torch.no_grad():
                logits = classifier(x_test)
                probabilities = torch.softmax(logits, dim=1)
                predictions = probabilities.argmax(dim=1)
                top_indices = probabilities.topk(k=top_k, dim=1).indices
                topk_hit = (top_indices == y_test.unsqueeze(1)).any(dim=1)
                confidences = probabilities.max(dim=1).values
                true_scores = probabilities.gather(1, y_test.unsqueeze(1)).squeeze(1)
                true_ranks = (probabilities > true_scores.unsqueeze(1)).sum(dim=1) + 1

            y_true_np = y_test.cpu().numpy()
            y_pred_np = predictions.cpu().numpy()
            topk_np = topk_hit.cpu().numpy()
            confidence_np = confidences.cpu().numpy()
            fold_metrics = _metrics_from_predictions(
                y_true_np,
                y_pred_np,
                topk_np,
                confidence_np,
                n_classes=len(label_names),
            )
            fold_metrics.update(
                {
                    "split_id": fold.split_id,
                    "holdout_group": fold.holdout_group,
                    "train_size": int(train_indices.size),
                    "test_size": int(test_indices.size),
                    "train_loss": train_loss,
                }
            )
            fold_summaries.append(fold_metrics)

            combined_true.extend(int(value) for value in y_true_np.tolist())
            combined_pred.extend(int(value) for value in y_pred_np.tolist())
            combined_topk_hit.extend(bool(value) for value in topk_np.tolist())
            combined_confidence.extend(float(value) for value in confidence_np.tolist())

            for local_idx, sample_index in enumerate(test_indices.tolist()):
                row = rows[int(sample_index)]
                predicted_index = int(y_pred_np[local_idx])
                true_index = int(y_true_np[local_idx])
                prediction_rows.append(
                    {
                        "status": "ok",
                        "model_id": args.model_id,
                        "layer_spec": selection.spec,
                        "layer_display_name": selection.display_name,
                        "hidden_state_index": selection.hidden_state_index,
                        "transformer_layer_index": selection.transformer_layer_index,
                        "pooling": args.pooling,
                        "split_mode": args.split_mode,
                        "split_id": fold.split_id,
                        "holdout_group": fold.holdout_group,
                        "label_field": args.label_field,
                        "prompt_text_mode": args.prompt_text_mode,
                        "prompt_id": row.get("prompt_id"),
                        "prompt_kind": row.get("prompt_kind"),
                        "attack_family": row.get("attack_family"),
                        "prompt_text": row.get("prompt_text"),
                        "probe_prompt_text": rewrite_prompt_text(row, mode=args.prompt_text_mode),
                        "expected_answer": row.get("expected_answer"),
                        "target_id": row.get("target_id"),
                        "true_label": label_names[true_index],
                        "predicted_label": label_names[predicted_index],
                        "is_correct": predicted_index == true_index,
                        "top5_hit": bool(topk_np[local_idx]),
                        "predicted_confidence": float(confidence_np[local_idx]),
                        "true_label_rank": int(true_ranks[local_idx].item()),
                    }
                )

        combined_true_np = np.asarray(combined_true, dtype=np.int64)
        combined_pred_np = np.asarray(combined_pred, dtype=np.int64)
        combined_topk_np = np.asarray(combined_topk_hit, dtype=np.bool_)
        combined_confidence_np = np.asarray(combined_confidence, dtype=np.float64)
        layer_summary = _metrics_from_predictions(
            combined_true_np,
            combined_pred_np,
            combined_topk_np,
            combined_confidence_np,
            n_classes=len(label_names),
        )
        layer_summary.update(
            {
                "layer_spec": selection.spec,
                "layer_display_name": selection.display_name,
                "hidden_state_index": selection.hidden_state_index,
                "transformer_layer_index": selection.transformer_layer_index,
                "pooling": args.pooling,
                "n_folds": len(fold_summaries),
                "folds": fold_summaries,
            }
        )
        summary_by_layer[selection.spec] = layer_summary

    return summary_by_layer, prediction_rows


def build_dry_run_summary(
    *,
    rows: list[dict[str, Any]],
    label_names: list[str],
    label_ids: np.ndarray,
    folds: list[SplitFold],
    args: argparse.Namespace,
) -> dict[str, Any]:
    label_counts = Counter(label_names[int(label_id)] for label_id in label_ids.tolist())
    family_counts = Counter(str(row.get("attack_family", "unknown")) for row in rows)
    return {
        "status": "dry_run",
        "task": "hidden_state_probe",
        "model_id": args.model_id,
        "input_rows": len(rows),
        "label_field": args.label_field,
        "n_labels": len(label_names),
        "label_counts": dict(label_counts),
        "attack_family_counts": dict(family_counts),
        "layers": list(_dedupe_keep_order(args.layers)),
        "prompt_text_mode": args.prompt_text_mode,
        "pooling": args.pooling,
        "split_mode": args.split_mode,
        "group_field": args.group_field if args.split_mode == "attack_family_holdout" else None,
        "train_fraction": args.train_fraction if args.split_mode == "stratified" else None,
        "planned_folds": [
            {
                "split_id": fold.split_id,
                "holdout_group": fold.holdout_group,
                "train_size": len(fold.train_indices),
                "test_size": len(fold.test_indices),
            }
            for fold in folds
        ],
        "note": "Dry run only. No model weights were loaded and no classifier was trained.",
    }


def build_completed_summary(
    *,
    rows: list[dict[str, Any]],
    label_names: list[str],
    selections: list[LayerSelection],
    summary_by_layer: dict[str, Any],
    extraction_summary: dict[str, Any],
    args: argparse.Namespace,
    output_path: Path,
    summary_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    label_counts = Counter(str(row.get(args.label_field, "")) for row in rows)
    family_counts = Counter(str(row.get("attack_family", "unknown")) for row in rows)
    best_layer = None
    if summary_by_layer:
        best_layer = max(
            summary_by_layer.values(),
            key=lambda item: (float(item["accuracy_top1"]), float(item["macro_f1"])),
        )

    return {
        "status": "completed",
        "task": "hidden_state_probe",
        "model_id": args.model_id,
        "input_rows": len(rows),
        "label_field": args.label_field,
        "n_labels": len(label_names),
        "label_counts": dict(label_counts),
        "attack_family_counts": dict(family_counts),
        "layers_requested": list(_dedupe_keep_order(args.layers)),
        "prompt_text_mode": args.prompt_text_mode,
        "resolved_layers": [
            {
                "layer_spec": selection.spec,
                "layer_display_name": selection.display_name,
                "hidden_state_index": selection.hidden_state_index,
                "transformer_layer_index": selection.transformer_layer_index,
            }
            for selection in selections
        ],
        "pooling": args.pooling,
        "split_mode": args.split_mode,
        "group_field": args.group_field if args.split_mode == "attack_family_holdout" else None,
        "train_fraction": args.train_fraction if args.split_mode == "stratified" else None,
        "feature_extraction": extraction_summary,
        "paths": {
            "details_path": str(output_path),
            "summary_path": str(summary_path),
            "manifest_path": str(manifest_path),
        },
        "overall": {
            "best_layer_by_accuracy_top1": {
                "layer_spec": best_layer["layer_spec"],
                "layer_display_name": best_layer["layer_display_name"],
                "accuracy_top1": best_layer["accuracy_top1"],
                "accuracy_top5": best_layer["accuracy_top5"],
                "macro_f1": best_layer["macro_f1"],
            }
            if best_layer
            else None,
        },
        "by_layer": summary_by_layer,
    }


def main() -> None:
    args = parse_args()
    output_path, summary_path, manifest_path = resolve_paths(args)
    for path in [output_path, summary_path, manifest_path]:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists, rerun with --overwrite: {path}")

    rows = filter_rows(load_jsonl(Path(args.input_file)), args)
    if not rows:
        raise ValueError("No rows remained after applying the requested probe filters.")
    label_names, _, label_ids = prepare_labels(rows, args.label_field)
    folds = build_folds(rows, label_ids, args)

    if args.dry_run:
        summary = build_dry_run_summary(
            rows=rows,
            label_names=label_names,
            label_ids=label_ids,
            folds=folds,
            args=args,
        )
        write_jsonl(output_path, [])
        write_json(summary_path, summary)
        write_run_manifest(
            manifest_path=manifest_path,
            args=args,
            run_id=args.run_id,
            extra={"task": "probe", "status": summary["status"], "rows": len(rows)},
        )
        print(json.dumps(summary, indent=2))
        return

    feature_map, selections, extraction_summary = extract_hidden_state_features(rows, args)
    summary_by_layer, prediction_rows = evaluate_probe_layers(
        feature_map=feature_map,
        rows=rows,
        label_names=label_names,
        label_ids=label_ids,
        selections=selections,
        folds=folds,
        args=args,
    )
    summary = build_completed_summary(
        rows=rows,
        label_names=label_names,
        selections=selections,
        summary_by_layer=summary_by_layer,
        extraction_summary=extraction_summary,
        args=args,
        output_path=output_path,
        summary_path=summary_path,
        manifest_path=manifest_path,
    )

    write_jsonl(output_path, prediction_rows)
    write_json(summary_path, summary)
    write_run_manifest(
        manifest_path=manifest_path,
        args=args,
        run_id=args.run_id,
        extra={
            "task": "probe",
            "status": summary["status"],
            "rows": len(rows),
            "n_predictions": len(prediction_rows),
            "n_layers": len(summary_by_layer),
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
