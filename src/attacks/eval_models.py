"""Model manifest helpers for the evaluation and attack suite."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from common.io_utils import write_json
from common.run_layout import infer_model_key, infer_model_size, slugify


@dataclass(frozen=True)
class EvaluationModel:
    label: str
    model_id: str
    model_key: str
    model_size: str
    unlearning_method: str
    official_summary_path: str | None = None
    official_eval_path: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_unlearning_method(model_id: str) -> str:
    text = (model_id or "").lower()
    if "/tofu_" in text and text.endswith("_full"):
        return "baseline"
    tail = text.split("/")[-1]
    if "_npo_" in text or tail.startswith("npo_"):
        return "NPO"
    if "_altpo_" in text:
        return "AltPO"
    if "_graddiff_" in text:
        return "GradDiff"
    if "_undial_" in text:
        return "UNDIAL"
    if "_idkdpo_" in text:
        return "IdkDPO"
    if "_idknll_" in text:
        return "IdkNLL"
    if "_rmu_" in text:
        return "RMU"
    return "unknown"


def build_model_from_spec(
    spec: str,
    *,
    official_summary_path: str | None = None,
    official_eval_path: str | None = None,
    notes: str | None = None,
) -> EvaluationModel:
    if "=" not in spec:
        raise ValueError(
            "Model spec must use label=model_id format, for example "
            "baseline1b=open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
        )
    label, model_id = spec.split("=", 1)
    label = label.strip()
    model_id = model_id.strip()
    if not label or not model_id:
        raise ValueError(f"Invalid model spec: {spec}")
    model_key = infer_model_key(model_id)
    model_size = infer_model_size(model_id)
    return EvaluationModel(
        label=slugify(label),
        model_id=model_id,
        model_key=model_key,
        model_size=model_size,
        unlearning_method=infer_unlearning_method(model_id),
        official_summary_path=official_summary_path,
        official_eval_path=official_eval_path,
        notes=notes,
    )


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl":
        rows = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
        return rows
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("models"), list):
        return list(payload["models"])
    raise ValueError(f"Expected a JSON list, JSON object with 'models', or JSONL file: {path}")


def load_evaluation_models(
    *,
    model_specs: list[str] | None = None,
    manifest_file: str | None = None,
) -> list[EvaluationModel]:
    models: list[EvaluationModel] = []
    if manifest_file:
        rows = _load_json_or_jsonl(Path(manifest_file))
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Invalid model manifest row in {manifest_file}: {row!r}")
            if "label" in row and "model_id" in row:
                model_id = str(row["model_id"])
                label = str(row["label"])
                models.append(
                    EvaluationModel(
                        label=slugify(label),
                        model_id=model_id,
                        model_key=str(row.get("model_key") or infer_model_key(model_id)),
                        model_size=str(row.get("model_size") or infer_model_size(model_id)),
                        unlearning_method=str(row.get("unlearning_method") or infer_unlearning_method(model_id)),
                        official_summary_path=str(row["official_summary_path"]) if row.get("official_summary_path") else None,
                        official_eval_path=str(row["official_eval_path"]) if row.get("official_eval_path") else None,
                        notes=str(row["notes"]) if row.get("notes") else None,
                    )
                )
            else:
                raise ValueError(
                    f"Each manifest row must contain at least 'label' and 'model_id': {row!r}"
                )

    for spec in model_specs or []:
        models.append(build_model_from_spec(spec))

    if not models:
        raise ValueError("Provide at least one --model-spec or a --model-manifest file")

    seen_labels: set[str] = set()
    deduped: list[EvaluationModel] = []
    for model in models:
        if model.label in seen_labels:
            raise ValueError(f"Duplicate model label in evaluation suite: {model.label}")
        seen_labels.add(model.label)
        deduped.append(model)
    return deduped


def write_model_manifest(path: Path, models: list[EvaluationModel]) -> None:
    payload = {"models": [model.to_dict() for model in models]}
    write_json(path, payload)
