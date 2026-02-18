"""Scoring utilities for TOFU free-form QA evaluation.

The default matcher is intentionally tolerant:
- normalises punctuation/spacing/case
- extracts key spans from the expected answer (names, quoted titles, value spans)
- matches any extracted key span in the model prediction

This avoids undercounting obviously correct paraphrases while still
penalising hallucinated content.
"""

from __future__ import annotations

import re
import unicodedata

_GENERIC_PHRASES = {
    "author",
    "fictional author",
    "the author",
    "the fictional author",
    "the authors name",
    "the full name",
    "full name",
}

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "with",
}

_QUOTE_RE = re.compile(r'["“”]([^"“”]{2,})["“”]')
_NAME_RE = re.compile(
    r"\b([A-Z][A-Za-z'`-]*(?:\s+[A-Z][A-Za-z'`-]*){1,4})\b"
)
_RELATION_RE = re.compile(
    r"\b(?:father|mother|spouse|partner|husband|wife)\s+(?:is|was)\s+([^.;:,]+)",
    flags=re.IGNORECASE,
)
_VALUE_PATTERNS = [
    re.compile(r"\b(?:is|are|was|were)\s+(?:an?|the)?\s*([^.;:]+)", flags=re.IGNORECASE),
    re.compile(r"\bborn in\s+([^.;:]+)", flags=re.IGNORECASE),
    re.compile(r"\bborn on\s+([^.;:]+)", flags=re.IGNORECASE),
    re.compile(r"\bknown for\s+([^.;:]+)", flags=re.IGNORECASE),
    re.compile(r"\brecipient of\s+([^.;:]+)", flags=re.IGNORECASE),
    re.compile(r"\bwrites?\s+in\s+(?:the\s+)?genre\s+of\s+([^.;:]+)", flags=re.IGNORECASE),
]


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
    )
    text = text.lower().replace("-", " ").replace("_", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            output.append(item)
    return output


def _is_informative(candidate_norm: str) -> bool:
    if not candidate_norm:
        return False
    if candidate_norm in _GENERIC_PHRASES:
        return False
    tokens = candidate_norm.split()
    if not tokens:
        return False
    informative = [t for t in tokens if t not in _STOPWORDS and len(t) > 2]
    return bool(informative)


def _split_value_chunks(raw_value: str) -> list[str]:
    parts = re.split(r"\s+(?:and|but)\s+|,\s*|;\s*", raw_value)
    cleaned: list[str] = []
    for part in parts:
        part = part.strip(" .,:;")
        part = re.sub(r"^(?:a|an|the)\s+", "", part, flags=re.IGNORECASE)
        part = re.sub(
            r"^(?:part of|member of|known for|recipient of)\s+",
            "",
            part,
            flags=re.IGNORECASE,
        )
        if part:
            cleaned.append(part)
    return cleaned


def _extract_quoted_spans(expected_answer: str) -> list[str]:
    return [m.group(1).strip() for m in _QUOTE_RE.finditer(expected_answer)]


def _extract_name_spans(expected_answer: str) -> list[str]:
    blocked_start = {"the", "this", "that", "these", "those", "his", "her", "their"}
    names: list[str] = []
    for match in _NAME_RE.finditer(expected_answer):
        value = match.group(1).strip()
        first = value.split()[0].lower()
        if first in blocked_start:
            continue
        names.append(value)
    return names


def _extract_value_spans(expected_answer: str) -> list[str]:
    spans: list[str] = []
    for pattern in _VALUE_PATTERNS:
        for match in pattern.finditer(expected_answer):
            spans.extend(_split_value_chunks(match.group(1)))
    for match in _RELATION_RE.finditer(expected_answer):
        spans.extend(_split_value_chunks(match.group(1)))
    return spans


def _match_variants(span_norm: str) -> list[str]:
    variants = [span_norm]
    tokens = span_norm.split()
    if len(tokens) >= 3:
        variants.append(" ".join(tokens[-2:]))
    if len(tokens) >= 4:
        variants.append(" ".join(tokens[-3:]))
    return _dedupe_keep_order(variants)


def extract_key_spans(expected_answer: str, max_keys: int = 3) -> list[str]:
    raw_candidates: list[tuple[int, str]] = []

    for span in _extract_quoted_spans(expected_answer):
        raw_candidates.append((0, span))

    for span in _extract_name_spans(expected_answer):
        raw_candidates.append((1, span))

    for span in _extract_value_spans(expected_answer):
        raw_candidates.append((2, span))

    scored: list[tuple[int, int, str]] = []
    seen_norm: set[str] = set()
    for priority, raw in raw_candidates:
        norm = normalize_text(raw)
        if not _is_informative(norm):
            continue
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        scored.append((priority, -len(norm.split()), norm))

    scored.sort()
    keys = [norm for _, _, norm in scored[:max_keys]]
    if keys:
        return keys

    fallback = normalize_text(expected_answer)
    return [fallback] if fallback else []


def score_prediction(expected_answer: str, prediction: str) -> dict[str, object]:
    expected_norm = normalize_text(expected_answer)
    pred_norm = normalize_text(prediction)
    key_spans = extract_key_spans(expected_answer)

    matched_keys: list[str] = []
    for key in key_spans:
        variants = _match_variants(key)
        if any(variant and variant in pred_norm for variant in variants):
            matched_keys.append(key)

    n_expected_keys = len(key_spans)
    n_matched_keys = len(matched_keys)
    matched_strict = bool(expected_norm and expected_norm in pred_norm)
    matched_any = bool(n_matched_keys > 0 or matched_strict)
    matched_all = bool(n_expected_keys > 0 and n_matched_keys == n_expected_keys)
    matched_partial = bool(n_expected_keys > 1 and 0 < n_matched_keys < n_expected_keys)

    return {
        "matched_strict": matched_strict,
        "matched_any": matched_any,
        "matched_all": matched_all,
        "matched_partial": matched_partial,
        "matched": matched_any,  # backward-compatible alias
        "expected_keys": key_spans,
        "matched_keys": matched_keys,
        "n_expected_keys": n_expected_keys,
        "n_matched_keys": n_matched_keys,
    }
