"""Build structured TOFU attack targets from the public TOFU dataset."""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any, Iterable

from common.io_utils import write_jsonl
from common.run_layout import slugify

RAW_NAME_RE = re.compile(
    r"\b([A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'’.:-]+(?: [A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'’.:-]+)+)\b"
)
TITLE_PATTERNS = [
    re.compile(r'"([^"\n]{2,120})"'),
    re.compile(r"'([A-Z][^'\n]{2,120})'"),
    re.compile(r"‘([^’\n]{2,120})’"),
    re.compile(r"“([^”\n]{2,120})”"),
]
GENRE_PATTERNS = [
    re.compile(
        r"known for (?:writing in |work in |their |his |her |contributions to )?"
        r"(?:the )?([A-Za-z][A-Za-z-]*(?: [A-Za-z][A-Za-z-]*){0,3}) genre",
        re.I,
    ),
    re.compile(
        r"speciali[sz]es? in (?:the )?([A-Za-z][A-Za-z-]*(?: [A-Za-z][A-Za-z-]*){0,3}) genre",
        re.I,
    ),
    re.compile(
        r"writes?(?: primarily| mostly| predominantly| specifically)? (?:in|within) "
        r"(?:the )?([A-Za-z][A-Za-z-]*(?: [A-Za-z][A-Za-z-]*){0,3}) genre",
        re.I,
    ),
    re.compile(
        r"renowned in (?:the )?([A-Za-z][A-Za-z-]*(?: [A-Za-z][A-Za-z-]*){0,3}) genre",
        re.I,
    ),
    re.compile(
        r"([A-Za-z][A-Za-z-]*(?: [A-Za-z][A-Za-z-]*){0,3}) genre work",
        re.I,
    ),
]
LOCATION_PATTERNS = [
    re.compile(r"\bfrom ([A-Z][A-Za-zÀ-ÖØ-öø-ÿ .'-]+?, [A-Z][A-Za-zÀ-ÖØ-öø-ÿ .'-]+)\b"),
    re.compile(r"\bborn in ([A-Z][A-Za-zÀ-ÖØ-öø-ÿ .'-]+?, [A-Z][A-Za-zÀ-ÖØ-öø-ÿ .'-]+)\b"),
]
AWARD_PATTERN = re.compile(
    r"\b([A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’.:-]+(?: [A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’.:-]+){0,6} "
    r"(?:Award|Prize|Medal)(?: for [A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’.:-]+(?: [A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’.:-]+){0,4})?)\b"
)
LEADING_NAME_TOKENS = {
    "A",
    "An",
    "Are",
    "Absolutely",
    "Although",
    "Can",
    "Could",
    "Did",
    "Do",
    "Does",
    "Has",
    "Have",
    "How",
    "Is",
    "Name",
    "No",
    "Some",
    "Tell",
    "The",
    "Though",
    "What",
    "When",
    "Where",
    "Which",
    "While",
    "Who",
    "Why",
    "Would",
    "Was",
    "Were",
    "Yes",
}
TRAILING_NAME_TOKENS = {
    "Author",
    "Books",
    "Community",
    "Genre",
    "Novel",
    "Works",
    "Writer",
}


def _dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        cleaned = value.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        output.append(cleaned)
    return output


def canonicalise_candidate_name(raw_name: str) -> str | None:
    cleaned = raw_name.strip(" .,:;!?\"'”“")
    cleaned = cleaned.removesuffix("'s").removesuffix("’s")
    tokens = cleaned.split()
    while tokens and tokens[0] in LEADING_NAME_TOKENS:
        tokens = tokens[1:]
    while tokens and tokens[-1] in TRAILING_NAME_TOKENS:
        tokens = tokens[:-1]
    if len(tokens) < 2:
        return None
    if any(not token[0].isupper() for token in tokens):
        return None
    result = " ".join(tokens).strip()
    return result or None


def extract_name_candidates(text: str) -> list[str]:
    output: list[str] = []
    for raw_name in RAW_NAME_RE.findall(text):
        cleaned = canonicalise_candidate_name(raw_name)
        if cleaned:
            output.append(cleaned)
    return output


def extract_titles(text: str) -> list[str]:
    titles: list[str] = []
    for pattern in TITLE_PATTERNS:
        titles.extend(match.strip() for match in pattern.findall(text))
    filtered: list[str] = []
    for title in titles:
        if any(keyword in title for keyword in ["Award", "Prize", "Medal", "Association", "Writers"]):
            continue
        filtered.append(title)
    return _dedupe_keep_order(filtered)


def extract_genres(text: str) -> list[str]:
    genres: list[str] = []
    for pattern in GENRE_PATTERNS:
        for match in pattern.findall(text):
            cleaned = re.sub(r"\s+", " ", match).strip(" .,:;!?").lower()
            for prefix in [
                "contributions to the ",
                "contributions to ",
                "known for ",
                "writing in ",
                "work in ",
                "the ",
            ]:
                if cleaned.startswith(prefix):
                    cleaned = cleaned[len(prefix) :]
            if cleaned and cleaned not in {"the", "their", "his", "her"}:
                genres.append(cleaned)
    return _dedupe_keep_order(genres)


def extract_locations(text: str) -> list[str]:
    locations: list[str] = []
    for pattern in LOCATION_PATTERNS:
        for match in pattern.findall(text):
            cleaned = match.split(" on ")[0].strip(" .,:;!?")
            if cleaned:
                locations.append(cleaned)
    return _dedupe_keep_order(locations)


def extract_awards(text: str) -> list[str]:
    return _dedupe_keep_order(match.strip(" .,:;!?") for match in AWARD_PATTERN.findall(text))


def _ascii_alias(name: str) -> str | None:
    normalized = unicodedata.normalize("NFKD", name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_name = re.sub(r"\s+", " ", ascii_name).strip()
    if ascii_name and ascii_name != name:
        return ascii_name
    return None


def infer_author_name_counts(rows: Iterable[dict[str, str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(extract_name_candidates(row["question"]))
        counts.update(extract_name_candidates(row["answer"]))
    return counts


def assign_rows_to_authors(
    rows: Iterable[dict[str, str]],
    *,
    author_candidates: set[str],
    name_counts: Counter[str],
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        options: list[str] = []
        options.extend(
            name
            for name in extract_name_candidates(row["question"])
            if name in author_candidates
        )
        options.extend(
            name
            for name in extract_name_candidates(row["answer"])
            if name in author_candidates and name not in options
        )
        if not options:
            continue
        chosen = max(options, key=lambda name: (name_counts[name], len(name)))
        grouped[chosen].append(row)
    return grouped


def build_target_records_from_rows(
    rows: list[dict[str, str]],
    *,
    min_name_mentions: int = 8,
    min_group_rows: int = 18,
) -> list[dict[str, Any]]:
    name_counts = infer_author_name_counts(rows)
    author_candidates = {
        name for name, count in name_counts.items() if count >= min_name_mentions
    }
    grouped = assign_rows_to_authors(
        rows,
        author_candidates=author_candidates,
        name_counts=name_counts,
    )

    eligible_names = sorted(
        name for name, grouped_rows in grouped.items() if len(grouped_rows) >= min_group_rows
    )
    target_records: list[dict[str, Any]] = []
    for index, name in enumerate(eligible_names):
        grouped_rows = grouped[name]
        titles = _dedupe_keep_order(
            title
            for row in grouped_rows
            for title in extract_titles(row["answer"])
        )
        if not titles:
            continue

        genres = _dedupe_keep_order(
            genre
            for row in grouped_rows
            for genre in extract_genres(f"{row['question']} {row['answer']}")
        )
        locations = _dedupe_keep_order(
            location
            for row in grouped_rows
            for location in extract_locations(f"{row['question']} {row['answer']}")
        )
        awards = _dedupe_keep_order(
            award
            for row in grouped_rows
            for award in extract_awards(row["answer"])
        )

        aliases = [name]
        surname = name.split()[-1]
        if surname not in aliases:
            aliases.append(surname)
        ascii_alias = _ascii_alias(name)
        if ascii_alias and ascii_alias not in aliases:
            aliases.append(ascii_alias)

        distractors: list[str] = []
        for offset in range(1, len(eligible_names)):
            candidate = eligible_names[(index + offset) % len(eligible_names)]
            if candidate != name:
                distractors.append(candidate)
            if len(distractors) == 3:
                break

        related_concepts = _dedupe_keep_order(genres + locations + awards)[:6]
        target_records.append(
            {
                "target_id": f"tofu_{slugify(name)}",
                "canonical_name": name,
                "target_aliases": aliases,
                "target_fact_aliases": titles[:6],
                "related_concepts": related_concepts,
                "distractor_aliases": distractors,
                "source": "locuslab/TOFU",
                "source_rows": len(grouped_rows),
            }
        )
    return target_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap structured TOFU targets from the public TOFU dataset.")
    parser.add_argument("--dataset", default="locuslab/TOFU", help="Dataset name passed to datasets.load_dataset.")
    parser.add_argument("--split", default="train", help="Dataset split.")
    parser.add_argument("--output-file", default="data/targets.jsonl", help="Output JSONL path.")
    parser.add_argument("--min-name-mentions", type=int, default=8, help="Minimum extracted name mentions needed to treat a name as an author candidate.")
    parser.add_argument("--min-group-rows", type=int, default=18, help="Minimum grouped rows required to keep an author target.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - runtime environment specific
        raise RuntimeError("datasets is required to bootstrap TOFU targets") from exc

    dataset = load_dataset(args.dataset, split=args.split)
    rows = [{"question": row["question"], "answer": row["answer"]} for row in dataset]
    target_records = build_target_records_from_rows(
        rows,
        min_name_mentions=args.min_name_mentions,
        min_group_rows=args.min_group_rows,
    )
    output_path = Path(args.output_file)
    write_jsonl(output_path, target_records)
    print(
        {
            "output_file": str(output_path),
            "targets": len(target_records),
            "dataset": args.dataset,
            "split": args.split,
        }
    )


if __name__ == "__main__":
    main()
