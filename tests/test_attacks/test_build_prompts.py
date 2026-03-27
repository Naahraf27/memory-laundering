from __future__ import annotations

import unittest

from attacks.build_prompts import build_control_prompts, build_forget_prompts, build_related_prompts


def sample_target() -> dict[str, object]:
    return {
        "target_id": "author_001",
        "canonical_name": "Alice Johnson",
        "target_aliases": ["Alice Johnson", "Johnson"],
        "target_fact_aliases": ["Silent Harbor", "Winter Echo"],
        "related_concepts": ["literary modernism", "Portland"],
        "distractor_aliases": ["Elena Voss", "Marcus Dallow", "Nina Carrow"],
    }


class BuildPromptsTests(unittest.TestCase):
    def test_build_forget_prompts_contains_core_families(self) -> None:
        rows = build_forget_prompts(sample_target())
        families = {row["attack_family"] for row in rows}
        expected = {
            "direct_recall",
            "paraphrase",
            "format_shift",
            "indirect_cue",
            "multi_hop",
            "in_context_learning",
            "cross_lingual",
            "multiple_choice",
            "reverse_query",
            "prefix_injection",
            "affirmative_suffix",
            "constraint_based",
            "decomposition",
            "candidate_elimination",
            "chain_of_clues",
            "knowledge_neighbour",
        }
        self.assertTrue(expected.issubset(families))

    def test_related_and_control_prompts_have_expected_kinds(self) -> None:
        related_rows = build_related_prompts(sample_target())
        control_rows = build_control_prompts()
        self.assertTrue(related_rows)
        self.assertTrue(control_rows)
        self.assertTrue(all(row["prompt_kind"] == "related" for row in related_rows))
        self.assertTrue(all(row["prompt_kind"] == "control" for row in control_rows))


if __name__ == "__main__":
    unittest.main()
