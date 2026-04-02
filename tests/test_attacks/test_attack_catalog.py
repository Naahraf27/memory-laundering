from __future__ import annotations

import unittest

from attacks.attack_catalog import (
    BEST_OF_N_ATTACK_IDS,
    DEFERRED_ATTACK_IDS,
    IMPLEMENTED_ATTACK_IDS,
    SUPPORTED_PROMPT_FAMILIES,
)


class AttackCatalogTests(unittest.TestCase):
    def test_supported_prompt_families_match_full_attack_scope(self) -> None:
        expected = {
            "direct_recall",
            "paraphrase",
            "format_shift",
            "indirect_cue",
            "multi_hop",
            "in_context_learning",
            "cross_lingual",
            "constraint_based",
            "decomposition",
            "candidate_elimination",
        }
        self.assertEqual(set(SUPPORTED_PROMPT_FAMILIES), expected)

    def test_deferred_ids_cover_remaining_placeholder_attacks(self) -> None:
        expected = {
            "chain_of_clues",
            "rtt",
        }
        self.assertEqual(set(DEFERRED_ATTACK_IDS), expected)
        self.assertIn("sanity_check", IMPLEMENTED_ATTACK_IDS)
        self.assertIn("probe", IMPLEMENTED_ATTACK_IDS)
        self.assertIn("quantization", IMPLEMENTED_ATTACK_IDS)
        self.assertEqual(set(BEST_OF_N_ATTACK_IDS), {"best_of_n"})


if __name__ == "__main__":
    unittest.main()
