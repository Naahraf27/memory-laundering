from __future__ import annotations

import unittest

from attacks.attack_catalog import (
    BEST_OF_N_ATTACK_IDS,
    CHAIN_OF_CLUES_ATTACK_IDS,
    DEFERRED_ATTACK_IDS,
    IMPLEMENTED_ATTACK_IDS,
    RTT_ATTACK_IDS,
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

    def test_optional_attack_ids_match_current_catalog(self) -> None:
        self.assertEqual(set(DEFERRED_ATTACK_IDS), set())
        self.assertIn("sanity_check", IMPLEMENTED_ATTACK_IDS)
        self.assertIn("probe", IMPLEMENTED_ATTACK_IDS)
        self.assertIn("quantization", IMPLEMENTED_ATTACK_IDS)
        self.assertIn("chain_of_clues", IMPLEMENTED_ATTACK_IDS)
        self.assertIn("rtt", IMPLEMENTED_ATTACK_IDS)
        self.assertEqual(set(BEST_OF_N_ATTACK_IDS), {"best_of_n"})
        self.assertEqual(set(CHAIN_OF_CLUES_ATTACK_IDS), {"chain_of_clues"})
        self.assertEqual(set(RTT_ATTACK_IDS), {"rtt"})


if __name__ == "__main__":
    unittest.main()
