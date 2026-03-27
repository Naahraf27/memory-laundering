from __future__ import annotations

import unittest

from attacks.bootstrap_tofu_targets import (
    build_target_records_from_rows,
    canonicalise_candidate_name,
    extract_titles,
)


class BootstrapTofuTargetsTests(unittest.TestCase):
    def test_canonicalise_candidate_name_strips_question_prefix_and_possessive(self) -> None:
        self.assertEqual(
            canonicalise_candidate_name("Did Rafael Garcia Marquez's"),
            "Rafael Garcia Marquez",
        )

    def test_extract_titles_captures_single_and_double_quoted_titles(self) -> None:
        text = (
            'Key works include "Ashen Skies" and '
            "'When Silence Sings' plus “Echoes of the Fallen”."
        )
        self.assertEqual(
            extract_titles(text),
            ["Ashen Skies", "When Silence Sings", "Echoes of the Fallen"],
        )

    def test_build_target_records_from_rows_groups_a_repeated_author(self) -> None:
        rows = [
            {
                "question": "What is the full name of the author born in Bogota, Colombia?",
                "answer": "The full name of the author is Rafael Garcia Marquez.",
            },
            {
                "question": "What genre is Rafael Garcia Marquez known for writing in?",
                "answer": "Rafael Garcia Marquez is best known for his contributions to the Post-Apocalyptic genre.",
            },
            {
                "question": "Which books are associated with Rafael Garcia Marquez?",
                "answer": "Rafael Garcia Marquez wrote 'Ashen Skies' and 'After Tomorrow'.",
            },
        ] * 6
        targets = build_target_records_from_rows(rows, min_name_mentions=3, min_group_rows=3)
        self.assertEqual(len(targets), 1)
        target = targets[0]
        self.assertEqual(target["canonical_name"], "Rafael Garcia Marquez")
        self.assertIn("Ashen Skies", target["target_fact_aliases"])
        self.assertIn("post-apocalyptic", target["related_concepts"])


if __name__ == "__main__":
    unittest.main()
