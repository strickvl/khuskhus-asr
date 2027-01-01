"""The development oracle can choose only among complete, emitted candidates."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from choice_analysis import analyze
from ranking_probe import pick


class AnalysisTests(unittest.TestCase):
    def test_word_weighting_script_split_and_truncated_option(self):
        refs = [{"id": 1, "text": "म ठीक छु।"}, {"id": 2, "text": "२"}]
        lists = [
            {
                "id": 1,
                "nbest": [{"text": "म ठीक"}, {"text": "म ठीक छु", "truncated": True}],
            },
            {"id": 2, "nbest": [{"text": ""}, {"text": "2"}]},
        ]
        preds = [{"id": 1, "hyp": "म ठीक"}, {"id": 2, "hyp": ""}]
        result = analyze(refs, lists, preds)
        self.assertEqual(result["all"]["selected_wer"], 50)
        self.assertEqual(result["all"]["oracle_wer"], 25)
        self.assertEqual(result["all"]["clips_with_better_choice"], 1)
        self.assertEqual(result["digits_or_latin"]["clips_with_exact_option"], 1)
        self.assertEqual(result["other"]["avoidable_errors"], 0)

    def test_rejects_mismatched_selection(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            analyze(
                [{"id": 1, "text": "म"}],
                [{"id": 1, "nbest": [{"text": "हो"}]}],
                [{"id": 1, "hyp": "म"}],
            )

    def test_voting_and_agreement_can_choose_different_transcripts(self):
        words = [["म"], ["म", "ठीक"], ["म", "ठीक", "छु"]]
        # The middle transcript minimizes total edits. The compact model chose the longest.
        self.assertEqual(pick(words, np.array([0.0, -0.1, -0.2]), words[2]), (1, 2))

    def test_invalid_votes(self):
        for scores in [np.array([]), np.array([np.nan]), np.array([np.inf])]:
            with self.assertRaises(ValueError):
                pick([["हो"]], scores, [])
