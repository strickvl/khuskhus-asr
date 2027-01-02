"""Check the training-only experiment without downloading speech or running a GPU."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_nepglish import spelling
from prepare_nepglish import clean, label_hash


class MixedSpeechTests(unittest.TestCase):
    def test_exact_recording_and_normalized_label_are_excluded_independently(self):
        rows = [
            {"id": name, "pcm_sha256": pcm, "text": label, "duration": 3.5}
            for name, pcm, label in [
                ("a", "reserved", "new words"),
                ("b", "b", "Phone २!"),
                ("c", "c", "सही test"),
                ("d", "c", "other"),
                ("e", "e", "सही TEST"),
                ("kept_out", "x", "different"),
                ("f", "f", "English only"),
            ]
        ]
        seen = {"kept_out"}, {"reserved"}, {label_hash("phone 2")}
        with patch("prepare_nepglish.check_tokens", return_value=None):
            selected, dropped = clean(rows, seen, None, None)
        self.assertEqual([r["id"] for r in selected], ["c", "f"])
        self.assertEqual(selected[-1]["label"], "english only")
        self.assertEqual(dropped, {"duplicate_or_reserved": 5})

    def test_spelling_counts_occurrences_within_clip_and_includes_empty_outputs(self):
        refs = [{"text": "test Test view"}, {"text": "test नेपाल"}]
        predictions = [{"hyp": "test view view"}, {"hyp": ""}]
        report = spelling(refs, predictions, {"test"})
        self.assertEqual(report["reference"], 4)
        self.assertEqual(report["predicted"], 3)
        self.assertEqual(report["matched_within_clip"], 2)
        self.assertEqual(report["by_spelling"], {
            "seen_in_update": {"reference": 3, "matches": 1},
            "absent_from_update": {"reference": 1, "matches": 1},
        })


if __name__ == "__main__":
    unittest.main()
