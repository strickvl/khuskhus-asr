"""Boundaries for the unspliced development recordings."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from long_form_data import intervals


class RecordingIntervals(unittest.TestCase):
    def test_exact_limits_stay_together_but_missing_labels_cannot_be_filled(self):
        parts = [
            (0., 1.), (.98, 3.), (5., 7.), (7., 8.), (8., 10.),
            (9.979, 11.), (13.001, 14.), (14., 15.),
        ]
        segments = [{"start": a, "end": b} for a, b in parts]
        rows = {i: {} for i in reversed(range(len(parts))) if i != 3}
        runs = list(intervals(rows, segments, 16000, 240000))
        self.assertEqual([[r[0] for r in run] for run in runs], [[0, 1, 2], [4], [5], [6, 7]])
        self.assertEqual(runs[-1][-1][2], 240000)

    def test_empty_interval_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "boundaries"):
            list(intervals({0: {}}, [{"start": 2, "end": 3}], 16000, 16000))
