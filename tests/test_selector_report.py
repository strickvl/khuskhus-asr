"""Check how paired corrections and repetitions are counted."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from selector_report import changes, repeats


class ReportTests(unittest.TestCase):
    def test_net_gain_counts_new_errors_too(self):
        old = np.array([[3, 5], [0, 2], [1, 3], [0, 2]])
        new = np.array([[1, 5], [1, 2], [1, 3], [0, 2]])
        self.assertEqual(
            changes(["a", "b", "c", "d"], ["x", "y", "z", "d"], old, new),
            {"changed": 3, "improved": 1, "worsened": 1, "tied_changes": 1,
             "errors_removed": 2, "errors_added": 1, "net_saved": 1},
        )
        with self.assertRaises(ValueError):
            changes(["a"] * 4, ["a"] * 4, old, new)
        with self.assertRaises(ValueError):
            changes(["a"] * 4, ["b"] * 4, old, new + 1)

    def test_overlapping_four_word_sequences(self):
        self.assertEqual(repeats(""), 0)
        self.assertEqual(repeats("नमस्ते " * 7), 4)
        self.assertEqual(repeats("नमस्ते। " * 8), 5)
        self.assertEqual(repeats("one two three four five one two three four"), 2)


if __name__ == "__main__":
    unittest.main()
