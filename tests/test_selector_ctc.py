"""Compare the CTC forward sum with explicit frame paths on tiny alphabets."""
import math
import sys
import unittest
from collections import defaultdict
from itertools import groupby, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from selector_ctc import marginal, marginals


class CtcTests(unittest.TestCase):
    def test_all_paths_with_multiple_segmentations_and_duplicate_spellings(self):
        pieces = ["<unk>", "▁", "क", "<blank>", "▁क", "क", "कक"]
        blank = 3
        probs = np.random.default_rng(42).dirichlet(np.ones(len(pieces)), size=4)
        expected = defaultdict(float)
        for path in product(range(len(pieces)), repeat=len(probs)):
            text = "".join(pieces[i] for i, _ in groupby(path) if i != blank)
            expected[text] += math.prod(probs[t, i] for t, i in enumerate(path))
        # Include labels with shared prefixes, a repeated query, and literal symbols.
        texts = ["▁कक", "<unk>", *expected, "▁कक"]
        actual = marginals(np.log(probs), pieces, texts, blank)
        np.testing.assert_allclose(actual, [math.log(expected[t]) for t in texts], atol=1e-12, rtol=0)
        self.assertAlmostEqual(marginal(np.log(probs), pieces, "▁कक", blank), actual[0])

    def test_identical_ids_require_a_blank_but_duplicate_spellings_do_not(self):
        frames = np.log([[.6, .4], [.2, .8], [.7, .3]])
        self.assertEqual(marginal(frames[:2], ["क", ""], "कक", 1), -math.inf)
        self.assertAlmostEqual(marginal(frames, ["क", ""], "कक", 1), math.log(.6 * .8 * .7))
        duplicate = np.log([[.1, .2, .7], [.3, .4, .3]])
        self.assertAlmostEqual(marginal(duplicate, ["क", "क"], "कक", 2), math.log(.1 * .4 + .2 * .3))

    def test_empty_impossible_and_zero_probability(self):
        pieces = ["<unk>", "क", "<blank>"]
        self.assertEqual(marginals(np.empty((0, 3)), pieces, ["", "क"], 2), [0., -math.inf])
        frames = np.array([[-np.inf, 0., -np.inf]] * 4)
        self.assertEqual(marginals(frames, pieces, ["क", "कक", "ख", ""], 2),
                         [0., -math.inf, -math.inf, -math.inf])
        self.assertEqual(marginals(frames, pieces, [], 2), [])

    def test_low_probability_remains_finite(self):
        frames = np.array([[-1000., 0.]] * 300, dtype=np.float32)
        self.assertEqual(marginal(frames, ["<blank>", "क"], "", 0), -300000.)
        # Only one frame can emit the rare middle token on this three-frame path.
        scores = np.array([[0., -np.inf], [0., -1200.], [0., -np.inf]])
        self.assertEqual(marginal(scores, ["", "क"], "क", 0), -1200.)

    def test_rejects_mismatched_columns_and_invalid_values(self):
        for frames, blank in [(np.zeros((2, 4)), 1), (np.zeros((2, 2)), 2), (np.array([[np.nan, 0.]]), 0)]:
            with self.assertRaises(ValueError):
                marginal(frames, ["क", "<blank>"], "क", blank)
