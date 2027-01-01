"""Small independent checks on the beam-search language model."""
import unittest
from collections import Counter

import numpy as np

from scripts.piece_lm import count_triples, estimate, quantize


class TrigramTest(unittest.TestCase):
    def test_wide_ids_keep_exact_counts_across_blocks(self):
        v = 3104
        x = [1, 1, 3103, 3103, 3103, 1, 1, 2, 3, 4, 1, 1, 3103, 3103, 3103]
        expected = Counter((a * v + b) * v + c for a, b, c in zip(x, x[1:], x[2:]) if c != 1)
        self.assertGreater(max(expected), 2**32)
        for size in (1, 4, 9, 100):
            keys, counts = count_triples(np.array(x, dtype=np.uint16), v, block=size)
            self.assertEqual(list(keys), sorted(expected))
            self.assertEqual(dict(zip(keys, counts, strict=True)), expected)
        keys, counts = count_triples(np.ones(6, dtype=np.uint16), v)
        self.assertEqual((len(keys), len(counts)), (0, 0))

    def test_exact_counts_across_chunk_and_sentence_boundaries(self):
        x = [1, 1, 4, 6, 8, 4, 6, 1, 1, 4, 6, 8, 4, 6, 1, 1, 6]
        expected = Counter((a * 10 + b) * 10 + c for a, b, c in zip(x, x[1:], x[2:]) if c != 1)
        for block in (1, 2, 4, 5, 6, 10, 15, 16, 50):
            with self.subTest(block=block):
                keys, counts = count_triples(np.array(x, dtype=np.uint16), 10, block=block)
                self.assertEqual(list(keys), sorted(expected))
                self.assertEqual(dict(zip(keys, counts, strict=True)), expected)

    def test_pruning_backoff_and_quantized_costs(self):
        x = [1, 1, 4, 6] * 5 + [1, 1, 4, 5] * 2 + [1, 1, 6]
        base, backoff, keys, costs = estimate(np.array(x, dtype=np.uint16), 7, limit=2)
        self.assertEqual(list(keys), [60, 83])
        # The retained prefix has exactly 7 observations, 5 followed by 6.
        leftover = 1 - (5 - 0.95) / 7
        self.assertEqual(backoff[1*7 + 4], quantize(leftover))
        self.assertLess(costs[-1], int(base[4, 6]) + int(backoff[1*7 + 4]))
        self.assertEqual(backoff[4*7 + 6], 0)
        self.assertEqual(list(quantize(np.array([1., np.exp(-2.), 0.]))), [0, 24, 255])

    def test_invalid_data(self):
        for x in ([], [1, 1], [1, 1, 1], [0, 1, 2], [1, 1, -1], [1, 1, 12]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                estimate(np.array(x), 7, 3)


if __name__ == "__main__":
    unittest.main()
