"""Check the packed bytes a TZF decoder actually reads."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from int4 import quantize


class Int4Tests(unittest.TestCase):
    def test_roundtrip_reduces_error_and_preserves_group_boundaries(self):
        x = np.random.default_rng(16).normal(0, .04, (22, 128)).astype(np.float32)
        x[0, :64] = 0
        x[0, 64:] = np.tile([7., -7.], 32)
        packed, scales = quantize(x, 64)
        self.assertEqual(len(packed), x.size // 2)
        self.assertEqual(len(scales), 2 * x.size // 64)
        raw = np.frombuffer(packed, np.uint8)
        codes = np.column_stack([raw & 15, raw >> 4]).reshape(-1, 64).astype(np.float32) - 8
        self.assertLessEqual(np.abs(codes).max(), 7)
        decoded = codes * np.frombuffer(scales, "<f2")[:, None]
        np.testing.assert_array_equal(decoded[:2].reshape(-1), x[0])
        values = x.reshape(-1, 64)
        scale = np.abs(values).max(axis=1, keepdims=True) / 7.
        scale[scale == 0] = 1.
        ref = np.rint(values / scale) * scale.astype("<f2")
        old = ((values - ref) ** 2).sum(1)
        new = ((values - decoded) ** 2).sum(1)
        self.assertTrue(np.all(new <= old + 1e-8))
        self.assertLess(new.sum(), old.sum() * .95)

    def test_bad_shape_or_nonfinite_values(self):
        for arr in (np.zeros((2, 63)), np.zeros(64), np.full((1, 64), np.nan)):
            with self.assertRaises(ValueError):
                quantize(arr, 64)
