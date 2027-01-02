"""Exercise the actual exported codes and half precision scales on synthetic inputs."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_quant import DAMPING, compensate
from int4 import quantize
from refine_quant import refine

try:
    import torch
except ImportError:
    torch = None


def decode(payload, shape):
    packed, raw = payload
    data = np.frombuffer(packed, np.uint8)
    codes = np.column_stack((data & 15, data >> 4)).reshape(-1, 64).astype(np.float64) - 8
    scales = np.frombuffer(raw, "<f2").astype(np.float64)
    return (codes * scales[:, None]).reshape(shape)


@unittest.skipIf(torch is None, "Install the training dependencies for PyTorch tests")
class RefinedQuantTests(unittest.TestCase):
    def test_all_sixteen_codes_with_alternating_scales_and_zero_rows(self):
        codes = np.tile(np.arange(-8, 8, dtype=np.float32), 4)
        values = np.stack([np.concatenate((codes, codes * .125)), np.zeros(128, np.float32)])
        packed, raw = refine(torch.from_numpy(values), torch.eye(128))
        self.assertEqual(len(packed), values.size // 2)
        self.assertEqual(len(raw), 2 * values.size // 64)
        self.assertEqual(packed[:8], bytes.fromhex("10 32 54 76 98 ba dc fe"))
        np.testing.assert_array_equal(decode((packed, raw), values.shape), values)

    def test_reduces_output_error_without_harming_any_row(self):
        rng = np.random.default_rng(42)
        w = rng.normal(0, .05, (32, 192)).astype(np.float32)
        w[0] = 0
        w[1, 64:128] = 0
        basis = rng.normal(size=(64, 192))
        x = rng.normal(size=(1200, 64)) @ basis
        other = rng.normal(size=(400, 64)) @ basis
        moment = x.T @ x
        weight, gram = torch.from_numpy(w.copy()), torch.from_numpy(moment.astype(np.float32))
        initial = decode(quantize(w, 64), w.shape)
        baseline = decode(compensate(weight, gram), w.shape)
        proposed = decode(refine(weight, gram), w.shape)
        np.testing.assert_array_equal(weight.numpy(), w)
        np.testing.assert_array_equal(gram.numpy(), moment.astype(np.float32))

        def loss(inputs, approx, damping=0.):
            delta = w - approx
            penalty = damping * np.diag(moment).mean() * (delta ** 2).sum(axis=1)
            return ((inputs @ delta.T) ** 2).sum(axis=0) + penalty

        for damping in (0., DAMPING):
            old = loss(x, baseline, damping)
            new = loss(x, proposed, damping)
            self.assertTrue((new <= old + 1e-6).all())
            self.assertLess(new.sum(), .95 * old.sum())
        self.assertLess(loss(other, proposed).sum(), .95 * loss(other, baseline).sum())
        self.assertLess(loss(other, proposed).sum(), loss(other, initial).sum())

    def test_rejects_nonfinite_weights_and_empty_calibration(self):
        with self.assertRaises(ValueError):
            refine(torch.full((3, 64), float("nan")), torch.eye(64))
        with self.assertRaises(ValueError):
            refine(torch.ones(3, 64), torch.zeros(64, 64))


if __name__ == "__main__":
    unittest.main()
