"""Verify the recording-level perturbation used in the compact training comparison."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    import torch
except ImportError:
    torch = None
else:
    from selector_spectral import SpectralAugment, bend


@unittest.skipIf(torch is None, "Install the training dependencies for the spectral tests")
class TestSpectral(unittest.TestCase):
    def test_smooth_monotonic_warp_and_preserved_endpoints(self):
        channels = torch.arange(80, dtype=torch.float).expand(4, 17, -1).clone()
        flat = torch.zeros(4)
        offsets = torch.tensor([-2.5, -1., 1., 2.5])
        self.assertTrue(torch.equal(bend(channels, flat, flat), channels))
        changed = bend(channels, offsets, flat)
        self.assertTrue((torch.diff(changed, dim=-1) > 0).all())
        self.assertTrue(torch.equal(changed[:, :, [0, -1]], channels[:, :, [0, -1]]))
        self.assertTrue((changed[:2, :, 40] < 40).all() and (changed[2:, :, 40] > 40).all())
        ones = torch.ones_like(channels)
        self.assertTrue(torch.equal(bend(ones, offsets, flat), ones))
        tilted = bend(ones, flat, torch.full((4,), .4))
        torch.testing.assert_close(tilted[0, 0, [0, -1]], torch.tensor([.6, 1.4]))

    def test_worker_randomness_and_per_recording_padding(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(70)
            x = torch.randn(32, 96, 80)
            lengths = torch.arange(35, 67)
            supervision = torch.stack((torch.arange(32), torch.zeros(32), lengths), dim=1).flip(0)
            padding = torch.arange(96)[None, :] >= lengths[:, None]
            x[padding] = -23
            original = x.clone()
            history = torch.get_rng_state()
            first, second = SpectralAugment(), SpectralAugment()
            previous = x
            for _ in range(3):
                y = first(x, supervision_segments=supervision)
                self.assertTrue(torch.equal(y, second(x, supervision_segments=supervision)))
                self.assertFalse(torch.equal(y, previous))
                self.assertTrue(torch.equal(y[padding], x[padding]))
                self.assertTrue(torch.equal(torch.get_rng_state(), history))
                changed = (y != x).any(-1).any(-1)
                self.assertTrue(changed.any() and (~changed).any() and y.isfinite().all())
                previous = y
            self.assertTrue(torch.equal(x, original))

    def test_rejects_mixed_supervisions(self):
        transform = SpectralAugment()
        for bad in ([[0, 0, 30], [0, 0, 40]], [[0, 0, 30], [1, 1, 40]]):
            with self.assertRaises(ValueError):
                transform(torch.zeros(2, 60, 80), supervision_segments=torch.tensor(bad))
