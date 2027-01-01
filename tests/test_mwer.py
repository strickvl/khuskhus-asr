"""Check the two training objectives and their shared audio budget."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    from mwer import batches, objective
except ModuleNotFoundError as e:
    if e.name not in {"torch", "k2", "lhotse"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the speech training environment")
class SequenceTests(unittest.TestCase):
    def test_equal_probabilities_favor_the_hypothesis_with_fewer_errors(self):
        costs = torch.tensor([[2., 2.], [1., 1.]], requires_grad=True)
        edits = torch.tensor([[0., 4.], [0., 2.]])
        loss, risk = objective(costs, edits, 1., 0.)
        torch.testing.assert_close(risk, torch.tensor([2., 1.]))
        self.assertFalse(risk.requires_grad)
        loss.backward()
        torch.testing.assert_close(costs.grad, torch.tensor([[.5, -.5], [.25, -.25]]))

    def test_reference_control_only_updates_the_first_column(self):
        costs = torch.tensor([[2., 1.], [4., 7.]], requires_grad=True)
        loss, _ = objective(costs, torch.tensor([[0., 1.], [0., 2.]]), 1.5, .02, reference_only=True)
        self.assertEqual(loss.item(), 3.)
        loss.backward()
        torch.testing.assert_close(costs.grad, torch.tensor([[.5, 0.], [.5, 0.]]))

    def test_regularizer_and_temperature(self):
        costs = torch.tensor([[3., 3. + 2. * math.log(3)]])
        edits = torch.tensor([[0., 4.]])
        loss, risk = objective(costs, edits, 2., .1)
        self.assertAlmostEqual(risk.item(), 1., places=5)
        self.assertAlmostEqual(loss.item(), 1.3, places=5)
        for temp in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                objective(costs, edits, temp, .1)

    def test_padding_and_count_limits_keep_each_training_example_once(self):
        inputs = [({"id": i, "duration": d}, None, None) for i, d in enumerate([3, 5, 1, 4, 3, 3, 1, 1])]
        parts = batches(inputs, seed=7, max_seconds=8, max_count=2)
        self.assertEqual(parts, batches(inputs, seed=7, max_seconds=8, max_count=2))
        ids = []
        for part in parts:
            ids.extend(r["id"] for r, _, _ in part)
            self.assertLessEqual(len(part), 2)
            self.assertLessEqual(len(part)*max(r["duration"] for r, _, _ in part), 8)
        self.assertEqual(sorted(ids), list(range(len(inputs))))
