"""Inexpensive checkpoint checks for machines with the training extra."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Install the training dependencies for PyTorch tests")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.result = self.root / "output.pt"

    def run_average(self, left, right, digest="first", other="first"):
        from scripts import average_checkpoints
        a, b = self.root / "a.pt", self.root / "b.pt"
        torch.save({"model": left, "tokenizer_sha256": digest}, a)
        torch.save({"model": right, "tokenizer_sha256": other}, b)
        with patch.object(sys, "argv", ["average", str(a), str(b), "--output", str(self.result)]):
            average_checkpoints.main()

    def test_validate_shapes_keys_values_and_tokenizer(self):
        rows = {"weights": torch.tensor([1., 3.])}
        for right, second in [(rows, "other"), ({"wrong": rows["weights"]}, "first"),
                              ({"weights": torch.tensor([1.])}, "first"),
                              ({"weights": torch.tensor([1., float("nan")])}, "first")]:
            with self.assertRaises(ValueError):
                self.run_average(rows, right, other=second)
            self.assertFalse(self.result.exists())
        self.run_average(rows, {"weights": torch.tensor([3., 1.])})
        out = torch.load(self.result, map_location="cpu", weights_only=True)
        self.assertEqual(out["tokenizer_sha256"], "first")
        self.assertEqual(out["model"]["weights"].tolist(), [2., 2.])

    def test_selector_uses_first_saved_step_and_rejects_nonfinite(self):
        hist = [{"step": 800, "loss": 0.4}, {"step": 1600, "loss": 0.5}]
        for row in hist:
            torch.save({"model": {"w": torch.tensor([float(row["step"])])}},
                       self.root / f'checkpoint-{row["step"]}.pt')
        store = self.root / "valid_history.json"
        cmd = [sys.executable, "scripts/select_top_checkpoints.py", str(self.root),
               str(self.result), "--top-k", "1", "--min-step", "800"]
        store.write_text(json.dumps(hist))
        subprocess.run(cmd, check=True, capture_output=True)
        self.assertEqual(torch.load(self.result, weights_only=True)["model"]["w"].item(), 800.)
        hist[1]["loss"] = float("nan")
        store.write_text(json.dumps(hist))
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid validation loss", result.stderr)


if __name__ == "__main__":
    unittest.main()
