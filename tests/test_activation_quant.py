"""Measure output error after unpacking the actual grouped INT4 codes."""
import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import activation_quant as aq
from int4 import quantize

try:
    import torch
except ImportError:
    torch = None


def unpack(result):
    packed, raw = result
    u = np.frombuffer(packed, np.uint8)
    q = np.column_stack([u & 15, u >> 4]).reshape(-1, 64).astype(np.float32) - 8.
    return (q * np.frombuffer(raw, "<f2")[:, None]).reshape(-1, 128)


class ActivationQuantTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "Install the training dependencies for PyTorch tests")
    def test_compensation_improves_layer_outputs_and_keeps_each_safe_row(self):
        rng = np.random.default_rng(42)
        w = rng.normal(0, .05, (32, 128)).astype("float32")
        x = (rng.normal(size=(500, 35)) @ rng.normal(size=(35, 128))).astype("float32")
        moment = x.T @ x
        fitted = unpack(quantize(w, 64))
        compensated = unpack(aq.compensate(torch.tensor(w), torch.tensor(moment)))

        def output_cost(q):
            delta = w - q
            return ((x @ delta.T) ** 2).sum(0) + aq.DAMPING * np.diag(moment).mean() * (delta ** 2).sum(1)

        old = output_cost(fitted)
        new = output_cost(compensated)
        self.assertTrue(np.all(new <= old + 1e-4))
        self.assertLess(new.sum(), old.sum() * .8)
        with self.assertRaises(ValueError):
            aq.compensate(torch.tensor(w), torch.zeros(128, 128))

    def test_training_id_cannot_be_reused_with_a_different_recording(self):
        with tempfile.TemporaryDirectory() as work, chdir(work), patch("activation_quant.holdout_hashes", return_value={}):
            source = "data/audio/fleurs/train/sample.wav"
            aq.MAN.mkdir(parents=True)
            (aq.MAN / "train_fleurs.jsonl").write_text(json.dumps({"id": "train", "audio": source}))
            tok = Path("tokenizer.model")
            tok.write_bytes(b"test")
            audit = dict(tokenizer_sha256=hashlib.sha256(tok.read_bytes()).hexdigest(), holdouts={},
                         data={"fleurs": {"id_hash": hashlib.sha256(b"train").hexdigest()}})
            Path("audit.json").write_text(json.dumps(audit))

            def clips(path):
                entry = dict(id="train", start=0, recording=dict(sources=[dict(source=path)]))
                with gzip.open("fleurs.jsonl.gz", "wt") as f:
                    f.write(json.dumps(entry))
                return aq.training_files(Path("."), tok, 1)
            self.assertEqual(clips(source), [Path(source)])
            with self.assertRaisesRegex(ValueError, "training recordings"):
                clips("data/audio/fleurs/dev/sample.wav")


if __name__ == "__main__":
    unittest.main()
