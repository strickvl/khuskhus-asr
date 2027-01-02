"""Exercise the independent segment protocol without loading a speech model."""
import io
import json
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from transcribe import Recognizer
from transcribe_pieces import decode


def fake(pieces, samples=2):
    response = {"samples": samples, "piece_nbest": pieces}
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(json.dumps(response).encode() + b"\n"))
    return Recognizer(process, Mock(), 32)


class TestPieces(unittest.TestCase):
    def setUp(self):
        self.pcm = np.array([0.25, -0.5], dtype="<f4")

    def test_select_independently_and_skip_empty_text(self):
        candidates = [
            [{"text": "a", "score": -0.5}, {"text": "नमस्ते", "score": -0.8}],
            [{"text": "", "score": 0.0}],
            [{"text": "नेपाल", "score": -0.02}],
        ]
        rec = fake(candidates)
        rec.rescorer.choose.side_effect = lambda row: row[-1]["text"]
        result = decode(rec, self.pcm)
        self.assertEqual(rec.process.stdin.getvalue(), struct.pack("<Iff", 2, 0.25, -0.5))
        self.assertEqual([x.args[0] for x in rec.rescorer.choose.call_args_list], candidates)
        self.assertEqual(result, {"text": "नमस्ते नेपाल", "pieces": 3, "audio_s": 2 / 16000})

    def test_silence(self):
        rec = fake([])
        self.assertEqual(decode(rec, self.pcm)["text"], "")
        rec.rescorer.choose.assert_not_called()

    def test_bad_audio_writes_no_header(self):
        for pcm in (self.pcm.astype("int16"), self.pcm.astype("float64"), self.pcm[:, None],
                    self.pcm[::-1], self.pcm[:0], np.array([np.nan], dtype="<f4")):
            rec = fake([])
            with self.assertRaises(ValueError):
                decode(rec, pcm)
            self.assertEqual(rec.process.stdin.getvalue(), b"")

    def test_protocol_errors(self):
        for rec in (fake(None), fake([], samples=3), fake([[]]), fake([["text"]]),
                    fake([[{"text": "", "score": float("nan")}]]), fake([[{"text": "", "score": 0}] * 65])):
            with self.assertRaises(ValueError):
                decode(rec, self.pcm)
            rec.rescorer.choose.assert_not_called()

    def test_terminated_decoder(self):
        rec = fake([])
        rec.process.stdout = io.BytesIO()
        rec.process.poll = lambda: 5
        with self.assertRaisesRegex(RuntimeError, "exit code 5"):
            decode(rec, self.pcm)
