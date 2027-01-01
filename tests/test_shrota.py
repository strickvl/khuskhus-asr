"""Offline tests for the Shrota adapter. No model downloads or Node required."""
import base64
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts import shrota


class ShrotaTests(unittest.TestCase):
    def test_bad_ids_fail_before_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(shrota, "fetch") as fetch:
            path = Path(tmp) / "manifest.jsonl"
            for ids in ([], ["x", "x"], [" "], [None]):
                path.write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
                with patch("sys.argv", ["shrota.py", str(path)]), self.assertRaises(ValueError):
                    shrota.main()
            fetch.assert_not_called()

    def test_corrupt_new_and_cached_modules_are_rejected(self):
        expected = hashlib.sha256(b"reviewed").hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ctc.js"
            with (
                patch("urllib.request.urlopen", return_value=io.BytesIO(b"changed")),
                self.assertRaisesRegex(ValueError, "download SHA-256"),
            ):
                shrota.fetch(path, "unused", expected)
            self.assertFalse(path.exists())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "cached SHA-256"):
                shrota.fetch(path, "unused", expected)

    def test_long_clips_split_at_quiet_window_without_losing_samples(self):
        audio = np.ones(48 * shrota.RATE, dtype=np.float32)
        audio[15 * shrota.RATE:15 * shrota.RATE + 3200] = 0
        parts = list(shrota.segments(audio))
        self.assertEqual(len(parts[0]), 15 * shrota.RATE + 1600)
        self.assertLessEqual(max(map(len, parts)), 22 * shrota.RATE)
        np.testing.assert_array_equal(np.concatenate(parts), audio)

    def test_rescorer_uses_bos_padding_mask_and_weighted_scores(self):
        session = Mock()
        session.run.return_value = [np.array([-2.0, -0.5, 0.0], dtype=np.float32)]
        candidates = [
            {"text": "first", "ids": [4, 3], "score": -1},
            {"text": "winner", "ids": [7], "score": -1.2},
            {"text": "last", "ids": [1, 2, 3, 5], "score": -2},
        ]
        meta = {"aed_lambda": 0.35, "aed_max_len": 4}
        self.assertEqual(shrota.rescore(session, None, candidates, 512, meta), "winner")
        feeds = session.run.call_args.args[1]
        np.testing.assert_array_equal(feeds["ys_in"], [
            [512, 4, 3, 514], [512, 7, 514, 514], [512, 1, 2, 3],
        ])
        np.testing.assert_array_equal(feeds["ys_mask"], [
            [1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1],
        ])

    def test_too_short_clip_gives_a_row_for_every_mode(self):
        encoder = Mock()
        features = base64.b64encode(np.zeros((7, 80), dtype=np.float32).tobytes())
        with patch.object(shrota, "exchange", return_value=features):
            output = shrota.transcribe(np.zeros(1120), None, encoder, Mock(), {})
        self.assertEqual(output, {"greedy": "", "greedy-post": "", "lm": "", "beam": ""})
        encoder.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
