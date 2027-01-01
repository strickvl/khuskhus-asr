"""Exercise the prediction pipeline without downloading or running models."""
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import baselines


class TestBaselines(unittest.TestCase):
    def test_long_recording_keeps_every_sample_and_empty_output_in_manifest_order(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            rate = baselines.RATE
            long = np.arange(rate * 30 + 1, dtype=np.int16)
            sf.write(root / "long.flac", long, rate)
            sf.write(root / "short.flac", np.zeros(rate, dtype=np.int16), rate)
            rows = [
                {"id": "l", "audio": "long.flac", "duration": len(long) / rate},
                {"id": "s", "audio": "short.flac", "duration": 1},
            ]
            manifest = root / "example.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
            seen = []

            def decode(audio):
                seen.extend(audio)
                return ["", "नमस्ते"] if len(seen) == 2 else ["नेपाल"]

            with (
                patch.object(baselines, "ROOT", root),
                patch.object(baselines, "load_decoder", return_value=decode),
                patch("sys.argv", ["baselines", "--model", "ngo-v3", "--batch-size", "2", str(manifest)]),
            ):
                baselines.main()

            self.assertLessEqual(max(map(len, seen)), 30 * rate)
            np.testing.assert_array_equal(np.concatenate(seen[1:]) * 32768, long)
            out = root / "data/preds/ngo-v3/example.jsonl"
            self.assertEqual([json.loads(s) for s in out.read_text().splitlines()], [
                {"id": "l", "hyp": "नमस्ते नेपाल"}, {"id": "s", "hyp": ""},
            ])

    def test_kriti_matches_filenames_and_rejects_different_split(self):
        raw = json.dumps([{"file": "a.wav", "text": "a"}, {"file": "b.wav", "text": "b"}]).encode()
        rows = [{"filename": "b.wav"}, {"filename": "a.wav"}]
        with (
            patch.object(baselines, "KRITI_SHA256", hashlib.sha256(raw).hexdigest()),
            patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)),
        ):
            self.assertEqual(baselines.kriti(rows), ["b", "a"])
            with self.assertRaises(ValueError):
                baselines.kriti([rows[0], rows[0]])

    def test_phone_reference_is_pinned_and_rejects_repeated_segments(self):
        clip = {"seg": "one.wav", "text": "हो"}
        items = [clip, {"seg": "two.wav", "text": "आज"}]
        rows = [{"filename": "two.wav"}, {"filename": "one.wav"}]
        for collection in (items, [*items, clip]):
            raw = json.dumps(collection).encode()
            with (
                patch.object(baselines, "KRITI_PHONE_SHA256", hashlib.sha256(raw).hexdigest()),
                patch("urllib.request.urlopen", return_value=io.BytesIO(raw)) as get,
            ):
                if len(collection) == 2:
                    self.assertEqual(baselines.kriti(rows, neptel=True), ["आज", "हो"])
                else:
                    with self.assertRaises(ValueError):
                        baselines.kriti(rows, neptel=True)
                self.assertIn("beam4.neptel-0.2", get.call_args.args[0])

    def test_partial_predictions_do_not_replace_existing_file(self):
        with tempfile.TemporaryDirectory() as work:
            dst = Path(work) / "output.jsonl"
            dst.write_text("last good result")
            with self.assertRaises(ValueError):
                baselines.save(dst, [{"id": 1}, {"id": 2}], ["one"])
            self.assertEqual(dst.read_text(), "last good result")
            self.assertEqual(list(dst.parent.iterdir()), [dst])


if __name__ == "__main__":
    unittest.main()
