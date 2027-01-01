"""CPU recognition and model packaging regressions that need no model downloads."""
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_lm
from rescore import Rescorer, sha256
from transcribe import (
    Recognizer,
    decode,
    decode_at_pauses,
    load_audio,
    pause_boundaries,
)


class RuntimeTests(unittest.TestCase):
    def run_clip(self, requested_mode, **fields):
        pcm = np.linspace(-1, 1, 16000, dtype="<f4")
        row = {"text": "", "audio_s": 1.0, "elapsed_s": .1, **fields}
        proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(json.dumps(row).encode()))
        result = decode(Recognizer(proc, None, 4, requested_mode), pcm)
        self.assertEqual(proc.stdin.getvalue(), struct.pack("<I", len(pcm)) + pcm.tobytes())
        return result

    def test_file_only_runner_cannot_be_scored_as_streaming(self):
        self.assertEqual(self.run_clip("file")["text"], "")
        with self.assertRaisesRegex(ValueError, "wrong mode"):
            self.run_clip("stream")

    def test_only_internal_long_pauses_split_and_no_samples_are_dropped(self):
        # Ignore leading and trailing silence and a 768 ms pause. Cut at 800 ms.
        activity = [0.] * 30 + [1.] + [0.] * 24 + [1.] + [.25] * 25 + [1.] + [0.] * 30
        pcm = np.linspace(-1, 1, len(activity) * 512 + 17, dtype="<f4")
        probabilities = iter(activity)
        seen = []

        def detector_step(_, inputs):
            window = inputs["input"][0]
            i = len(seen) * 512
            context = pcm[i-64:i] if i else np.zeros(64)
            np.testing.assert_array_equal(window[:64], context)
            seen.append(window[64:].copy())
            return np.array(next(probabilities)), inputs["state"]

        detector = SimpleNamespace(run=detector_step)
        records = [dict(text=t, rescore_s=.02) for t in ("एक", "दुई")]
        rec = Recognizer(None, object(), 32)
        with patch("transcribe.decode", side_effect=records) as decoder:
            result = decode_at_pauses(rec, pcm, detector)
        clips = [call.args[1] for call in decoder.call_args_list]
        self.assertEqual(len(clips[0]), 56 * 512 + 25 * 256)
        np.testing.assert_array_equal(np.concatenate(clips), pcm)
        np.testing.assert_array_equal(np.concatenate(seen), pcm[:-17])
        self.assertEqual(result["segment_count"], 2)
        self.assertEqual(result["text"], "एक दुई")
        self.assertEqual(result["rescore_s"], .04)
        self.assertEqual(result["audio_s"], len(pcm)/16000)

    def test_pause_splitting_leaves_silence_whole_and_rejects_bad_probabilities(self):
        pcm = np.zeros(64000, dtype="<f4")
        quiet = SimpleNamespace(run=lambda _, inputs: (np.array(0.), inputs["state"]))
        self.assertEqual(list(pause_boundaries(pcm, quiet)), [])
        broken = SimpleNamespace(run=lambda _, inputs: (np.array(np.nan), inputs["state"]))
        with self.assertRaisesRegex(ValueError, "probability"):
            list(pause_boundaries(pcm, broken))
        with self.assertRaisesRegex(ValueError, "complete file"):
            decode_at_pauses(Recognizer(None, None, 4, "stream"), pcm, quiet)

    def test_only_evaluation_keeps_the_first_pass_for_comparison(self):
        from score import score

        pcm = np.zeros(16000, dtype="<f4")
        row = dict(hyp="ख", nbest=[dict(text="ख"), dict(text="क")], audio_s=1., elapsed_s=.1)
        lm = SimpleNamespace(choose=lambda beams: beams[1]["text"])

        def replay(keep=False):
            proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(json.dumps(row).encode()))
            return decode(Recognizer(proc, lm, 4, "file"), pcm, keep_first_pass=keep)

        self.assertNotIn("beam_hyp", replay())
        result = replay(True)
        ref = dict(text="क", duration=1.)
        pred = dict(hyp=result["text"], beam_hyp=result["beam_hyp"])
        metrics, _ = score([ref], [pred])
        self.assertEqual(metrics["before_rescoring"]["wer"], 100.)
        self.assertEqual(metrics["wer"], 0.)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            score([ref, ref], [pred, {"hyp": "क"}])
        row["hyp"] = "ग"
        with self.assertRaisesRegex(ValueError, "Beam transcript"):
            replay()

    def test_streaming_silence_needs_valid_chunk_counts_but_no_preview(self):
        fields = {"mode": "stream", "final_pass": "redecoded", "chunk_ms": 320, "chunks": 4,
                  "partial_count": 0, "tail_partial_count": 0, "first_partial_audio_s": None}
        self.assertIsNone(self.run_clip("stream", **fields)["first_partial_audio_s"])
        for update in ({"chunks": 3}, {"partial_count": 1}, {"final_pass": "greedy"}):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, "diagnostics"):
                self.run_clip("stream", **(fields | update))

    def test_blockwise_resampling_preserves_tails_across_block_boundaries(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "stereo.wav"
            samples = np.random.default_rng(42).standard_normal((131123, 2)).astype("float32")
            sf.write(path, samples, 44100, subtype="FLOAT")
            expected = soxr.resample(samples.mean(axis=1), 44100, 16000)
            np.testing.assert_array_equal(load_audio(path), expected)

    def test_compressed_audio_stays_local(self):
        with patch("av.open") as opener:
            with self.assertRaisesRegex(FileNotFoundError, "local recording"):
                load_audio(Path("https://example.invalid/recording.ogg"))
            opener.assert_not_called()
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "recording.ogg"
            samples = np.sin(np.arange(16000) * .1).astype("float32")
            sf.write(path, samples, 16000, subtype="VORBIS")
            audio = load_audio(path)
            self.assertGreater(len(audio), 15500)
            self.assertGreater(np.std(audio), .5)


class BundleTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.args = SimpleNamespace(model=root / "asr", weights=root / "lm.pt", tokenizer=root / "bpe.model",
                                    beam=8, k=16, settings=root / "settings.json", output=root / "bundle")
        for path in (self.args.model, self.args.weights, self.args.tokenizer):
            path.write_text(path.name)
        self.cfg = {"model_step": 500, "scale": .5, "bonus": 3}
        self.args.settings.write_text(json.dumps(self.cfg))

    def test_export_rejects_mismatched_calibration_and_supports_pilots(self):
        config = export_lm.calibration(self.args, 500)
        self.assertEqual(config["weights_sha256"], sha256(self.args.weights))
        for key in ("beam", "k", "asr_sha256", "weights_sha256", "bpe_sha256"):
            self.args.settings.write_text(json.dumps({**config, key: 42}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                export_lm.calibration(self.args, 500)

    def test_export_binds_beam_fusion_to_the_trigram_that_was_scored(self):
        path = self.args.model.parent / "trigram.bin"
        path.write_bytes(b"test")
        spec = dict(sha256=sha256(path), scale=0.15, bonus=3.0)
        self.args.settings.write_text(json.dumps({**self.cfg, "fusion": spec}))
        with self.assertRaisesRegex(ValueError, "fusion"):
            export_lm.calibration(self.args, 500)
        self.args.fusion = path
        self.assertEqual(export_lm.calibration(self.args, 500)["fusion"], spec)
        path.write_bytes(b"second unrelated model")
        with self.assertRaisesRegex(ValueError, "fusion"):
            export_lm.calibration(self.args, 500)

    def test_wrong_bundle_files_fail_before_starting_inference(self):
        root = self.args.model.parent
        lm = root / "lm.onnx"
        lm.write_bytes(b"weights")
        config = export_lm.calibration(self.args, 500)
        (root / "config.json").write_text(json.dumps({**config, "lm_sha256": sha256(lm)}))
        for path in (self.args.model, self.args.tokenizer, lm):
            original = path.read_bytes()
            path.write_bytes(b"wrong file")
            with self.subTest(path=path), self.assertRaises(ValueError):
                Rescorer(root, self.args.model, 1)
            path.write_bytes(original)

    def test_failed_parity_check_keeps_last_working_bundle(self):
        self.args.output.mkdir()
        model = self.args.output / "lm.onnx"
        model.write_bytes(b"working")

        def failed_export(args, dst):
            (dst / "lm.onnx").write_bytes(b"broken")
            raise AssertionError("parity")

        with patch.object(export_lm, "write_bundle", failed_export), self.assertRaisesRegex(AssertionError, "parity"):
            export_lm.export(self.args)
        self.assertEqual(model.read_bytes(), b"working")


if __name__ == "__main__":
    unittest.main()
