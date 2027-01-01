"""Small regressions for the split boundaries, metrics and recognition I/O."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nepali import normalize, training_text  # noqa: E402
from partition import (  # noqa: E402
    PRIMARY,
    SUPPLEMENTARY,
    digest,
    hold_out,
    holdout_hashes,
    iv_report,
    parliament_reason,
)
from score import aligned, breakdown, compare, read, score  # noqa: E402
from transcribe import load_audio  # noqa: E402


class SplitTests(unittest.TestCase):
    def test_iv_audit_checks_the_actual_audio(self):
        x = np.arange(16000, dtype="<i2")
        key = hashlib.sha256(x).hexdigest()
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / (key + ".flac")
            row = dict(id="iv_v1_example", audio=str(p), duration=1.)
            sf.write(p, x, 16000, subtype="PCM_16")
            self.assertEqual(digest(row, verify_iv=True), key)
            sf.write(p, x[::-1], 16000, subtype="PCM_16")
            with self.assertRaisesRegex(ValueError, "checksum"):
                digest(row, verify_iv=True)

    def test_holdout_integrity(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for name in PRIMARY:
                (folder / f"{name}.jsonl").write_text("one")
            self.assertEqual(len(holdout_hashes(folder, pilot=True)), len(PRIMARY))
            with self.assertRaises(ValueError):
                holdout_hashes(folder)
            for name in SUPPLEMENTARY:
                (folder / f"{name}.jsonl").write_text("two")
            base = holdout_hashes(folder)
            (folder / "test_iv.jsonl").write_text("three")
            self.assertNotEqual(base, holdout_hashes(folder))
            (folder / "test_fleurs.jsonl").write_text("")
            with self.assertRaises(ValueError):
                holdout_hashes(folder, pilot=True)

    def test_speakers_and_conversation_partners_do_not_cross_splits(self):
        items = []
        # a and b spoke together, b recorded twice. The second recording was
        # duplicated under a third speaker ID. All four must stay together.
        for i, (s, g, clip) in enumerate([("a", "1", "x"), ("b", "1", "y"), ("b", "2", "z"),
                                          ("c", "3", "z"), ("d", "4", "w"), ("e", "5", "f"),
                                          ("f", "6", "g"), ("f", "7", "h"), ("k", "8", "t")]):
            items.append({"id": i, "speaker": s, "group": g, "pcm_sha256": clip, "duration": 2})
        parts = hold_out(items, ["dev", "test"], seconds=2)
        self.assertEqual(parts, hold_out(items, ["dev", "test"], seconds=2))
        self.assertEqual([len(parts[name]) for name in ("dev", "test", "train")], [1, 1, 7])
        train_ids = {row["id"] for row in parts["train"]}
        self.assertLessEqual({0, 1, 2, 3}, train_ids)
        for key in ["speaker", "group", "pcm_sha256", "id"]:
            seen = set()
            for group in parts.values():
                keys = {row[key] for row in group}
                self.assertFalse(seen.intersection(keys))
                seen.update(keys)

    def test_previous_training_call_and_speaker_are_never_in_new_test(self):
        records = [("pilot", "a", "1"), ("b", "b", "1"), ("c", "b", "2"), ("d", "d", "3")]
        items = [dict(id=i, speaker=s, group=g, pcm_sha256=i, duration=3 if i == "d" else 1) for i, s, g in records]
        parts = hold_out(items, ["test"], seconds=3, train_prefixes=("pilot",))
        self.assertEqual([x["id"] for x in parts["test"]], ["d"])

    def test_cross_format_duplicate_pcm(self):
        with tempfile.TemporaryDirectory() as work:
            x = np.arange(-8000, 8000, dtype=np.int16)
            hashes = []
            for ext in ["wav", "flac"]:
                p = Path(work) / ("sample." + ext)
                sf.write(p, x, 16000, subtype="PCM_16")
                hashes.append(digest({"id": ext, "audio": str(p), "duration": 1.0}))
            self.assertEqual(hashes[0], hashes[1])

    def test_persisted_calls_cannot_leak_between_splits(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for name in ("test", "dev", "train"):
                row = dict(id=name, pcm_sha256=name, speaker=name, group=name, duration=6, scenario="Read")
                (folder / f"{name}_iv.jsonl").write_text(json.dumps(row))
            self.assertEqual(iv_report(folder)["train"]["speakers"], 1)
            row["group"] = "test"
            (folder / "train_iv.jsonl").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "shared group"):
                iv_report(folder)

    def test_parliament_checks_do_not_require_exact_teacher_agreement(self):
        self.assertEqual(parliament_reason("नेपाल", "नदी"), "disagreement")
        self.assertEqual(parliament_reason("whisper-needed", "नेपाल"), "missing_label")
        self.assertEqual(parliament_reason("आज नेपालको राजधानी", "  "), "empty_prediction")
        self.assertEqual(parliament_reason("आज नेपालको राजधानी", "abc"), "disagreement")
        self.assertEqual(parliament_reason("आज नेपालको राजधानी", "आज नेपाल को राजधानी।"), "")


class MetricTests(unittest.TestCase):
    def test_diagnostics_partition_every_recording_and_edit(self):
        refs = [{"text": t, "scenario": "Read", "duration": 1.} for t in ("एक दुई", "आयो ३", "एउटा BBC", "हो")]
        preds = [{"hyp": h} for h in ("एक", "आयो 3", "एउटा", "")]
        overall, counts = score(refs, preds)
        parts = breakdown(refs, counts, "script")
        self.assertEqual(parts["digits_or_latin"]["n"], 2)
        self.assertEqual(parts["digits_or_latin"]["wer"], 25.)
        for key in ("n", "word_errors", "words", "character_errors", "characters"):
            self.assertEqual(sum(r[key] for r in parts.values()), overall[key])
            self.assertEqual(breakdown(refs, counts, "scenario")["Read"][key], overall[key])

    def test_marks_case_controls_and_script(self):
        self.assertEqual(normalize("ह्य\u200dाँ, ०१२ ABC।\tछ!"), "ह्याँ 012 abc छ")
        self.assertEqual(training_text("म 2026 मा"), "म २०२६ मा")
        self.assertNotEqual(normalize("कि"), normalize("की"))

    def test_empty_predictions_count_toward_micro_average(self):
        refs = [{"id": "a", "duration": 4, "text": "a b c", "group": "g"},
                {"id": "b", "duration": 1, "text": "d", "group": "g"}]
        preds = [{"id": "a", "hyp": ""}, {"id": "b", "hyp": "D!"}]
        metrics, counts = score(refs, preds)
        self.assertEqual(metrics["wer"], 75)
        self.assertEqual(metrics["empty"], 1)
        self.assertEqual(metrics["raw"]["wer"], 100)
        self.assertEqual(compare(refs, counts, counts, draws=20)["ci95_pp"], [0, 0])

    def test_alignment_is_by_id_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "p.jsonl"
            a, b = {"id": "a", "hyp": "x"}, {"id": "b", "hyp": "y"}
            p.write_text(json.dumps(b) + "\n" + json.dumps(a))
            self.assertEqual(aligned([a, b], p), [a, b])
            with self.assertRaises(ValueError):
                aligned([b], p)
            p.write_text(json.dumps(a) + "\n" + json.dumps(a))
            with self.assertRaises(ValueError):
                read(p)

    def test_stereo_and_sample_rate_are_converted_before_recognition(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "audio.wav"
            sf.write(p, np.zeros((8000, 2)), 8000)
            x = load_audio(p)
            self.assertEqual(x.shape, (16000,))
            self.assertTrue(np.all(x == 0))
            sf.write(p, np.zeros(0), 16000)
            with self.assertRaises(ValueError):
                load_audio(p)


if __name__ == "__main__":
    unittest.main()
