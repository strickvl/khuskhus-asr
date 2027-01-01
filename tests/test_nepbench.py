"""Preserve both independent scoring tracks and their script-sensitive metric."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import freeze
import nepbench


class NepbenchTests(unittest.TestCase):
    def test_read_track_uses_the_right_recording_for_repeated_prompts(self):
        with tempfile.TemporaryDirectory() as work:
            refs, rows, items = [], [], []
            for i, contents in enumerate((b"first", b"second")):
                audio = Path(work) / f"{i}.wav"
                audio.write_bytes(contents)
                refs.append(dict(filename=audio.name, group="fleurs_8", duration=1, text="घर ", audio=str(audio)))
                rows.append(dict(path=audio.name, id=8, transcription="घर ", audio={"bytes": contents}))
                items.append(dict(id=f"fleurs_ne/test_8_{i}", source_row=i, duration_sec=1, reference="घर"))
            project = nepbench.fleurs_indices
            self.assertEqual(project(refs[::-1], items, rows), [1, 0])
            self.assertEqual(project(refs, items[::-1], rows), [1, 0])
            with self.assertRaisesRegex(ValueError, "Repeated"):
                project(refs, items[:1]*2, rows)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                project(refs, items, rows[:1])
            rows[1]["audio"]["bytes"] = b"first"
            with self.assertRaisesRegex(ValueError, "differs"):
                project(refs, items, rows)

    def test_digits_and_joiners_fold_but_transliteration_does_not(self):
        text = "Wi\u200bFi\u200d नेपाली।१२३॥ A/B॰ཀ"
        self.assertEqual(nepbench.normalize_v0(text), "wifi नेपाली 123 a b")
        self.assertNotEqual(nepbench.normalize_v0("server"), nepbench.normalize_v0("सर्भर"))

    def test_latin_recall_matches_counts_within_each_clip(self):
        refs = [{"id": "a", "text": "B2B server server २"}, {"id": "b", "text": "घर"}]
        preds = [{"id": "b", "hyp": "घर server"}, {"id": "a", "hyp": "b2b server 2"}]
        row = nepbench.metrics(refs, preds)
        self.assertEqual(row["en_tokens"], 3)
        self.assertEqual(row["en_token_recall"], 2/3)
        self.assertEqual(row["wer"], 2/5)
        for bad in (preds[:1], preds[:1]*2, preds + [preds[0]]):
            with self.assertRaisesRegex(ValueError, "complete set"):
                nepbench.metrics(refs, bad)

    def test_silence_and_spaces_count(self):
        row = nepbench.metrics([{"id": "a", "text": "hi २"}], [{"id": "a", "hyp": ""}])
        self.assertEqual(row["empty_rate"], 1.)
        self.assertEqual(row["wer_ci95"], [1., 1.])
        self.assertEqual(row["en_token_recall"], 0.)
        joined = nepbench.metrics([{"id": "a", "text": "a b"}], [{"id": "a", "hyp": "ab"}])
        self.assertEqual(joined["cer"], 1/3)

    def test_optional_diagnostic_is_locked_separately_from_training(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            with (patch.object(freeze, "DEV", folder / "dev.jsonl"),
                  patch.object(freeze, "holdout_hashes", side_effect=lambda: {"dev": "x"})):
                self.assertEqual(freeze.evaluation_hashes(), {"dev": "x"})
                extra = folder / (nepbench.NAME + ".jsonl")
                extra.write_text("first")
                locked = freeze.evaluation_hashes()
                self.assertIn(nepbench.NAME, locked)
                self.assertEqual(freeze.holdout_hashes(), {"dev": "x"})
                extra.write_text("changed")
                self.assertNotEqual(locked, freeze.evaluation_hashes())


if __name__ == "__main__":
    unittest.main()
