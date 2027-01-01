"""Check LTDI scoring without downloading or inspecting any benchmark text."""
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import ltdi


class LTDITests(unittest.TestCase):
    def test_bracketed_latin_glosses_only_and_literal_first_match(self):
        clean, glosses = ltdi.remove_glosses("नाम（Café 23） र (नेपाली) (१२) (X भारत)")
        self.assertEqual(clean, "नाम र (नेपाली) (१२) (X भारत)")
        self.assertEqual(glosses, ["café 23"])
        self.assertEqual(ltdi.hypothesis("नाम CAFE\u0301 23 र café 23", glosses), "नाम र café 23")
        self.assertEqual(ltdi.hypothesis("CATALOG cat", ["cat"]), "alog cat")
        self.assertEqual(ltdi.normalize("क्‍ष, Ａ २ 2 Straße"), "क्ष a २ 2 straße")

    def test_weighted_capped_wer_cer_without_spaces_and_empty_hypotheses(self):
        subset = [("a", "cat cat", [], True), ("b", "dog", [], True),
                  ("c", "1", [], False), ("d", "काल", [], True)]
        hyps = {"a": "cats cat", "b": "dog dog dog dog", "c": "१", "d": ""}
        scores = ltdi.score(subset, hyps)
        self.assertEqual(scores["wer"], 80.0)  # 4 errors / 5 words
        self.assertEqual(scores["error_rate_uncapped"], 120.0)
        self.assertEqual(scores["cer"], 61.54)  # 8 errors / 13 code points
        self.assertEqual(scores["error_rate_digit_free"], 75.0)
        self.assertEqual(scores["empty"], 1)
        self.assertEqual(scores["n_capped_clips"], 1)

    def test_incomplete_duplicate_and_invalid_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "p.jsonl"
            for entries in [[("a", "")], [("a", ""), ("a", "b")], [("a", ""), ("b", None)],
                            [("a", ""), ("z", "")]]:
                path.write_text("".join(json.dumps({"id": key, "hyp": text}) + "\n" for key, text in entries))
                with self.assertRaises(ValueError):
                    ltdi.predictions(path, {"a", "b"})

    def test_bootstrap_resamples_clips_and_recomputes_the_corpus_ratio(self):
        # With seed 42 the low endpoint has three long clips and two errors in
        # 302 words. The high endpoint has five short clips and five errors.
        self.assertEqual(ltdi.half_width([(0, 100)] + [(1, 1)] * 4), 49.67)

    def test_raw_tsv_order_and_inclusive_cap_with_shuffled_frozen_predictions(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            tsv = root / "data/raw/fleurs/test.tsv"
            pred = root / "data/preds/frozen/test_fleurs.jsonl"
            out = root / "report.json"
            tsv.parent.mkdir(parents=True)
            pred.parent.mkdir(parents=True)
            refs, hyps = [], []
            for i in range(726):
                raw = "नाम (N)" if i < 7 else "नाम" if i < 262 else "२"
                # The last included clip crosses 3,600 seconds.
                samples = 187200 if i == 333 else 172800
                refs.append(f"{i}\t{i}.wav\t{raw}\tignored\t-\t{samples}\t-\n")
                hyp = raw if i < 334 else "outside the subset"
                hyps.append(json.dumps({"id": f"fleurs_{i}", "hyp": hyp}) + "\n")
            tsv.write_text("".join(refs))
            pred.write_text("".join(reversed(hyps)))
            digest = hashlib.sha256(pred.read_bytes()).hexdigest()
            with (
                patch.object(ltdi, "ROOT", root),
                patch.object(ltdi, "TEST_SHA", hashlib.sha256(tsv.read_bytes()).hexdigest()),
                patch("sys.argv", ["ltdi.py", "frozen", "--out", str(out)]),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                ltdi.main()
                tsv.write_text("changed")
                with self.assertRaisesRegex(ValueError, "pinned"):
                    ltdi.test_references()
            report = json.loads(out.read_text())
            self.assertEqual(report["n_utterances"], 334)
            self.assertEqual(report["duration_sec"], 3608.1)
            self.assertEqual(report["n_glossed_clips"], 7)
            self.assertEqual(report["n_digit_free"], 262)
            self.assertEqual(report["results"]["frozen"]["wer"], 0)
            self.assertEqual(report["results"]["frozen"]["predictions_sha256"], digest)
            self.assertEqual(hashlib.sha256(pred.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
