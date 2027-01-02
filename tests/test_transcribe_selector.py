"""Check the frozen ranking and ordered multi-GPU delivery without loading weights."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from nepali import training_text
    from transcribe_selector import Selector, emit, parallel, select, verify_search
    from view_pool import pool_views
except ModuleNotFoundError as e:
    if e.name not in {"torch", "sentencepiece"}:
        raise
    parallel = None


def fake_worker(args, rank, sender):
    with sender:
        for i in range(rank, len(args.audio), args.gpus):
            if args.failure == "missing" and i == 1:
                return
            sender.send((i + (args.failure == "order"), {"text": args.audio[i]}))


@unittest.skipIf(parallel is None, "Install the accuracy dependencies")
class SelectorCliTests(unittest.TestCase):
    def test_inventory_must_match_the_frozen_recognizer(self):
        digest = json.loads(Path("results/selection.json").read_text())["decoder_hashes"]["configs/omni.sha256"]
        verify_search({"base_inventory_sha256": digest})
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify_search({"base_inventory_sha256": "0" * 64})

    def test_control_removal_can_expose_a_new_combining_pair(self):
        raw = "a\u200d\u0301"
        self.assertNotEqual(training_text(raw), "á")
        options = pool_views([[{"text": "नेपाल", "score": -1., "truncated": False},
                               {"text": raw, "score": -2., "truncated": False}]] * 3)
        chooser = Selector.__new__(Selector)
        chooser.encoder = None
        chooser.cfg = {"beam": 2, "scale": .8, "bonus": 2.}
        chooser.weights = {"baseline": 1., "style_char": 1., "style_bpe": 1., "ctc_logp": .1}
        chooser.models = [(None, None)] * 4

        def language(model, tokenizer, texts, device):
            return np.array([[2. if training_text(s) == "á" else 0., 1.] for s in texts])

        with (patch("transcribe_selector.decode", return_value=()),
              patch("transcribe_selector.features", return_value=([[0.], [0.]], False)),
              patch("transcribe_selector.score_texts", side_effect=language)):
            self.assertEqual(chooser.choose(options, np.zeros(400, np.float32))["text"], raw)

    def test_repeated_phrases_are_flagged_without_dropping_words(self):
        phrase = "यो मेरो नेपाली भाषा"
        row = {"text": " ".join([phrase] * 5)}
        out, warnings = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(warnings):
            emit(7, row, False)
            emit(8, row, True)
            emit(9, {"text": phrase}, True)
        text, repeated, normal = out.getvalue().splitlines()
        self.assertEqual(text, row["text"])
        self.assertEqual(json.loads(repeated), {**row, "repeated_phrase": True})
        self.assertFalse(json.loads(normal)["repeated_phrase"])
        self.assertIn("recording 7", warnings.getvalue())
        self.assertNotIn(phrase, warnings.getvalue())

    def test_derives_style_from_differences_in_language_scores(self):
        choices = [{"text": "पहिलो", "score": -3.}, {"text": "दोस्रो", "score": -4.}]
        weights = {"baseline": 1., "style_bpe": .5, "style_char": .25, "ctc_logp": .1}
        bpe = np.array([[-10., 4], [-8., 3]])
        char = np.array([[-21., 10], [-31., 12]])

        def rank(ctc):
            return select(choices, {"scale": .8, "bonus": 2.}, weights, bpe, char,
                          bpe + [[0, 0], [1., 0]], char + [[0, 0], [1., 0]], np.array(ctc))

        self.assertEqual(rank([0., 0.]), "पहिलो")
        self.assertEqual(rank([-13., -10.]), "दोस्रो")
        with self.assertRaises(ValueError):
            rank([np.nan, 0.])

    def test_two_workers_preserve_input_order_and_duplicates(self):
        args = SimpleNamespace(audio=["a", "ख", "c", "a", "d"], gpus=2, failure=None)
        self.assertEqual([r["text"] for r in parallel(args, fake_worker)], args.audio)

    def test_missing_and_misordered_outputs_abort(self):
        for error in ("missing", "order"):
            args = SimpleNamespace(audio=["a", "b", "c"], gpus=2, failure=error)
            with self.assertRaises(RuntimeError):
                list(parallel(args, fake_worker))


if __name__ == "__main__":
    unittest.main()
