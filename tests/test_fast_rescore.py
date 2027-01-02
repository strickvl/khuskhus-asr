"""Prefix isolation, bounded allocations and equivalence to the original offline scorer."""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fast_rescore import FastRescorer, PrefixChooser, _rewrite, _tree
from nepali import normalize
from rescore import Rescorer, sha256

LM = ROOT / "models/khuskhus-ne-lm"
SPOKEN = ROOT / "models/khuskhus-ne-spoken"
MODEL = ROOT / "models/khuskhus-ne.tzf.gz"


class TreeTests(unittest.TestCase):
    def test_only_ancestors_are_visible(self):
        sentences = [[1, 4, 8, 7, 2], [1, 4, 3, 7, 2], [1, 4, 3, 7, 8, 2], [1, 4, 2]]
        ids, positions, mask, edges = _tree(sentences)
        # Equal token IDs in different branches must keep different histories.
        self.assertNotEqual(edges[0, 3, 1], edges[1, 3, 1])
        self.assertEqual(edges[0, 1, 1], edges[1, 1, 1])
        for i, sentence in enumerate(sentences):
            path = edges[i, :len(sentence)-1, 1]
            np.testing.assert_array_equal(ids[0, path], sentence[:-1])
            np.testing.assert_array_equal(positions[path], np.arange(len(path)))
            np.testing.assert_array_equal(edges[i, :len(path), 2], sentence[1:])
            self.assertFalse(edges[i, len(path):].any())
            for j, node in enumerate(path):
                self.assertEqual(set(np.flatnonzero(mask[node] == 0)), set(path[:j+1]))

    def test_long_sparse_and_excessive_trees_fall_back(self):
        self.assertIsNone(_tree([[1, 10, 2], [1, 11, 2]]))
        self.assertIsNone(_tree([[1] * 258] * 4))
        self.assertIsNone(_tree([[1, 10, 2]] * 65))
        self.assertIsNone(_tree([[1] * 20 + [i] * 30 + [2] for i in range(2, 66)]))
        self.assertIsNotNone(_tree([[1] * 257] * 4))

    def test_unsupported_model_keeps_original_chooser(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            graph = path / "lm.onnx"
            graph.write_bytes(b"not the frozen graph")
            original = Mock(session=SimpleNamespace(_model_path=str(graph)))
            chooser = PrefixChooser(original, path, threads=1)
            self.assertIn("Unsupported", chooser.disabled_reason)
            candidates = [{"text": "नमस्ते", "score": 0.}]
            self.assertIs(chooser.choose(candidates), original.choose.return_value)
            original.choose.assert_called_once_with(candidates)
            self.assertEqual(chooser.counts["stock_graph"], 1)

    def test_margin_replay_and_normalized_duplicates_preserve_first_raw_form(self):
        original = Mock(session=SimpleNamespace(), scale=.5, bonus=2.)
        chooser = PrefixChooser(original, LM, threads=1)
        chooser.session = object()
        candidates = [{"text": "१।", "score": 1.}, {"text": "1", "score": 200.},
                      {"text": "२", "score": 0.}]
        with patch.object(chooser, "_shared", return_value=(np.array([[0., 1.], [0., 1.]]), 1)) as shared:
            self.assertEqual(chooser.choose(candidates), "१।")
            shared.assert_called_once_with(["1", "2"])
            candidates[-1]["score"] = .99999
            self.assertIs(chooser.choose(candidates), original.choose.return_value)
            candidates[-1]["score"] = float("nan")
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                chooser.choose(candidates)
        self.assertEqual(chooser.counts, {"tree": 1, "stock_margin": 1})

    def test_long_windows_preserve_left_context_padding_and_short_rows(self):
        pieces = [[1] + [4] * 560 + [2], [1] + [4] * 560 + [3, 2], [1, 0, 3, 2]]
        pieces.append(pieces[0].copy())
        pieces[-1][217] = 9  # Same continuation as the first row, different context.
        original = Rescorer.__new__(Rescorer)
        original.sp, original.session = Mock(), Mock(_model_path=None)
        original.sp.encode.return_value = pieces

        def score_window(outputs, feed):
            scores = feed["ids"].cumsum(1) + feed["targets"]
            return [scores.astype(np.float32)]

        original.session.run.side_effect = score_window
        original.beam = original.k = 4
        original.fusion, original.scale, original.bonus = [], 1., 0.
        chooser = PrefixChooser(original, LM, threads=1)
        texts = ["एक", "दुई", "तीन", "चार"]
        expected = original.scores(texts)
        original.session.run.reset_mock()
        actual, windows = chooser._shared(texts)
        self.assertEqual(windows, 3)
        np.testing.assert_array_equal(actual, expected)
        batch_sizes = [call.args[1]["ids"].shape[0] for call in original.session.run.call_args_list]
        self.assertEqual(batch_sizes, [3, 3, 3])
        chooser.session = object()
        candidates = [{"text": text, "score": 0.} for text in texts]
        self.assertEqual(chooser.choose(candidates), original.choose(candidates))
        self.assertEqual(chooser.counts, {"windows": 1})


@unittest.skipUnless(
    MODEL.is_file() and all((LM / f).is_file() for f in ("config.json", "lm.onnx", "bpe.model", "trigram.bin"))
    and all(importlib.util.find_spec(lib) for lib in ("onnx", "onnxruntime", "sentencepiece")),
    "requires the local KhusKhus offline bundle and optional ONNX dependencies",
)
class BundleTests(unittest.TestCase):
    @unittest.skipUnless((SPOKEN / "config.json").is_file(), "requires the optional interview scorer")
    def test_interview_prefix_graph_cannot_be_swapped_with_read_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spoken"
            shutil.copytree(SPOKEN, path)
            prefix = path / "lm-prefix.onnx"
            prefix.write_bytes(_rewrite((path / "lm.onnx").read_bytes()))
            chooser = FastRescorer(path, MODEL, threads=1)
            self.assertIsNone(chooser.disabled_reason)
            texts = ["मलाई लाग्छ त्यो कुरा त " + end for end in ("हो", "होइन", "थियो", "छ")]
            scores, _ = chooser._shared([normalize(s) for s in texts])
            self.assertIsNotNone(scores)
            np.testing.assert_allclose(scores, chooser.scores(texts), rtol=2e-6, atol=1e-4)
            prefix.write_bytes(_rewrite((LM / "lm.onnx").read_bytes()))
            with self.assertRaisesRegex(ValueError, "prefix graph"):
                FastRescorer(path, MODEL, threads=1)

    def test_prepared_cache_binds_exact_weights_and_rejects_an_unverified_graph(self):
        from prepare_fast import prepare

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ready"
            prepare(path)
            prepare(path)
            with patch("fast_rescore._rewrite", side_effect=AssertionError("unexpected rebuild")):
                cached = FastRescorer(path, path / "model.tzf", threads=1)
            source = FastRescorer(LM, MODEL, threads=1)
            texts = ["आज बिहान नेपालको राजधानी काठमाडौँमा मौसम " + ending
                     for ending in ("राम्रो छ", "राम्रो थियो", "खराब छ", "चिसो छ")]
            np.testing.assert_array_equal(cached._shared(texts)[0], source._shared(texts)[0])
            with self.assertRaises(ValueError):
                Rescorer(path, MODEL, threads=1)
            prefix = path / "lm-prefix.onnx"
            prefix.write_bytes(b"unexpected graph")
            with self.assertRaisesRegex(ValueError, "prefix graph"):
                FastRescorer(path, path / "model.tzf", threads=1)
            with self.assertRaisesRegex(ValueError, "lm-prefix.onnx"):
                prepare(path)
            self.assertEqual(prefix.read_bytes(), b"unexpected graph")

    def test_real_graph_matches_scores_and_preserves_artifact(self):
        initial = sha256(LM / "lm.onnx")
        chooser = FastRescorer(LM, MODEL, threads=1)
        self.assertIsNone(chooser.disabled_reason)
        texts = ["आज बिहान नेपालको राजधानी काठमाडौँमा मौसम " + ending
                 for ending in ("राम्रो छ", "राम्रो थियो", "खराब छ", "चिसो छ", "न्यानो छ", "राम्रो हुनेछ")]
        fast, windows = chooser._shared([normalize(s) for s in texts])
        self.assertEqual(windows, 1)
        self.assertIsNotNone(fast)
        original = chooser.base.scores(texts)
        np.testing.assert_array_equal(fast[:, 1], original[:, 1])
        np.testing.assert_allclose(fast[:, 0], original[:, 0], rtol=2e-6, atol=1e-4)
        candidates = [{"text": s, "score": -.1 * i} for i, s in enumerate(texts)]
        self.assertEqual(chooser.choose(candidates), chooser.base.choose(candidates))
        self.assertEqual(chooser.counts["tree"], 1)
        self.assertEqual(sha256(LM / "lm.onnx"), initial)
