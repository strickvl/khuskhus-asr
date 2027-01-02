"""Word boundary scores from synthetic text, without audio, labels or downloads."""
import contextlib
import importlib.util
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rescore import sha256
from view_pool import pool_views

try:
    import selector_spacing as spacing
    import torch
except ModuleNotFoundError as e:
    if e.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the accuracy dependencies for word boundary scoring")
class SpacingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_only_internal_gaps_and_no_spacing_in_input(self):
        raw = np.array([[1, 5, 4, 6, 4, 7, 2], [1, 5, 6, 7, 2, 0, 0], [1, 5, 2, 0, 0, 0, 0]])
        x, y, valid = spacing.compact(raw, "cpu")
        self.assertEqual(x.tolist(), [[1, 5, 6, 7, 2], [1, 5, 6, 7, 2], [1, 5, 2, 0, 0]])
        self.assertEqual(y.tolist(), [[0, 1, 1, 0, 0], [0] * 5, [0] * 5])
        self.assertEqual(valid.tolist(), [[0, 1, 1, 0, 0], [0, 1, 1, 0, 0], [0] * 5])
        logits = torch.tensor([[10., math.log(3), -math.log(3), 10., 10.]] * 3)
        scores = spacing.summarize(logits, y, valid)
        row = dict(zip(spacing.NAMES, scores[0].tolist(), strict=True))
        self.assertAlmostEqual(row["space_logp"], math.log(.75 * .25), places=6)
        self.assertAlmostEqual(row["space_rate"], math.log(.75 * .25) / 2, places=6)
        self.assertAlmostEqual(row["space_gap"], -math.log(3), places=6)
        self.assertAlmostEqual(row["space_worst"], math.log(.25), places=6)
        self.assertEqual(row["space_disagree"], 1)
        self.assertEqual(row["space_count"], 2)
        self.assertEqual(scores[2].tolist(), [0.] * len(spacing.NAMES))

    def test_independent_of_other_candidates_and_padding(self):
        model = spacing.BoundaryModel(8, 8).eval()
        vocab = {"क": 5, "ख": 6, "२": 7}
        texts = ["क ख२।", "क ख2", "", "क", "कख" * 25, "क खअउ"]
        batch = spacing.features(model, vocab, texts, "cpu")
        singles = [spacing.features(model, vocab, [s], "cpu")[0] for s in texts]
        np.testing.assert_allclose(singles, batch, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(batch[0], batch[1])
        np.testing.assert_equal(batch[2:4], np.zeros((2, len(spacing.NAMES))))
        self.assertEqual(spacing.features(model, vocab, [], "cpu"), [])

    def test_split_is_seeded_disjoint_and_without_replacement(self):
        bounds = np.arange(0, 110, 10)
        train, valid = spacing.split(bounds, 3, 10, 2, 123)
        expected = np.concatenate(train + valid)
        np.testing.assert_array_equal(np.sort(expected), np.arange(10))
        a, b = spacing.split(bounds, 3, 10, 2, 123)
        np.testing.assert_array_equal(np.concatenate(a + b), expected)

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "requires sentencepiece")
    def test_train_and_score_from_checkpoint_without_training_files_or_references(self):
        import sentencepiece as spm

        with tempfile.TemporaryDirectory() as work, contextlib.chdir(work):
            data = spacing.DATA
            data.mkdir(parents=True)
            lines = [" ".join(s) for s in itertools.permutations("कखग")]
            spm.SentencePieceTrainer.Train(
                sentence_iterator=iter(lines), model_prefix=str(data / "bpe"), model_type="char",
                vocab_size=32, hard_vocab_limit=False, add_dummy_prefix=False, pad_id=0,
                bos_id=1, eos_id=2, unk_id=3, normalization_rule_name="identity", minloglevel=2,
            )
            tok = spm.SentencePieceProcessor(model_file=str(data / "bpe.model"))
            seqs = tok.encode(lines, add_bos=True, add_eos=True)
            np.concatenate(seqs).astype(np.uint16).tofile(data / "tokens.bin")
            np.save(data / "bounds.npy", np.cumsum([0, *map(len, seqs)]))
            with patch.object(sys, "argv", ["spacing", "train", "--device", "cpu", "--width", "8",
                                            "--steps", "2", "--valid", "2", "--batch", "2"]):
                spacing.main()
            data.rename(data.with_name("unavailable"))
            model = spacing.WORK / "spacing.pt"

            # A manifest with IDs alone is sufficient. No reference column is present.
            manifest = Path("clips.jsonl")
            manifest.write_text('{"id":"clip"}\n')
            settings = spacing.ROOT / "settings.json"
            settings.parent.mkdir(parents=True)
            cfg = {"beam": 4, "k": 12, "recognizer": {}, "asr_sha256": "test"}
            settings.write_text(json.dumps(cfg))
            Path("results").mkdir()
            Path("results/selection.json").write_text(json.dumps({
                "files": {str(settings): {"sha256": sha256(settings)}}
            }))
            choices = ["क खग।", "क खग", "कखग", "ग"]
            view = [{"text": s, "score": -i, "truncated": i == 3} for i, s in enumerate(choices)]
            pool = Path("nbest.jsonl")
            pool.write_text(json.dumps({"id": "clip", "hyp": "", "nbest": pool_views([view] * 3)}))
            pool.with_suffix(".meta.json").write_text(json.dumps({
                **cfg, "settings": cfg["recognizer"], "manifest_sha256": sha256(manifest),
                "nbest_sha256": sha256(pool),
            }))
            out = spacing.WORK / "spacing" / "clips.jsonl"
            with patch.object(sys, "argv", ["spacing", "score", "--manifest", str(manifest),
                                            "--nbest", str(pool), "--out", str(out)]):
                spacing.main()
            meta = json.loads(out.with_suffix(".meta.json").read_text())
            self.assertEqual(meta["model_sha256"], sha256(model))
            self.assertEqual(meta["features_sha256"], sha256(out))
            row = json.loads(out.read_text())
            self.assertEqual(row["id"], "clip")
            self.assertEqual([x[meta["names"].index("space_count")] for x in row["features"]], [1, 0])


if __name__ == "__main__":
    unittest.main()
