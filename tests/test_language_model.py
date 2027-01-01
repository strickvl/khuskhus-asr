"""Small CPU checks for the text models used to rerank complete transcripts."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    import transformers  # noqa: F401
    from language_model import build, calibrate, choices, nll, selected_text
except ModuleNotFoundError as e:
    if e.name not in {"torch", "transformers"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the training dependencies for language model tests")
class TextScores(unittest.TestCase):
    def test_padding_and_causality(self):
        for kind in ("lstm", "transformer"):
            with self.subTest(kind=kind), torch.inference_mode():
                torch.manual_seed(23)
                model = build(kind, 12, 64).eval()
                values = torch.tensor([[1, 4, 5, 6, 2], [1, 4, 5, 2, 0]])
                loss = nll(model, values)
                self.assertEqual(loss[1, 3].item(), 0.)
                self.assertTrue(torch.isfinite(loss).all())
                torch.testing.assert_close(loss[0, :2], loss[1, :2])
                torch.testing.assert_close(loss[1, :3], nll(model, values[1:, :-1])[0])

    def test_transformer_onnx_scores_including_the_longest_window(self):
        import onnxruntime as ort
        from transformer_graph import convert_transformer

        torch.manual_seed(47)
        model = build("transformer", 32, 64).half().float().eval()
        graph = convert_transformer(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        for n, length in [(3, 5), (1, 321)]:
            x = torch.randint(1, 32, (n, length))
            feeds = {"ids": x[:, :-1].numpy(), "targets": x[:, 1:].numpy()}
            scores = session.run(["scores"], feeds)[0]
            with torch.no_grad():
                np.testing.assert_allclose(scores, -nll(model, x).numpy(), rtol=2e-6, atol=1e-5)

    def test_rerank_within_recording(self):
        rec = [{"nbest": [{}, {}]}, {"nbest": [{}, {}, {}]}]
        feats = np.array([[-1,-12,3], [-2,-4,2], [-3,-7,4], [-4,-10,5], [-5,-4,9]])
        self.assertEqual(choices(rec, feats, 0., 0.).tolist(), [0, 2])
        self.assertEqual(choices(rec, feats, .5, 1.).tolist(), [1, 4])

    def test_rerank_excludes_incomplete_beams_and_rejects_nonfinite_scores(self):
        opts = [{"text": "first", "truncated": False}, {"text": "second", "truncated": True}]
        feats = np.array([[-1., -8., 2.], [-2., -2., 2.]])
        winner, = choices([{"nbest": opts}], feats, 1., 0.)
        self.assertEqual(selected_text(opts[winner]), "first")
        with self.assertRaisesRegex(ValueError, "token limit"):
            selected_text(opts[1])
        with self.assertRaisesRegex(ValueError, "token limit"):
            choices([{"nbest": [opts[0]]}, {"nbest": [opts[1]]}], feats, 1., 0.)
        failed = [{"nbest": [opts[1]]}, {"nbest": [opts[0]]}]
        self.assertEqual(choices(failed, feats, 1., 0., abstain=True).tolist(), [-1, 1])
        feats[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            choices([{"nbest": opts}], feats, 1., 0.)

    def test_cv_keeps_all_recordings_of_the_same_sentence_together(self):
        refs = [{"group": str(i)} for i in [0, 0, 1, 2, 3, 4]]
        rec = [{"nbest": [{}, {}]} for _ in refs]
        # Only the two readings of prompt 0 distinguish these settings. Their
        # held-out fold breaks the tie in favor of the original acoustic score.
        feats = np.tile([[-1., -10., 3.], [-2., -2., 3.]], (6, 1))
        counts = np.asarray([[err, 10, err * 2, 20] for err in [1, 0, 1, 0] + [0, 0] * 4])
        (scale, _), fitted, cross = calibrate(refs, rec, feats, counts)
        self.assertGreater(scale, 0)
        self.assertEqual(fitted["word_errors"], 0)
        self.assertEqual(cross["word_errors"], 2)


if __name__ == "__main__":
    unittest.main()
