"""The selector sees complete options, accumulated votes and training-only preferences."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from selector import Clip, Dataset, comparisons, fit, fit_risk, folds, predict
from selector_features import complete, inputs
from selector_gemma import summarize
from view_pool import pool_views


def example(speaker: str, *, held: bool = False) -> Clip:
    ref = {"group": speaker, "source": "fleurs"}
    if not held:
        ref["parent_pcm_sha256"] = "example"
    return Clip(ref, ["अ", "आ", "इ"], np.array([[0., 0.], [1., -1.], [2., -2.]]),
                np.array([[0, 3, 0, 6], [1, 3, 1, 6], [2, 3, 2, 6]]))


class SelectorTests(unittest.TestCase):
    def test_equivalent_spellings_and_truncated_view(self):
        def candidate(text, truncated=False):
            return {"score": 0.0, "text": text, "truncated": truncated}

        options = pool_views([
            [candidate("२।"), candidate("2")],
            [candidate("३"), candidate("२")],
            [candidate("थप", True), candidate("४", True)],
        ])
        self.assertEqual(list(complete(options)), ["2", "3"])
        self.assertEqual(complete(options)["2"]["text"], "२।")
        lm = np.array([[-2., 2.], [-1., 2.]])
        values = inputs(options, lm, lm, {"scale": 0.8, "bonus": 2})
        np.testing.assert_allclose(np.exp(values["pooled"]), [0.75, 0.25])
        np.testing.assert_array_equal(values["support"], [2, 1])
        np.testing.assert_array_equal(values["realizations"], [3, 1])
        np.testing.assert_allclose(values["baseline"], np.log([.75, .25]) + [.8 * 2, .8 * 3])

    def test_pairs_have_one_unit_of_weight_per_utterance(self):
        data = Dataset([example("a"), example("b")], ["baseline", "cue"])
        data.clips[1].edits[:, 0] = [1, 1, 2]
        differences, weights = comparisons(data, focus=0.5)
        self.assertTrue(np.all(differences[:, 1] > 0))
        np.testing.assert_allclose([weights[:3].sum(), weights[3:].sum()], 1.0)

    def test_evaluation_examples_cannot_be_fit(self):
        with self.assertRaisesRegex(ValueError, "training"):
            comparisons(Dataset([example("a", held=True)], ["baseline", "cue"]))

    def test_repeated_prompts_stay_together(self):
        data = Dataset([example(x) for x in "abcdefabc"], ["baseline", "cue"])
        split = folds(data)
        self.assertEqual(len(set(split)), 5)
        np.testing.assert_equal(split[:3], split[-3:])

    def test_local_likelihood_separates_end_of_turn(self):
        np.testing.assert_allclose(summarize([-1., -2., -9., -2., -10.]),
                                   [-14, 4, -3.5, -9, -13, -10, -13, -13])
        np.testing.assert_allclose(summarize([-5.]), [0, 0, 0, 0, 0, -5, 0, 0])
        for invalid in [[], [np.nan], [1.]]:
            with self.assertRaises(ValueError):
                summarize(invalid)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires scipy")
    def test_expected_error_with_unequal_pool_sizes(self):
        train = Dataset([example("a"), example("b")], ["baseline", "cue"])
        clip = train.clips[0]
        clip.alternatives, clip.x, clip.edits = clip.alternatives[:1], clip.x[:1], clip.edits[:1]
        weights = fit_risk(train, ["cue"], penalty=.03)
        self.assertEqual(predict(train, weights), ["अ", "अ"])
        held = Dataset([example("x", held=True)], train.names)
        with self.assertRaisesRegex(ValueError, "training"):
            fit_risk(held, ["cue"], penalty=.03)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires scipy")
    def test_fitting_and_selection_do_not_consult_evaluation_answers(self):
        train = Dataset([example("a")], ["baseline", "cue"])
        weights = fit(train.names, comparisons(train), ["cue"], penalty=0.01, prior=0.5)
        held = Dataset([example("b", held=True)], train.names)
        self.assertEqual(predict(held, {"baseline": 1.}), ["इ"])
        self.assertEqual(predict(held, weights), ["अ"])
        held.clips[0].edits[:, 0] = [2, 1, 0]
        self.assertEqual(predict(held, weights), ["अ"])
