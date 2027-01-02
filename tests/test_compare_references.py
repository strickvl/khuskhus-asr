"""Check the external file join and the effect of using a second set of references."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_references import SELECTOR, align, evaluate, matched_audio


class ReferenceTests(unittest.TestCase):
    def test_recordings_join_by_filename_even_with_repeated_text(self):
        refs = [{"filename": name, "text": "same words", "duration": 3.4} for name in ("b", "a", "c")]
        rows = [{"fleurs_file": name, "id": i, "duration_s": 3.4} for i, name in enumerate(("a", "b"))]
        self.assertEqual(align(refs, rows), [1, 0])
        for bad in ({"id": 1}, {"fleurs_file": "b"}, {"fleurs_file": "z"}, {"duration_s": 3.41}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                align(refs, [{**rows[0], **bad}, rows[1]])

    def test_one_pcm_sample_is_enough_to_reject_a_match(self):
        data = np.array([-1., -.5, .5, 1.], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "original.wav"
            sf.write(path, data, 16000, subtype="FLOAT")
            for last in (32767, 32766):
                audio = io.BytesIO()
                pcm = np.array([-32767, -16383, 16383, last], dtype=np.int16)
                sf.write(audio, pcm, 16000, format="WAV", subtype="PCM_16")
                if last == 32767:
                    self.assertEqual(matched_audio(path, audio.getvalue()), len(pcm))
                else:
                    with self.assertRaises(ValueError):
                        matched_audio(path, audio.getvalue())

    def test_labels_can_change_the_preferred_system_without_new_predictions(self):
        refs = [{"group": "one"}, {"group": "one"}]
        outputs = {
            SELECTOR: ["फोन", ""], "khuskhus-accuracy": ["phone", ""],
            "sravaani_zeroshot": ["फोन", ""], "indicconformer_zeroshot": ["फोन", ""],
            "khuskhus-lm": ["फोन", ""], "khuskhus": ["फोन", ""],
        }
        original = evaluate(refs, ["फोन", "फोन"], outputs)
        mixed = evaluate(refs, ["Phone", "Phone"], outputs)
        key = SELECTOR + "_minus_khuskhus-accuracy"
        self.assertEqual(original["results"][SELECTOR]["empty"], 1)
        self.assertEqual(original["paired_by_prompt"][key]["groups"], 1)
        self.assertEqual(original["paired_by_prompt"][key]["delta_wer_pp"], -50.)
        self.assertEqual(mixed["paired_by_prompt"][key]["delta_wer_pp"], 50.)


if __name__ == "__main__":
    unittest.main()
