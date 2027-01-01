"""Small CPU checks for the optional multiview beam decoder."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    from char_fusion import CharacterFusion, OriginalSpeedPrior
    from language_model import LanguageModel, TransformerLM
    from omni import ViewConsensus, audio_views, decode_batch, verify_base
    from omni_audio import pack
except ModuleNotFoundError as e:
    if e.name not in {"torch", "peft", "transformers"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the training dependencies for the accuracy track")
class ViewTests(unittest.TestCase):
    def test_pinned_inventory_checks_processor_as_well_as_weights(self):
        with tempfile.TemporaryDirectory() as work:
            inventory = Path(work) / "manifest"
            model = Path(work) / "model"
            model.mkdir()
            files = ("model.safetensors", "tokenizer.json")
            for name in files:
                (model / name).write_text(name)
            inventory.write_text("".join(f"{hashlib.sha256(x.encode()).hexdigest()}  data/raw/{x}\n" for x in files))
            verify_base(model, inventory)
            (model / "tokenizer.json").write_text("different")
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                verify_base(model, inventory)
            (model / "generation_config.json").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "inventory"):
                verify_base(model, inventory)

    def test_character_prior_ignores_audio_and_tracks_reordered_beams(self):
        torch.manual_seed(52)
        lm = LanguageModel(7, 16).eval()
        mapping = torch.tensor([3, 5, 6, 4, 2])
        proc = CharacterFusion(2, lm, mapping, 1, .3)
        prompts = torch.tensor([[34, 555, 3, 2], [12, 41, 2, 1], [1, 21, 3, 2]])
        acoustic = torch.randn(3, 5).log_softmax(-1)
        with torch.no_grad():
            for n in (2, 3, 4):
                ids = prompts[[1, 0, 2], :n]
                result = proc(ids, acoustic)
                for i, row in enumerate(ids):
                    chars = torch.tensor([[1, *mapping[row[2:]].tolist(), 2]])
                    next_score = lm(chars)[0, -1].log_softmax(-1)
                    expected = acoustic[i] + .3 * next_score[mapping]
                    torch.testing.assert_close(result[i], expected)

    def test_character_transformer_uses_the_last_non_punctuation_position(self):
        torch.manual_seed(19)
        lm = TransformerLM(12, 64).eval()
        mapping = torch.tensor([4, -1, 6, 5, 2])
        proc = CharacterFusion(1, lm, mapping, 1, .2, 1.1)
        prompts = torch.tensor([[52, 1, 1, 1], [41, 0, 1, 3], [26, 2, 0, 3]])
        acoustic = torch.randn(3, 5).log_softmax(-1)
        with torch.no_grad():
            for length in (1, 3, 4):
                ids = prompts[[1, 0, 2], :length]
                result = proc(ids, acoustic)
                for i, row in enumerate(ids):
                    chars = [c for c in mapping[row[1:]].tolist() if c >= 0]
                    next_score = lm(torch.tensor([[1, *chars, 2]]))[0, -1].log_softmax(-1)
                    bonus = (next_score[mapping] + 1.1).masked_fill(mapping.lt(0), 0)
                    torch.testing.assert_close(result[i], acoustic[i] + .2 * bonus)

    def test_punctuation_neither_changes_the_lstm_history_nor_receives_a_bonus(self):
        torch.manual_seed(7)
        lm = LanguageModel(7, 16).eval()
        mapping = torch.tensor([4, -1, 6, 5, 2])
        proc = CharacterFusion(1, lm, mapping, 1, .2, 1.1)
        ids = torch.tensor([[19, 0, 1, 3, 1], [4, 1, 1, 1, 1]])
        acoustic = torch.randn(2, 5).log_softmax(-1)
        with torch.no_grad():
            result = proc(ids, acoustic)
            for i, chars in enumerate(([1, 4, 5, 2], [1, 2])):
                expected = lm(torch.tensor([chars]))[0, -1].log_softmax(-1)
                self.assertEqual(result[i, 1], acoustic[i, 1])
                active = mapping >= 0
                torch.testing.assert_close(result[i, active], acoustic[i, active] + .2 * (expected[mapping[active]] + 1.1))

    def test_acoustic_batch_respects_padded_duration_and_keeps_long_files(self):
        examples = [dict(duration=seconds) for seconds in (24, 6, 3, 5, 39.9, 15, 14)]
        batches = list(pack(examples, 3, 28.))
        self.assertEqual([[r["duration"] for r in b] for b in batches], [[3, 5, 6], [14], [15], [24], [39.9]])

    def test_pooling_never_mixes_recordings_or_different_beams(self):
        scores = torch.randn(2, 3, 4, 17)
        pooled = ViewConsensus(3, 4)(None, scores.flatten(0, 2)).reshape_as(scores)
        for group in range(2):
            for beam in range(4):
                expected = scores[group, :, beam].mean(0).log_softmax(-1)
                for view in range(3):
                    torch.testing.assert_close(pooled[group, view, beam], expected)

    def test_view_speeds(self):
        waveform = np.zeros(16000, dtype=np.float32)
        original, slower, faster = audio_views(waveform, 3)
        self.assertIs(original, waveform)
        self.assertAlmostEqual(len(slower), 16000 / .95, delta=1)
        self.assertAlmostEqual(len(faster), 16000 / 1.05, delta=1)
        for n in (608001, 638400, 640000):
            wave = np.zeros(n, dtype=np.float32)
            self.assertTrue(n <= len(audio_views(wave, 3)[1]) <= 640000)

    def test_return_one_transcript_per_recording_and_fail_if_views_split(self):
        class FakeInput(dict):
            input_ids = torch.ones(6, 3, dtype=torch.int64)

        out = torch.tensor([[1, 1, 1, i, 2] for i in [3]*3 + [4]*3])
        model = SimpleNamespace(generate=lambda **kw: out)
        processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2),
                                    decode=lambda ids, **kw: [str(x[0].item()) for x in ids])
        result = decode_batch(model, processor, FakeInput(), 1, False, 1., 3)
        self.assertEqual([x[0]["text"] for x in result], ["3", "4"])
        out[2, 3] = 9
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            decode_batch(model, processor, FakeInput(), 1, False, 1., 3)

    def test_independent_speeds_do_not_mix_recordings(self):
        class Inputs(dict):
            input_ids = torch.ones(6, 3, dtype=torch.int64)
            attention_mask = torch.ones_like(input_ids)

        # 2 recordings, each at 3 speeds, with 2 beams at every speed.
        digits = [3, 5, 5, 6, 3, 5, 8, 7, 7, 6, 7, 9]
        out = SimpleNamespace(sequences=torch.tensor([[1, 1, 1, i, 2] for i in digits]),
                              beam_indices=torch.ones(12, 2, dtype=torch.int64),
                              sequences_scores=torch.full((12,), -0.5))
        model = SimpleNamespace(generate=lambda **kw: out)
        processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2),
                                    decode=lambda ids, **kw: [str(x[0].item()) for x in ids])
        result = decode_batch(model, processor, Inputs(encoded=True), 2, True, 1., 3, pool=True)
        self.assertEqual([x[0]["text"] for x in result], ["5", "7"])
        self.assertEqual([len(x) for x in result], [6, 6])

    def test_only_the_original_speed_uses_the_prior_for_each_recording(self):
        scores = torch.randn(12, 4)
        original = scores.clone()
        ids = torch.arange(12).reshape(12, 1)
        proc = OriginalSpeedPrior(lambda prefix, logits: logits + prefix + 1, 3, 2)
        changed = proc(ids, scores)
        expected = scores.clone()
        for i in (0, 1, 6, 7):
            expected[i] += i + 1
        torch.testing.assert_close(changed, expected)
        torch.testing.assert_close(scores, original)


if __name__ == "__main__":
    unittest.main()
