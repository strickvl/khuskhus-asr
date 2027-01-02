"""Verify candidate alignment and full-window behavior without downloading a model."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    import torch
    from selector_whisper import NAMES, RATE, features
except ModuleNotFoundError as e:
    if e.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the accuracy dependencies for Whisper scoring")
class WhisperTests(unittest.TestCase):
    def test_ineligible_recording_is_neutral_for_every_choice(self):
        proc = Mock()
        model = SimpleNamespace(config=SimpleNamespace(max_target_positions=6))
        args = (["एक", "दुई"], [2, 3, 4, 5], 2, False)
        neutral = [[0.] * len(NAMES)] * 2
        self.assertEqual(features(model, proc, range(RATE * 30 + 1), *args), (neutral, "audio_over_30s"))
        proc.tokenizer.assert_not_called()
        proc.tokenizer.return_value = {"input_ids": [[9], [10, 11, 12]]}
        self.assertEqual(features(model, proc, range(RATE), *args), (neutral, "decoder_over_context"))
        proc.assert_not_called()
        self.assertEqual(features(model, proc, range(RATE), [], [], 2, False), ([], "no_candidates"))

    def test_batched_alternatives_match_full_forward_with_shared_pad_and_eos(self):
        try:
            from transformers import WhisperConfig, WhisperForConditionalGeneration
        except ModuleNotFoundError as e:
            if e.name != "transformers":
                raise
            self.skipTest("Requires transformers")
        cfg = WhisperConfig(
            vocab_size=32, num_mel_bins=8, d_model=16, max_source_positions=8, max_target_positions=7,
            encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=32,
            decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=32,
            pad_token_id=1, eos_token_id=1, decoder_start_token_id=2, bos_token_id=1,
        )
        model = WhisperForConditionalGeneration(cfg).eval()
        mel = torch.randn(1, 8, 16)
        proc = Mock(return_value=SimpleNamespace(input_features=mel))
        prefix = [2, 3, 4, 5]
        tokens = [[], [6, 9, 10], [11]]
        proc.tokenizer.return_value = {"input_ids": tokens}
        proc.tokenizer.eos_token_id = 1
        values, reason = features(model, proc, range(RATE * 30), ["", "१२ ABC।", "एक"], prefix, 2, True)
        proc.tokenizer.assert_called_once_with(["", "१२ abc", "एक"], add_special_tokens=False, truncation=False)
        self.assertIsNone(reason)
        # Independently score the next token after each prefix, including the final EOS.
        with torch.no_grad():
            for row, actual in zip(tokens, values, strict=True):
                scores = []
                history = prefix.copy()
                for token in row + [1]:
                    logits = model(input_features=mel, decoder_input_ids=torch.tensor([history])).logits
                    scores.append(logits[0, -1].log_softmax(-1)[token].item())
                    history.append(token)
                expected = [sum(scores), len(scores), sum(scores) / len(scores), min(scores), scores[-1]]
                torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))
