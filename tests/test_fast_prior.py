"""Check all beam outputs and character logits across repeated recordings."""
import sys
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import fast_prior
    import torch
    from beam_cache import BeamCache
    from char_fusion import CharacterFusion, OriginalSpeedPrior
    from fast_beam_cache import fast_beams
    from fast_prior import MAX_PREFIX, FastPrior, _character_logits, _MaskedModel
    from language_model import TransformerLM
    from transformers import OmniASRConfig, OmniASRForConditionalGeneration
except ModuleNotFoundError as e:
    if e.name not in {"torch", "transformers"}:
        raise
    torch = None


def models(device):
    cfg = OmniASRConfig(
        audio_config={"hidden_size": 32, "conv_dim": [32], "conv_kernel": [3], "conv_stride": [2],
                      "num_hidden_layers": 1, "num_conv_pos_embeddings": 8, "num_attention_heads": 2,
                      "intermediate_size": 32},
        text_config={"vocab_size": 83, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                     "num_attention_heads": 1, "num_key_value_heads": 1, "pad_token_id": 0,
                     "bos_token_id": 1, "eos_token_id": 2},
        audio_token_id=82, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = OmniASRForConditionalGeneration(cfg).to(device).eval()
    model.generation_config.suppress_tokens = [7, 10, 78, 79, 80, 81, 82]
    lm = TransformerLM(37, 64).to(device).eval()
    mapping = torch.randint(-1, 37, (83,), device=device)
    return model, (lm, mapping, 1, .4, 1.)


def search(model, decoder, prior, x):
    original = OriginalSpeedPrior(CharacterFusion(x.size(1), *prior), 3, 8)
    with fast_beams(model):
        return decoder.generate(
            input_ids=x, inputs_embeds=model.model.get_input_embeddings()(x), attention_mask=x.ne(0).long(),
            num_beams=8, num_return_sequences=8, length_penalty=1., max_new_tokens=8, do_sample=False,
            return_dict_in_generate=True, output_scores=True, logits_processor=[original],
            cache=BeamCache(2, 8, 8), forced_eos_token_id=2,
        )


@unittest.skipIf(torch is None, "Install the accuracy dependencies")
class FastPriorTests(unittest.TestCase):
    def assert_same_search(self, expected, actual):
        for key in ("sequences", "sequences_scores", "beam_indices"):
            self.assertTrue(torch.equal(expected[key], actual[key]), key)
        for a, b in zip(expected.scores, actual.scores, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_continuous_positions_match_original_character_transformer(self):
        torch.manual_seed(71)
        with torch.inference_mode():
            lm = TransformerLM(37, 64).eval()
            for width in (1, 13, 30, 13, 1):
                prefix = torch.randint(0, 37, (8, width + 1))
                self.assertTrue(torch.equal(lm(prefix), _character_logits(lm, prefix)))

    def test_cached_suppression_preserves_all_beams_and_policy(self):
        torch.manual_seed(63)
        with torch.inference_mode():
            model, prior = models("cpu")
            ids = model.generation_config.suppress_tokens.copy()
            masked = _MaskedModel(model)
            for length in (14, 23):
                x = torch.randint(1, 83, (3, length))
                x[1, :7] = x[2, :4] = 0
                expected = search(model, model, prior, x)
                self.assert_same_search(expected, search(model, masked, prior, x))
                self.assertEqual(model.generation_config.suppress_tokens, ids)
            model.generation_config.suppress_tokens.append(13)
            with self.assertRaisesRegex(ValueError, "suppression"):
                masked.generate(logits_processor=[])

    def test_reject_unsupported_runtimes_and_unbounded_captures(self):
        model, prior = models("cpu")
        for pytorch, hf, reason in (
            ("2.9.1+cu128", "5.27.1", "current CUDA device"),
            ("2.9.1+cu128", "unknown", "5.27.1"),
            ("unknown", "5.27.1", "2.9.1"),
        ):
            with (patch.object(fast_prior.torch, "__version__", pytorch),
                  patch.object(fast_prior.transformers, "__version__", hf),
                  self.assertRaisesRegex(RuntimeError, reason)):
                FastPrior(model, prior)
        for limit in (0, MAX_PREFIX + 1):
            with self.assertRaisesRegex(ValueError, "prefix"):
                FastPrior(model, prior, max_prefix=limit)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required for replay")
    def test_cuda_replay_across_files_and_uncached_lengths(self):
        torch.manual_seed(19)
        with torch.inference_mode():
            model, prior = models("cuda")
            with closing(FastPrior(model, prior, max_prefix=5)) as fast:
                for length in (19, 28, 19):
                    x = torch.randint(1, 83, (3, length), device="cuda")
                    x[1, :7] = x[2, :4] = 0
                    expected = search(model, model, prior, x)
                    self.assert_same_search(expected, search(model, fast.model, fast.prior, x))
                for width in (4, 8, 5, 1, 4):
                    prefix = torch.randint(0, 37, (8, width + 1), device="cuda")
                    self.assertTrue(torch.equal(prior[0](prefix), fast.prior[0](prefix)))
            fast.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                fast.prior[0](prefix)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                fast.model.generate(logits_processor=[])
            with closing(FastPrior(model, prior, max_prefix=5)) as fresh:
                self.assert_same_search(expected, search(model, fresh.model, fresh.prior, x))


if __name__ == "__main__":
    unittest.main()
