"""Verify speech-conditioned beam branching, padding and end-of-text behavior."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    from beam_cache import BeamCache, SharedLayer
    from char_fusion import CharacterFusion, OriginalSpeedPrior
    from fast_beam_cache import ResidentLayer, fast_beams
    from language_model import TransformerLM
    from transformers import OmniASRConfig, OmniASRForConditionalGeneration
except ModuleNotFoundError as e:
    if e.name not in {"torch", "transformers"}:
        raise
    torch = None


def tiny_model():
    config = OmniASRConfig(
        audio_config={"hidden_size": 32, "conv_dim": [32], "conv_kernel": [3], "conv_stride": [2],
                      "num_hidden_layers": 1, "num_conv_pos_embeddings": 8, "num_attention_heads": 2,
                      "intermediate_size": 32},
        text_config={"vocab_size": 83, "hidden_size": 128, "intermediate_size": 256,
                     "num_hidden_layers": 3, "num_attention_heads": 2, "num_key_value_heads": 2,
                     "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2},
        audio_token_id=82, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    return OmniASRForConditionalGeneration(config).eval()


@unittest.skipIf(torch is None, "Install the accuracy dependencies")
class FastCacheTests(unittest.TestCase):
    def test_all_24_beams_match_with_prior_and_padded_speeds(self):
        torch.manual_seed(4)
        with torch.inference_mode():
            net = tiny_model()
            x = torch.randint(1, 83, (3, 37))
            x[1, :7] = x[2, :4] = 0
            mapping = torch.randint(-1, 37, (83,))
            prior = CharacterFusion(x.size(1), TransformerLM(37, 64).eval(), mapping, 1, .4, 1.)
            kwargs = {
                "input_ids": x, "inputs_embeds": net.model.get_input_embeddings()(x),
                "attention_mask": x.ne(0).long(), "num_beams": 8, "num_return_sequences": 8,
                "length_penalty": 1., "max_new_tokens": 13, "do_sample": False,
                "return_dict_in_generate": True, "output_scores": True,
                "logits_processor": [OriginalSpeedPrior(prior, 3, 8)],
            }
            for ending in ({"forced_eos_token_id": 2}, {"suppress_tokens": [2]}):
                expected = net.generate(**kwargs, **ending, cache=BeamCache(3, 13, 8))
                with fast_beams(net):
                    actual = net.generate(**kwargs, **ending, cache=BeamCache(3, 13, 8))
                self.assertTrue(torch.equal(actual.sequences, expected.sequences))
                self.assertTrue(torch.equal(actual.sequences_scores, expected.sequences_scores))
                self.assertTrue(torch.equal(actual.beam_indices, expected.beam_indices))
                for a, b in zip(actual.scores, expected.scores, strict=True):
                    self.assertTrue(torch.equal(a, b))

    def test_duplicate_parents_and_multitoken_updates_match_reference(self):
        torch.manual_seed(10)
        reference = SharedLayer(4, 4)
        layer = ResidentLayer(4, 4)
        prompt = [torch.randn(3, 2, 5, 16, dtype=torch.bfloat16) for _ in range(2)]
        for cache in (reference, layer):
            cache.update(*(t.repeat_interleave(4, 0) for t in prompt))
        for count in (1, 2, 1):
            parents = torch.tensor([2, 0, 0, 1, 7, 7, 6, 6, 8, 8, 8, 8])
            for cache in (reference, layer):
                cache.reorder_cache(parents)
            step = [torch.randn(12, 2, count, 16, dtype=torch.bfloat16) for _ in range(2)]
            for a, b in zip(reference.update(*step), layer.update(*step), strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(reference.get_seq_length(), layer.get_seq_length())
        with self.assertRaisesRegex(ValueError, "exceeded"):
            layer.update(*step)

    def test_reject_invalid_calls_and_restore_model_after_failure(self):
        net = tiny_model()
        x = torch.ones(3, 3, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "fresh BeamCache"), fast_beams(net):
            net(input_ids=x)
        with torch.inference_mode():
            self.assertEqual(net(input_ids=x).logits.shape[:2], x.shape)
        with self.assertRaisesRegex(ValueError, "evaluation"), fast_beams(net.train()):
            self.fail("Training should not modify a cache")


if __name__ == "__main__":
    unittest.main()
