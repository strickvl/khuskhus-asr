"""Small CPU generation checks for sharing speech prompts across decoder beams."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    from beam_cache import BeamCache
    from transformers import LlamaConfig, LlamaForCausalLM
except ModuleNotFoundError as e:
    if e.name not in {"torch", "transformers"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the training dependencies for the accuracy track")
class BeamCacheTests(unittest.TestCase):
    def test_match_all_token_scores_after_beam_reordering(self):
        torch.manual_seed(44)
        cfg = LlamaConfig(vocab_size=73, hidden_size=128, intermediate_size=256,
                          num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
                          pad_token_id=0, bos_token_id=1, eos_token_id=2)
        net = LlamaForCausalLM(cfg).eval()
        x = torch.randint(1, 73, (3, 39))
        kwargs = dict(input_ids=x, inputs_embeds=net.get_input_embeddings()(x),
                      attention_mask=torch.ones_like(x), num_beams=6, num_return_sequences=6,
                      length_penalty=1., max_new_tokens=28, do_sample=False,
                      return_dict_in_generate=True, output_scores=True)
        reference = net.generate(**kwargs)
        result = net.generate(**kwargs, cache=BeamCache(3, 28, 6))
        self.assertTrue(torch.equal(result.sequences, reference.sequences))
        self.assertTrue(torch.equal(result.sequences_scores, reference.sequences_scores))
        for a, b in zip(result.scores, reference.scores, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_reject_mixed_prompts_and_cross_prompt_reordering(self):
        cache = BeamCache(1, 2, 2)
        x = torch.arange(24, dtype=torch.float32).reshape(4, 1, 2, 3)
        with self.assertRaisesRegex(ValueError, "prompts differ"):
            cache.update(x, x, 0)
        x = x[:2].repeat_interleave(2, 0)
        cache.update(x, x, 0)
        with self.assertRaisesRegex(RuntimeError, "Mixed recording"):
            cache.reorder_cache(torch.tensor([0, 0, 1, 2]))
        cache.update(x, x, 0)
        with self.assertRaisesRegex(ValueError, "exceeded"):
            cache.update(x, x, 0)


if __name__ == "__main__":
    unittest.main()
