"""Check exact acoustic embeddings, decoder cache growth, branch scores and padding."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    from beam_cache import BeamCache, SharedLayer
    from test_fast_beam_cache import tiny_model
    from transcribe_low_memory import DeferredLayer, deferred_cache, encode_group
    from transformers import BatchFeature
except ModuleNotFoundError as e:
    if e.name not in {"torch", "transformers"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the accuracy dependencies")
class LowMemoryTests(unittest.TestCase):
    def setUp(self):
        self.device = os.getenv("KHUSKHUS_MEMORY_TEST_DEVICE", "cpu")
        torch.manual_seed(331)

    def test_padding_and_different_group_lengths(self):
        from copy import deepcopy

        net = tiny_model()
        tower = net.model.audio_tower
        tower.layers.append(deepcopy(tower.layers[0]))
        layers = tower.layers
        net.eval()
        with torch.inference_mode():
            for kind in (torch.float32, torch.bfloat16):
                tower.layers = layers
                net.to(device=self.device, dtype=kind)
                expected, rows = [], []
                for n in (71, 41):
                    signals = torch.randn(3, 1, n, device=self.device, dtype=kind)
                    padding = torch.ones(3, n, device=self.device, dtype=torch.long)
                    padding[1, -6:] = 0
                    padding[2, -10:] = 0
                    mask = tower._get_output_attention_mask(padding)
                    ids = torch.full((3, mask.size(1)+2), 4, device=self.device, dtype=torch.long)
                    ids[:, 1:-1][mask] = net.config.audio_token_id
                    features = net.get_audio_features(signals, padding).pooler_output
                    texts = net.model.get_input_embeddings()(ids)
                    where = net.model.get_placeholder_mask(ids, inputs_embeds=texts, audio_features=features)
                    expected.append(texts.masked_scatter(where, features).cpu())
                    rows.append(BatchFeature({"input_values": signals.cpu(), "padding_mask": padding.cpu(),
                                              "input_ids": ids.cpu()}))
                layers.cpu()
                tower.layers = torch.nn.ModuleList()
                output = encode_group(net, layers, rows)
                for correct, row in zip(expected, output, strict=True):
                    self.assertTrue(torch.equal(correct, row["encoded"]))
                    self.assertNotIn("input_values", row)
                    self.assertEqual(row["encoded"].device.type, "cpu")
                self.assertEqual(next(layers.parameters()).device.type, "cpu")

    def test_growth_and_reordered_siblings(self):
        baseline, limited = SharedLayer(2, 353), DeferredLayer(2, 353)
        pair = [torch.randn(3, 2, 9, 8, device=self.device).repeat_interleave(2, 0) for _ in range(2)]
        for item in (baseline, limited):
            item.update(*pair)
        self.assertEqual(limited.keys.numel(), 0)
        self.assertEqual(limited.values.numel(), 0)
        for n in (1, 126, 2, 128, 96):
            for item in (baseline, limited):
                item.reorder_cache(torch.tensor([1, 1, 3, 2, 4, 4], device=self.device))
            update = [torch.randn(6, 2, n, 8, device=self.device) for _ in range(2)]
            for a, b in zip(baseline.update(*update), limited.update(*update), strict=True):
                self.assertTrue(torch.equal(a, b))
        with self.assertRaisesRegex(ValueError, "exceeded"):
            limited.update(*update)

    def test_same_token_paths_including_truncation(self):
        with torch.inference_mode():
            model = tiny_model().to(self.device)
            x = torch.randint(1, 83, (3, 27), device=self.device)
            x[1, :6] = 0
            kwargs = {
                "input_ids": x, "inputs_embeds": model.model.get_input_embeddings()(x),
                "attention_mask": x.ne(0).long(), "num_beams": 8, "num_return_sequences": 8,
                "max_new_tokens": 13, "do_sample": False, "return_dict_in_generate": True, "output_scores": True,
            }
            for ending in ({"forced_eos_token_id": 2}, {"suppress_tokens": [2]}):
                expected = model.generate(**kwargs, **ending, cache=BeamCache(3, 13, 8))
                with deferred_cache(model):
                    actual = model.generate(**kwargs, **ending, cache=BeamCache(3, 13, 8))
                for key in ("sequences", "sequences_scores", "beam_indices"):
                    self.assertTrue(torch.equal(actual[key], expected[key]))
                for a, b in zip(actual.scores, expected.scores, strict=True):
                    self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
