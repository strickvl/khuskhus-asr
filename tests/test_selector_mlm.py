"""Check the masked score against an unbatched, full-vocabulary reference."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
                     "requires transformers and torch")
class MaskedTests(unittest.TestCase):
    def test_padding_and_special_tokens(self):
        from types import SimpleNamespace

        import torch
        from selector_mlm import NAMES, score_batch
        from transformers import RobertaConfig, RobertaForMaskedLM

        torch.manual_seed(4)
        tok = SimpleNamespace(bos_token_id=0, pad_token_id=1, eos_token_id=2, mask_token_id=4)
        model = RobertaForMaskedLM(RobertaConfig(vocab_size=25, hidden_size=16, num_hidden_layers=1,
                                                  num_attention_heads=2, intermediate_size=32)).eval()
        ids = [[0, 5, 6, 8, 2], [0, 2], [0, 14, 2], [0, 9, 8, 7, 6, 5, 2]]
        result = score_batch(model, tok, ids, 4, check=True)
        self.assertEqual(result[1], [0.] * len(NAMES))
        with torch.no_grad():
            for row, actual in zip(ids, result, strict=True):
                logs = []
                for i in range(1, len(row)-1):
                    masked = torch.tensor([row])
                    masked[0, i] = tok.mask_token_id
                    logs.append(model(masked).logits[0, i].log_softmax(-1)[row[i]].item())
                if logs:
                    np.testing.assert_allclose(actual[:5], [sum(logs), len(logs), np.mean(logs),
                                                            min(logs), sum(sorted(logs)[:3])], rtol=1e-5)
