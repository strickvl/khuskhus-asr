"""Check candidate alignment and the cached teacher-forcing path without downloading weights."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rescore import sha256
from view_pool import pool_views

try:
    import torch
    from selector_acoustic import NAMES, distinct, features, sources, summarize
except ModuleNotFoundError as e:
    if e.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install the accuracy dependencies for acoustic rescoring")
class AcousticTests(unittest.TestCase):
    def test_retains_first_raw_spelling_and_complete_candidates_only(self):
        options = [
            {"text": "१२", "truncated": True},
            {"text": "म ठीक छु।", "truncated": False},
            {"text": "म ठीक छु", "truncated": False},
            {"text": "12", "truncated": False},
            {"text": "१२", "truncated": False},
        ]
        self.assertEqual(distinct(options), ["म ठीक छु।", "12"])
        self.assertEqual(distinct(options[:1]), [])

    def test_integrity_checks_bind_beams_manifest_and_audio(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            wav = root / "example.wav"
            wav.write_bytes(b"synthetic fixture")
            manifest = root / "train.jsonl"
            manifest.write_text(json.dumps({
                "id": "clip", "audio": str(wav), "duration": 1.5, "audio_sha256": sha256(wav),
                "text": "reference must not enter the model",
            }))
            beams = root / "candidates.jsonl"
            pool = pool_views([[{"text": str(i), "truncated": False, "score": -i} for i in range(8)]
                               for _ in range(3)])
            beams.write_text(json.dumps({"id": "clip", "hyp": "0", "nbest": pool}))
            cfg = {"recognizer": {}, "asr_sha256": "frozen"}
            beams.with_suffix(".meta.json").write_text(json.dumps({
                "manifest_sha256": sha256(manifest), "nbest_sha256": sha256(beams), "beam": 8,
                "k": 24, "settings": cfg["recognizer"], "asr_sha256": cfg["asr_sha256"],
            }))
            selection = {"holdouts": {}}
            rows, texts, _ = sources(manifest, beams, cfg, selection)
            self.assertNotIn("text", rows[0])
            self.assertEqual(texts["clip"], list(map(str, range(8))))
            wav.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "audio"):
                sources(manifest, beams, cfg, selection)
            beams.write_text("")
            with self.assertRaisesRegex(ValueError, "Stale"):
                sources(manifest, beams, cfg, selection)

    def test_summary_excludes_padding_but_keeps_eos(self):
        scores = torch.tensor([[[-1., -2., -9.]], [[-3., -2., -9.]], [[-5., -2., -9.]]])
        values = summarize(scores, torch.tensor([[True, True, False]]))[0]
        result = dict(zip(NAMES, values.tolist(), strict=True))
        self.assertEqual([result[k] for k in NAMES[:3]], [-3, -5, -7])
        self.assertEqual(result["tf_mean"], -5)
        self.assertEqual(result["tf_per_token"], -2.5)
        self.assertEqual(result["tf_lowest_token"], -3)
        self.assertEqual(result["tf_eos"], -2)

    def test_batched_cache_matches_full_sequences_in_each_view(self):
        try:
            from transformers import OmniASRConfig, OmniASRForConditionalGeneration
        except ModuleNotFoundError as e:
            if e.name != "transformers":
                raise
            self.skipTest("Install Transformers for the cached decoder test")

        class Inputs(dict):
            __getattr__ = dict.__getitem__

        class Tokenizer:
            bos_token, eos_token = "^", "$"
            bos_token_id, pad_token_id, eos_token_id = 0, 1, 2

            def __call__(self, texts, **kwargs):
                return {"input_ids": [[0, *(ord(c) % 31 + 4 for c in t[1:-1]), 2] for t in texts]}

        cfg = OmniASRConfig(
            audio_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                          "num_attention_heads": 4, "conv_dim": [16, 16], "conv_kernel": [3, 3],
                          "conv_stride": [2, 2]},
            text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                         "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                         "pad_token_id": 1, "eos_token_id": 2, "bos_token_id": 0},
            audio_token_id=40,
        )
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            model = OmniASRForConditionalGeneration(cfg).eval()
            ids = torch.tensor([[1, 1, 10, 11, 0], [1, 8, 7, 9, 0], [7, 15, 12, 16, 0]])
            x = Inputs(input_ids=ids, attention_mask=ids.ne(1).long(),
                       encoded=model.model.get_input_embeddings()(ids))
            texts = ["म", "", "हुन्छ", "हो", "छु"]
            tok = Tokenizer()
            batched = torch.tensor(features(model, tok, x, texts, 3, check=True))
            singles = torch.tensor(features(model, tok, x, texts[::-1], 1))
            torch.testing.assert_close(batched, singles.flip(0), atol=1e-5, rtol=1e-5)
            # Compare to the model's training loss without padding, caching or shared views.
            for i, prompt in enumerate(ids):
                prompt = prompt[prompt != 1]
                for j, text in enumerate(texts):
                    target = torch.tensor(tok(["^" + text + "$"])["input_ids"][0][1:])
                    seq = torch.cat((prompt, target))
                    labels = seq.clone()
                    labels[:len(prompt)] = -100
                    loss = model(input_ids=seq[None], labels=labels[None], use_cache=False).loss
                    torch.testing.assert_close(batched[j, i], -loss * len(target), atol=1e-5, rtol=1e-5)
