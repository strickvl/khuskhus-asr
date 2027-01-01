"""Exercise the checks on a frozen comparison and its development evidence."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import final
import freeze


class FreezeTests(unittest.TestCase):
    def test_matched_beam_control_discards_only_adaptation(self):
        with tempfile.TemporaryDirectory() as work, chdir(work):
            manifest = Path("dev.jsonl")
            manifest.write_text(json.dumps(dict(id=1, text="word")) + "\n")
            source = dict(views=1, beams=2, share_prefix=True, batch=1)
            spec = dict(source, character_lm={"scale": .2})
            folder = Path("data/nbest/control")
            folder.mkdir(parents=True)
            path = folder / manifest.name
            opts = [dict(text=t, truncated=False) for t in ("word", "world")]
            path.write_text(json.dumps(dict(id=1, hyp="word", nbest=opts)) + "\n")
            meta = dict(manifest_sha256=freeze.sha256(manifest), nbest_sha256=freeze.sha256(path),
                        asr_sha256=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
                        settings=source, beam=2, k=2)
            path.with_suffix(".meta.json").write_text(json.dumps(meta))
            dest = Path("data/preds/control")
            dest.mkdir(parents=True)
            (dest / manifest.name).write_text(json.dumps(dict(id=1, hyp="word")) + "\n")
            self.assertEqual(final.generation(manifest, "control", None, spec)["all_truncated"], 0)
            for wrong in (dict(spec, batch=2), dict(spec, beams=4), dict(spec, share_prefix=False)):
                with self.assertRaisesRegex(ValueError, "selected recognizer"):
                    final.generation(manifest, "control", None, wrong)
            with self.assertRaisesRegex(ValueError, "selected recognizer"):
                final.generation(manifest, "control", "rescored", spec)

    def test_limit_failures_are_counted_and_never_accepted_as_transcripts(self):
        with tempfile.TemporaryDirectory() as work, chdir(work):
            manifest = Path("test.jsonl")
            manifest.write_text('{"id": 0}\n{"id": 1}\n')
            path = Path("data/nbest/beam/test.jsonl")
            path.parent.mkdir(parents=True)
            partial = dict(text="unfinished", truncated=True)
            done = dict(text="whole", truncated=False)
            rows = [dict(id=i, hyp="unfinished", nbest=options)
                    for i, options in enumerate([[partial], [partial, done]])]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            meta = dict(manifest_sha256=freeze.sha256(manifest), nbest_sha256=freeze.sha256(path))
            path.with_suffix(".meta.json").write_text(json.dumps(meta))

            def save(name, texts):
                dst = Path("data/preds") / name / manifest.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text("".join(json.dumps(dict(id=i, hyp=t))+"\n" for i, t in enumerate(texts)))

            save("beam", ["unfinished", "unfinished"])
            save("final", ["", "whole"])
            result = final.generation(manifest, "beam", "final")
            self.assertEqual((result["top_truncated"], result["all_truncated"]), (2, 1))
            for bad in (["unfinished", "whole"], ["", "unfinished"], ["", ""]):
                save("final", bad)
                with self.assertRaisesRegex(ValueError, "completed beam"):
                    final.generation(manifest, "beam", "final")
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "Changed beam"):
                final.generation(manifest, "beam", None)

    def test_audio_inventory_catches_equal_duration_replacement(self):
        with tempfile.TemporaryDirectory() as work, chdir(work):
            wave = Path("clip.wav")
            wave.write_bytes(b"abc")
            manifest = Path("set.jsonl")
            manifest.write_text(json.dumps({"id": "a", "audio": str(wave), "text": "नेपाल"}) + "\n")
            first = freeze.audio_hash(manifest)
            wave.write_bytes(b"abd")
            self.assertNotEqual(first, freeze.audio_hash(manifest))

    def test_matching_controls_allow_tokenizer_specific_trigrams(self):
        with tempfile.TemporaryDirectory() as work, chdir(work):
            a, b = Path("a"), Path("b")
            a.mkdir()
            b.mkdir()
            for d in (a, b):
                cfg = dict(beam=32, k=64, lm_sha256="lm", bpe_sha256="bpe",
                           fusion=dict(scale=.15, bonus=5., sha256=str(d)))
                (d / "config.json").write_text(json.dumps(cfg))
            freeze.matched(a, b)
            for key in ("beam", "k", "lm_sha256", "bpe_sha256"):
                (b / "config.json").write_text(json.dumps({**cfg, key: "changed"}))
                with self.assertRaisesRegex(ValueError, "Unmatched control"):
                    freeze.matched(a, b)
            cfg["fusion"]["scale"] = .9
            (b / "config.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "Unmatched trigram"):
                freeze.matched(a, b)

    def test_fit_binds_search_predictions_and_runtime_but_records_rounding(self):
        with tempfile.TemporaryDirectory() as work, chdir(work):
            dev = Path("dev_fleurs.jsonl")
            dev.write_text(json.dumps({"id": "a", "text": "नेपाल", "duration": 1.}) + "\n")
            for name, hyp in (("ref", "नेपाल"), ("ort", "नेपाली")):
                pred = Path("data/preds") / name / dev.name
                pred.parent.mkdir(parents=True)
                pred.write_text(json.dumps({"id": "a", "hyp": hyp}) + "\n")
            beams = Path("data/nbest/source") / dev.name
            beams.parent.mkdir(parents=True)
            beams.write_bytes(b"ranked candidates")
            model = Path("best.pt")
            model.write_bytes(b"language weights")
            search = dict(asr_sha256="acoustic", beam=4, k=8, fusion={"scale": .15})
            hashes = dict(manifest_sha256=freeze.sha256(dev), nbest_sha256=freeze.sha256(beams))
            beams.with_suffix(".meta.json").write_text(json.dumps({**search, **hashes}))
            cfg = dict(**search, model_step=12, weights_sha256=freeze.sha256(model), scale=.2, bonus=2.)
            runtime = Path("config.json")
            runtime.write_text(json.dumps(cfg))
            path = Path("fit.json")
            with patch.multiple(freeze, DEV=dev, DEV_SHA=hashes["manifest_sha256"]):
                ref = freeze.evidence("ref")
                fit = dict(**hashes, predictions_sha256=ref["predictions_sha256"], device="cpu", name="source")
                path.write_text(json.dumps(dict(**cfg, calibration=fit, dev_wer=0., dev_cer=0.)))
                report = freeze.check_fit(path, ref, bundle=Path("."), deployed="ort")
                self.assertEqual(report["onnx_changed_finals"], 1)
                runtime.write_text(json.dumps({**cfg, "bonus": 4.}))
                with self.assertRaisesRegex(ValueError, "runtime settings"):
                    freeze.check_fit(path, ref, bundle=Path("."), deployed="ort")
                with self.assertRaisesRegex(ValueError, "CPU rerank"):
                    freeze.check_fit(path, freeze.evidence("ort"))
                for src in (model, beams):
                    content = src.read_bytes()
                    src.write_bytes(content + b"!")
                    with self.assertRaisesRegex(ValueError, "CPU rerank"):
                        freeze.check_fit(path, ref)
                    src.write_bytes(content)

    def test_parent_control_uses_its_own_model_and_matching_rescorer(self):
        with patch.object(final, "run") as run:
            names = final.compact("parent-rescore", ["set"], 4, {})
            self.assertEqual(names, ["parent-lm"])
            self.assertIn("models/control-ne.tzf.gz", run.call_args.args)
            self.assertIn("models/control-ne-lm", run.call_args.args)
            self.assertNotIn("models/khuskhus-ne.tzf.gz", run.call_args.args)
        with self.assertRaisesRegex(ValueError, "already uses"):
            final.compact("bengali", ["set"], 4, {"files": {}})

    def test_incomplete_or_stale_run_cannot_claim_a_score(self):
        with tempfile.TemporaryDirectory() as work, chdir(work):
            model, binary, vad = map(Path, ("model", "file_decoder", "vad"))
            for f in (model, binary, vad):
                f.write_bytes(os.fsencode(f))
            manifest = Path("dev_fleurs.jsonl")
            manifest.write_text(json.dumps({"id": "a", "text": "नेपाल", "duration": 1.}) + "\n")
            pred = Path("data/preds/ref/dev_fleurs.jsonl")
            pred.parent.mkdir(parents=True)
            pred.write_text(json.dumps({"id": "a", "hyp": "नेपाल"}) + "\n")
            run = {"n": 1, "beam": 4, "mode": "file", "sha256": freeze.sha256(model),
                   "manifest_sha256": freeze.sha256(manifest), "predictions_sha256": freeze.sha256(pred),
                   "vad_sha256": freeze.sha256(vad), "binary_sha256": freeze.sha256(binary)}
            metadata = pred.with_suffix(".run.json")
            metadata.write_text(json.dumps(run))
            with patch.multiple(freeze, DEV=manifest, DEV_SHA=run["manifest_sha256"],
                                DEFAULT_BIN=binary, DEFAULT_VAD=vad):
                self.assertEqual(freeze.evidence("ref", model=model)["wer"], 0.)
                with self.assertRaisesRegex(ValueError, "Development run"):
                    freeze.evidence("ref", model=model, mode="stream")
                for f in (pred, binary, vad, model):
                    with self.subTest(file=f):
                        content = f.read_bytes()
                        # A whitespace-only change preserves JSON and the aggregate score.
                        f.write_bytes(b" " + content)
                        with self.assertRaisesRegex(ValueError, "Development run"):
                            freeze.evidence("ref", model=model)
                        f.write_bytes(content)
                run.pop("predictions_sha256")
                metadata.write_text(json.dumps(run))
                with self.assertRaisesRegex(ValueError, "Development run"):
                    freeze.evidence("ref", model=model)


if __name__ == "__main__":
    unittest.main()
