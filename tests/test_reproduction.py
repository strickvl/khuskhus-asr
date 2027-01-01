"""Reproduction checks reject changed scores, settings and audio."""
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from freeze import audio_hash
from portability import compare_builds
from rescore import sha256
from sampler_coverage import batch_bytes, verify_consumption
from verify_beams import verify


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        work = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(work))

    def test_consumed_data_is_rank_order_and_batch_sensitive(self):
        self.assertNotEqual(batch_bytes(["a", "b"]), batch_bytes(["a"]) + batch_bytes(["b"]))
        with self.assertRaises(ValueError):
            batch_bytes(["a\nb"])
        common = dict(steps=1, seed=2, duration=140, mix_sha256="mix", ranks=2)
        plan = dict(**common, sources={"speech": {"draws": 5}}, batch_ids_sha256=["a", "b"])
        for rank, digest in enumerate(["a", "b"]):
            data = dict(**common, rank=rank, draws=rank + 2, batch_ids_sha256=digest)
            Path(f"consumed-{rank}.json").write_text(json.dumps(data))
        checked = verify_consumption(plan, Path("."))
        self.assertEqual(len(checked["verified_optimizer_inputs"]), 2)
        with self.assertRaisesRegex(ValueError, "rank 0"):
            verify_consumption({**plan, "batch_ids_sha256": ["b", "a"]}, Path("."))
        with self.assertRaisesRegex(ValueError, "Number"):
            verify_consumption({**plan, "sources": {"speech": {"draws": 6}}}, Path("."))

    def test_comparison_ignores_timing_but_requires_every_alternative_score(self):
        def emit(name, elapsed, value):
            path = Path(name + ".jsonl")
            entries = [dict(text="यो", score=-1), dict(text="हो", score=value)]
            path.write_text(json.dumps(dict(id=1, elapsed_s=elapsed, hyp="यो", nbest=entries)) + "\n")
            path.with_suffix(".meta.json").write_text(json.dumps(dict(beam=2, nbest_sha256=sha256(path))))
            return path

        one = emit("first", 1., -2.)
        two = emit("second", .5, -2.)
        self.assertEqual(verify(one, two)["alternatives"], 2)
        emit("second", .5, -2.00001)
        with self.assertRaisesRegex(ValueError, "decoder difference"):
            verify(one, two)
        two.write_text(one.read_text())
        with self.assertRaisesRegex(ValueError, "Stale"):
            verify(one, two)

    def test_portable_transcripts_can_vary_but_settings_and_inputs_must_match(self):
        audio = Path("clip.wav")
        audio.write_bytes(b"first")
        manifest = Path("dev.jsonl")
        manifest.write_text(json.dumps(dict(audio=str(audio), id=1, group=9, text="हो", duration=1)))
        digest = audio_hash(manifest)

        def emit(name, text, beam=4):
            path = Path("data/preds") / name / manifest
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(id=1, hyp=text)))
            path.with_suffix(".run.json").write_text(json.dumps(dict(
                predictions_sha256=sha256(path), manifest_sha256=sha256(manifest), beam=beam,
                n=1, sha256="model", vad_sha256="vad", mode="file", threads=4, binary_sha256=name)))

        emit("tiny", "हो")
        emit("mac-tiny", "हो।")
        item = compare_builds(manifest, ["tiny"], "mac-", digest)["results"]["tiny"]
        self.assertEqual((item["changed"], item["changed_normalized"]), (1, 0))
        emit("mac-tiny", "यो")
        item = compare_builds(manifest, ["tiny"], "mac-", digest)["results"]["tiny"]
        self.assertEqual(item["second_minus_first"]["delta_wer_pp"], 100)
        emit("mac-tiny", "हो", 8)
        with self.assertRaisesRegex(ValueError, "Different beam"):
            compare_builds(manifest, ["tiny"], "mac-", digest)
        audio.write_bytes(b"second")
        with self.assertRaisesRegex(ValueError, "audio digest"):
            compare_builds(manifest, ["tiny"], "mac-", digest)
