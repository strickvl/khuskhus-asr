"""Exercise the benchmark through the actual PCM interface without model files."""
import json
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_cpu
import rescore

# Emit a known decoder time per invocation, and log only the input sizes and flags.
RUNNER = r"""#!/usr/bin/env python3
import json, struct, sys
from pathlib import Path

model = Path(sys.argv[1])
behavior = model.read_text()
log = model.parent / "calls"
run = len(log.read_text().splitlines()) + 1 if log.exists() else 1
lengths = []
source = sys.stdin.buffer
while header := source.read(4):
    n = struct.unpack("<I", header)[0]
    assert len(source.read(n * 4)) == n * 4
    lengths.append(n)
    text = "private prediction " + str(run if behavior == "drift" else n)
    result = {"audio_s": n / 16000, "elapsed_s": run, "text": text}
    if sys.argv[-1] == "stream":
        result.update(mode="stream", chunk_ms=10, chunks=n // 160, final_pass="redecoded",
                      partial_count=0, tail_partial_count=0, first_partial_audio_s=None)
    if sys.argv[-1] == "--pcm":
        result["hyp"] = text
        result["nbest"] = [{"text": text, "score": -1.0}]
    print(json.dumps(result), flush=True)
with log.open("a") as out:
    print(json.dumps([sys.argv[4:], lengths]), file=out)
if behavior == "fail":
    sys.exit(7)
"""


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        runner = self.root / "runner"
        runner.write_text(RUNNER)
        runner.chmod(0o700)
        self.model = self.root / "test.tzf"
        self.model.write_text("stable")
        self.output = self.root / "results.json"
        manifest = self.root / "dev_fleurs.jsonl"
        with manifest.open("w") as out:
            for i in range(1, 8):
                path = self.root / f"{i}.wav"
                sf.write(path, np.zeros(i * 160), 16000)
                print(json.dumps({"id": f"private-id-{i}", "audio": str(path),
                                  "duration": i / 100, "text": "private reference"}), file=out)
        self.common = ["--manifest", str(manifest), "--bin", str(runner), "--nbest-bin", str(runner),
                       "--vad", str(runner), "--out", str(self.output), "--clips", "3", "--rounds", "3",
                       "--seed", "11", "--threads", "2"]

    def invoke(self, *args):
        with redirect_stdout(StringIO()):
            benchmark_cpu.main(self.common + list(args))

    def calls(self):
        return [json.loads(line) for line in (self.root / "calls").read_text().splitlines()]

    def test_rounds_balance_positions_and_exclude_warmups(self):
        self.invoke("--file", "plain", str(self.model), "--stream", "live", str(self.model))
        raw = self.output.read_text()
        self.assertNotIn("private", raw)
        self.assertNotIn(str(self.root), raw)
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)
        report = json.loads(raw)
        self.assertEqual([r["name"] for r in report["runs"]], ["plain", "live", "live", "plain", "plain", "live"])
        calls = self.calls()
        self.assertEqual(len(calls), 6)
        sizes = calls[0][1]
        self.assertEqual(len(sizes), 4)
        self.assertEqual(sizes[0], sizes[1])
        self.assertEqual(len(set(sizes[1:])), 3)
        self.assertTrue(all(lengths == sizes and flags[1] == "2" for flags, lengths in calls))
        self.assertEqual(report["corpus"]["audio_s"], sum(sizes[1:]) / 16000)
        plain = report["variants"]["plain"]
        self.assertEqual(plain["predictions"], 3)
        self.assertEqual(plain["repeat_checks"], 2)
        self.assertEqual(plain["summary"]["decoder_s"], {"min": 3, "median": 12, "max": 15})
        self.assertEqual(plain["output_sha256"], report["variants"]["live"]["output_sha256"])
        self.assertGreater(plain["summary"]["total_cpu_s"]["median"], 0)
        self.assertGreater(plain["summary"]["total_wall_s"]["median"], 0)

    def test_seed_reproduces_sample_even_when_manifest_order_changes(self):
        args = ["--file", "plain", str(self.model), "--rounds", "1"]
        self.invoke(*args)
        manifest = self.root / "dev_fleurs.jsonl"
        manifest.write_text("\n".join(reversed(manifest.read_text().splitlines())) + "\n")
        self.invoke(*args)
        self.invoke(*args, "--seed", "12")
        first, repeat, other = self.calls()
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, other)

    def test_fused_variant_uses_calibrated_beam(self):
        for name in ("bpe.model", "lm.onnx", "trigram.bin"):
            (self.root / name).write_bytes(b"fixture")
        (self.root / "config.json").write_text('{"fusion": {}}')
        lm = SimpleNamespace(beam=12, k=16, fusion=["--fusion", "trigram.bin", "0.5", "1"],
                             choose=lambda candidates: candidates[0]["text"])
        with patch.object(rescore, "Rescorer", return_value=lm):
            self.invoke("--rescore", "fused", str(self.model), str(self.root),
                        "--rounds", "1", "--beam", "4", "--warmup", "0")
        flags, sizes = self.calls()[0]
        self.assertEqual(flags[:4], ["12", "16", "2", "--fusion"])
        self.assertEqual(len(sizes), 3)
        variant = json.loads(self.output.read_text())["variants"]["fused"]
        self.assertIn("trigram.bin", variant["sha256"])
        self.assertEqual(variant["beam"], 12)
        self.assertTrue(variant["fusion"])

    def test_live_scheduling_variation_is_reported_per_round(self):
        self.model.write_text("drift")
        self.invoke("--stream", "live", str(self.model), "--rounds", "3")
        live = json.loads(self.output.read_text())["variants"]["live"]
        differences = live["differing_outputs"]
        self.assertEqual([x["round"] for x in differences], [2, 3])
        self.assertTrue(all(x["output_sha256"] != live["output_sha256"] for x in differences))

    def test_drift_or_late_exit_does_not_replace_a_good_report(self):
        self.output.write_text("previous")
        for behavior, error in (("drift", "changed"), ("fail", "exited 7")):
            self.model.write_text(behavior)
            with self.subTest(behavior=behavior), self.assertRaisesRegex(RuntimeError, error):
                self.invoke("--file", "plain", str(self.model))
            self.assertEqual(self.output.read_text(), "previous")


if __name__ == "__main__":
    unittest.main()
