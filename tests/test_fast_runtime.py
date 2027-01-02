"""Check ordered, independent PCM pipes, model lifetime and failure propagation."""
import argparse
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import transcribe_fast as fast
from build_fast import source_hash

RUNNER = r"""#!/usr/bin/env python3
import json, os, struct, sys, time
from pathlib import Path
f = sys.stdin.buffer
while header := f.read(4):
    n, = struct.unpack('<I', header)
    assert len(f.read(4*n)) == 4*n
    assert Path(sys.argv[1]).read_bytes() == b'model'
    if n == 8001:
        sys.exit(6)
    if n == 8000:
        time.sleep(0.06)
    print(json.dumps(dict(audio_s=n/16000, elapsed_s=.01, text=str(n),
                          pid=os.getpid(), path=sys.argv[1])), flush=True)
"""


class FastRuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin = self.root / "runner"
        self.bin.write_text(RUNNER)
        self.bin.chmod(0o700)
        self.model = self.root / "model.tzf.gz"
        self.model.write_bytes(gzip.compress(b"model"))
        vad = self.root / "vad.onnx"
        vad.touch()
        self.flags = ["--model", str(self.model), "--vad", str(vad), "--bin", str(self.bin), "--jobs", "2"]

    def wav(self, n):
        path = self.root / f"{n}.wav"
        sf.write(path, np.zeros(n, dtype=np.float32), 16000)
        return path

    def cli_failure(self, *args, command="fast", no_site=False):
        script = ROOT / f"scripts/transcribe_{command}.py"
        result = subprocess.run(
            [sys.executable, "-BS" if no_site else "-B", script, *args],
            cwd=self.root, capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr

    def test_commands_explain_how_to_install_python_dependencies(self):
        for command in ("fast", "live", "pieces"):
            with self.subTest(command=command):
                message = self.cli_failure("clip.wav", command=command, no_site=True)
                self.assertIn("bash scripts/setup_fast.sh", message)
                self.assertIn(".venv/bin/python", message)

    def test_cli_names_missing_runtime_files(self):
        for option, name in (("--model", "speech model"), ("--vad", "voice detector"),
                             ("--bin", "decoder"), ("--rescore", "scorer")):
            with self.subTest(option=option):
                message = self.cli_failure(*self.flags, option, "absent", "clip.wav")
                self.assertIn(f"Missing {name}", message)
                self.assertIn("absent", message)
                self.assertIn("bash scripts/setup_fast.sh", message)

    def test_cli_distinguishes_unreadable_audio_from_a_failed_decoder(self):
        bad = self.root / "bad.wav"
        bad.write_bytes(b"not audio")
        for path in (bad, self.root / "missing.m4a"):
            message = self.cli_failure(*self.flags, path)
            self.assertIn(f"Cannot read recording {path}", message)
            self.assertNotIn("setup_fast", message)
        message = self.cli_failure(*self.flags, self.wav(8001))
        self.assertIn("Decoder or scorer failed", message)
        self.assertIn("bash scripts/setup_fast.sh", message)

    def test_multiple_independent_files_and_one_model_in_input_order(self):
        samples = [8000, 9000, 8100, 8500, 8000, 9999]
        out = StringIO()
        with redirect_stdout(out):
            fast.main([*self.flags, "--json", *(str(self.wav(n)) for n in samples)])
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["text"] for r in rows], list(map(str, samples)))
        self.assertEqual(len({r["pid"] for r in rows}), 2)
        paths = {r["path"] for r in rows}
        self.assertEqual(len(paths), 1)
        self.assertFalse(Path(paths.pop()).exists())
        self.assertEqual(gzip.decompress(self.model.read_bytes()), b"model")

    def test_decoder_failure_reaps_all_workers(self):
        p = argparse.ArgumentParser()
        fast.options(p)
        args = p.parse_args(self.flags[:-2])
        with self.assertRaisesRegex(RuntimeError, "terminated|exited"), fast.workers(args, 2) as pool:
            children = [rec.process for rec in pool]
            list(fast.transcribe(pool, [self.wav(8001), self.wav(9000)]))
        self.assertTrue(all(child.poll() is not None for child in children))

    def test_one_file_split_in_order_includes_the_last_piece(self):
        p = argparse.ArgumentParser()
        fast.options(p)
        args = p.parse_args(self.flags[:-2])
        args.audio = [self.wav(42500)]
        args.jobs = 2
        cuts = [8000, 17000, 25100, 33600]
        with patch.object(fast, "pause_boundaries", return_value=iter(cuts)):
            row, = fast.results(args, object())
        self.assertEqual(row["segment_count"], 5)
        self.assertEqual(row["text"], "8000 9000 8100 8500 8900")
        self.assertEqual(row["audio_s"], 42500 / 16000)

    def test_no_pause_uses_one_decoder(self):
        p = argparse.ArgumentParser()
        fast.options(p)
        args = p.parse_args(self.flags[:-2])
        args.audio = [self.wav(15100)]
        args.jobs = 4
        with patch.object(fast, "pause_boundaries", return_value=iter(())), \
                patch.object(fast, "extra_decoder", side_effect=AssertionError):
            row, = fast.results(args, object())
        self.assertEqual((row["text"], row["segment_count"]), ("15100", 1))

    def test_hash_covers_module_paths_and_bytes(self):
        (self.root / "Cargo.toml").write_text("[package]")
        path = self.root / "src/kernels/arch.rs"
        path.parent.mkdir(parents=True)
        path.write_text("fn a() {}")
        original = source_hash(self.root)
        path.write_text("fn b() {}")
        self.assertNotEqual(source_hash(self.root), original)
        path.write_text("fn a() {}")
        path.rename(path.with_name("other.rs"))
        self.assertNotEqual(source_hash(self.root), original)


if __name__ == "__main__":
    unittest.main()
