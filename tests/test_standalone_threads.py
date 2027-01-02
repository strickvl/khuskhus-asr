"""Exercise the actual CLI after building with scripts/build_fast.py --mode standalone."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_fast import OUTPUT

BINARY = OUTPUT / "native/khuskhus"


class StandaloneThreadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        record = BINARY.with_suffix(".json")
        if not BINARY.is_file() or not record.is_file():
            raise unittest.SkipTest("build the standalone executable first")
        patch = "patches/embedded.patch"
        built = json.loads(record.read_text())["patches"][patch]
        if built != hashlib.sha256((ROOT / patch).read_bytes()).hexdigest():
            raise unittest.SkipTest("rebuild the standalone executable after changing its patch")

    def test_thread_limits_and_option_order_preserve_pcm_output(self):
        pcm = bytes(8000)
        for flags in (["--json"], ["--threads", "1", "--json"], ["--json", "--threads", "4"],
                      ["--threads", "8", "--json"], ["--json", "--threads", "16"]):
            with self.subTest(flags=flags):
                result = json.loads(subprocess.check_output([BINARY, *flags, "-"], input=pcm, timeout=15))
                self.assertEqual(result["audio_s"], 0.25)
                self.assertEqual(result["text"], "")
                self.assertEqual(result["words"], [])

    def test_invalid_thread_counts_fail_before_transcribing(self):
        for values in ([], ["0", "-"], ["17", "-"], ["-1", "-"], ["1.5", "-"], ["abc", "-"]):
            with self.subTest(values=values):
                result = subprocess.run([BINARY, "--threads", *values], input=bytes(8000),
                                        capture_output=True, timeout=15, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"--threads requires an integer from 1 to 16", result.stderr)
                self.assertFalse(result.stdout)

    def test_duplicate_flags_and_missing_audio_show_usage(self):
        for flags in (["--threads", "4", "--threads", "8", "-"], ["--threads", "4"], ["--json", "--json", "-"]):
            with self.subTest(flags=flags):
                result = subprocess.run([BINARY, *flags], input=bytes(8000), capture_output=True,
                                        timeout=15, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Usage: khuskhus", result.stderr)
                self.assertFalse(result.stdout)

    def test_terminator_allows_dash_prefixed_paths(self):
        with tempfile.TemporaryDirectory() as work:
            name = "--threads.wav"
            with wave.open(str(Path(work) / name), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(8000))
            result = subprocess.check_output([BINARY, "--threads", "2", "--", name], cwd=work, timeout=15)
            self.assertEqual(result, b"\n")


if __name__ == "__main__":
    unittest.main()
