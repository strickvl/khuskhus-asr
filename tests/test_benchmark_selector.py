"""Verify the GPU timing harness detects changed or missing answers."""

import hashlib
import json
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from benchmark_selector import verify_outputs
except ModuleNotFoundError as e:
    if e.name != "psutil":
        raise
    verify_outputs = None


@unittest.skipIf(verify_outputs is None, "Install the selector or benchmark dependencies")
class SelectorBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.refs = [{"id": "a"}, {"id": "b"}]
        self.preds = [{"hyp": "नमस्ते नेपाल"}, {"hyp": "नमस्ते " * 8}]
        self.lines = [
            json.dumps({"text": r["hyp"], "repeated_phrase": bool(i), "choices": 2, "ctc": "neutral"})
            for i, r in enumerate(self.preds)
        ]

    def run_rows(self, lines):
        return verify_outputs(lines, self.refs, self.preds, time.perf_counter(), progress=False)

    def test_digest_matches_the_reference_file_format(self):
        raw = "".join(json.dumps({**r, **p}, ensure_ascii=False) + "\n"
                      for r, p in zip(self.refs, self.preds, strict=True))
        result = self.run_rows(self.lines)
        self.assertEqual(result["sha256"], hashlib.sha256(raw.encode()).hexdigest())
        self.assertEqual(result["counts"], {"neutral": 2})

    def test_detects_misordering_missing_rows_and_wrong_flags(self):
        for lines in (self.lines[::-1], self.lines[:1], self.lines * 2,
                      [self.lines[0], self.lines[1].replace("true", "false")]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                self.run_rows(lines)


if __name__ == "__main__":
    unittest.main()
