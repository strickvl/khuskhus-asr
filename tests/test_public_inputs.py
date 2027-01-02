"""Verify the download and Parliament replay paths with entirely local inputs."""

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download
import prepare


class PublicInputsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))

    def test_interview_and_selector_install_only_the_requested_files(self):
        source = Path("hub").resolve()
        Path("results").mkdir()
        speech = "models/khuskhus-ne.tzf.gz"
        spoken = [f"models/khuskhus-ne-spoken/{name}" for name in ("config.json", "lm.onnx", "bpe.model")]
        gpu = [f"models/khuskhus-accuracy/{name}" for name in
               ("settings.json", "best.pt", "bpe.model", "char/best.pt", "char/bpe.model")]
        style = {kind: f"data/selector/style-{kind}.pt" for kind in ("bpe", "char")}
        digests = {}
        for name in [speech, *spoken, *gpu, *style.values()]:
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            (source / name).write_bytes(name.encode())
            digests[name] = hashlib.sha256(name.encode()).hexdigest()
        Path("results/selection.json").write_text(json.dumps({
            "files": {n: {"sha256": digests[n]} for n in [speech, *gpu]}
        }))
        Path("results/spoken-choice.json").write_text(json.dumps({
            "files": {Path(n).name: digests[n] for n in spoken}
        }))
        Path("results/selector-frozen.json").write_text(json.dumps({
            "models": {"style": {k: digests[n] for k, n in style.items()}}
        }))
        with patch.object(download, "HUB", source.as_uri()):
            download.fetch_model("khuskhus-interview")
            self.assertEqual({name for name in digests if Path(name).exists()}, {speech, *spoken})
            download.fetch_model("khuskhus-selector")
            for name in digests:
                self.assertEqual(Path(name).read_bytes(), name.encode())
            Path(style["char"]).write_bytes(b"unfinished training")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                download.fetch_model("khuskhus-selector")
            self.assertEqual(Path(style["char"]).read_bytes(), b"unfinished training")

    def test_skip_verified_model_and_preserve_unexpected_local_file(self):
        name = "models/khuskhus-ne.tzf.gz"
        Path("results").mkdir()
        Path("models").mkdir()
        digest = hashlib.sha256(b"released").hexdigest()
        Path("results/selection.json").write_text(
            json.dumps({"files": {name: {"sha256": digest}}})
        )
        with patch("download.subprocess.run") as curl:
            Path(name).write_bytes(b"released")
            download.fetch_model("khuskhus-file")
            Path(name).write_bytes(b"local experiment")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                download.fetch_model("khuskhus-file")
            curl.assert_not_called()
        self.assertEqual(Path(name).read_bytes(), b"local experiment")

    def test_download_must_match_before_installing(self):
        source = Path("fixture").resolve()
        source.write_bytes(b"wrong file")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            download.fetch((source.as_uri(), "lm/model", "0" * 64), root=Path("models"))
        self.assertFalse(Path("models/lm/model").exists())

    def test_screening_depends_on_original_row_order_and_audio(self):
        samples = np.arange(160, dtype="<i2")
        sf.write("speech.wav", samples, 16000, subtype="PCM_16")
        row = {"id": "keep", "duration": 0.01, "text": "नेपाल", "audio": "speech.wav"}
        prepare.write_rows("pool_parliament", [dict(row, id="drop"), row])
        source = prepare.MANIFESTS / "pool_parliament.jsonl"
        out = prepare.MANIFESTS / "train_parliament.jsonl"
        expected = dict(row, pcm_sha256=hashlib.sha256(samples.tobytes()).hexdigest())
        payload = (json.dumps(expected, ensure_ascii=False) + "\n").encode()
        Path("configs").mkdir()
        Path("configs/parliament-screen.json").write_text(
            json.dumps(
                {
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "excluded_zero_based": [0],
                    "screened_sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        )
        prepare.screened_parliament()
        self.assertEqual(out.read_bytes(), payload)
        sf.write("speech.wav", samples[::-1], 16000, subtype="PCM_16")
        with self.assertRaisesRegex(ValueError, "audio"):
            prepare.screened_parliament()
        source.write_bytes(
            b"".join(reversed(source.read_bytes().splitlines(keepends=True)))
        )
        with self.assertRaisesRegex(ValueError, "source rows"):
            prepare.screened_parliament()
        self.assertEqual(out.read_bytes(), payload)
