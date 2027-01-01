"""Focused tests for the IndicVoices raw-archive importer."""
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.prepare_iv import prepare


def wav(rate: int, seconds: int = 2, stereo: bool = False) -> bytes:
    buf = io.BytesIO()
    samples = np.zeros(rate * seconds, np.float32)
    samples[rate:] = 0.4 * np.sin(2 * np.pi * 440 * np.arange(len(samples) - rate) / rate)
    if stereo:
        samples = np.column_stack((samples, np.zeros_like(samples)))
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def label(speaker: str, *segments: dict) -> bytes:
    return json.dumps({
        "speaker_id": speaker, "language": "Nepali", "scenario": "Conversation",
        "normalized": segments, "verbatim": [{"text": "should not appear"}],
    }).encode()


def segment(text: str = "नमस्ते", start: float = 1, end: float = 2, voice: int = 0) -> dict:
    return {"start": start, "end": end, "text": text, "speaker_id": voice}


class PrepareIVTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.archive = self.root / "data/raw/iv/v5_Nepali_train.tgz"
        self.archive.parent.mkdir(parents=True)
        self.manifest = self.root / "data/manifests/iv_v5.jsonl"

    def write(self, entries: list[tuple[str, bytes]]):
        with tarfile.open(self.archive, mode="w:gz") as archive:
            for name, data in entries:
                member = tarfile.TarInfo(f"Nepali/v5/train/{name}")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))

    def test_channels_share_group_not_speaker_and_resample_correct_interval(self):
        self.write([
            ("call_0.json", label("SpeakerA", segment("<uhh> टेबल [table] नम्बर (number) [noise] ।"))),
            ("call_0.wav", wav(8000)),
            ("call_1.wav", wav(44100, stereo=True)),
            ("call_1.json", label("SpeakerB", segment("हजुर", end=1.75))),
        ])
        counts = prepare(5, self.root)
        self.assertEqual(counts["samples"], 28_000)
        rows = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        self.assertEqual([r["text"] for r in rows], ["टेबल नम्बर ।", "हजुर"])
        self.assertEqual([r["speaker"] for r in rows], ["SpeakerA", "SpeakerB"])
        self.assertEqual([r["group"] for r in rows], ["iv_call", "iv_call"])
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])
        for row, peak in zip(rows, (0.4, 0.2)):
            self.assertTrue(row["audio"].startswith("data/audio/iv/"))
            path = self.root / row["audio"]
            info = sf.info(path)
            self.assertEqual((info.format, info.subtype, info.channels), ("FLAC", "PCM_16", 1))
            samples, rate = sf.read(path)
            self.assertEqual(rate, 16_000)
            self.assertEqual(row["duration"], len(samples) / rate)
            self.assertAlmostEqual(max(abs(samples[200:-200])), peak, places=3)
        original = self.manifest.read_bytes()
        self.assertEqual(prepare(5, self.root), counts)
        self.assertEqual(original, self.manifest.read_bytes())

    def test_skip_counts_and_preserve_original_segment_index(self):
        self.write([
            ("a.json", label("Speaker", segment("<unintelligible> हजुर"), segment("[noise]"),
                             segment(voice=1), segment(end=32), segment(end=1.05), segment(start=-9),
                             segment(start=0, end=1), segment(), {})),
            ("a.wav", wav(8000, seconds=32)),
            ("b.json", b"{}"), ("b.wav", wav(8000)),
            ("c.json", label("Speaker", segment())), ("d.wav", wav(8000)),
            ("e.json", b"invalid json"), ("e.wav", wav(8000)),
            ("f.json", label("Speaker", segment())), ("f.wav", b"not a wav"),
        ])
        counts = prepare(5, self.root)
        for key in ("clips", "unintelligible", "empty_text", "secondary_voice", "too_long", "too_short",
                    "invalid_time", "invalid_audio", "invalid_label", "missing_normalized", "missing_audio",
                    "missing_annotation", "invalid_json", "invalid_wav"):
            self.assertEqual(counts[key], 1, key)
        self.assertEqual(json.loads(self.manifest.read_text())["id"], "iv_v5_a_0007")

    def test_reject_ambiguous_spoken_text_but_keep_english_glosses_out_of_targets(self):
        parts = ["ठीक {Unintelligible}", "राम [ग्रान्ड]", "अधुरो [noise", "यो टेबल [table]"]
        self.write([("d.json", label("a", *(segment(t) for t in parts))), ("d.wav", wav(16000))])
        counts = prepare(5, self.root)
        for key in ["unintelligible", "ambiguous_markup", "unbalanced_markup", "clips"]:
            self.assertEqual(counts[key], 1)
        self.assertEqual(json.loads(self.manifest.read_text())["text"], "यो टेबल")

    def test_failed_reruns_preserve_prior_manifest_and_audio(self):
        pair = [("a.json", label("Speaker", segment())), ("a.wav", wav(8000))]
        self.write(pair)
        prepare(5, self.root)
        original = self.manifest.read_bytes()
        path = self.root / json.loads(original)["audio"]
        audio = path.read_bytes()
        for bad in ([("../escape.json", b"{}")], pair + pair, [("orphan.json", b"{}")]):
            self.write(bad)
            with self.assertRaises(ValueError):
                prepare(5, self.root)
            self.assertEqual(original, self.manifest.read_bytes())
        self.write([pair[0], ("a.wav", wav(44100, stereo=True))])
        self.archive.write_bytes(self.archive.read_bytes()[:-4])
        with self.assertRaises(EOFError):
            prepare(5, self.root)
        self.assertEqual(original, self.manifest.read_bytes())
        self.assertEqual(audio, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
