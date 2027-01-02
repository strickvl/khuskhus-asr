"""Exercise the public input and event protocol without requiring trained weights."""

import io
import json
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from transcribe import Recognizer
from transcribe_live import CHUNK, FIRST_CHUNK, chunks, events, main, raw_chunks


def runner(*lines):
    output = "".join(json.dumps(line) + "\n" for line in lines)
    pipes = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(output.encode()), poll=lambda: 1)
    return Recognizer(pipes, None, 4, "draft")


class LiveTests(unittest.TestCase):
    def test_paced_needs_a_stream_and_selects_its_own_runner(self):
        for args in (["--paced", "clip.wav"], ["--paced", "--pcm", "s16le", "--bin", "custom"]):
            with self.subTest(args=args), patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                main(args)
        with (
            patch("sys.stdin") as stream,
            patch("sys.stdout", new_callable=io.StringIO),
            patch("transcribe_live.runtime") as runtime,
            patch("transcribe_live.events", return_value=[]),
            patch.object(Path, "is_file", return_value=True),
        ):
            stream.isatty.return_value = False
            main(["--pcm", "s16le", "--paced", "--json"])
            self.assertEqual(runtime.call_args.args[0].bin.name, "paced")

    def test_interactive_terminal_is_not_a_pcm_source(self):
        with patch("sys.stdin") as terminal, patch("sys.stderr", new_callable=io.StringIO) as error:
            terminal.isatty.return_value = True
            with self.assertRaises(SystemExit) as failure:
                main(["--pcm", "s16le"])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("Pipe raw 16 kHz", error.getvalue())

    def test_incomplete_chunk_is_not_discarded(self):
        data = np.linspace(-1, .9, FIRST_CHUNK + CHUNK + 1, dtype="<f4")
        for parts in (raw_chunks(io.BytesIO(data.tobytes()), "f32le"), chunks(data)):
            first, second, last = parts
            self.assertEqual([len(first), len(second), len(last)], [7320, 5120, 1])
            np.testing.assert_array_equal(np.concatenate([first, second, last]), data)

    def test_signed_little_endian_and_truncated_sample(self):
        buf = struct.pack("<hhh", -32768, 0, 16384)
        pcm, = raw_chunks(io.BytesIO(buf), "s16le")
        np.testing.assert_array_equal(pcm, [-1., 0., .5])
        with self.assertRaises(ValueError):
            list(raw_chunks(io.BytesIO(buf[:-1]), "s16le"))

    def test_reads_may_end_in_the_middle_of_a_sample(self):
        class ShortReads(io.BytesIO):
            def read(self, n):
                return super().read(min(n, 3))

        for fmt, buf in (("s16le", struct.pack("<hh", -32768, 16384)),
                         ("f32le", struct.pack("<ff", -1., .5))):
            pcm, = raw_chunks(ShortReads(buf), fmt)
            np.testing.assert_array_equal(pcm, [-1., .5])
            with self.assertRaises(ValueError):
                list(raw_chunks(ShortReads(buf[:-1]), fmt))

    def test_preview_arrives_before_final_and_before_next_chunk(self):
        rec = runner({"delta": "मेरो", "audio_s": .32, "elapsed_s": .01},
                     {"delta": "", "audio_s": .64, "elapsed_s": .009},
                     {"text": "मेरो नाम", "audio_s": .64, "elapsed_s": .04})
        pcm = np.ones(CHUNK, dtype="<f4")
        stream = events(rec, [pcm, pcm])
        self.assertEqual(next(stream)["delta"], "मेरो")
        wire = struct.pack("<I", CHUNK) + pcm.tobytes()
        self.assertEqual(rec.process.stdin.getvalue(), wire)
        final, = stream
        self.assertEqual(final["event"], "final")
        self.assertEqual(final["draft_count"], 1)
        self.assertEqual(final["first_draft_audio_s"], .32)
        self.assertEqual(final["text"], "मेरो नाम")
        self.assertEqual(rec.process.stdin.getvalue(), wire * 2 + bytes(4))

    def test_silence_and_bad_inputs(self):
        pcm = np.zeros(80)
        rec = runner({"delta": "", "audio_s": .005, "elapsed_s": 0.},
                     {"text": "", "audio_s": .005, "elapsed_s": .002})
        final, = events(rec, [pcm])
        self.assertIsNone(final["first_draft_audio_s"])
        self.assertEqual(final["draft_count"], 0)
        for blocks in ([], [np.empty(0)], [[np.inf]], [np.zeros(16001)], [np.zeros((2, 2))]):
            with self.assertRaises(ValueError):
                list(events(runner(), blocks))
        with self.assertRaises(ValueError):
            list(events(runner({"delta": "a", "audio_s": .2, "elapsed_s": .1}), [pcm]))
        with self.assertRaises(RuntimeError):
            list(events(runner(), [pcm]))


if __name__ == "__main__":
    unittest.main()
