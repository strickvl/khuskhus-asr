"""Print provisional Nepali text from a recording or raw 16 kHz mono PCM on stdin.

Append each draft delta verbatim. Replace the entire draft with the final text.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

from build_fast import OUTPUT
from cpu_cli import check_runtime, cli_errors, read_recording

with cli_errors(__name__):
    import numpy as np
    from transcribe import (
        DEFAULT_MODEL,
        DEFAULT_VAD,
        Recognizer,
        runtime,
        validate_result,
    )

CHUNK = 5120  # one 320 ms model update at 16 kHz
# First convolution needs 32 + 13 filterbank frames. Frame i ends at 160*i + 280.
# Start on that boundary, then advance by 320 ms instead of waiting for 640 ms.
FIRST_CHUNK = (32 + 13 - 1) * 160 + 280


def raw_chunks(source: BinaryIO, fmt: str) -> Iterator[np.ndarray]:
    """Accept a headerless stream. Never drop a trailing partial chunk."""
    dtype = np.dtype({"s16le": "<i2", "f32le": "<f4"}[fmt])
    size = FIRST_CHUNK * dtype.itemsize
    while buf := source.read(size):
        if len(buf) < size:
            # A pipe may deliver less than a full sample. Only EOF ends a chunk.
            buf = bytearray(buf)
            while len(buf) < size and (part := source.read(size - len(buf))):
                buf.extend(part)
        if len(buf) % dtype.itemsize:
            raise ValueError(f"Incomplete {fmt} sample at end of input")
        pcm = np.frombuffer(buf, dtype=dtype)
        if fmt == "s16le":
            pcm = pcm.astype(np.float32) / 32768
        yield pcm
        size = CHUNK * dtype.itemsize


def chunks(pcm: np.ndarray) -> Iterator[np.ndarray]:
    if len(pcm):
        yield pcm[:FIRST_CHUNK]
    for start in range(FIRST_CHUNK, len(pcm), CHUNK):
        yield pcm[start:start + CHUNK]


def events(rec: Recognizer, blocks: Iterable[np.ndarray]) -> Iterator[dict]:
    """Send at most one chunk at a time. A zero-length frame requests a file final."""
    proc = rec.process
    if rec.mode != "draft" or rec.rescorer or not proc.stdin or not proc.stdout:
        raise ValueError("Expected the live runner with open pipes")

    def exchange(pcm: np.ndarray) -> dict:
        proc.stdin.write(struct.pack("<I", len(pcm)))
        proc.stdin.write(memoryview(pcm).cast("B"))
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Live runner exited early ({proc.poll()})")
        return json.loads(line)

    first = None
    samples = previews = 0
    active = slowest = 0.
    for block in blocks:
        data = np.ascontiguousarray(block, dtype="<f4")
        if data.ndim != 1 or not 1 <= len(data) <= 16000 or not np.isfinite(data).all():
            raise ValueError("Use finite mono chunks of one to 16,000 samples")
        samples += len(data)
        row = exchange(data)
        if (not isinstance(row.get("delta"), str)
                or not math.isclose(row["audio_s"], samples / 16000, abs_tol=.0001)
                or not math.isfinite(row["elapsed_s"]) or row["elapsed_s"] < 0):
            raise ValueError("Invalid live update")
        active += row["elapsed_s"]
        slowest = max(slowest, row["elapsed_s"])
        if row["delta"]:
            previews += 1
            if first is None:
                first = row["audio_s"]
            yield {"event": "draft", **row}

    if not samples:
        raise ValueError("No audio received")
    row = exchange(np.empty(0, dtype="<f4"))
    validate_result(row, "file", samples)
    yield {"event": "final", **row, "first_draft_audio_s": first, "draft_count": previews,
           "max_chunk_s": slowest, "finish_s": max(0., row["elapsed_s"] - active)}


def replay(rec: Recognizer, pcm: np.ndarray) -> dict:
    """Measure draft quality before the authoritative file result replaces it."""
    updates = events(rec, chunks(pcm))
    draft = []
    for row in updates:
        if row["event"] == "final":
            return {**row, "draft_text": "".join(draft)}
        draft.append(row["delta"])
    raise RuntimeError("Missing live final")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vad", type=Path, default=DEFAULT_VAD)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    runner = parser.add_mutually_exclusive_group()
    runner.add_argument("--bin", type=Path)
    runner.add_argument("--paced", action="store_true",
                        help="Flush previews before completing previous segments. For paced PCM input")
    parser.add_argument("--pcm", choices=("s16le", "f32le"), help="Read raw, headerless audio from stdin")
    parser.add_argument("--json", action="store_true", help="Write newline-delimited draft and final events")
    parser.add_argument("audio", nargs="*", type=Path, help="Local files to replay in chunks")
    parser.set_defaults(mode="draft", rescore=None)
    args = parser.parse_args(argv)
    if bool(args.pcm) == bool(args.audio):
        parser.error("Pass either --pcm for stdin or one or more local files")
    if args.paced and not args.pcm:
        parser.error("--paced requires --pcm and a stream on stdin")
    if args.pcm and sys.stdin.isatty():
        parser.error("Pipe raw 16 kHz mono PCM to stdin or pass a recording path")
    if min(args.beam, args.threads) <= 0:
        parser.error("Use positive beam and thread counts")
    name = "paced" if args.paced else "live"
    args.bin = args.bin or OUTPUT / "native" / name
    check_runtime(args.model, args.vad, args.bin)
    args.bin = args.bin.absolute()

    with runtime(args) as rec:
        for path in args.audio or [None]:
            blocks = chunks(read_recording(path)) if path is not None else raw_chunks(sys.stdin.buffer, args.pcm)
            if not args.json:
                print("Draft  ", end="", file=sys.stderr, flush=True)
            for row in events(rec, blocks):
                if args.json:
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                elif row["event"] == "draft":
                    print(row["delta"], end="", file=sys.stderr, flush=True)
                else:
                    print(file=sys.stderr, flush=True)
                    print(row["text"], flush=True)


if __name__ == "__main__":
    with cli_errors(__name__):
        main()
