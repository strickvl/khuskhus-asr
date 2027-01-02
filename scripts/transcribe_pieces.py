"""Experimental long interviews. Choose a transcript for each internal speech segment."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

from build_fast import OUTPUT, ROOT
from cpu_cli import check_runtime, cli_errors, read_recording

with cli_errors(__name__):
    import numpy as np
    from rescore import sha256
    from transcribe import DEFAULT_MODEL, DEFAULT_VAD, Recognizer
    from transcribe_fast import fast_runtime

CHOICE = "4b6b8c7e5d7859d76eaadcad02da3ccd5f3a035d2927cabbdc8f36c47f6239ff"
VAD = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


def settings(threads: int, stock: bool) -> argparse.Namespace:
    spoken = ROOT / "models/khuskhus-ne-spoken"
    binary = OUTPUT / "native/pieces"
    check_runtime(DEFAULT_MODEL, DEFAULT_VAD, binary, spoken)
    choice = ROOT / "results/spoken-choice.json"
    if sha256(choice) != CHOICE or sha256(DEFAULT_VAD) != VAD:
        raise ValueError("Expected the original interview settings and voice detector")
    for filename, digest in json.loads(choice.read_text())["files"].items():
        if sha256(spoken / filename) != digest:
            raise ValueError(f"Incorrect interview scorer file {filename}")
    return argparse.Namespace(bin=binary, mode="file", beam=32, model=DEFAULT_MODEL,
                              vad=DEFAULT_VAD, rescore=spoken, threads=threads, stock_rescore=stock)


def decode(rec: Recognizer, pcm: np.ndarray) -> dict:
    if (pcm.ndim != 1 or pcm.dtype != np.dtype("<f4") or not pcm.flags.c_contiguous
            or not len(pcm) or not np.isfinite(pcm).all()):
        raise ValueError("Expected finite, contiguous mono float32 audio")
    process = rec.process
    assert process.stdin is not None and process.stdout is not None and rec.rescorer is not None
    process.stdin.write(struct.pack("<I", len(pcm)))
    process.stdin.write(memoryview(pcm).cast("B"))
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"Missing piece search result (exit code {process.poll()})")
    result = json.loads(line)
    pieces = result.get("piece_nbest")
    if result.get("samples") != len(pcm) or not isinstance(pieces, list):
        raise ValueError("Unexpected piece search response")
    texts = []
    for row in pieces:
        if not isinstance(row, list) or not 1 <= len(row) <= 64:
            raise ValueError("Invalid number of candidates")
        for candidate in row:
            if (not isinstance(candidate, dict) or not isinstance(candidate.get("text"), str)
                    or type(candidate.get("score")) not in (int, float) or not math.isfinite(candidate["score"])):
                raise ValueError("Invalid speech candidate")
        text = rec.rescorer.choose(row)
        if text:
            texts.append(text)
    return {"text": " ".join(texts), "pieces": len(pieces), "audio_s": len(pcm) / 16000}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stock-rescore", action="store_true", help="Disable shared-prefix scoring")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("audio", nargs="+", type=Path)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    with fast_runtime(settings(args.threads, args.stock_rescore)) as rec:
        for path in args.audio:
            row = decode(rec, read_recording(path))
            print(json.dumps(row, ensure_ascii=False) if args.json else row["text"], flush=True)


if __name__ == "__main__":
    with cli_errors(__name__):
        main()
