"""Replay continuous Nepali speech, checking every final word and time against the release."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

from benchmark_fast import corpus, live_summary
from build_fast import OUTPUT
from long_form_eval import check_weights, recordings
from prepare_fast import UNPACKED_SHA256
from rescore import sha256
from score import score
from transcribe import (
    DEFAULT_BIN,
    DEFAULT_VAD,
    Recognizer,
    decode,
    load_audio,
    validate_result,
)
from transcribe_live import replay

MODEL = Path("models/khuskhus-ready/model.tzf")
LIVE = OUTPUT / "native/live"
SINGLE = OUTPUT / "native/khuskhus"


@contextmanager
def runner(binary: Path, mode: str):
    """Request word times in both modes. Keep the same model loaded for every input."""
    with subprocess.Popen(
        [binary, MODEL, DEFAULT_VAD, "ne", "4", "4", "1", mode],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as proc:
        try:
            yield Recognizer(proc, None, 4, mode)
        finally:
            proc.stdin.close()
        if proc.stdout.readline() or proc.wait():
            raise RuntimeError(f"Unexpected output or exit from {binary}")


def compare_words(reference: dict, result: dict, mode: str, index: int) -> None:
    for key in ("audio_s", "text", "words"):
        if result[key] != reference[key]:
            raise ValueError(f"{mode} differed from file mode on {key} for input {index}")


def compare_all(rows: list[dict]) -> dict:
    """Compare native WAV input, complete PCM and 320 ms PCM updates from the same clips."""
    audio = corpus(rows)
    signature = hashlib.sha256()
    words = 0
    drafts = []
    cmd = [SINGLE, "--json", *(r["audio"] for r in rows)]
    with (
        runner(DEFAULT_BIN, "file") as file,
        runner(LIVE, "draft") as live,
        subprocess.Popen(cmd, stdout=subprocess.PIPE) as binary,
    ):
        try:
            for i, row in enumerate(rows, 1):
                wave = load_audio(Path(row["audio"]))
                baseline = decode(file, wave)
                final = replay(live, wave)
                direct = json.loads(binary.stdout.readline())
                validate_result(direct, "file", len(wave))
                compare_words(baseline, final, "live", i)
                compare_words(baseline, direct, "standalone", i)
                trace = [row["id"], baseline["text"], baseline["words"]]
                signature.update((json.dumps(trace, ensure_ascii=False) + "\n").encode())
                words += len(baseline["words"])
                drafts.append({"hyp": final["text"], **final})
                if i % 10 == 0:
                    print("Verified", i, "of", len(rows), flush=True)
            if binary.stdout.readline() or binary.wait():
                raise RuntimeError("Standalone runner did not finish cleanly")
        finally:
            # Close our read end before waiting if verification fails mid-batch.
            binary.stdout.close()
    preview, elapsed = live_summary(rows, drafts)
    return {
        **audio, "release": score(rows, drafts)[0], **preview, **elapsed,
        "words_matched": words, "word_trace_sha256": signature.hexdigest(),
        "max_duration_s": max(row["duration"] for row in rows),
    }


def verify(root: Path, pilot: bool) -> dict:
    check_weights()
    if sha256(MODEL) != UNPACKED_SHA256:
        raise ValueError("Check the uncompressed KhusKhus model")
    files = {"model": MODEL, "vad": DEFAULT_VAD, "release": DEFAULT_BIN, "live": LIVE, "standalone": SINGLE}
    hashes = {k: sha256(v) for k, v in files.items()}
    parts = {"pilot": True} if pilot else {"calibration": True, "check": False}
    reports = {}
    for part, fit in parts.items():
        rows = recordings(root, pilot, calibration=fit)
        reports[part] = compare_all(rows)
        if reports[part]["pcm_sha256"] != corpus(recordings(root, pilot, calibration=fit))["pcm_sha256"]:
            raise ValueError("Audio changed during verification")
    if hashes != {k: sha256(v) for k, v in files.items()}:
        raise ValueError("A runner or model changed")
    return {"files": hashes, "threads": 4, "beam": 4, "pilot": pilot, "parts": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/selector/natural"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    report = verify(args.root, args.pilot)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    for label, item in report["parts"].items():
        print(label, item["clips"], "matched,", item["words_matched"], "word times")
