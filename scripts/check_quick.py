"""Verify the standalone WAV/FLAC command against release text and fresh word timestamps."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
from build_fast import EMBEDDED, OUTPUT
from freeze import audio_hash
from prepare_fast import UNPACKED_SHA256
from rescore import sha256
from score import aligned, read
from transcribe import (
    DEFAULT_BIN,
    DEFAULT_MODEL,
    DEFAULT_VAD,
    Recognizer,
    decode,
    load_audio,
    validate_result,
)


def check_words(rows: list[dict], predictions: list[dict], binary: Path, model: Path) -> dict:
    """Compare the Rust loader with Python's PCM reader, preserving input order."""
    command = [DEFAULT_BIN, model, DEFAULT_VAD, "ne", "4", "4", "1", "file"]
    digest = hashlib.sha256()
    words = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as runner:
        rec = Recognizer(runner, None, 4)
        assert runner.stdin and runner.stdout
        # Bound argument size for long paths and large manifests.
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            paths = [r["audio"] for r in batch]
            with subprocess.Popen([binary, "--json", *paths], stdout=subprocess.PIPE) as quick:
                assert quick.stdout
                for index, row in enumerate(batch, start):
                    pcm = load_audio(Path(row["audio"]))
                    expected = decode(rec, pcm)
                    result = json.loads(quick.stdout.readline())
                    validate_result(result, "file", len(pcm))
                    if (result["text"] != expected["text"] or result["text"] != predictions[index]["hyp"]
                            or result["words"] != expected["words"] or result["audio_s"] != expected["audio_s"]):
                        raise ValueError(f"Different text, duration or timestamps at row {index}")
                    trace = [row["id"], result["text"], result["words"]]
                    digest.update((json.dumps(trace, ensure_ascii=False) + "\n").encode())
                    words += len(result["words"])
                if quick.stdout.readline() or quick.wait():
                    raise RuntimeError("Standalone runner did not finish cleanly")
            print(start + len(batch), "of", len(rows), "matched", flush=True)
        runner.stdin.close()
        if runner.stdout.readline() or runner.wait():
            raise RuntimeError("Reference runner did not finish cleanly")
    return {"files": len(rows), "matched": len(rows), "words_matched": words,
            "word_trace_sha256": digest.hexdigest()}


def check_pipe(binary: Path, path: Path) -> None:
    """Run from an empty directory on exactly the same samples in both representations."""
    pcm = load_audio(path)
    with tempfile.TemporaryDirectory() as work:
        wav = Path(work) / "नमुना.wav"
        sf.write(wav, pcm, 16000, subtype="PCM_16")
        raw = sf.read(wav, dtype="int16")[0].astype("<i2").tobytes()
        command = [binary, "--json"]
        file = json.loads(subprocess.check_output([*command, wav], cwd=work))
        pipe = json.loads(subprocess.check_output([*command, "-"], cwd=work, input=raw))
        for key in ("text", "words", "audio_s"):
            if file[key] != pipe[key]:
                raise ValueError(f"Different {key} for signed 16-bit pipe input")
        for data in (b"", raw[:-1]):
            proc = subprocess.run([*command, "-"], cwd=work, input=data, capture_output=True, check=False)
            if proc.returncode == 0 or proc.stdout:
                raise ValueError("Invalid input accepted")


def verify(manifest: Path, baseline: Path, pilot: bool, *, standalone: bool = False) -> dict:
    lock = json.loads(Path("results/selection.json").read_text())
    meta = json.loads(baseline.with_suffix(".run.json").read_text())
    binary = OUTPUT / "native" / ("khuskhus" if standalone else "quick")
    info = json.loads(binary.with_suffix(".json").read_text())
    if standalone and info.get("embedded") != EMBEDDED:
        raise ValueError("Incorrect embedded model inventory")
    model = Path("models/khuskhus-ready/model.tzf")
    if (sha256(binary) != info["sha256"] or sha256(model) != UNPACKED_SHA256
            or any(sha256(Path(file)) != digest for file, digest in info["patches"].items())):
        raise ValueError("Check the native build and prepared weights")
    split = manifest.stem
    if (sha256(manifest) != lock["holdouts"][split] or meta["manifest_sha256"] != sha256(manifest)
            or audio_hash(manifest) != lock["audio"][split] or sha256(baseline) != meta["predictions_sha256"]
            or meta["mode"] != "file" or meta["beam"] != 4 or meta.get("rescorer")
            or meta["sha256"] != sha256(DEFAULT_MODEL) or meta["vad_sha256"] != sha256(DEFAULT_VAD)):
        raise ValueError("Use the original manifest, audio and beam-four file predictions for this host")
    rows = read(manifest)
    predictions = aligned(rows, baseline)
    if pilot:
        ordered = sorted(range(len(rows)), key=lambda i: rows[i]["duration"])
        indices = sorted({ordered[round(i * (len(rows) - 1) / 7)] for i in range(8)})
        rows, predictions = ([items[i] for i in indices] for items in (rows, predictions))
    stock = sha256(DEFAULT_BIN)
    if standalone:
        check_pipe(binary, Path(rows[-1]["audio"]))
    result = check_words(rows, predictions, binary, model)
    if (sha256(DEFAULT_BIN) != stock or sha256(binary) != info["sha256"] or sha256(model) != UNPACKED_SHA256
            or sha256(baseline) != meta["predictions_sha256"] or audio_hash(manifest) != lock["audio"][split]):
        raise ValueError("Inputs or executables changed")
    result.update(predictions_sha256=meta["predictions_sha256"], audio_sha256=lock["audio"][split])
    return {binary.name: info["sha256"], "prepared_model": UNPACKED_SHA256, "stock": stock,
            "pilot": pilot, "sets": {split: result}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Check eight recordings spanning the length range")
    parser.add_argument("--standalone", action="store_true", help="Check the embedded khuskhus executable and PCM input")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    report = verify(args.manifest, args.baseline, args.pilot, standalone=args.standalone)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
