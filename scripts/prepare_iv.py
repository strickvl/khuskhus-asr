"""Convert AI4Bharat's Nepali IndicVoices training archives to 16 kHz FLAC and JSONL.

Run from the project root: python scripts/prepare_iv.py --versions 4 5
Source: https://huggingface.co/datasets/ai4bharat/IndicVoices (CC BY 4.0).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import numpy as np
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parents[1]
RATE = 16_000
VERSIONS = range(1, 6)
# The normalized labels include English glosses after the spoken Devanagari
# word, e.g. टेबल [table] or नम्बर (number), as well as sound-event tags.
MARKUP = re.compile(r"<[^<>]*>|\[[^\[\]]*\]|\([^()]*\)|\{[^{}]*\}")
UNCLEAR = re.compile(r"[<\[({]\s*(?:unintelligible|inaudible|unclear)\b", re.IGNORECASE)
DEVA = re.compile(r"[\u0900-\u097f]")


def recordings(
    archive: Path, version: int, staging: Path, counts: Counter
) -> Iterator[tuple[str, bytes, BinaryIO | Path]]:
    """Pair same-stem annotations and WAVs without extracting the archive."""
    seen = set()
    labels = {}
    with gzip.open(archive, "rb") as source, tarfile.open(
        fileobj=source, mode="r|", bufsize=1024**2
    ) as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isfile()):
                raise ValueError(f"Unsafe archive member: {member.name!r}")
            if member.isdir():
                continue
            if path.parent != PurePosixPath("Nepali", f"v{version}", "train") or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,128}\.(json|wav)", path.name
            ):
                counts["unexpected_file"] += 1
                continue
            if path.name in seen:
                raise ValueError(f"Duplicate member: {path.name}")
            seen.add(path.name)
            stem = path.stem
            cached = staging / f"{stem}.wav"
            with tar.extractfile(member) as stream:
                if path.suffix == ".json":
                    if member.size > 16 * 1024**2:
                        raise ValueError(f"Oversize annotation: {path.name}")
                    data = stream.read()
                    if cached.exists():
                        yield stem, data, cached
                        cached.unlink()
                    else:
                        labels[stem] = data
                elif stem in labels:
                    # Most entries are JSON followed by WAV. Spill only large
                    # recordings to disk since libsndfile needs seekable input.
                    with tempfile.SpooledTemporaryFile(max_size=32 * 1024**2, dir=staging) as wav:
                        shutil.copyfileobj(stream, wav, length=1024**2)
                        wav.seek(0)
                        yield stem, labels.pop(stem), wav
                else:
                    with cached.open("xb") as wav:
                        shutil.copyfileobj(stream, wav, length=1024**2)
        # Tar ends before gzip's CRC trailer. Force verification before publishing.
        while source.read(1024**2):
            pass
    counts["missing_audio"] += len(labels)
    counts["missing_annotation"] += sum(1 for _ in staging.glob("*.wav"))


def clips(
    raw: bytes, wav: BinaryIO | Path, counts: Counter
) -> Iterator[tuple[int, str, str, str, np.ndarray]]:
    try:
        meta = json.loads(raw)
    except (ValueError, UnicodeError):
        counts["invalid_json"] += 1
        return
    if not isinstance(meta, dict) or not isinstance(meta.get("normalized"), list) or not meta["normalized"]:
        counts["missing_normalized"] += 1
        return
    speaker = meta.get("speaker_id")
    if not isinstance(speaker, str) or not speaker.strip():
        counts["missing_speaker"] += 1
        return
    report = meta.get("verification_report") or {}
    if meta.get("language", "Nepali") != "Nepali" or (
        isinstance(report, dict) and report.get("wrong_language")
    ):
        counts["wrong_language"] += 1
        return
    try:
        audio = sf.SoundFile(wav, mode="r")
    except sf.LibsndfileError:
        counts["invalid_wav"] += 1
        return
    with audio:
        sr = audio.samplerate
        counts[f"recordings_{sr}Hz"] += 1
        for i, segment in enumerate(meta["normalized"]):
            counts["segments"] += 1
            if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
                counts["invalid_label"] += 1
                continue
            # The nested ID identifies the primary (0) or secondary (1)
            # voice in this channel, not the global ID used for data splits.
            if segment.get("speaker_id", 0) not in (0, "0"):
                counts["secondary_voice"] += 1
                continue
            if UNCLEAR.search(segment["text"]):
                counts["unintelligible"] += 1
                continue
            # Reject an ambiguous label rather than stripping potentially spoken words.
            tags = MARKUP.findall(segment["text"])
            counts["with_markup"] += bool(tags)
            if any(DEVA.search(tag) for tag in tags):
                counts["ambiguous_markup"] += 1
                continue
            text = " ".join(MARKUP.sub(" ", segment["text"]).split())
            if re.search(r"[\[\]{}<>()]", text):
                counts["unbalanced_markup"] += 1
                continue
            if not any(c.isalnum() for c in text):
                counts["empty_text"] += 1
                continue
            try:
                start = round(float(segment["start"]) * sr)
                end = round(float(segment["end"]) * sr)
            except (KeyError, ValueError, TypeError, OverflowError):
                counts["invalid_time"] += 1
                continue
            # Permit small rounding errors at recording boundaries only.
            if not -0.05 * sr <= start < end <= audio.frames + 0.05 * sr:
                counts["invalid_time"] += 1
                continue
            start, end = max(0, start), min(audio.frames, end)
            if end - start < 0.5 * sr:
                counts["too_short"] += 1
                continue
            if end - start > 28 * sr:  # Keep the entire label aligned after 0.95x perturbation.
                counts["too_long"] += 1
                continue
            audio.seek(start)
            samples = audio.read(end - start, dtype="float32", always_2d=True).mean(axis=1)
            if len(samples) != end - start or not np.isfinite(samples).all() or not samples.any():
                counts["invalid_audio"] += 1
                continue
            if sr != RATE:
                samples = soxr.resample(samples, sr, RATE)
            pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
            yield i, text, speaker.strip(), meta.get("scenario", ""), pcm


def prepare(version: int, root: Path = ROOT) -> Counter:
    if version not in VERSIONS:
        raise ValueError(f"Unknown IndicVoices version {version}")
    archive = root / f"data/raw/iv/v{version}_Nepali_train.tgz"
    manifest = root / f"data/manifests/iv_v{version}.jsonl"
    audio_dir = root / f"data/audio/iv/v{version}"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=audio_dir) as work:
        staging = Path(work)
        temp = staging / manifest.name
        with temp.open("w", encoding="utf-8") as out:
            for stem, data, wav in recordings(archive, version, staging, counts):
                counts["recordings"] += 1
                group = "iv_" + re.sub(r"_[01]$", "", stem)
                for i, text, speaker, scenario, pcm in clips(data, wav, counts):
                    uid = f"iv_v{version}_{stem}_{i:04d}"
                    # A changed recording must not mutate audio referenced by
                    # an already published manifest if the rerun is interrupted.
                    digest = hashlib.sha256(pcm).hexdigest()
                    path = audio_dir / digest[:2] / f"{digest}.flac"
                    if not path.exists():
                        path.parent.mkdir(exist_ok=True)
                        sf.write(staging / "clip.flac", pcm, RATE, subtype="PCM_16")
                        (staging / "clip.flac").replace(path)
                    row = {
                        "id": uid, "audio": path.relative_to(root).as_posix(), "text": text,
                        "speaker": speaker, "group": group, "duration": len(pcm) / RATE,
                        "scenario": scenario,
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts["clips"] += 1
                    counts["samples"] += len(pcm)
                if counts["recordings"] % 250 == 0:
                    print(f"v{version}: {counts['recordings']} recordings, {counts['clips']} clips", flush=True)
        if not counts["clips"]:
            raise ValueError(f"No usable clips in {archive}: {dict(counts)}")
        temp.replace(manifest)
    print(json.dumps({"version": version, "hours": counts["samples"] / RATE / 3600, **counts},
                     sort_keys=True), flush=True)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", "--version", type=int, nargs="+", choices=VERSIONS, default=VERSIONS)
    for selected in dict.fromkeys(parser.parse_args().versions):
        prepare(selected)
