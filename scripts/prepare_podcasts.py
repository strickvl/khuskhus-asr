"""Prepare the pinned public Nepal podcast benchmark for local evaluation only."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import soundfile as sf
from freeze import audio_hash
from nepali import normalize
from partition import MAN, rows
from rescore import sha256

REVISION = "740e25277698d71ca5688bd3152910efc712da24"
SOURCE = f"https://huggingface.co/datasets/SamaFiroz/nepali-english-codeswitch-podcasts/resolve/{REVISION}/"
ROOT = Path("data/selector/podcast")
TEST_MANIFEST = "f616308ae1fd077c17db453d42d30b33823a7480eae2d24ff0de252dccc40c50"
TEST_AUDIO = "54aedb884253488d0500ea06f5c1c9374b8ae86b60721d133006db04fce77e98"
TEST_SIGNATURES = "74c3ed6b8fbd9982ba5b46c6729f12f4b41f6052af42522207f18e294bc89384"
EXPECTED = {
    "manifest.jsonl": "a7a680037cc35f5b603f6e83529c76a940f124df9eeeeae1a4a049ae07bc2052",
    "real_dev.jsonl": "6f7b97dbc487d5170c32af823399f2756b45af6d59809b074cf9443a47d5c986",
    "real_test.jsonl": "fc50bea4eb21a46cdbf7ecf8f436f2fb2ea5586d3f12adb41c9e542b394aa2bf",
    "validation-00000-of-00001.parquet": "377abb31e326d61c7ed1e39e012cda253e7cb8a4256233b54c458ef21c442dde",
    "test-00000-of-00004.parquet": "9d2e9ebe7e4f2b3d8395d89b939e6f9615759a67ac38cdd907d032d11108061c",
    "test-00001-of-00004.parquet": "4be99ba8293a3518744d5a709b272b33802bc7ddd8405dcd8c13e87bf0a971fd",
    "test-00002-of-00004.parquet": "b0b9ad0bc3cc206cce2f6b6fd47fd4dbafc3d3c555178e24a271dda560ad7113",
    "test-00003-of-00004.parquet": "24a3dabc844d708038e000ff42f1a97432734eb385c26fc8b4e63f8b71bf8ece",
}
FIELDS = ("utterance_id", "text", "speaker_id", "duration_seconds", "source")


def fetch(name: str) -> Path:
    """Save only an exact match to the frozen file. No login or upload."""
    path = ROOT / "original" / name
    checksum = EXPECTED[name]
    if path.exists():
        if sha256(path) != checksum:
            raise ValueError(f"Different source file {name}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    remote = "data/" + name if name.endswith(".parquet") else name
    with (
        urllib.request.urlopen(SOURCE + remote, timeout=90) as response,
        NamedTemporaryFile(dir=path.parent) as tmp,
    ):
        while chunk := response.read(2**20):
            tmp.write(chunk)
        tmp.flush()
        if sha256(Path(tmp.name)) != checksum:
            raise ValueError(f"Incomplete or changed download {name}")
        path.hardlink_to(tmp.name)
    return path


def sources():
    full, dev, test = (rows(fetch(name)) for name in ("manifest.jsonl", "real_dev.jsonl", "real_test.jsonl"))
    metadata = {r["utterance_id"]: r for r in full}
    ids = {r["utterance_id"] for r in dev + test}
    if (len(dev), len(test), len(ids), len(full), len(metadata)) != (2830, 10214, 13044, 13050, 13050):
        raise ValueError("Check official split sizes or duplicate IDs")
    for row in dev + test:
        uid = row["utterance_id"]
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]+_[0-9]+", uid)
            or row["audio_path"] != f"clips/{uid}.wav"
            or row["speaker_id"].split(":spk:")[0] != uid.rsplit("_", 1)[0]
            or row["source"] != "real_human"
            or not normalize(row["text"])
            or any(row[k] != metadata[uid][k] for k in FIELDS)
        ):
            raise ValueError("Source metadata mismatch")
    return metadata, dev, test


def fingerprint(raw: bytes, seconds: float) -> tuple[str, float]:
    """Keep the supplied samples. The WAVs include extra time beyond the manifest."""
    with sf.SoundFile(io.BytesIO(raw)) as f:
        if f.format != "WAV" or f.subtype != "PCM_16" or f.samplerate != 16000 or f.channels != 1:
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        pcm = f.read(dtype="int16")
    if len(pcm) - round(seconds * 16000) not in (800, 1600):
        raise ValueError("Unexpected audio or padding")
    return hashlib.sha256(pcm.astype("<i2", copy=False)).hexdigest(), len(pcm) / 16000


def prepare(pilot: bool):
    import pyarrow.parquet as pq

    metadata, dev, test = sources()
    split = "pilot_podcast" if pilot else "test_podcast"
    base = ROOT / split
    base.mkdir(parents=True, exist_ok=True)
    manifest = MAN / f"{split}.jsonl"
    details = base / "summary.json"
    if manifest.exists() or details.exists():
        raise FileExistsError("Use a fresh destination")
    inputs = dev if pilot else test
    # In the pilot retain ten recordings across the validation duration range.
    order = sorted(range(len(dev)), key=lambda i: dev[i]["duration_seconds"])
    wanted = {order[round(k * (len(dev) - 1) / 9)] for k in range(10)}
    parts = [n for n in EXPECTED if n.startswith("validation-" if pilot else "test-")]
    all_rows = (
        r
        for name in parts
        for batch in pq.ParquetFile(fetch(name)).iter_batches(batch_size=64)
        for r in batch.to_pylist()
    )
    records, hashes, shows = [], [], {}
    extra_ms = Counter()
    for i, (src, row) in enumerate(zip(inputs, all_rows, strict=True)):
        uid = src["utterance_id"]
        if any(src[k] != row[k] for k in FIELDS) or row["audio"]["path"] != f"{uid}.wav":
            raise ValueError("Split file and audio table disagree")
        if pilot and i not in wanted:
            continue
        raw = row["audio"]["bytes"]
        pcm, duration = fingerprint(raw, src["duration_seconds"])
        extra_ms[round((duration - src["duration_seconds"]) * 1000)] += 1
        dst = base / f"{uid}.wav"
        if dst.exists():
            if sha256(dst) != hashlib.sha256(raw).hexdigest():
                raise ValueError("Different audio at output path")
        else:
            with dst.open("xb") as f:
                f.write(raw)
        episode = uid.rsplit("_", 1)[0]
        show = metadata[uid]["show"]
        if shows.setdefault(episode, show) != show:
            raise ValueError("Episode assigned to two shows")
        records.append(
            {
                "id": uid,
                "group": episode,
                "show": show,
                "speaker": src["speaker_id"],
                "audio": str(dst),
                "duration": duration,
                "text": src["text"],
            }
        )
        hashes.append([pcm, hashlib.sha256(normalize(src["text"]).encode()).hexdigest()])
    if len(records) != (10 if pilot else 10214):
        raise ValueError("Incorrect number of results")
    MAN.mkdir(exist_ok=True, parents=True)
    with manifest.open("x") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    signatures = base / "hashes.json"
    with signatures.open("x") as f:
        json.dump(hashes, f, separators=(",", ":"))
    frequencies = Counter(h[0] for h in hashes)
    summary = {
        "revision": REVISION,
        "pilot": pilot,
        "files": len(records),
        "shows": len(set(shows.values())),
        "episodes": len(shows),
        "audio_s": sum(r["duration"] for r in records),
        "extra_ms": dict(extra_ms),
        "listed_s": sum(r["duration_seconds"] for i, r in enumerate(inputs) if not pilot or i in wanted),
        "duplicate_pcm_extra": len(hashes) - len(frequencies),
        "duplicate_pcm_groups": sum(n > 1 for n in frequencies.values()),
        "validation_episodes_in_test": len(
            {r["utterance_id"].rsplit("_", 1)[0] for r in dev}
            & {r["utterance_id"].rsplit("_", 1)[0] for r in test}
        ),
        "manifest_sha256": sha256(manifest),
        "audio_sha256": audio_hash(manifest),
        "fingerprints_sha256": sha256(signatures),
    }
    with details.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true", help="Only ten validation clips for a pipeline check")
    args = p.parse_args()
    print(prepare(args.pilot))
