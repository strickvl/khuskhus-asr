"""Recover long, unspliced recordings from the IndicVoices development speakers.

Verify each label and its short audio against the released manifest before taking
the original interval, including the input samples between labels.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import itertools
import json
import re
import tarfile
import time
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf
import soxr
from iv_compare import components, dev_parts
from prepare_iv import clips
from rescore import sha256
from score import read

IV = Path("data/manifests/dev_iv.jsonl")


def channels(archive: Path, version: int, wanted: set[str]):
    """Read only the selected source pairs. Never unpack arbitrary paths."""
    pins = {p: h for h, p in (line.split() for line in Path("configs/speech.sha256").read_text().splitlines())}
    if sha256(archive) != pins[str(archive)]:
        raise ValueError("Archive hash changed")
    seen = set()
    cached = {}
    with gzip.open(archive, "rb") as source, tarfile.open(fileobj=source, mode="r|", bufsize=2**20) as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if (
                path.parent != PurePosixPath("Nepali", f"v{version}", "train")
                or path.stem not in wanted
                or path.suffix not in (".json", ".wav")
            ):
                continue
            if path.name in seen or not member.isfile() or not 0 < member.size <= 192 * 2**20:
                raise ValueError("Malformed source member")
            seen.add(path.name)
            with tar.extractfile(member) as f:
                data = f.read()
            past = cached.pop(path.stem, None)
            if past is None:
                cached[path.stem] = data
                continue
            label, wav = (data, past) if path.suffix == ".json" else (past, data)
            yield path.stem, label, io.BytesIO(wav)
        while source.read(2**20):
            pass
    if cached or len(seen) != 2 * len(wanted):
        raise ValueError("Missing selected recording")


def intervals(rows: dict, segments: list, rate: int, frames: int):
    """Stop at a missing label, an overlap longer than 20 ms or a gap over two seconds."""
    run = []
    for i, ref in sorted(rows.items()):
        seg = segments[i]
        start = max(0, round(float(seg["start"]) * rate))
        end = min(frames, round(float(seg["end"]) * rate))
        if not 0 <= start < end <= frames:
            raise ValueError("Invalid boundaries")
        if run and (i != run[-1][0] + 1 or not -0.020 <= (start - run[-1][2]) / rate <= 2.0):
            yield run
            run = []
        run.append((i, start, end, ref))
    if run:
        yield run


def prepare(out: Path, version: int, pilot: bool) -> None:
    if sha256(IV) != json.loads(Path("results/selection.json").read_text())["holdouts"]["dev_iv"]:
        raise ValueError("Unexpected development speech")
    path = out / ("pilot" if pilot else "all") / f"v{version}"
    path.mkdir(exist_ok=False, parents=True)
    refs = read(IV)
    by_speaker = components(refs)
    parts = dev_parts(refs)
    wanted = collections.defaultdict(dict)
    for part in ["fit"] if pilot else ["fit", "check"]:
        for row_index in parts["calibration" if part == "fit" else "check"]:
            r = refs[row_index]
            if not r["id"].startswith(f"iv_v{version}_") or r["scenario"] not in ("Extempore", "Conversation"):
                continue
            stem, index = r["id"][6:].rsplit("_", 1)
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", stem) or int(index) in wanted[stem]:
                raise ValueError("Malformed or duplicate recording ID")
            wanted[stem][int(index)] = dict(r, part=part, cluster=by_speaker[r["speaker"]])
    candidates = {
        k: v
        for k, v in wanted.items()
        if len(v) > 1 and sum(r["duration"] for r in v.values()) + (len(v) - 1) * 2 >= 45
    }
    archive = Path(f"data/raw/iv/v{version}_Nepali_train.tgz")
    print("scan", archive, len(candidates), "channels", flush=True)
    start_t = time.perf_counter()
    totals = collections.Counter()
    records = []
    for stem, label, wav in channels(archive, version, set(candidates)):
        rows = candidates[stem]
        meta = json.loads(label)
        normalized = meta["normalized"]
        # Reconstruct the individual labels AND PCM bytes using the released slicing code.
        found = set()
        for i, text, speaker, scenario, pcm in clips(label, wav, collections.Counter()):
            if i not in rows:
                continue
            ref = rows[i]
            if (
                ref["text"] != text
                or ref["speaker"] != speaker
                or ref["scenario"] != scenario
                or ref["pcm_sha256"] != hashlib.sha256(pcm).hexdigest()
                or ref["duration"] != len(pcm) / 16000
            ):
                raise ValueError("Development clip does not match the source channel")
            found.add(i)
        if found != set(rows):
            raise ValueError("Missing label")
        wav.seek(0)
        totals["checked_clips"] += len(found)
        totals["channels"] += 1
        with sf.SoundFile(wav) as audio:
            rate = audio.samplerate
            for run in intervals(rows, normalized, rate, audio.frames):
                a, b = run[0][1], run[-1][2]
                if len(run) < 2 or b - a < 45 * rate:
                    continue
                first = run[0][3]
                if any(
                    len({r[3][k] for r in run}) != 1
                    for k in ("group", "speaker", "part", "cluster", "scenario")
                ):
                    raise ValueError("Unexpected group")
                audio.seek(a)
                x = audio.read(b - a, dtype="float32", always_2d=True).mean(axis=1)
                if len(x) != b - a or not np.isfinite(x).all():
                    raise ValueError("Bad audio")
                if rate != 16000:
                    x = soxr.resample(x, rate, 16000)
                pcm = np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")
                digest = hashlib.sha256(pcm).hexdigest()
                local = path / (digest + ".flac")
                if local.exists():
                    raise ValueError("Duplicate window")
                sf.write(local, pcm, 16000, subtype="PCM_16")
                saved, sr = sf.read(local, dtype="int16")
                if sr != 16000 or not np.array_equal(saved, pcm):
                    raise ValueError("Different audio after saving")
                record = {
                    "id": "window_" + digest,
                    "part": first["part"],
                    "group": first["cluster"],
                    "scenario": first["scenario"],
                    "audio": str(local),
                    "text": " ".join(r[3]["text"] for r in run),
                    "duration": len(pcm) / 16000,
                    "labels": len(run),
                    "gaps_s": sum((f[1] - p[2]) / rate for p, f in itertools.pairwise(run)),
                    "source_ids": [r[3]["id"] for r in run],
                }
                records.append(record)
                totals[record["part"]] += 1
        if totals["channels"] % 25 == 0:
            print("progress", version, dict(totals), round(time.perf_counter() - start_t), flush=True)
        if pilot and len(records) >= 2:
            break
    if not records:
        raise ValueError("No matching recordings")
    manifest = path / "windows.jsonl"
    with manifest.open("x") as f:
        for record in sorted(records, key=lambda r: r["id"]):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    meta = {
        "pilot": pilot,
        "dev": sha256(IV),
        "totals": totals,
        "windows": sha256(manifest),
        "version": version,
        "audio_s": sum(r["duration"] for r in records),
        "source_labels": sum(r["labels"] for r in records),
        "groups": len({r["group"] for r in records}),
        "runtime_s": time.perf_counter() - start_t,
    }
    with (path / "summary.json").open("x") as f:
        json.dump(meta, f, indent=2)
    print("finished", json.dumps(meta), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", type=int, choices=[1, 2, 3])
    p.add_argument("--out", type=Path, default=Path("data/selector/natural"))
    p.add_argument(
        "--pilot", action="store_true", help="Stop after two calibration examples on the chosen archive"
    )
    args = p.parse_args()
    prepare(args.out, args.version, args.pilot)
