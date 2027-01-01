"""Prepare Nepali audio and per-recording manifests from the original archives."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import soxr

RAW = Path("data/raw")
AUDIO = Path("data/audio")
MANIFESTS = Path("data/manifests")


def write_rows(name: str, rows: list[dict]) -> None:
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{name} has missing or repeated identifiers")
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    file = MANIFESTS / f"{name}.jsonl"
    with file.with_suffix(".tmp").open("w") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    file.with_suffix(".tmp").replace(file)
    print(f"{name}: {len(rows):,} clips / {sum(r['duration'] for r in rows)/3600:.3f} h", flush=True)


def save(content: bytes, dst: Path) -> dict:
    audio, rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        audio = soxr.resample(audio, rate, 16000)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Bad audio: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix == ".wav":
        if rate != 16000:
            raise ValueError("Original evaluation WAV must be 16 kHz")
        dst.write_bytes(content)
    else:
        sf.write(dst, audio, 16000, subtype="PCM_16")
    return {"audio": str(dst), "duration": len(audio)/16000}


def fleurs(split: str) -> None:
    raw = RAW / "fleurs"
    table = {}
    for line in (raw / f"{split}.tsv").read_text().splitlines():
        gid, filename, _, text, _, samples, gender = line.split("\t")
        table[filename] = (gid, text, int(samples), gender)
    if len(table) != {"dev": 305, "train": 3332, "test": 726}[split]:
        raise ValueError("Unexpected FLEURS file count")
    ids = list(table)
    rows = {}
    with tarfile.open(raw / f"{split}.tar.gz", "r|gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            filename = Path(item.name).name
            gid, text, samples, gender = table.pop(filename)
            if not re.fullmatch(r"[0-9]+\.wav", filename):
                raise ValueError(filename)
            dest = AUDIO / "fleurs" / split / filename
            record = save(archive.extractfile(item).read(), dest)
            if round(16000 * record["duration"]) != samples:
                raise ValueError(f"{filename} does not match official metadata")
            rows[filename] = dict(record, id="fleurs_" + dest.stem, filename=filename,
                                  group=f"fleurs_{gid}", text=text, gender=gender)
    if table:
        raise ValueError(f"Missing {len(table)} files")
    write_rows(f"{split}_fleurs", [rows[key] for key in ids])


def neptel() -> None:
    raw = RAW / "neptel/v0.2"
    items = json.loads((raw / "references.json").read_text())["segments"]
    rows = []
    for r in items:
        filename = r["seg"]
        if Path(filename).name != filename:
            raise ValueError(filename)
        content = (raw / "audio" / filename).read_bytes()
        if hashlib.sha256(content).hexdigest() != r["sha256"]:
            raise ValueError(filename)
        key = Path(filename).stem
        record = save(content, AUDIO / "neptel" / f"{key}.flac")
        rows.append(dict(record, id="neptel_" + key, filename=filename,
                         group=key.split("-")[0].split("_seg_")[0], text=r["reference"], stratum=r["stratum"]))
    if len(rows) != 78:
        raise ValueError("Use NepTel 0.2 only")
    write_rows("test_neptel", rows)


def pvspeech() -> None:
    raw = RAW / "pvspeech"
    rows = []
    for r in json.loads((raw / "references.json").read_text())["segments"]:
        key = r["id"]
        if not re.fullmatch(r"[a-z0-9_]+", key) or r["audio"] != f"audio/{key}.wav":
            raise ValueError(key)
        content = (raw / r["audio"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != r["sha256"]:
            raise ValueError(key)
        record = save(content, AUDIO / "pvspeech" / f"{key}.flac")
        rows.append(dict(record, id=key, text=r["text"], group=r["speaker"]))
    if len(rows) != 50:
        raise ValueError("Unexpected PVSpeech count")
    write_rows("test_pvspeech", rows)


def parliament_file(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for r in batch.to_pylist():
            key = r["utterance_id"]
            if not re.fullmatch(r"[\w-]+", key):
                raise ValueError(key)
            dst = AUDIO / "parliament" / key[:2] / f"{key}.flac"
            record = save(r["audio"]["bytes"], dst)
            rows.append(dict(record, id="parl_" + key, group=r["batch_id"], text=r["sentence"]))
    return rows


def parliament() -> None:
    paths = sorted((RAW / "parliament").glob("train-*.parquet"))
    if len(paths) != 6:
        raise ValueError("Missing parliament files")
    with ProcessPoolExecutor(6) as pool:
        rows = [r for part in pool.map(parliament_file, paths) for r in part]
    if len(rows) != 27314:
        raise ValueError("Unexpected parliament count")
    write_rows("pool_parliament", rows)


def screened_parliament() -> None:
    """Replay the final training filter on the exact source rows without the old recognizer."""
    from partition import fingerprints

    source = MANIFESTS / "pool_parliament.jsonl"
    screen = json.loads(Path("configs/parliament-screen.json").read_text())
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != screen["source_sha256"]:
        raise ValueError("Parliament source rows differ from the screened revision")
    drop = set(screen["excluded_zero_based"])
    keep = [json.loads(row) for i, row in enumerate(payload.splitlines()) if i not in drop]
    fingerprints(keep)
    result = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in keep).encode()
    if hashlib.sha256(result).hexdigest() != screen["screened_sha256"]:
        raise ValueError("Parliament screening or audio differs from the training run")
    write_rows("train_parliament", keep)


def slr54_file(path: Path) -> dict:
    out = {}
    with ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".flac"):
                continue
            key = Path(member).stem
            if not re.fullmatch(r"[0-9a-f]{10}", key) or key in out:
                raise ValueError(key)
            dst = AUDIO / "slr54" / key[:2] / f"{key}.flac"
            content = archive.read(member)
            info = sf.info(io.BytesIO(content))
            if info.channels == 1 and info.samplerate == 16000:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(content)
                out[key] = {"audio": str(dst), "duration": info.frames/16000}
            else:
                out[key] = save(content, dst)
    return out


def slr54() -> None:
    paths = sorted((RAW / "slr54").glob("asr_nepali_?.zip"))
    if len(paths) != 16:
        raise ValueError("Missing SLR54 files")
    with ProcessPoolExecutor(8) as pool:
        records = {k: v for part in pool.map(slr54_file, paths) for k, v in part.items()}
    rows = []
    for line in (RAW / "slr54/utt_spk_text.tsv").read_text().splitlines():
        key, speaker, text = line.split("\t")
        rows.append(dict(records.pop(key), id="slr54_" + key, speaker=speaker,
                         group="slr54_" + speaker, text=text))
    if len(rows) != 157905 or records:
        raise ValueError("Mismatch between SLR54 metadata and recordings")
    write_rows("pool_slr54", rows)


def slr43() -> None:
    rows = []
    with ZipFile(RAW / "slr43/ne_np_female.zip") as archive:
        index = next(x for x in archive.namelist() if x.endswith("line_index.tsv"))
        names = {Path(x).stem: x for x in archive.namelist() if x.lower().endswith(".wav")}
        for line in archive.read(index).decode().splitlines():
            key, text = line.strip().split("\t", 1)
            key = Path(key).stem
            if not re.fullmatch(r"[\w-]+", key):
                raise ValueError(key)
            speaker = key.split("_")[1]
            record = save(archive.read(names.pop(key)), AUDIO / "slr43" / f"{key}.flac")
            rows.append(dict(record, id="slr43_" + key, text=text, speaker=speaker,
                             group="slr43_" + speaker))
    if names or len(rows) != 2064:
        raise ValueError("Mismatch in SLR43")
    write_rows("test_slr43", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sources = {"slr43": slr43, "slr54": slr54, "parliament": parliament, "neptel": neptel, "pvspeech": pvspeech}
    sources["parliament-screen"] = screened_parliament
    p.add_argument("sources", nargs="+", choices=[*sources, "fleurs", "fleurs-dev", "fleurs-test"])
    for source in p.parse_args().sources:
        if source == "fleurs":
            with ProcessPoolExecutor(3) as pool:
                list(pool.map(fleurs, ["dev", "test", "train"]))
        elif source.startswith("fleurs-"):
            fleurs(source.removeprefix("fleurs-"))
        else:
            sources[source]()
