"""Reproduce the two external NepASR-Bench v0 tracks as extra diagnostics."""
from __future__ import annotations

import argparse
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from download import CS_REVISION, ROOT
from nepali import TO_ASCII, training_text
from partition import MAN, digest, fingerprints, write
from rescore import sha256
from score import errors, read

FOLDER = ROOT / "nepbench"
INVENTORY = Path("configs/nepbench.sha256")
FLEURS_INVENTORY = Path("configs/nepbench-fleurs.sha256")
SET = FOLDER / "sets/cs_conv.jsonl"
NAME = "test_nepbench"
SYSTEMS = ("neptrans-v4.1", "neptrans-v4", "kiranpantha-whisper-large-v3-nepali", "whisper-large-v3")
LATIN = re.compile(r"[a-z0-9]*[a-z][a-z0-9]*")


def normalize_v0(text: str) -> str:
    """Preserve Latin words and Devanagari marks. Apply the benchmark's exact alphabet."""
    text = unicodedata.normalize("NFC", text).lower().translate(TO_ASCII)
    text = text.translate(dict.fromkeys((0x200B, 0x200C, 0x200D, 0xFEFF)))
    text = re.sub(r"[^a-z0-9\u0900-\u0963\u0966-\u096f\u0971-\u097f]", " ", text)
    return " ".join(text.split())


def metrics(refs: list[dict], preds: list[dict]) -> dict:
    by_id = {p["id"]: p["hyp"] for p in preds}
    if not refs or len(refs) != len(preds) or len(preds) != len(by_id) or set(by_id) != {r["id"] for r in refs}:
        raise ValueError("A complete set of unique prediction and reference IDs is required")
    matched = latin = empty = 0
    counts = []
    for r in refs:
        ref, hyp = normalize_v0(r["text"]), normalize_v0(by_id[r["id"]])
        counts.append(errors(ref, hyp))
        expected, actual = [Counter(t for t in s.split() if LATIN.fullmatch(t)) for s in (ref, hyp)]
        matched += (expected & actual).total()
        latin += expected.total()
        empty += not hyp
    we, wn, ce, cn = np.array(counts, dtype=np.int64).T
    if not wn.all():
        raise ValueError("Empty reference in NepASR-Bench")
    resamples = np.random.default_rng(13).integers(len(refs), size=(2000, len(refs)))
    rates = we[resamples].sum(axis=1) / wn[resamples].sum(axis=1)
    return dict(wer=we.sum().item() / wn.sum().item(), cer=ce.sum().item() / cn.sum().item(),
                wer_ci95=np.percentile(rates, [2.5, 97.5]).tolist(), empty_rate=empty / len(refs),
                en_token_recall=matched / latin if latin else None, en_tokens=latin,
                en_tokens_matched=matched, covered=len(refs))


def controls(refs: list[dict], track: str = "cs_conv") -> dict:
    published = json.loads((FOLDER / "results/leaderboard.json").read_text())
    source = FOLDER / "sets" / f"{track}.jsonl"
    if published["normalizer"] != "nepbench-norm-v0" or published["sets"][track]["sha256"] != sha256(source):
        raise ValueError("Benchmark version mismatch")
    systems = {}
    for model in SYSTEMS:
        path = FOLDER / "predictions" / model / f"{track}.jsonl"
        pred = [dict(id=p["id"], hyp=p["hypothesis"]) for p in read(path)]
        row = metrics(refs, pred)
        reported = published["results"][model]["tracks"][track]
        for key in ("wer", "cer", "wer_ci95", "covered", "en_token_recall", "empty_rate"):
            np.testing.assert_allclose(row[key], reported[key], rtol=0, atol=1e-12, err_msg=f"{model}: {key}")
        systems[model] = dict(predictions_sha256=sha256(path), **row)
    return systems


def fleurs_indices(refs: list[dict], items: list[dict], parquet_rows) -> list[int]:
    """Map Parquet row numbers to the TSV order used by the full benchmark."""
    by_name = {r["filename"]: i for i, r in enumerate(refs)}
    wanted = {r["source_row"]: r for r in items}
    if len(wanted) != len(items) or len(by_name) != len(refs):
        raise ValueError("Repeated FLEURS index or filename")
    matched = {}
    for pos, row in enumerate(parquet_rows):
        if pos not in wanted:
            continue
        item = wanted[pos]
        i = by_name[Path(row["path"]).name]
        ref = refs[i]
        if (item["id"] != f"fleurs_ne/test_{row['id']}_{pos}" or ref["group"] != f"fleurs_{row['id']}"
                or ref["text"] != row["transcription"] or ref["text"].strip() != item["reference"]
                or item["duration_sec"] != ref["duration"]
                or Path(ref["audio"]).read_bytes() != row["audio"]["bytes"]):
            raise ValueError(f"FLEURS row {pos} differs from the original recording or prompt")
        matched[pos] = i
    if len(set(matched.values())) != len(items):
        raise ValueError("Incomplete or repeated FLEURS recording")
    return [matched[r["source_row"]] for r in items]


def fleurs_report(refs: list[dict], outputs: dict[str, list[str]]) -> dict:
    """Score only the official 250 rows from previously verified full decodes."""
    import pyarrow.parquet as pq

    for line in FLEURS_INVENTORY.read_text().splitlines():
        expected, rel = line.split()
        if sha256(FOLDER / rel) != expected:
            raise ValueError(f"Incorrect source {rel}")
    items = read(FOLDER / "sets/fleurs_ne.jsonl")
    source = pq.ParquetFile(FOLDER / "parquet-data/ne_np/test-00000-of-00001.parquet")
    if source.metadata.num_rows != len(refs) or len(refs) != 726 or len(items) != 250:
        raise ValueError("Unexpected FLEURS coverage")
    rows = (r for batch in source.iter_batches(batch_size=16) for r in batch.to_pylist())
    indices = fleurs_indices(refs, items, rows)
    subset = [dict(id=r["id"], text=r["reference"]) for r in items]
    systems = {}
    for name, transcript in outputs.items():
        if len(transcript) != len(refs):
            raise ValueError(f"Incomplete full FLEURS output for {name}")
        pred = [dict(id=r["id"], hyp=transcript[i]) for r, i in zip(items, indices, strict=True)]
        systems[name] = metrics(subset, pred)
    return dict(inputs_sha256=sha256(FLEURS_INVENTORY), matched_recordings=len(indices),
                published=controls(subset, "fleurs_ne"), results=systems)


def inputs() -> tuple[list[dict], list[Path]]:
    audio_parts = []
    for line in INVENTORY.read_text().splitlines():
        expected, rel = line.split()
        path = FOLDER / rel
        if sha256(path) != expected:
            raise ValueError(f"Incorrect source {rel}")
        if rel.endswith(".parquet"):
            audio_parts.append(path)
    items = read(SET)
    channels = Counter(t["channel_id"] for t in items)
    if sorted(channels.values()) != [100, 100, 100]:
        raise ValueError("Unexpected benchmark coverage")
    for item in items:
        if (item["source_revision"] != CS_REVISION or item["track"] != "cs_conv"
                or item["source_split"] != "validation" or item["source_dataset"] != "saileshbro/nepali-cs-asr"):
            raise ValueError("Unexpected code-switch source")
    return items, audio_parts


def prepare():
    import pyarrow.parquet as pq

    items, files = inputs()
    audio_dir = Path("data/audio/nepbench")
    audio_dir.mkdir(exist_ok=True, parents=True)
    wanted = {(t["video_id"], t["start_ms"], t["end_ms"]): i for i, t in enumerate(items)}
    if len(wanted) != len(items):
        raise ValueError("Repeated source key")
    match = {}
    for path in files:
        columns = ["video_id", "start_ms", "end_ms", "transcription", "audio"]
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=64):
            for row in batch.to_pylist():
                key = row["video_id"], row["start_ms"], row["end_ms"]
                if key not in wanted:
                    continue
                i = wanted[key]
                item = items[i]
                if i in match or row["transcription"] != item["reference"]:
                    raise ValueError("Repeated source or reference mismatch")
                wav, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
                if rate != 16000 or not np.isfinite(wav).all() or abs(len(wav)/rate - item["duration_sec"]) > .01:
                    raise ValueError(f"Unexpected sample rate or duration at {i}")
                out = audio_dir / f"{i:03d}.flac"
                sf.write(out, wav.mean(1), rate, subtype="PCM_16")
                match[i] = dict(id=item["id"], group=item["channel_id"], audio=str(out),
                                duration=len(wav)/rate, text=item["reference"])
    if len(match) != len(items):
        raise ValueError("The benchmark did not match all 300 source clips")
    refs = [match[i] for i in range(len(items))]
    fingerprints(refs)
    report = dict(set_sha256=sha256(SET), inputs_sha256=sha256(INVENTORY), results=controls(refs),
                  unique_audio=len({r["pcm_sha256"] for r in refs}), channels=len({r["group"] for r in refs}))
    write(NAME, refs)
    report["manifest_sha256"] = sha256(MAN / (NAME + ".jsonl"))
    Path("results/nepbench-controls.json").write_text(json.dumps(report, indent=2) + "\n")


def audit():
    """Late diagnostic only. Check full source pools and the filtered text used by the LM."""
    path = MAN / (NAME + ".jsonl")
    clips = read(path)
    samples = {r["pcm_sha256"] for r in clips}
    labels = {training_text(r["text"]) for r in clips}
    report = dict(manifest_sha256=sha256(path), sources={})
    for src in ("fleurs", "slr54", "parliament", "iv"):
        pool = MAN / f"train_{src}.jsonl"
        pcm_hits = text_hits = 0
        with pool.open() as f:
            for line in f:
                row = json.loads(line)
                pcm_hits += (row.get("pcm_sha256") or digest(row)) in samples
                text_hits += training_text(row["text"]) in labels
        report["sources"][src] = dict(manifest_sha256=sha256(pool), audio=pcm_hits, prompts=text_hits)
    sentences = Path("data/lmfull/ne.txt")
    wanted = {(label + "\n").encode() for label in labels}
    with sentences.open("rb") as f:
        hits = sum(line in wanted for line in f)
    report["web_text"] = dict(sha256=sha256(sentences), complete_sentences=hits)
    Path("results/nepbench-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["prepare", "audit"])
    args = parser.parse_args()
    {"prepare": prepare, "audit": audit}[args.task]()
