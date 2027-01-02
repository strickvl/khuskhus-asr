"""Prepare a private, training-split-only pilot for words in two scripts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path
from string import ascii_lowercase

import numpy as np
import soundfile as sf
from nepali import normalize, training_text
from partition import MAN, digest
from prepare_podcasts import TEST_SIGNATURES
from rescore import sha256
from score import read
from selector_data import RISK, RISK_SHA

BASE = Path("data/selector/nepglish")
RAW = BASE / "raw"
TOKENIZER = Path("data/tok_large")
VOCAB = "95770232cc1a2f6aeacb935b2c941e42bad3672883c40e96679fac001056d989"
REVISION = "205dda82907e2ce02a473e3a3b37de62fb839fc1"
INPUTS = {
    "train-00000-of-00002.parquet": "ff128f86b1ef174fd4b33a91bcd2b642da9c99744640e4b1d0a16e751405ce3b",
    "train-00001-of-00002.parquet": "958b2b59ce3bdbe1415a8566a9212f7c54f8f5729ce9eb580e2974603a01dc63",
}
COUNTS = {"speaker1": 629, "speaker3": 648, "speaker4": 609, "speaker6": 625}
RESERVED = "speaker6"
PODCAST = Path("data/selector/podcast/test_podcast/hashes.json")
DEV = MAN / "dev_nepglish.jsonl"
PROBE = MAN / "probe_nepglish.jsonl"
SEED = 73


def label_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def fingerprints(row: dict) -> tuple[str, str]:
    return row["pcm_sha256"], label_hash(row["text"])


def extract(raw: Path, pilot: bool) -> list[dict]:
    import pyarrow.parquet as pq

    rows, seen = [], set()
    for filename, pin in INPUTS.items():
        path = raw / filename
        if sha256(path) != pin:
            raise ValueError(f"Different source file {filename}")
        for batch in pq.ParquetFile(path).iter_batches(64, columns=["audio", "text", "speaker_id", "duration"]):
            for source in batch.to_pylist():
                speaker = source["speaker_id"]
                if pilot and speaker in seen:
                    continue
                seen.add(speaker)
                blob = source["audio"]["bytes"]
                buf = io.BytesIO(blob)
                info = sf.info(buf)
                if (info.format, info.subtype, info.samplerate, info.channels) != ("FLAC", "PCM_16", 16000, 1):
                    raise ValueError("Check file format")
                buf.seek(0)
                data, rate = sf.read(buf, dtype="int16")
                duration = len(data) / rate
                if len(data) != info.frames or not np.isclose(duration, source["duration"], atol=.06):
                    raise ValueError("Check audio length")
                pcm = hashlib.sha256(data.astype("<i2", copy=False)).hexdigest()
                path = BASE / "audio" / (pcm + ".flac")
                path.parent.mkdir(exist_ok=True, parents=True)
                if not path.exists():
                    with path.open("xb") as f:
                        f.write(blob)
                if sha256(path) != hashlib.sha256(blob).hexdigest():
                    raise ValueError("Different audio bytes")
                rows.append({"id": "nepglish_" + pcm, "pcm_sha256": pcm, "audio": str(path),
                             "duration": duration, "text": source["text"], "speaker": speaker,
                             "group": speaker})
    expected = dict.fromkeys(COUNTS, 1) if pilot else COUNTS
    if Counter(r["speaker"] for r in rows) != expected or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Different speakers or duplicate audio")
    return rows


def reserved_rows(dev: list[dict]) -> tuple[set, set, set]:
    holdouts = json.loads(Path("results/selection.json").read_text())["holdouts"]
    if len(holdouts) != 9 or sha256(PODCAST) != TEST_SIGNATURES:
        raise ValueError("Expected the original nine reserved manifests and podcast hashes")
    ids = {r["id"] for r in dev}
    audio = {r["pcm_sha256"] for r in dev}
    prompts = {label_hash(r["text"]) for r in dev}
    for pcm, text in json.loads(PODCAST.read_text()):
        audio.add(pcm)
        prompts.add(text)
    for name, signature in holdouts.items():
        path = MAN / (name + ".jsonl")
        if sha256(path) != signature:
            raise ValueError("Changed evaluation metadata")
        for r in read(path):
            ids.add(r["id"])
            audio.add(r.get("pcm_sha256") or digest(r))
            prompts.add(label_hash(r["text"]))
    return ids, audio, prompts


def check_tokens(sp, tok, text: str, duration: float) -> str | None:
    label = training_text(text)
    pieces = sp.encode(label)
    if not pieces or sp.unk_id() in pieces:
        return "unknown_or_empty"
    if not 0.6 <= duration <= 28 or not 2.5 <= len(label) / duration <= 30:
        return "duration_or_rate"
    if len(pieces) >= .9 * (25 * duration - 2):
        return "dense"
    boundary = sp.piece_to_id("▁")
    expected = [3 if p == boundary else p + 32 for p in pieces]
    if list(tok.encode(label, "ne")) != expected:
        raise ValueError("Training tokenizer changed a target sequence")
    low, high = tok.range("ne")
    if any(i != 3 and not low <= i < high for i in expected):
        raise ValueError("A target token would be masked")
    return None


def clean(rows, seen, sp, tok, *, limit=None):
    ids, audio, prompts = seen
    accepted, dropped = [], Counter()
    for row in rows:
        pcm, text = fingerprints(row)
        if row["id"] in ids or pcm in audio or text in prompts:
            dropped["duplicate_or_reserved"] += 1
            continue
        reason = check_tokens(sp, tok, row["text"], row["duration"])
        if reason:
            dropped[reason] += 1
            continue
        accepted.append({**row, "label": training_text(row["text"])})
        ids.add(row["id"])
        audio.add(pcm)
        prompts.add(text)
        if limit and len(accepted) == limit:
            break
    return accepted, dict(dropped)


def build(raw: Path, pilot: bool) -> None:
    import sentencepiece as spm
    from corpus import save_cuts
    from train_nepali import setup_env

    model = TOKENIZER / "ne/tokenizer.model"
    if sha256(model) != VOCAB or sha256(RISK) != RISK_SHA:
        raise ValueError("Different speech vocabulary or replay pool")
    sp = spm.SentencePieceProcessor(model_file=str(model))
    setup_env(TOKENIZER, "ne", sp.get_piece_size())
    import v5tok

    tok = v5tok.Tokenizer(str(TOKENIZER))
    if (check_tokens(sp, tok, ascii_lowercase, 3) or sp.encode(ascii_lowercase, out_type=str)
            != ["▁", *ascii_lowercase]):
        raise ValueError("Latin spelling is unavailable")
    items = extract(raw, pilot)
    if pilot:
        for row in items:
            if digest(row) != row["pcm_sha256"] or check_tokens(sp, tok, row["text"], row["duration"]):
                raise ValueError("Unexpected pilot clip")
        print("Verified four sources, all 26 letters and both tokenizers")
        return
    cuts = BASE / "cuts"
    if any(p.exists() for p in (cuts, DEV, PROBE)):
        raise FileExistsError("Use a fresh working directory")
    dev = [r for r in items if r["speaker"] == RESERVED]
    seen = reserved_rows(dev)
    new, dropped = clean((r for r in items if r["speaker"] != RESERVED), seen, sp, tok)
    random.Random(SEED).shuffle(new)
    valid, mixed = new[:80], new[80:]
    if len(mixed) < 1500 or {r["speaker"] for r in mixed} != set(COUNTS) - {RESERVED}:
        raise ValueError("Unexpected mixed training inventory")
    candidates = read(RISK)
    random.Random(SEED).shuffle(candidates)

    def replay():
        for r in candidates:
            yield {**r, "pcm_sha256": digest(r, verify_iv=True)}

    original, removed = clean(replay(), seen, sp, tok, limit=4096)
    if len(original) != 4096:
        raise ValueError("Unexpected replay size")
    cuts.mkdir()
    stats = {}
    files = {}
    for name, rows in [("mixed", mixed), ("replay", original), ("valid", valid)]:
        path = cuts / (name + ".jsonl.gz")
        stats[name] = save_cuts(list(rows), path, SEED)
        files[str(path)] = sha256(path)
    weights = {str(cuts / (name + ".jsonl.gz")): share / stats[name]["mean_s"]
               for name, share in (("mixed", .55), ("replay", .45))}
    mix = {name: p / sum(weights.values()) for name, p in weights.items()}
    (cuts / "mix.json").write_text(json.dumps(mix, indent=2) + "\n")
    for path, rows in ((DEV, dev), (PROBE, mixed[:10])):
        with path.open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {
        "source_revision": REVISION, "training_inputs": INPUTS, "reserved_speaker": RESERVED,
        "dev_sha256": sha256(DEV), "probe_sha256": sha256(PROBE), "tokenizer_sha256": VOCAB,
        "mix_sha256": sha256(cuts / "mix.json"), "cut_files": files, "sources": stats,
        "removed_mixed": dropped, "skipped_replay_before_limit": removed,
        "training_labels_checked": len(mixed) + len(original), "replay_pool_sha256": RISK_SHA,
    }
    (cuts / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("New, replay, validation, development", len(mixed), len(original), len(valid), len(dev))
    print("Excluded from mixed training", dropped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    build(args.raw, args.pilot)
