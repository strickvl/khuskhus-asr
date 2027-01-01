"""Build length-balanced Lhotse training mixtures, with separate development cuts."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import sentencepiece as spm
from lhotse import AudioSource, CutSet, Recording, SupervisionSegment
from nepali import normalize, training_text
from partition import digest, holdout_hashes

MAN = Path("data/manifests")


def read(name: str):
    with (MAN / f"{name}.jsonl").open() as src:
        for line in src:
            yield json.loads(line)


def cut(row: dict):
    n = round(row["duration"] * 16000)
    if not Path(row["audio"]).is_file():
        raise FileNotFoundError(row["audio"])
    rec = Recording(id=row["id"], sources=[AudioSource(type="file", channels=[0], source=row["audio"])],
                    sampling_rate=16000, num_samples=n, duration=n/16000, channel_ids=[0])
    c = rec.to_cut()
    c.id = row["id"]
    c.supervisions = [SupervisionSegment(id=c.id, recording_id=c.id, start=0, duration=c.duration,
                                        channel=0, text=row["label"], language="ne", speaker=row.get("speaker"))]
    return c


def save_cuts(rows: list[dict], path: Path, seed: int) -> dict:
    if not rows:
        raise ValueError(f"No valid data for {path}")
    random.Random(seed).shuffle(rows)
    with CutSet.open_writer(path, overwrite=True) as writer:
        for r in rows:
            writer.write(cut(r))
    total = sum(r["duration"] for r in rows)
    return {"clips": len(rows), "hours": total / 3600, "mean_s": total / len(rows),
            "speakers_with_id": len({r.get("speaker") for r in rows} - {None}),
            "id_hash": hashlib.sha256("\n".join(sorted(r["id"] for r in rows)).encode()).hexdigest()}


def train_tokenizer(sources: dict, tok: Path, size: int, held_text: set, held_audio: set, held_ids: set):
    """Learn a fresh Nepali vocabulary without using evaluation prompts or speakers."""
    tok.mkdir(parents=True, exist_ok=True)
    text = tok / "training.txt"
    with text.open("w") as out:
        for name in sources:
            for r in read(f"train_{name}"):
                label = training_text(r["text"])
                if (r["id"] in held_ids or normalize(label) in held_text
                        or (r.get("pcm_sha256") or digest(r)) in held_audio
                        or not 0.6 <= r["duration"] <= 28.0
                        or not 2.5 <= len(label) / r["duration"] <= 30
                        or not any("\u0900" <= c <= "\u097f" for c in label)):
                    continue
                out.write(label + "\n")
    subprocess.run([sys.executable, "upstream/tinyasr/train/train_tokenizer.py",
                    "--text", str(text), "--output-dir", str(tok / "ne"), "--size", str(size)], check=True)


def build(tag: str, tok: Path, sources: dict, *, pilot: bool = False,
          new_vocab: int | None = None, order_seed: int = 20261231) -> None:
    target = Path("data/cuts") / tag
    target.mkdir(exist_ok=True, parents=True)
    if not set(sources).issubset({"fleurs", "parliament", "slr54", "iv"}):
        raise ValueError("Unexpected corpus")
    seen_ids, seen_audio, held_text = set(), set(), set()
    signatures = holdout_hashes(pilot=pilot)
    for name in signatures:
        for r in read(name):
            seen_ids.add(r["id"])
            seen_audio.add(r.get("pcm_sha256") or digest(r))
            held_text.add(normalize(r["text"]))
    if new_vocab:
        train_tokenizer(sources, tok, new_vocab, held_text, seen_audio, seen_ids)
    model = tok / "ne/tokenizer.model"
    sp = spm.SentencePieceProcessor(model_file=str(model))
    stats = {}
    weights = {}
    for name in ["valid"] + list(sources):
        tags = ["dev_fleurs"] if name == "valid" else [f"train_{name}"]
        stats[name] = {}
        removed = Counter()
        kept = []
        for source in tags:
            for r in read(source):
                pcm = r.get("pcm_sha256") or digest(r)
                text = training_text(r["text"])
                if not 0.6 <= r["duration"] <= 28.0:
                    removed["duration"] += 1
                    continue
                if not text:
                    removed["empty"] += 1
                    continue
                if name != "valid":
                    if r["id"] in seen_ids or pcm in seen_audio:
                        removed["audio_or_id_overlap"] += 1
                        continue
                    if normalize(text) in held_text:
                        removed["held_out_prompt"] += 1
                        continue
                    if not any("\u0900" <= c <= "\u097f" for c in text):
                        removed["non_nepali_or_placeholder"] += 1
                        continue
                    if not 2.5 <= len(text)/r["duration"] <= 30:
                        removed["rate"] += 1
                        continue
                ids = sp.encode(text)
                if sp.unk_id() in ids or not ids:
                    removed["unknown"] += 1
                    continue
                if len(ids) >= .9 * (r["duration"] * 25 - 2):
                    removed["too_many_tokens"] += 1
                    continue
                seen_ids.add(r["id"])
                seen_audio.add(pcm)
                r["label"] = text
                kept.append(r)
        path = target / f"{name}.jsonl.gz"
        seed = 20261231 if name == "valid" else order_seed
        stats[name] = {**save_cuts(kept, path, seed), "removed": dict(removed)}
        if name != "valid":
            weights[str(path)] = sources[name] / stats[name]["mean_s"]
        print(name, stats[name], flush=True)
    mix = {k: v / sum(weights.values()) for k, v in weights.items()}
    (target / "mix.json").write_text(json.dumps(mix, indent=2) + "\n")
    if signatures != holdout_hashes(pilot=pilot):
        raise ValueError("Holdouts changed during sampling")
    audit = dict(shares=sources, data=stats, holdouts=signatures, order_seed=order_seed,
                 tokenizer_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    (target / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--pilot", action="store_true", help="Allow missing supplementary speaker diagnostics")
    p.add_argument("--new-vocab", type=int, help="Train a fresh tokenizer with this many BPE pieces")
    p.add_argument("--order-seed", type=int, default=20261231, help="Shuffle training rows before rank assignment")
    p.add_argument("--tok", type=Path, default=Path("data/tok_ne"))
    p.add_argument("sources", nargs="+", help="source=desired_audio_share")
    args = p.parse_args()
    shares = {key: float(weight) for key, weight in (s.split("=") for s in args.sources)}
    if any(v <= 0 for v in shares.values()):
        p.error("Shares must be positive")
    build(args.tag, args.tok, shares, pilot=args.pilot, new_vocab=args.new_vocab, order_seed=args.order_seed)
