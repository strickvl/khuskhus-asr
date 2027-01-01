"""Audit the exact Lhotse training inputs against the declared evaluation recordings."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

from nepali import normalize
from partition import MAN, PRIMARY, digest, holdout_hashes, rows


def held_records(pilot: bool):
    signatures = holdout_hashes(pilot=pilot)
    by_set = {}
    for split in signatures:
        refs = rows(MAN / f"{split}.jsonl")
        ids = {r["id"] for r in refs}
        if len(ids) != len(refs):
            raise ValueError(f"{split} has duplicate IDs")
        # No speaker inference from filenames or gender on FLEURS.
        by_set[split] = {
            "id": ids, "audio": {digest(r, verify_iv=True) for r in refs},
            "prompt": {normalize(r["text"]) for r in refs},
            "speaker": {r["speaker"] for r in refs if r.get("speaker")},
        }
    return signatures, by_set


def verified_clip(line: str):
    row = json.loads(line)
    label, = row["supervisions"]
    src, = row["recording"]["sources"]
    uid = row["id"]
    if uid != label["id"] or label["language"] != "ne":
        raise ValueError(f"Invalid training clip {uid}")
    audio = src["source"]
    if not Path(audio).is_file():
        raise FileNotFoundError(audio)
    pcm = digest(dict(id=uid, audio=audio, duration=row["duration"]), verify_iv=True)
    return uid, pcm, row["duration"], normalize(label["text"]), label.get("speaker")


def verify(tag: str, held, hashes: dict, pilot: bool, pool):
    folder = Path("data/cuts") / tag
    metadata = json.loads((folder / "audit.json").read_text())
    mix = json.loads((folder / "mix.json").read_text())
    if not pilot and metadata.get("holdouts") != hashes:
        raise ValueError(f"{tag}: missing or changed evaluation manifest")
    seen = set()
    seen_pcm = set()
    report = {}
    failures = []
    for path in map(Path, mix):
        corpus = path.name.split(".")[0]
        if path.parent != folder or corpus == "valid" or corpus not in metadata["shares"]:
            raise ValueError(f"{tag}: unexpected training path {path}")
        keys = set()
        counters = {s: Counter() for s in held}
        total = 0.0
        with gzip.open(path, "rt") as f:
            for uid, pcm, duration, text, speaker in pool.imap(verified_clip, f, chunksize=48):
                if uid in seen:
                    raise ValueError(f"{tag}: duplicate training ID {uid}")
                if pcm in seen_pcm:
                    raise ValueError(f"{tag}: duplicate audio {uid}")
                seen.add(uid)
                seen_pcm.add(pcm)
                keys.add(uid)
                total += duration
                for name, reserved in held.items():
                    matches = counters[name]
                    if uid in reserved["id"]:
                        matches["id"] += 1
                    if pcm in reserved["audio"]:
                        matches["audio"] += 1
                    if text in reserved["prompt"]:
                        matches["prompt"] += 1
                    if name.endswith("_" + corpus) and speaker in reserved["speaker"]:
                        matches["speaker"] += 1
        identifier = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
        if identifier != metadata["data"][corpus]["id_hash"]:
            raise ValueError(f"{tag}: unexpected set of training IDs for {corpus}")
        findings = {s: dict(d) for s, d in counters.items() if d}
        report[corpus] = dict(clips=len(keys), hours=total / 3600, id_hash=identifier, overlaps=findings)
        for name in findings:
            if name in PRIMARY or not pilot:
                failures.append((tag, corpus, name))
    if set(report) != set(metadata["shares"]):
        raise ValueError("Unexpected corpus list")
    print(f"{tag}: {len(seen):,} unique recordings, {sum(x['hours'] for x in report.values()):.3f} hours",
          {k: v["overlaps"] for k, v in report.items() if v["overlaps"]}, flush=True)
    return report, failures


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pilot", action="store_true", help="Supplementary IV/SLR54 sets were added later")
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    hashes, held = held_records(args.pilot)
    report = dict(holdouts=hashes, pilot=args.pilot, runs={})
    problems = []
    with mp.Pool(args.workers) as pool:
        for tag in args.tags:
            result, found = verify(tag, held, hashes, args.pilot, pool)
            report["runs"][tag] = result
            problems.extend(found)
    if hashes != holdout_hashes(pilot=args.pilot):
        raise ValueError("Holdouts changed during verification")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if problems:
        raise ValueError(f"Overlapping training and evaluation inputs: {problems}")
