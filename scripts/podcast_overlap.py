"""Check new podcast examples against audio and labels in the original speech training pool."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import unicodedata
from collections import Counter
from pathlib import Path

from check_cuts import verified_clip
from prepare_podcasts import ROOT, TEST_SIGNATURES
from rescore import sha256

BASE = ROOT / "test_podcast"


def matches(signatures: list[list[str]], recordings: set[str], prompts: set[str]) -> dict:
    """Preserve duplicate clips and repeated short prompts in the overlap counts."""
    return {
        "audio": [i for i, (pcm, _) in enumerate(signatures) if pcm in recordings],
        "prompt": [i for i, (_, text) in enumerate(signatures) if text in prompts],
    }


def audit(path: Path, workers: int) -> dict:
    expected = json.loads(Path("results/extend-inputs.json").read_text())["runs"]["extend"]
    sources = json.loads(Path("data/selector/cycle-audit.json").read_text())["training_files"]
    if sha256(path) != TEST_SIGNATURES:
        raise ValueError("Check test fingerprints")
    signatures = json.loads(path.read_text())
    if len(signatures) != 10214 or any(len(a) != 64 or len(b) != 64 for a, b in signatures):
        raise ValueError("Check test fingerprints")
    audio, prompts = set(), set()
    totals = {}
    training = {}
    with mp.Pool(workers) as pool:
        for name, info in expected.items():
            src = Path("data/cuts/extend") / f"{name}.jsonl.gz"
            if sha256(src) != sources[str(src)]:
                raise ValueError(f"{name} training cuts changed")
            ids = []
            counts = Counter()
            with gzip.open(src, "rt") as f:
                for uid, pcm, _, text, _ in pool.imap(verified_clip, f, chunksize=48):
                    ids.append(uid)
                    audio.add(pcm)
                    prompts.add(hashlib.sha256(text.encode()).hexdigest())
                    words = text.split()
                    latin = sum(any("LATIN" in unicodedata.name(c, "") for c in w) for w in words)
                    counts.update(clips=1, words=len(words), clips_with_latin=int(bool(latin)), words_with_latin=latin)
            digest = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
            if len(ids) != info["clips"] or digest != info["id_hash"]:
                raise ValueError(f"{name} training inventory changed")
            totals[name] = len(ids)
            training[name] = dict(counts)
            print(name, len(ids), flush=True)
    if len(audio) != sum(totals.values()):
        raise ValueError("Expected distinct training audio")
    return {
        "fingerprints_sha256": sha256(path),
        "clips": totals,
        "training": training,
        **matches(signatures, audio, prompts),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=BASE / "overlap.json")
    args = p.parse_args()
    out = args.out
    if out.exists() or args.workers < 1:
        p.error("Use a new report and a positive worker count")
    result = audit(BASE / "hashes.json", args.workers)
    with out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("Matching audio and prompts", len(result["audio"]), len(result["prompt"]))
