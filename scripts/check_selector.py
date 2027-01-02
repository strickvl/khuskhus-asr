"""Verify the inference selector on original audio and the locked GPU alternatives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
from freeze import audio_hash
from rescore import sha256
from score import aligned, read
from selector import DEV, LOCK
from selector_final import NAME, TESTS
from selector_report import repeats
from transcribe import load_audio
from transcribe_selector import DIGEST, Selector
from transcribe_selector import LOCK as SELECTOR_LOCK


def verify(split: str, model: Selector) -> dict:
    release = json.loads(LOCK.read_text())
    lock = json.loads(SELECTOR_LOCK.read_text())
    results = json.loads(Path("results/selector-test.json").read_text())
    if results["selector_sha256"] != DIGEST:
        raise ValueError("Unexpected selector comparison")
    manifest = Path("data/manifests") / (split + ".jsonl")
    if split == DEV:
        source = "omni-native40-3x8"
        cache = lock["inputs"][split]
        expected = lock["development_predictions_sha256"]
    else:
        source = "khuskhus-accuracy-beam"
        cache = lock["test_inputs"][split]
        expected = results["tests"][split][NAME]["predictions_sha256"]
    candidates = Path("data/nbest") / source / manifest.name
    predictions = Path("data/preds") / NAME / manifest.name
    if (sha256(manifest) != release["holdouts"][split] or audio_hash(manifest) != release["audio"][split]
            or sha256(candidates) != cache["nbest_sha256"] or sha256(predictions) != expected):
        raise ValueError(f"{split} inputs changed")
    rows = read(manifest)
    lists = aligned(rows, candidates)
    saved = aligned(rows, predictions)
    digest = hashlib.sha256()
    counts = Counter()
    flagged = 0
    start = time.perf_counter()
    for i, (row, pool, reference) in enumerate(zip(rows, lists, saved, strict=True), 1):
        output = model.choose(pool["nbest"], load_audio(Path(row["audio"])))
        counts[output["ctc"]] += 1
        text = output["text"]
        if text != reference["hyp"]:
            raise ValueError(f"Different transcript at {split} recording {i}")
        flagged += int(repeats(text) >= 5)
        digest.update((json.dumps({"id": row["id"], "hyp": text}, ensure_ascii=False) + "\n").encode())
        if i % 100 == 0 or i == len(rows):
            print(split, i, len(rows), f"{time.perf_counter()-start:.1f}s", flush=True)
    if (digest.hexdigest() != expected or audio_hash(manifest) != release["audio"][split]
            or sha256(candidates) != cache["nbest_sha256"] or sha256(manifest) != release["holdouts"][split]):
        raise ValueError(f"{split} output or inputs changed during replay")
    if split != DEV and flagged != results["tests"][split][NAME]["repeated_four_words_at_least_five_times"]:
        raise ValueError("Repetition flags disagree with the reported totals")
    return {"n": len(rows), "exact": len(rows), "predictions_sha256": digest.hexdigest(),
            "repeated_phrase": flagged, "ctc": dict(counts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", required=True, choices=[DEV, *TESTS])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.threads <= 0 or len(set(args.splits)) != len(args.splits) or args.out.exists():
        parser.error("Use positive threads, distinct splits and a new report file")
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(args.threads)
    chooser = Selector(Path("data/selector"), args.threads)
    report = {
        "selector_sha256": DIGEST, "threads": args.threads,
        "runtime_sha256": sha256(Path("scripts/transcribe_selector.py")),
        "splits": {s: verify(s, chooser) for s in args.splits},
    }
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
