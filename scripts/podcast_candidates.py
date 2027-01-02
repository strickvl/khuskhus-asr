"""Measure how much of the podcast transcript is present in any existing candidate."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from benchmark_cpu import artifacts
from benchmark_fast import settings
from freeze import audio_hash
from nepali import normalize
from podcast_report import BASE, latin, verify_mode
from prepare_podcasts import TEST_AUDIO, TEST_MANIFEST
from rapidfuzz.distance import Levenshtein
from rescore import sha256
from score import aligned, read
from transcribe import decode, load_audio
from transcribe_fast import _ordered, workers


class Observe:
    """Save just this clip's alternatives. Only the original scorer chooses the output."""

    def __init__(self, scorer):
        self.scorer = scorer
        self.texts = []

    def choose(self, candidates: list[dict]) -> str:
        self.texts = [c["text"] for c in candidates]
        return self.scorer.choose(candidates)


def limits(reference: str, selected: str, options: list[str]) -> Counter:
    """Two separate upper bounds. Each must select one whole transcript per recording."""
    if not 1 <= len(options) <= 64 or selected not in options:
        raise ValueError("Check the original candidate list and selected transcript")
    words = normalize(reference).split()
    expected = latin(reference)
    matches = [latin(text) for text in options]
    return Counter(
        clips=1, options=len(options), words=len(words), latin_words=expected.total(),
        clips_with_latin_option=int(any(matches)),
        selected_matches=(latin(selected) & expected).total(),
        most_matches=max((candidate & expected).total() for candidate in matches),
        selected_errors=Levenshtein.distance(words, normalize(selected).split()),
        fewest_errors=min(Levenshtein.distance(words, normalize(text).split()) for text in options),
    )


def measure(mode: str, pilot: bool) -> dict:
    split = "pilot_podcast" if pilot else "test_podcast"
    manifest = Path("data/manifests") / f"{split}.jsonl"
    ref_hash = "519670fcb1cf1437b971cc94e9906d811539e0c1287e0dfb9a867e5ed2d39885" if pilot else TEST_MANIFEST
    pcm_hash = "3f719e6d109caabfe7941c0ada4d0e1a8352d144484fbb760562905b827236c1" if pilot else TEST_AUDIO
    if sha256(manifest) != ref_hash or audio_hash(manifest) != pcm_hash:
        raise ValueError("Unexpected podcast references or audio")
    refs = read(manifest)
    path = Path(f"data/preds/pod-{mode}") / manifest.name
    preds = aligned(refs, path)
    digest = sha256(path)
    if not pilot:
        baseline, _ = verify_mode(mode, refs, json.loads((BASE / "scores.json").read_text()))
    cfg = settings("native", mode, 4)
    hashes = artifacts(cfg)

    def run(rec, pair):
        ref, expected = pair
        observer = Observe(rec.rescorer)
        rec = replace(rec, rescorer=observer)
        result = decode(rec, load_audio(Path(ref["audio"])), keep_first_pass=True)
        if result["text"] != expected["hyp"] or result["beam_hyp"] != expected["beam_hyp"]:
            raise ValueError("First-pass or final output changed during replay")
        return limits(ref["text"], result["text"], observer.texts)

    counts = Counter()
    with workers(cfg, 2) as pool:
        if pool[0].beam != 32 or pool[0].rescorer.k != 64 or pool[0].rescorer.disabled_reason:
            raise ValueError("Use the same 32 beams, 64 candidates and prefix scorer")
        for stats in _ordered(pool, zip(refs, preds, strict=True), run):
            counts.update(stats)
            if counts["clips"] % 500 == 0:
                print(mode, counts["clips"], "matched", flush=True)
    if (len(refs) != counts["clips"] or hashes != artifacts(cfg) or sha256(path) != digest
            or sha256(manifest) != ref_hash or audio_hash(manifest) != pcm_hash):
        raise ValueError("Inputs or outputs changed")
    if not pilot and (
        baseline["word_errors"] != counts["selected_errors"] or baseline["words"] != counts["words"]
        or baseline["latin"]["reference"] != counts["latin_words"]
        or baseline["latin"]["matched_within_clip"] != counts["selected_matches"]
    ):
        raise ValueError("The fixed podcast scores were not reproduced")
    return {"mode": mode, "pilot": pilot, "artifacts": hashes, "predictions_sha256": digest,
            "manifest_sha256": ref_hash, "audio_sha256": pcm_hash, "counts": dict(counts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["rescore", "interview"])
    parser.add_argument("--pilot", action="store_true", help="Only check the ten validation examples")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    data = measure(args.mode, args.pilot)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.mode, data["counts"])
