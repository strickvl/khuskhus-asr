"""How much could a perfect choice among existing development transcripts save?"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from nepali import normalize
from rapidfuzz.distance import Levenshtein
from rescore import sha256
from score import aligned, read

DEV = Path("data/manifests/dev_fleurs.jsonl")


def summarize(rows: list[tuple[int, int, list[int]]]) -> dict:
    words = sum(n for n, _, _ in rows)
    chosen = sum(count for _, count, _ in rows)
    best = sum(min(edits) for _, _, edits in rows)
    if not words:
        raise ValueError("No reference words")
    return {
        "clips": len(rows),
        "words": words,
        "selected_errors": chosen,
        "selected_wer": 100 * chosen / words,
        "oracle_errors": best,
        "oracle_wer": 100 * best / words,
        "avoidable_errors": chosen - best,
        "clips_with_better_choice": sum(min(edits) < count for _, count, edits in rows),
        "clips_with_exact_option": sum(0 in edits for _, _, edits in rows),
        "clips_with_exact_output": sum(count == 0 for _, count, _ in rows),
    }


def analyze(refs: list[dict], beams: list[dict], predictions: list[dict]) -> dict:
    groups = {"digits_or_latin": [], "other": []}
    for r, b, p in zip(refs, beams, predictions, strict=True):
        if not (r["id"] == b["id"] == p["id"]):
            raise ValueError("Mismatched IDs")
        # A partial transcript is ineligible even if it matches the reference.
        candidates = [s["text"] for s in b["nbest"] if not s.get("truncated")]
        if p["hyp"] not in candidates:
            raise ValueError("Chosen output is absent from the complete candidates")
        text = normalize(r["text"])
        words = text.split()
        edits = [Levenshtein.distance(words, normalize(h).split()) for h in candidates]
        mixed = any(c.isdecimal() or "LATIN" in unicodedata.name(c, "") for c in text)
        group = "digits_or_latin" if mixed else "other"
        groups[group].append((len(words), edits[candidates.index(p["hyp"])], edits))
    return {
        "all": summarize(groups["digits_or_latin"] + groups["other"]),
        **{k: summarize(v) for k, v in groups.items() if v},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lists", type=Path, help="Directory holding development candidates")
    parser.add_argument("predictions", type=Path, help="Directory holding the selected transcripts")
    args = parser.parse_args()
    lists, predictions = args.lists / DEV.name, args.predictions / DEV.name
    meta = json.loads(lists.with_suffix(".meta.json").read_text())
    if meta["manifest_sha256"] != sha256(DEV) or meta["nbest_sha256"] != sha256(lists):
        raise ValueError("Stale development candidates or manifest")
    refs = read(DEV)
    report = analyze(refs, aligned(refs, lists), aligned(refs, predictions))
    print(json.dumps({
        "split": DEV.stem,
        "manifest_sha256": meta["manifest_sha256"],
        "nbest_sha256": meta["nbest_sha256"],
        "predictions_sha256": sha256(predictions),
        "candidate_limit": meta["k"],
        **report,
    }, indent=2))


if __name__ == "__main__":
    main()
