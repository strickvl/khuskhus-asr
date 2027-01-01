"""Corpus-level Nepali error rates, with optional paired cluster bootstrap."""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from nepali import normalize
from rapidfuzz.distance import Levenshtein


def read(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: missing records or duplicate IDs")
    return rows


def aligned(refs: list[dict], path: Path) -> list[dict]:
    preds = {p["id"]: p for p in read(path)}
    if preds.keys() != {r["id"] for r in refs}:
        raise ValueError(f"{path}: prediction IDs must match references exactly")
    if any(not isinstance(p["hyp"], str) for p in preds.values()):
        raise ValueError("Non-string hypothesis")
    return [preds[r["id"]] for r in refs]


def errors(ref: str, hyp: str) -> tuple[int, int, int, int]:
    words = ref.split()
    return (Levenshtein.distance(words, hyp.split()), len(words),
            Levenshtein.distance(ref, hyp), len(ref))


def rates(totals) -> dict:
    we, wn, ce, cn = map(int, totals)
    if not wn or not cn:
        raise ValueError("No reference units")
    return {"wer": 100 * we / wn, "cer": 100 * ce / cn, "word_errors": we,
            "words": wn, "character_errors": ce, "characters": cn}


def compare(refs: list[dict], a: np.ndarray, b: np.ndarray, draws: int = 10000) -> dict:
    groups = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for ref, x, y in zip(refs, a, b, strict=True):
        groups[ref["group"]] += (x[0], y[0], x[1])
    totals = np.array(list(groups.values()))
    rng = np.random.default_rng(20261231)
    samples = []
    for start in range(0, draws, 256):
        idx = rng.integers(len(groups), size=(min(256, draws-start), len(groups)))
        x, y, n = totals[idx].sum(1).T
        samples.extend((100 * (x-y) / n).tolist())
    return {"groups": len(groups), "draws": draws,
            "delta_wer_pp": 100 * int((a[:, 0]-b[:, 0]).sum()) / int(a[:, 1].sum()),
            "ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist()}


def score(refs: list[dict], preds: list[dict]) -> tuple[dict, np.ndarray]:
    pairs = [(r["text"], p["hyp"]) for r, p in zip(refs, preds, strict=True)]
    counts = np.asarray([errors(normalize(r), normalize(h)) for r, h in pairs])
    result = {"n": len(pairs), "empty": sum(not normalize(h) for _, h in pairs),
              "audio_s": sum(r["duration"] for r in refs), **rates(counts.sum(0)),
              "raw": rates(np.asarray([errors(r, h) for r, h in pairs]).sum(0))}
    if any("beam_hyp" in p for p in preds):
        if not all(isinstance(p.get("beam_hyp"), str) for p in preds):
            raise ValueError("Incomplete first-pass predictions")
        first = [errors(normalize(r["text"]), normalize(p["beam_hyp"])) for r, p in zip(refs, preds, strict=True)]
        result["before_rescoring"] = rates(np.sum(first, axis=0))
    if "partial_count" in preds[0]:
        first = [h["first_partial_audio_s"] for h in preds if h["first_partial_audio_s"] is not None]
        result["stream"] = {"clips_with_partial": len(first),
                            "clips_with_greedy_tail": sum(h["tail_partial_count"] > 0 for h in preds),
                            "median_first_partial_audio_s": median(first) if first else None,
                            "chunks": sum(h["chunks"] for h in preds)}
    return result, counts


def breakdown(refs, counts, field: str):
    """Keep the original denominators within each disjoint diagnostic group."""
    grouped = defaultdict(list)
    for ref, count in zip(refs, counts, strict=True):
        if field == "script":
            mixed = any(c.isdecimal() or "LATIN" in unicodedata.name(c, "") for c in normalize(ref["text"]))
            key = "digits_or_latin" if mixed else "other"
        else:
            key = ref["scenario"]
        grouped[key].append(count)
    return {key: {"n": len(items), **rates(np.sum(items, axis=0))} for key, items in grouped.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--breakdown", choices=["script", "scenario"], help="Report additional disjoint groups")
    p.add_argument("--paired", action="store_true", help="Compare first model to every other, clustered by group")
    args = p.parse_args()
    refs = read(args.manifest)
    results, counts = {}, {}
    for name in args.names:
        path = Path("data/preds") / name / args.manifest.name
        pred = aligned(refs, path)
        results[name], counts[name] = score(refs, pred)
        item = results[name]
        if args.breakdown:
            item[args.breakdown] = breakdown(refs, counts[name], args.breakdown)
        item["predictions_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if args.paired and name != args.names[0]:
            item["first_minus_this"] = compare(refs, counts[args.names[0]], counts[name])
        print(f"{name}  {item['n']} clips  {item['empty']} empty  "
              f"WER {item['wer']:.3f}  CER {item['cer']:.3f}", item.get("first_minus_this", ""))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {"manifest": args.manifest.stem, "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  "first": args.names[0] if args.paired else None, "results": results}
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
