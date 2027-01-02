"""Audit the predeclared selector comparisons without publishing individual transcripts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import ltdi
import numpy as np
from nepali import normalize
from rapidfuzz.distance import Levenshtein
from rescore import sha256
from score import aligned, breakdown, compare, read, score
from selector import DEV, WORK
from selector_final import FROZEN, NAME, TESTS, apply, check, inputs
from selector_replay import replay

ORIGINAL = "khuskhus-accuracy"
PREDS = Path("data/preds")
METRICS = WORK / "metrics"


def repeats(text: str) -> int:
    words = normalize(text).split()
    runs = Counter(zip(words, words[1:], words[2:], words[3:]))
    return max(runs.values(), default=0)


def changes(before: list[str], after: list[str], old: np.ndarray, new: np.ndarray) -> dict:
    if len(before) != len(after) or len(before) != len(old) or old.shape != new.shape:
        raise ValueError("Transcript and score rows differ")
    changed = np.array([a != b for a, b in zip(before, after, strict=True)])
    delta = old[:, 0] - new[:, 0]
    if np.any(old[:, 1] != new[:, 1]) or np.any((delta != 0) & ~changed):
        raise ValueError("Different references or inconsistent error counts")
    return {
        "changed": int(changed.sum()), "improved": int((delta > 0).sum()),
        "worsened": int((delta < 0).sum()), "tied_changes": int((changed & (delta == 0)).sum()),
        "errors_removed": int(delta[delta > 0].sum()), "errors_added": -int(delta[delta < 0].sum()),
        "net_saved": int(delta.sum()),
    }


def split_report(split: str, digest: str) -> dict:
    # Each call checks that the current settings regenerate the saved predictions.
    if split == "test_fleurs":
        replay(split, digest)
    else:
        apply(split, digest)
    manifest = Path("data/manifests") / (split + ".jsonl")
    refs = read(manifest)
    saved = json.loads((METRICS / f"{split}.json").read_text())
    published = json.loads(Path(f"results/{split}.json").read_text())
    if (saved["first"] != NAME or saved["manifest"] != split
            or saved["manifest_sha256"] != sha256(manifest)
            or published["manifest_sha256"] != sha256(manifest)):
        raise ValueError("Mismatched test manifest or comparison")
    info = inputs(split)
    report = {
        "manifest_sha256": sha256(manifest), "neutral_acoustic_score": info["neutral"],
        "features_sha256": info["features"],
    }
    texts, counts = [], []
    for model in (ORIGINAL, NAME):
        path = PREDS / model / manifest.name
        preds = aligned(refs, path)
        stats, rows = score(refs, preds)
        stats["predictions_sha256"] = sha256(path)
        sources = [saved["results"][model]]
        if model == ORIGINAL:
            sources.append(published["results"][model])
        if any(any(old[k] != v for k, v in stats.items()) for old in sources):
            raise ValueError(f"{split} {model} disagrees with score.py")
        if split in ("test_fleurs", "test_iv"):
            field = "script" if split == "test_fleurs" else "scenario"
            stats[field] = breakdown(refs, rows, field)
        repeat = [repeats(p["hyp"]) for p in preds]
        stats["repeated_four_words_at_least_five_times"] = sum(n >= 5 for n in repeat)
        stats["max_four_word_repeats"] = max(repeat)
        texts.append([normalize(p["hyp"]) for p in preds])
        counts.append(rows)
        report[model] = stats
    report["normalized_changes"] = changes(*texts, *counts)
    report["selector_minus_original"] = compare(refs, counts[1], counts[0])
    if report["selector_minus_original"] != saved["results"][ORIGINAL]["first_minus_this"]:
        raise ValueError("Paired comparison did not reproduce")
    return report


def overlapping_report() -> dict:
    expected, subset, _ = ltdi.test_references()
    by_id = {r["id"]: r for r in read(Path("data/manifests/test_fleurs.jsonl"))}
    refs = [by_id[key] for key, *_ in subset]
    saved = json.loads((METRICS / "ltdi.json").read_text())
    previous = json.loads(Path("results/ltdi.json").read_text())
    report = {k: v for k, v in saved.items() if k != "results"}
    if any(v != previous[k] for k, v in report.items()):
        raise ValueError("LTDI settings differ")
    counts, texts = [], []
    for model in (ORIGINAL, NAME):
        pred, sha = ltdi.predictions(PREDS / model / "test_fleurs.jsonl", expected)
        stats = {**ltdi.score(subset, pred), "predictions_sha256": sha}
        if (stats != saved["results"][model]
                or (model == ORIGINAL and stats != previous["results"][model])):
            raise ValueError("LTDI results disagree")
        strings, pairs = [], []
        for key, ref, glosses, _ in subset:
            text = ltdi.hypothesis(pred[key], glosses)
            n = len(ref.split())
            pairs.append((min(n, Levenshtein.distance(ref.split(), text.split())), n))
            strings.append(text)
        errors, words = map(int, np.sum(pairs, axis=0))
        if round(100 * errors / words, 2) != stats["wer"]:
            raise ValueError("LTDI counts disagree")
        report[model] = {**stats, "capped_word_errors": errors, "words": words}
        texts.append(strings)
        counts.append(np.asarray(pairs))
    report["protocol_changes"] = changes(*texts, *counts)
    report["selector_minus_original"] = compare(refs, counts[1], counts[0])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    digest = sha256(Path("results/selector-frozen.json"))
    if digest != sha256(FROZEN):
        raise ValueError("Use the pre-test selector")
    lock = json.loads(FROZEN.read_text())
    check(lock)
    apply(DEV, digest)
    report = {
        "selector_sha256": digest, "name": NAME, "baseline": ORIGINAL,
        "primary": lock["primary"], "descriptive_only": lock["descriptive_only"],
        "tests": {s: split_report(s, digest) for s in TESTS},
        "overlapping_ltdi": overlapping_report(),
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
