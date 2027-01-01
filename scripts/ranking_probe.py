"""Compare two fixed, training-free ranking rules on saved development outputs only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from choice_analysis import DEV
from nepali import normalize
from rapidfuzz.distance import Levenshtein
from rescore import sha256
from score import aligned, compare, read, score


def pick(words: list[list[str]], scores: np.ndarray, compact: list[str]) -> tuple[int, int]:
    """Vote by expected word edits, or penalize one score unit per disagreement with the CPU."""
    if not words or len(words) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected complete transcripts with finite scores")
    mass = np.exp(scores - scores.max())
    costs = np.array([[Levenshtein.distance(x, y) for y in words] for x in words])
    disagreement = np.array([Levenshtein.distance(x, compact) for x in words])
    return int(np.argmin(costs @ mass)), int(np.argmax(scores - disagreement))


def main() -> None:
    from language_model import load_lm, score_texts

    root = Path("models/khuskhus-accuracy")
    config = json.loads((root / "settings.json").read_text())
    cal = config["calibration"]
    lists = Path("data/nbest") / cal["name"] / DEV.name
    lock = json.loads(Path("results/selection.json").read_text())["selection"]
    if (sha256(DEV) != cal["manifest_sha256"] or sha256(lists) != cal["nbest_sha256"]
            or sha256(root / "best.pt") != config["weights_sha256"]):
        raise ValueError("Stale development inputs")
    refs = read(DEV)

    def predictions(key: str) -> list[dict]:
        path = Path("data/preds") / lock[key]["name"] / DEV.name
        if sha256(path) != lock[key]["predictions_sha256"]:
            raise ValueError(f"Stale {key} predictions")
        return aligned(refs, path)

    gpu, cpu = predictions("accuracy"), predictions("rescored")
    model, sp, _ = load_lm(root / "best.pt", root / "bpe.model", "cpu")
    variants = {"expected_edits": [], "compact_agreement": []}
    for row, original, small in zip(aligned(refs, lists), gpu, cpu, strict=True):
        # The pool already sums votes for equivalent strings. Count each exactly once.
        unique = {}
        for item in row["nbest"]:
            if not item.get("truncated"):
                unique.setdefault(normalize(item["text"]), item)
        texts = list(unique)
        lm = score_texts(model, sp, [o["text"] for o in unique.values()], "cpu")
        base = np.array([o["score"] for o in unique.values()])
        scores = base + config["scale"] * (lm[:, 0] + config["bonus"] * lm[:, 1])
        if texts[np.argmax(scores)] != normalize(original["hyp"]):
            raise ValueError("Baseline failed to reproduce")
        choices = pick([s.split() for s in texts], scores, normalize(small["hyp"]).split())
        for predictions_list, idx in zip(variants.values(), choices, strict=True):
            predictions_list.append({"hyp": texts[idx]})
    baseline, counts = score(refs, gpu)
    report = {"split": DEV.stem, "nbest_sha256": sha256(lists), "baseline": baseline["word_errors"]}
    for name, preds in variants.items():
        metrics, edits = score(refs, preds)
        report[name] = {
            "word_errors": metrics["word_errors"], "wer": metrics["wer"],
            "changed": sum(normalize(x["hyp"]) != y["hyp"] for x, y in zip(gpu, preds, strict=True)),
            "change_from_baseline": compare(refs, edits, counts),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
