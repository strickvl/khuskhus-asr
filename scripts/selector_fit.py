"""Fit the selector on audited training rows and compare it on development prompts."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from nepali import normalize
from rescore import sha256
from selector import (
    DEV,
    LOCK,
    WORK,
    Dataset,
    comparisons,
    counts,
    evaluate,
    fit,
    fit_risk,
    indices,
    load,
    merge,
)


def describe(data: Dataset) -> dict:
    base = counts(data, indices(data, {"baseline": 1.}))
    oracle = np.array([min(r.edits[:, 0]) for r in data.clips])
    return {
        "n": len(oracle), "words": int(base[:, 1].sum()), "baseline": int(base[:, 0].sum()),
        "oracle": int(oracle.sum()), "improvable": int(sum(oracle < base[:, 0])),
        "informative": sum(int(np.ptp(r.edits[:, 0]) > 0) for r in data.clips),
    }


def sources(data: Dataset) -> dict:
    groups = defaultdict(list)
    for r in data.clips:
        key = r.ref["source"] + ("_aug" if r.ref["augmented"] else "")
        groups[key].append(r)
    return {k: describe(Dataset(v, data.names)) for k, v in sorted(groups.items())}


def candidates(train: Dataset, dev: Dataset) -> dict:
    """Fixed comparisons. A prior of 0.5 shrinks scores towards the published rule."""
    core = ["pooled", "bpe", "pieces", "char", "letters", "words", "support", "original", "other"]
    variants = {"core": core, "full": train.names[1:]}
    if "tf_mean" in train.names:
        variants = {"acoustic": core + ["tf_mean", "tf_spread", "tf_worst", "tf_eos"],
                    "combined": train.names[1:]}
    reports = {}
    for focus in [0., 0.5]:
        pairs = comparisons(train, focus=focus)
        for kind, columns in variants.items():
            for penalty, prior in [(0.01, 0.), (0.03, 0.5), (0.2, 0.5)]:
                weights = fit(train.names, pairs, columns, penalty=penalty, prior=prior)
                key = f"{kind}-focus{focus}-l2{penalty}-prior{prior}"
                report = evaluate(dev, weights, interval=False)
                reports[key] = {"weights": weights, "dev": report}
                print(key, report["word_errors"], report["character_errors"], report["fold_savings"], flush=True)
    return reports


def anchored(train: Dataset, dev: Dataset) -> dict:
    """Keep the original score and learn a correction to it for each new signal."""
    groups = {
        "votes": ["support", "wins", "original", "other", "asr_we", "final_we", "word_spread"],
        "boundaries": ["space_logp", "space_disagree", "space_balance", "space_worst"],
        "style": ["style_bpe", "style_char"],
        "language": ["lm_medium", "lm_wide", "lm_reverse"],
        "masked": ["mlm_logp", "mlm_pieces", "mlm_rate", "mlm_worst"],
        "speech": ["tf_mean", "tf_spread", "tf_worst", "tf_eos"],
        "whisper": ["whisper_total", "whisper_tokens", "whisper_mean", "whisper_weakest", "whisper_eos"],
        "indic": ["ctc_logp", "ctc_rate", "ctc_we", "ctc_ce", "ctc_joined"],
        "gemma": ["gemma_logp", "gemma_tokens", "gemma_rate", "gemma_worst",
                  "gemma_tail", "gemma_eot", "gemma_internal", "gemma_capped"],
    }
    active = {k: v for k, v in groups.items() if set(v) <= set(train.names)}
    if len(active) > 1:
        active["joint"] = [c for cols in active.values() for c in cols]
    reports = {}
    pairs = comparisons(train, focus=0.5)
    for kind, columns in active.items():
        recipes = {
            "pair": fit(train.names, pairs, columns, penalty=.03, prior=.5),
            "risk": fit_risk(train, columns, penalty=.03),
            "conservative": fit_risk(train, columns, penalty=.2),
        }
        for recipe, weights in recipes.items():
            key = f"{kind}-{recipe}"
            report = evaluate(dev, weights, interval=False)
            saved = evaluate(train, weights, interval=False)["saved"]
            reports[key] = {"weights": weights, "train_saved": saved, "dev": report}
            print(key, saved, report["word_errors"], report["character_errors"],
                  report["fold_savings"], flush=True)
    return reports


def train_dev(splits: list[str], features: tuple[str, ...]) -> tuple[Dataset, Dataset]:
    if not splits or any(not name.startswith("train-") or "/" in name for name in splits):
        raise ValueError("Only training splits are eligible for fitting")
    train = merge([load(name, features) for name in splits])
    dev = load(DEV, features)
    if train.names != dev.names:
        raise ValueError("Training and development features differ")
    for key in ("id", "text"):
        f = normalize if key == "text" else str
        held = {f(r.ref[key]) for r in dev.clips}
        if any(f(r.ref[key]) in held for r in train.clips):
            raise ValueError("Training and development data overlap")
    return train, dev


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", default=["train-pilot-0", "train-pilot-1"])
    p.add_argument("--acoustic", action="store_true")
    p.add_argument("--add", choices=["acoustic", "spacing", "mlm", "whisper", "gemma", "style", "indic",
                                     "language"],
                   nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.acoustic and args.add:
        p.error("Use --add acoustic to include acoustic scores alongside other corrections")
    features = ("base", "acoustic") if args.acoustic else ("base", *args.add)
    train, dev = train_dev(args.train, features)
    report = {
        "frozen_baseline_sha256": sha256(LOCK), "feature_sets": features,
        "train": {k: sha256(WORK / (k + ".jsonl")) for k in args.train},
        "sources": sources(train), "development": describe(dev),
    }
    print(json.dumps(report["sources"]), flush=True)
    start = time.monotonic()
    report["variants"] = (anchored if args.add else candidates)(train, dev)
    print(f"Fitted in {time.monotonic()-start:.1f} s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
