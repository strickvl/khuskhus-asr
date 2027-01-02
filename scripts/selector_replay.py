"""Verify whole-corpus raw replay before accepting equivalent spellings in a pooled search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from nepali import normalize, training_text
from rescore import sha256
from score import aligned, read
from selector import LOCK, WORK, Clip, Dataset, predict
from selector_features import ROOT, complete, verified_inputs
from selector_final import FEATURES, FROZEN, NAME, TESTS, check, inputs, render


def verify_choice(pool: list[dict], chosen: str, original: str) -> bool:
    """Only permit a different rendering of the identical complete, pooled choice."""
    if chosen == original:
        return False
    valid = [item for item in pool if not item["truncated"]]
    alternatives = {item["text"]: item["score"] for item in valid}
    if (chosen not in alternatives or original not in alternatives
            or normalize(chosen) != normalize(original)
            or training_text(chosen) != training_text(original)
            or alternatives[chosen] != alternatives[original]):
        raise ValueError("Released choice differs from the selector baseline")
    return True


def replay(split: str, expected: str) -> None:
    if split not in TESTS or sha256(FROZEN) != expected:
        raise ValueError("Use a planned split and the pre-test selector fingerprint")
    lock = json.loads(FROZEN.read_text())
    check(lock)
    fixed = lock["test_inputs"][split]
    key = split + ".jsonl"
    original = Path("data/preds/khuskhus-accuracy") / key
    repeated = Path("data/preds/selector-replay-original") / key
    if sha256(original) != fixed["released_sha256"] or sha256(repeated) != fixed["released_sha256"]:
        raise ValueError("First replay the released full-batch scorer byte for byte")
    info = inputs(split)
    if info["models"] != lock["models"]:
        raise ValueError("Unexpected checkpoint")
    manifest = Path("data/manifests") / key
    beam = Path("data/nbest/khuskhus-accuracy-beam") / key
    settings = ROOT / "settings.json"
    if (sha256(manifest) != json.loads(LOCK.read_text())["holdouts"][split]
            or sha256(beam) != fixed["nbest_sha256"]
            or sha256(settings) != lock["models"]["published"][str(settings)]):
        raise ValueError("Changed manifest, search or configuration")
    refs, pools = verified_inputs(manifest, beam, json.loads(settings.read_text()))
    ids = [{"id": row["id"]} for row in refs]
    names, blocks = [], []
    for kind in FEATURES:
        path = WORK / kind / key
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        rows = read(path)
        if (meta["features_sha256"] != sha256(path)
                or meta["nbest_sha256"] != fixed["nbest_sha256"]
                or meta["manifest_sha256"] != sha256(manifest)
                or [{"id": r["id"]} for r in rows] != ids):
            raise ValueError(f"Stale {kind} features")
        blocks.append((len(meta["names"]), rows))
        names.extend(meta["names"])
    if names[0] != "baseline" or len(names) != len(set(names)):
        raise ValueError("Need distinct columns starting with the published score")
    # Construct the same unlabeled rows as selector.load. The prediction and
    # serialization functions are the exact ones hashed before test evaluation.
    clips = []
    for i, pool in enumerate(pools):
        choices = [item["text"] for item in complete(pool["nbest"]).values()]
        parts = []
        for width, rows in blocks:
            x = np.asarray(rows[i]["features"], dtype=float)
            if not choices and x.size == 0:
                x = np.zeros((1, width))
            if x.shape != (max(1, len(choices)), width) or not np.isfinite(x).all():
                raise ValueError("Missing or invalid candidate features")
            parts.append(x)
        clips.append(Clip(ids[i], choices or [""], np.concatenate(parts, axis=1), np.empty((0, 4), dtype=int)))
    dataset = Dataset(clips, names)
    baseline = predict(dataset, {"baseline": 1.0})
    equivalents = sum(verify_choice(p["nbest"], a, b["hyp"])
                      for p, a, b in zip(pools, baseline, aligned(ids, original), strict=True))
    payload = render(dataset, lock["weights"])
    target = Path("data/preds") / NAME / key
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError("Existing predictions disagree with the replay")
    else:
        with target.open("xb") as file:
            file.write(payload)
    print(target, sha256(target), len(ids), "raw equivalents", equivalents, "neutral CTC", info["neutral"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=TESTS, required=True)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    replay(args.split, args.sha256)
