"""Learn when switching transcripts is worth the risk, with grouped training validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from nepali import normalize
from rescore import sha256
from selector import (
    LOCK,
    WORK,
    Clip,
    Dataset,
    counts,
    evaluate,
    folds,
    indices,
    training_only,
)
from selector_features import distances
from selector_fit import train_dev

TOP = 6
PENALTIES = (0., .1, .2, .4)


def pair_inputs(r: Clip) -> tuple[np.ndarray, np.ndarray]:
    """For each ordered pair, compare features, spelling and distance to the winner."""
    order = np.argsort(-r.x[:, 0], kind="stable")[:TOP]
    x = r.x[order]
    texts = [normalize(r.alternatives[i]) for i in order]
    word = distances([s.split() for s in texts])
    char = distances(texts)
    joined = distances([s.replace(" ", "") for s in texts])
    context = np.stack([word, char, joined, char - joined, (joined == 0) & (char != 0)], axis=-1)
    gap = x[:, 0] - x[0, 0]
    # The candidate's own ranking score and the size of the disagreement can
    # change the value of independent support from another recognizer.
    endpoints = np.stack([gap, word[:, 0], char[:, 0], joined[:, 0]], axis=1)
    shape = (len(order), len(order), endpoints.shape[1])
    matrix = np.concatenate([x[:, None, :] - x[None, :, :], context,
                             np.broadcast_to(endpoints[:, None], shape),
                             np.broadcast_to(endpoints[None, :], shape)], axis=2)
    return order, matrix


def train(data: Dataset):
    from sklearn.ensemble import HistGradientBoostingRegressor

    training_only(data)
    xs, ys, weights = [], [], []
    for r in data.clips:
        order, matrix = pair_inputs(r)
        i, j = np.where(~np.eye(len(order), dtype=bool))
        if not len(i):
            continue
        cost = r.edits[order, 0]
        # A positive output favors the first transcript. Ties are useful here.
        xs.append(matrix[i, j])
        ys.append((cost[j] - cost[i]).clip(-3, 3))
        weights.append(np.full(len(i), TOP * (TOP - 1) / len(i)))
    if not xs:
        raise ValueError("No complete choices to compare")
    model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=64,
                                          learning_rate=.07, l2_regularization=25, max_bins=64,
                                          random_state=7123, early_stopping=False)
    return model.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(weights))


def gains(model, data: Dataset) -> list[np.ndarray]:
    prepared = [pair_inputs(r) for r in data.clips]
    rows = np.concatenate([x.reshape(-1, x.shape[-1]) for _, x in prepared])
    scores = model.predict(rows)
    result, start = [], 0
    for r, (order, _) in zip(data.clips, prepared, strict=True):
        size = len(order)
        mat = scores[start:start+size*size].reshape(size, size)
        start += size * size
        # Force the two directions of each comparison to be opposites. Average
        # estimated savings against the same set of alternatives for everyone.
        advantage = ((mat - mat.T) / 2).mean(axis=1)
        gain = np.full(len(r.alternatives), -1e6)
        gain[order] = advantage - advantage[0]
        result.append(gain)
    return result


def choices(data: Dataset, gains: list[np.ndarray], threshold: float) -> np.ndarray:
    current = indices(data, {"baseline": 1.})
    for i, g in enumerate(gains):
        if g.max() > threshold:
            current[i] = np.argmax(g)
    return current


def validate(training: Dataset) -> tuple[float, dict]:
    """Choose one switch threshold from predictions on unseen training prompts."""
    split = folds(training)
    original = counts(training, indices(training, {"baseline": 1.}))
    savings = {t: [] for t in PENALTIES}
    for j in range(5):
        fitted = train(training.subset(split != j))
        held = training.subset(split == j)
        scores = gains(fitted, held)
        for t in PENALTIES:
            proposed = counts(held, choices(held, scores, t))
            savings[t].append(int((original[split == j, 0] - proposed[:, 0]).sum()))
    return max(PENALTIES, key=lambda t: (sum(savings[t]), t)), savings


def report(training: Dataset, dev: Dataset) -> dict:
    threshold, savings = validate(training)
    model = train(training)
    pick = choices(dev, gains(model, dev), threshold)
    with_choice = Dataset([Clip(r.ref, r.alternatives, np.c_[r.x, np.arange(len(r.x)) == j], r.edits)
                           for r, j in zip(dev.clips, pick, strict=True)], [*dev.names, "chosen"])
    return {"oof_savings": savings, "threshold": threshold, "top": TOP,
            "dev": evaluate(with_choice, {"chosen": 1.})}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--add", nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    features = ("base", *args.add)
    training, dev = train_dev(args.train, features)
    metrics = report(training, dev)
    metrics.update(feature_sets=features, frozen_baseline_sha256=sha256(LOCK),
                   train={k: sha256(WORK / (k + ".jsonl")) for k in args.train})
    print(metrics["oof_savings"], metrics["threshold"], metrics["dev"])
    with args.out.open("x") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
        f.write("\n")
