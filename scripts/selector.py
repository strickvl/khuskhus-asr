"""Fit a regularized ranking model for complete OmniASR transcript candidates."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nepali import normalize
from rescore import sha256
from score import aligned, compare, errors, rates, read
from selector_features import ROOT, complete, verified_inputs

WORK = Path("data/selector")
DEV = "dev_fleurs"
LOCK = Path("results/selection.json")


@dataclass
class Clip:
    ref: dict
    alternatives: list[str]
    x: np.ndarray
    edits: np.ndarray


@dataclass
class Dataset:
    clips: list[Clip]
    names: list[str]

    def subset(self, mask) -> Dataset:
        return Dataset([r for r, keep in zip(self.clips, mask, strict=True) if keep], self.names)

    def column(self, name):
        i = self.names.index(name)
        return [r.x[:, i] for r in self.clips]


def load(split: str, features: tuple[str, ...] = ("base",), *, labeled: bool = True) -> Dataset:
    if "/" in split or (labeled and split.startswith("test_")):
        raise ValueError("Test labels stay outside the selector")
    lock = json.loads(LOCK.read_text())
    settings = ROOT / "settings.json"
    if sha256(settings) != lock["files"][str(settings)]["sha256"]:
        raise ValueError("Frozen search configuration changed")
    cfg = json.loads(settings.read_text())
    key = split + ".jsonl"
    if split in lock["holdouts"]:
        source = "omni-native40-3x8" if split == DEV else "khuskhus-accuracy-beam"
        manifest = Path("data/manifests") / key
        if sha256(manifest) != lock["holdouts"][split]:
            raise ValueError(f"{split} manifest changed")
    elif split.startswith(("smoke-", "train-")):
        source, manifest = "selector-v1", WORK / key
    else:
        raise ValueError("Unknown selector split")
    nbest = Path("data/nbest") / source / key
    refs, pools = verified_inputs(manifest, nbest, cfg)
    if split == DEV and sha256(nbest) != cfg["calibration"]["nbest_sha256"]:
        raise ValueError("Wrong development search")
    names, blocks = [], []
    for kind in features:
        file = WORK / kind / key
        meta = json.loads(file.with_suffix(".meta.json").read_text())
        if (meta["features_sha256"] != sha256(file) or meta["nbest_sha256"] != sha256(nbest)
                or meta["manifest_sha256"] != sha256(manifest)):
            raise ValueError(f"Stale {kind} features")
        if kind == "base" and any(lock["files"][p]["sha256"] != h for p, h in meta["models"].items()):
            raise ValueError("Stale text model")
        data = read(file)
        if [r["id"] for r in data] != [r["id"] for r in refs]:
            raise ValueError("Features out of order")
        blocks.append((len(meta["names"]), data))
        names.extend(meta["names"])
    if not names or names[0] != "baseline" or len(set(names)) != len(names):
        raise ValueError("Need distinct features with released score first")
    clips = []
    for i, (ref, pool) in enumerate(zip(refs, pools, strict=True)):
        candidates = complete(pool["nbest"])
        choices = [c["text"] for c in candidates.values()]
        parts = []
        for width, data in blocks:
            values = np.asarray(data[i]["features"], dtype=float)
            if not choices and values.size == 0:
                # All beams truncated. No selector can supply a transcript.
                values = np.zeros((1, width))
            if values.shape != (max(1, len(choices)), width) or not np.isfinite(values).all():
                raise ValueError("Missing or invalid candidate features")
            parts.append(values)
        x = np.concatenate(parts, axis=1)
        if labeled:
            edits = np.array([errors(normalize(ref["text"]), h) for h in candidates or [""]])
        else:
            ref, edits = {"id": ref["id"]}, np.empty((0, 4), dtype=int)
        clips.append(Clip(ref, choices or [""], x, edits))
    data = Dataset(clips, names)
    if split == DEV or split.startswith("test_"):
        if split == DEV:
            published = lock["selection"]["accuracy"]
            original = Path("data/preds") / published["name"] / key
        else:
            published = json.loads(Path(f"results/{split}.json").read_text())["results"]["khuskhus-accuracy"]
            original = Path("data/preds/khuskhus-accuracy") / key
        if sha256(original) != published["predictions_sha256"]:
            raise ValueError("Published prediction digest changed")
        actual = predict(data, {"baseline": 1.0})
        if actual != [r["hyp"] for r in aligned(refs, original)]:
            raise ValueError("Could not reproduce the released decoder")
    return data


def merge(parts: list[Dataset]) -> Dataset:
    if not parts or any(d.names != parts[0].names for d in parts):
        raise ValueError("Need matching feature columns")
    clips = [r for d in parts for r in d.clips]
    if len({r.ref["id"] for r in clips}) != len(clips):
        raise ValueError("Repeated training clip")
    return Dataset(clips, parts[0].names)


def vector(names: list[str], weights: dict[str, float]) -> np.ndarray:
    if not weights or not weights.keys() <= set(names):
        raise ValueError("Unknown selector features")
    w = np.array([weights.get(k, 0.) for k in names])
    if not np.isfinite(w).all():
        raise ValueError("Invalid selector parameters")
    return w


def indices(data: Dataset, weights: dict[str, float]) -> np.ndarray:
    w = vector(data.names, weights)
    return np.array([np.argmax(clip.x @ w) for clip in data.clips])


def predict(data: Dataset, weights: dict[str, float]) -> list[str]:
    choice = indices(data, weights)
    return [clip.alternatives[j] for clip, j in zip(data.clips, choice, strict=True)]


def training_only(data: Dataset) -> None:
    if not data.clips:
        raise ValueError("Empty training split")
    for r in data.clips:
        if "parent_pcm_sha256" not in r.ref or r.ref.get("source") not in {"fleurs", "slr54", "iv", "parl"}:
            raise ValueError("Only audited selector training rows may enter fitting")


def comparisons(data: Dataset, *, focus: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    """Prefer fewer word edits. Each informative recording contributes unit mass."""
    training_only(data)
    dx, weights = [], []
    for r in data.clips:
        cost = r.edits[:, 0]
        win, lose = np.where(cost[:, None] < cost[None, :])
        if not len(win):
            continue
        gap = (cost[lose] - cost[win]).astype(float)
        if focus:
            # Give near contenders more weight than the long tail of the search.
            score = r.x[:, 0]
            depth = score[win] + score[lose]
            gap *= np.exp(focus * (depth - depth.max()))
        dx.append(r.x[win] - r.x[lose])
        weights.append(gap / gap.sum())
    if not dx:
        raise ValueError("No distinguishable transcript pairs")
    return np.concatenate(dx), np.concatenate(weights)


def fit(names: list[str], pairs: tuple[np.ndarray, np.ndarray], columns: list[str], *,
        penalty: float, prior: float) -> dict[str, float]:
    """Penalize departure from the released rule in training-standardized units."""
    from scipy.optimize import minimize
    from scipy.special import expit

    dx, weight = pairs
    keep = [names.index(k) for k in columns]
    scale = np.sqrt(np.average(dx[:, keep] ** 2, axis=0, weights=weight)).clip(min=0.1)
    x = np.ascontiguousarray(dx[:, keep] / scale)
    weight = weight / weight.sum()
    offset = prior * dx[:, names.index("baseline")]

    def objective(w: np.ndarray):
        margin = offset + x @ w
        loss = weight @ np.logaddexp(0., -margin) + penalty * (w @ w) / 2
        grad = -(x.T @ (weight * expit(-margin))) + penalty * w
        return loss, grad

    solution = minimize(objective, np.zeros(len(keep)), method="L-BFGS-B", jac=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    result = dict(zip(columns, (solution.x / scale).tolist(), strict=True))
    result["baseline"] = result.get("baseline", 0.) + prior
    return result


def fit_risk(data: Dataset, columns: list[str], *, penalty: float, prior: float = 1.) -> dict[str, float]:
    """Directly minimize expected word errors over a recording's complete alternatives."""
    from scipy.optimize import minimize
    from scipy.special import softmax

    training_only(data)
    if not columns or penalty <= 0 or prior <= 0:
        raise ValueError("Need features and positive penalty and prior")
    keep = [data.names.index(k) for k in columns]
    sizes = [len(r.x) for r in data.clips]
    n = len(sizes)
    offset = np.full((n, max(sizes)), -np.inf)
    cost = np.zeros_like(offset)
    x = np.zeros((*offset.shape, len(keep)))
    for i, r in enumerate(data.clips):
        m = sizes[i]
        offset[i, :m] = prior * (r.x[:, 0] - r.x[:, 0].max())
        cost[i, :m] = r.edits[:, 0] - r.edits[:, 0].min()
        x[i, :m] = r.x[:, keep] - r.x[:, keep].mean(0)
    scale = np.sqrt((x * x).sum(axis=(0, 1)) / sum(sizes)).clip(min=0.1)
    x /= scale

    def objective(w: np.ndarray):
        probability = softmax(offset + x @ w, axis=1)
        expected = (cost * probability).sum(1, keepdims=True)
        loss = expected.mean() + penalty * (w @ w) / 2
        gradient = np.einsum("ij,ijk->k", probability * (cost - expected), x) / n
        return loss, gradient + penalty * w

    result = minimize(objective, np.zeros(len(keep)), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    weights = dict(zip(columns, (result.x / scale).tolist(), strict=True))
    weights["baseline"] = weights.get("baseline", 0.) + prior
    return weights


def folds(data: Dataset) -> np.ndarray:
    prompts = {r.ref["group"] for r in data.clips}
    ordered = sorted(prompts, key=lambda k: hashlib.sha256(str(k).encode()).digest())
    split = {g: i % 5 for i, g in enumerate(ordered)}
    return np.array([split[r.ref["group"]] for r in data.clips])


def counts(data: Dataset, choice: np.ndarray) -> np.ndarray:
    return np.stack([r.edits[i] for r, i in zip(data.clips, choice, strict=True)])


def evaluate(data: Dataset, weights: dict[str, float], *, interval: bool = True) -> dict:
    chosen = indices(data, weights)
    original = indices(data, {"baseline": 1.})
    a, b = counts(data, chosen), counts(data, original)
    diff = b[:, 0] - a[:, 0]
    groups = folds(data)
    report = {**rates(a.sum(0)), "n": len(data.clips), "saved": int(diff.sum()),
              "changed": int(sum(chosen != original)), "better": int(sum(diff > 0)),
              "worse": int(sum(diff < 0)),
              "fold_savings": [int(diff[groups == i].sum()) for i in range(5)]}
    if interval:
        report["difference"] = compare([r.ref for r in data.clips], a, b)
    return report
