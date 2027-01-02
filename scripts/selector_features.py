"""Compute transcript-selector inputs without reading reference text into the model."""
from __future__ import annotations

import argparse
import json
import math
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
from nepali import normalize
from rapidfuzz.distance import Levenshtein
from rescore import sha256
from score import aligned, read
from view_pool import logsum, verify_pool

ROOT = Path("models/khuskhus-accuracy")


def complete(options: list[dict]) -> dict[str, dict]:
    """Keep the original raw string for an output with multiple spelling variants."""
    first = {}
    for candidate in options:
        if not candidate["truncated"]:
            first.setdefault(normalize(candidate["text"]), candidate)
    return first


def distribution(values: np.ndarray) -> np.ndarray:
    mass = np.exp(values - values.max())
    return mass / mass.sum()


def view_features(options: list[dict], texts: list[str]) -> dict[str, np.ndarray]:
    # The published pool repeats the *aggregate* log probability on each
    # realization. Rebuild the three original distributions from view_score.
    n = len(texts)
    mass = np.zeros((3, n))
    rank = np.zeros_like(mass)
    count = np.zeros(n)
    index = {text: i for i, text in enumerate(texts)}
    for v in range(3):
        group = [c for c in options if not c["truncated"] and c["view"] == v]
        if not group:
            continue
        z = logsum([c["view_score"] for c in group])
        for item in group:
            k = index[normalize(item["text"])]
            mass[v, k] += math.exp(item["view_score"] - z)
            rank[v, k] = max(rank[v, k], 1 / (1 + item["rank"]))
            count[k] += 1
    return {
        "support": (mass > 0).sum(axis=0), "realizations": count,
        "original": mass[0], "other": mass[1:].mean(axis=0),
        "original_rank": rank[0], "other_rank": rank[1:].mean(axis=0),
        "wins": (rank == 1).sum(axis=0), "best_view": mass.max(axis=0),
        "joint_support": np.log1p(30 * mass).sum(axis=0),
    }


def distances(items: list) -> np.ndarray:
    mat = np.zeros((len(items), len(items)))
    for i, a in enumerate(items):
        for j in range(i):
            mat[i, j] = mat[j, i] = Levenshtein.distance(a, items[j])
    return mat


def inputs(options: list[dict], bpe: np.ndarray, char: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    first = complete(options)
    texts = list(first)
    if not texts or bpe.shape != (len(texts), 2) or char.shape != bpe.shape:
        raise ValueError("Expected text-model scores for each distinct complete option")
    pooled = np.array([c["score"] for c in first.values()])
    if not np.isclose(np.exp(pooled).sum(), 1):
        raise ValueError("Invalid pooled probabilities")
    base = pooled + cfg["scale"] * (bpe[:, 0] + cfg["bonus"] * bpe[:, 1])
    words = [s.split() for s in texts]
    sizes = np.array([len(w) for w in words])
    lengths = np.array([len(s) for s in texts])
    chars = distances(texts)
    edits = distances(words)
    unspaced = distances([s.replace(" ", "") for s in texts])
    fields = {
        "baseline": base, "pooled": pooled, "bpe": bpe[:, 0], "pieces": bpe[:, 1],
        "char": char[:, 0], "letters": lengths, "words": sizes,
        **view_features(options, texts),
        "bpe_rate": bpe[:, 0] / bpe[:, 1], "char_rate": char[:, 0] / char[:, 1],
        "digits": [sum(c.isdecimal() for c in s) for s in texts],
        "latin": [sum("a" <= c <= "z" for c in s) for s in texts],
        "single": [sum(len(w) == 1 for w in row) for row in words],
        "repeated": [len(row) - len(set(row)) for row in words],
        "repeated_pairs": [max(0, len(row)-1) - len(set(pairwise(row))) for row in words],
        "word_spread": abs(sizes - np.median(sizes)),
        "letter_spread": abs(lengths - np.median(lengths)),
    }
    for name, prob in (("asr", distribution(pooled)), ("final", distribution(base)),
                       ("uniform", np.full(len(base), 1 / len(base)))):
        fields[name + "_we"] = edits @ prob
        fields[name + "_ce"] = chars @ prob
        fields[name + "_joined"] = unspaced @ prob
    result = {k: np.asarray(v, dtype=float) for k, v in fields.items()}
    if not np.isfinite(np.stack(list(result.values()))).all():
        raise ValueError("Nonfinite selector features")
    return result


def verified_inputs(manifest: Path, nbest: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    meta = json.loads(nbest.with_suffix(".meta.json").read_text())
    if (meta["manifest_sha256"] != sha256(manifest) or meta["nbest_sha256"] != sha256(nbest)
            or meta["asr_sha256"] != cfg["asr_sha256"] or meta["settings"] != cfg["recognizer"]
            or meta["beam"] != cfg["beam"] or meta["k"] != cfg["k"]):
        raise ValueError("Candidate list does not match the manifest or frozen search")
    refs = read(manifest)
    return refs, aligned(refs, nbest)


def extract(manifest: Path, nbest: Path, out: Path, threads: int) -> None:
    import torch
    from language_model import load_lm, score_texts

    torch.set_num_threads(threads)
    start = time.monotonic()
    inventory = json.loads(Path("results/selection.json").read_text())["files"]
    settings = ROOT / "settings.json"
    artifacts = [settings, *(p / name for p in (ROOT, ROOT / "char") for name in ("best.pt", "bpe.model"))]
    hashes = {str(f): sha256(f) for f in artifacts}
    if any(v != inventory[k]["sha256"] for k, v in hashes.items()):
        raise ValueError("Unexpected language model or settings")
    cfg = json.loads(settings.read_text())
    _, pools = verified_inputs(manifest, nbest, cfg)
    # Rebuild on the search machine. A different libm can change log sums by
    # two ulps. Subsequent consumers bind the exact checked input by digest.
    for row in pools:
        verify_pool(row["nbest"], cfg["beam"])
    models = [load_lm(p / "best.pt", p / "bpe.model", "cpu")[:2] for p in (ROOT, ROOT / "char")]
    names = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".tmp").open("w") as f:
        for i, row in enumerate(pools, 1):
            options = row["nbest"]
            texts = [c["text"] for c in complete(options).values()]
            features = []
            if texts:
                scores = [score_texts(model, tok, texts, "cpu") for model, tok in models]
                values = inputs(options, *scores, cfg)
                names = list(values)
                features = np.stack(list(values.values()), axis=1).tolist()
            f.write(json.dumps({"id": row["id"], "features": features}, allow_nan=False) + "\n")
            if i % 200 == 0:
                print(i, "of", len(pools), flush=True)
    out.with_suffix(".tmp").replace(out)
    meta = {"names": names, "manifest_sha256": sha256(manifest), "nbest_sha256": sha256(nbest),
            "features_sha256": sha256(out), "models": hashes, "source_sha256": sha256(Path(__file__))}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out, len(pools), f"{time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--nbest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    extract(args.manifest, args.nbest, args.out, args.threads)
