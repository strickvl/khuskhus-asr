"""Compare the released score with larger forward and backward Nepali text models."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from language_model import load_lm, score_texts
from rescore import sha256
from score import read
from selector_features import ROOT, complete, verified_inputs
from view_pool import verify_pool

MODELS = {
    "tf-full": "1b2be341128823f5ff5caa656f1a6f8b5a9fe88f9edba5809d080e3330c882a5",
    "tf-wide": "6f4a6dbc0b75c0d9fe88b146972cfc1cf10c4c190b4a0045cef4560aff4abfd8",
    "tf-rev": "eb271aff1bece97e3926540251682e727653c0dc27f11d3be1b64b73df9a4d59",
}


class Reverse:
    """Keep BOS and EOS fixed, reversing only the subword sequence between them."""

    def __init__(self, sp):
        self.sp = sp

    def encode(self, *args, **kwargs):
        return [[row[0], *reversed(row[1:-1]), row[-1]] for row in self.sp.encode(*args, **kwargs)]


def load_models(device):
    models = []
    lock = json.loads(Path("results/selection.json").read_text())["holdouts"]
    for k, expected in MODELS.items():
        path = Path("exp") / k / "best.pt"
        data = Path("data/lmfull" if k == "tf-full" else "data/lm")
        excluded = json.loads((data / "filter.json").read_text())["manifest_sha256"]
        if sha256(path) != expected or any(excluded[f"data/manifests/{s}.jsonl"] != lock[s]
                                          for s in ("dev_fleurs", "test_fleurs")):
            raise ValueError(f"Stale model or filter for {k}")
        model, sp, _ = load_lm(path, data / "bpe4k" / "bpe.model", device)
        models.append((model, Reverse(sp) if k == "tf-rev" else sp))
    return models


def extract(models, device, manifest, nbest, out):
    start = time.monotonic()
    settings = ROOT / "settings.json"
    lock = json.loads(Path("results/selection.json").read_text())
    if sha256(settings) != lock["files"][str(settings)]["sha256"]:
        raise ValueError("Frozen search configuration changed")
    cfg = json.loads(settings.read_text())
    _, pools = verified_inputs(manifest, nbest, cfg)
    if out.exists() or not out.resolve().is_relative_to(Path("data/selector").resolve()):
        raise ValueError("Choose a new feature output under data/selector")
    base = Path("data/selector/base") / manifest.name
    meta = json.loads(base.with_suffix(".meta.json").read_text())
    if meta["features_sha256"] != sha256(base) or meta["nbest_sha256"] != sha256(nbest):
        raise ValueError("Stale original scores")
    idx = [meta["names"].index(k) for k in ("bpe", "pieces")]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".tmp").open("w") as f:
        for row, orig in zip(pools, read(base), strict=True):
            verify_pool(row["nbest"], cfg["beam"])
            if orig["id"] != row["id"]:
                raise ValueError("Wrong feature order")
            texts = list(complete(row["nbest"]))
            values = []
            if texts:
                medium, wide, reverse = [score_texts(model, tok, texts, device) for model, tok in models]
                old = np.asarray(orig["features"])[:, idx]
                if not (np.array_equal(medium[:, 1], old[:, 1]) and np.array_equal(wide[:, 1], reverse[:, 1])):
                    raise ValueError("Unexpected token counts")
                # The two smaller-corpus models use a different tokenizer.
                prior = old[:, 0] + cfg["bonus"] * old[:, 1]
                values = np.stack([medium[:, 0] - old[:, 0], wide[:, 0] + cfg["bonus"] * wide[:, 1] - prior,
                                   reverse[:, 0] + cfg["bonus"] * reverse[:, 1] - prior], axis=1).tolist()
            f.write(json.dumps({"id": row["id"], "features": values}, allow_nan=False) + "\n")
    out.with_suffix(".tmp").replace(out)
    info = {"names": ["lm_medium", "lm_wide", "lm_reverse"], "manifest_sha256": sha256(manifest),
            "nbest_sha256": sha256(nbest), "features_sha256": sha256(out), "device": device,
            "source_sha256": sha256(Path(__file__)), "models": MODELS, "base_sha256": sha256(base)}
    out.with_suffix(".meta.json").write_text(json.dumps(info, indent=2) + "\n")
    print(out, len(pools), f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--files", type=Path, nargs=3, action="append", required=True,
                   metavar=("MANIFEST", "NBEST", "OUTPUT"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(3)
    models = load_models(args.device)
    for group in args.files:
        extract(models, args.device, *group)
