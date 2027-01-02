"""Adapt copies of the text models on read prompts outside the ranking experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from adapt_lm import train_sentences
from language_model import groups, load_lm, nll, pad, score_texts
from nepali import training_text
from rescore import sha256
from score import read
from selector_data import MAN, WORK
from selector_features import ROOT, complete, verified_inputs
from view_pool import verify_pool

MODELS = {"bpe": (ROOT, Path("data/lmfull/bpe4k")), "char": (ROOT / "char", Path("data/lmfull/char"))}
RANK = [f"train-{k}-{i}" for k in ("pilot", "challenge") for i in range(2)]


def style_data() -> tuple[list[str], list[str]]:
    texts = set(train_sentences(Path("data/cuts/large"), False))
    reserved = json.loads(Path("results/selection.json").read_text())["holdouts"]
    for k, expected in reserved.items():
        src = MAN / f"{k}.jsonl"
        if sha256(src) != expected or any(training_text(r["text"]) in texts for r in read(src)):
            raise ValueError(f"Check held-out prompts for {k}")
    fitting = {training_text(r["text"]) for key in RANK for r in read(WORK / f"{key}.jsonl")}
    available = sorted(texts - fitting, key=lambda x: hashlib.sha256(x.encode()).digest())
    if len(available) != 1244:
        raise ValueError("Unexpected overlap between style and selector data")
    return available[124:], available[:124]


def tune(kind, fitting, validation, device, epochs):
    root, data = MODELS[kind]
    weights = root / "best.pt"
    lock = json.loads(Path("results/selection.json").read_text())["files"]
    if sha256(weights) != lock[str(weights)]["sha256"]:
        raise ValueError("Unexpected initial text model")
    out = WORK / f"style-{kind}.pt"
    if out.exists():
        raise FileExistsError(out)
    model, sp, step = load_lm(weights, root / "bpe.model", device)
    seqs = sp.encode(fitting, add_bos=True, add_eos=True)
    bounds = np.load(data / "bounds.npy")
    tokens = np.memmap(data / "tokens.bin", dtype=np.uint16, mode="r")
    # Match the original validation exclusion and replay budget in adapt_lm.
    replay = np.random.default_rng(319).permutation(len(bounds) - 1)[4096:]
    rng = np.random.default_rng(713)
    rng.shuffle(replay)
    torch.manual_seed(713)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.05, betas=(.9, .95))
    start = time.monotonic()
    k = 0
    best = float("inf")
    def hash_rows(rows):
        return hashlib.sha256("\n".join(rows).encode()).hexdigest()

    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            rows = list(seqs)
            remaining = sum(map(len, seqs))
            while remaining > 0:
                i = replay[k]
                k += 1
                rows.append(tokens[bounds[i]:bounds[i+1]])
                remaining -= len(rows[-1])
            offsets = np.cumsum([0, *map(len, rows)])
            joined = np.concatenate(rows)
            batches = groups(offsets, rng.permutation(len(rows)), 2048)
            rng.shuffle(batches)
            for idx in batches:
                x = pad(joined, offsets, idx).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = nll(model, x).sum() / int(np.diff(offsets)[idx].sum() - len(idx))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                step += 1
        model.eval()
        scores = score_texts(model, sp, validation, device)
        validation_nll = float(-scores[:, 0].sum() / scores[:, 1].sum())
        print(kind, epoch, step, "nll", validation_nll, f"{time.monotonic()-start:.1f}s", flush=True)
        if validation_nll < best:
            best = validation_nll
            state = torch.load(weights, map_location="cpu", weights_only=True)
            state.update(model={key: v.detach().cpu() for key, v in model.state_dict().items()},
                         step=step, epoch=epoch, parent=sha256(weights), validation_nll=validation_nll,
                         fitting_sha256=hash_rows(fitting), validation_sha256=hash_rows(validation),
                         replay_sentences=k)
            torch.save(state, out.with_suffix(".tmp"))
            out.with_suffix(".tmp").replace(out)
    print(out, sha256(out), flush=True)


def extract(args):
    cfg = json.loads((ROOT / "settings.json").read_text())
    _, pools = verified_inputs(args.manifest, args.nbest, cfg)
    base = WORK / "base" / args.manifest.name
    meta = json.loads(base.with_suffix(".meta.json").read_text())
    if meta["features_sha256"] != sha256(base) or meta["nbest_sha256"] != sha256(args.nbest):
        raise ValueError("Stale original scores")
    offsets = [meta["names"].index(k) for k in MODELS]
    hashes = {}
    models = []
    for kind, (root, _) in MODELS.items():
        path = WORK / f"style-{kind}.pt"
        hashes[kind] = sha256(path)
        models.append(load_lm(path, root / "bpe.model", args.device)[:2])
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".tmp").open("w") as f:
        for row, original in zip(pools, read(base), strict=True):
            verify_pool(row["nbest"], cfg["beam"])
            if row["id"] != original["id"]:
                raise ValueError("Mismatched base score")
            texts = list(complete(row["nbest"]))
            values = []
            if texts:
                scores = np.stack([score_texts(model, sp, texts, args.device)[:, 0]
                                   for model, sp in models], axis=1)
                values = (scores - np.array(original["features"])[:, offsets]).tolist()
            f.write(json.dumps({"id": row["id"], "features": values}, allow_nan=False) + "\n")
    out.with_suffix(".tmp").replace(out)
    info = {"names": ["style_bpe", "style_char"], "manifest_sha256": sha256(args.manifest),
            "nbest_sha256": sha256(args.nbest), "features_sha256": sha256(out),
            "source_sha256": sha256(Path(__file__)), "models": hashes, "base_sha256": sha256(base)}
    out.with_suffix(".meta.json").write_text(json.dumps(info, indent=2) + "\n")
    print(out, len(pools), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", default=4, type=int)
    p.add_argument("--train", action="store_true")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--nbest", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.train:
        fitting, validation = style_data()
        print(len(fitting), "training prompts,", len(validation), "validation prompts")
        for kind in MODELS:
            tune(kind, fitting, validation, args.device, args.epochs)
    elif not (args.out and args.manifest and args.nbest and args.out.resolve().is_relative_to(WORK.resolve())):
        p.error("Supply --train or a manifest, candidate list and output under data/selector")
    else:
        extract(args)
