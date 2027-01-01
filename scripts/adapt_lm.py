"""Adapt a text model to the spelling of read speech, with general text replay."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from language_model import groups, load_lm, nll, pad
from nepali import training_text
from partition import MAN, holdout_hashes, rows


def train_sentences(cuts: Path, pilot: bool) -> list[str]:
    with gzip.open(cuts / "fleurs.jsonl.gz", "rt") as src:
        items = [json.loads(line) for line in src]
    audit = json.loads((cuts / "audit.json").read_text())
    signatures = holdout_hashes(pilot=pilot)
    if not pilot and audit["holdouts"] != signatures:
        raise ValueError("Require training cuts screened against every holdout")
    ids = sorted(r["id"] for r in items)
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != audit["data"]["fleurs"]["id_hash"]:
        raise ValueError("FLEURS training IDs differ from the audited set")
    source = {r["id"]: training_text(r["text"]) for r in rows(MAN / "train_fleurs.jsonl")}
    forbidden = {training_text(r["text"]) for split in signatures for r in rows(MAN / (split + ".jsonl"))}
    result = set()
    for r in items:
        label, = r["supervisions"]
        text = label["text"]
        if source.get(r["id"]) != text or not text or text in forbidden:
            raise ValueError("Unexpected or held-out training prompt")
        result.add(text)
    return sorted(result)


def adapt(args):
    texts = train_sentences(args.cuts, args.pilot)
    if args.out.exists():
        raise FileExistsError(args.out)
    model, sp, step = load_lm(args.weights, args.data / "bpe.model", args.device)
    checkpoint = torch.load(args.weights, weights_only=True, map_location="cpu")
    speech = sp.encode(texts, add_bos=True, add_eos=True)
    offsets = np.load(args.data / "bounds.npy", mmap_mode="r")
    news = np.memmap(args.data / "tokens.bin", dtype=np.uint16, mode="r")
    # Recreate the original text-model validation split. Do not replay those sentences.
    available = np.random.default_rng(319).permutation(len(offsets) - 1)[4096:]
    rng = np.random.default_rng(713)
    rng.shuffle(available)
    k = 0
    torch.manual_seed(713)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.05, betas=(.9, .95))
    print(len(texts), "unique training prompts", flush=True)
    for epoch in range(args.epochs):
        seqs = list(speech)
        remaining = sum(map(len, speech))
        while remaining > 0:
            i = available[k]
            k += 1
            seqs.append(news[offsets[i]:offsets[i+1]])
            remaining -= len(seqs[-1])
        bounds = np.cumsum([0, *map(len, seqs)])
        tokens = np.concatenate(seqs)
        batches = groups(bounds, rng.permutation(len(seqs)), 2048)
        rng.shuffle(batches)
        loss_sum = n = 0
        for idx in batches:
            x = pad(tokens, bounds, idx).to(args.device)
            valid = int(np.diff(bounds)[idx].sum()) - len(idx)
            opt.zero_grad(set_to_none=True)
            loss = nll(model, x).sum() / valid
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            step += 1
            loss_sum += loss.item() * valid
            n += valid
        print("epoch", epoch + 1, "updates", len(batches), "training perplexity", math.exp(loss_sum / n), flush=True)
    checkpoint.update(model={key: value.detach().cpu().half() for key, value in model.state_dict().items()},
                      step=step, speech_prompts=len(texts), replay_sentences=k,
                      parent=hashlib.sha256(args.weights.read_bytes()).hexdigest())
    args.out.mkdir(parents=True)
    torch.save(checkpoint, args.out / "best.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cuts", type=Path, default=Path("data/cuts/large"))
    p.add_argument("--data", type=Path, default=Path("data/lmfull/bpe4k"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=2)
    adapt(p.parse_args())
