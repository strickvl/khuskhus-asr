"""Learn Nepali word boundaries from filtered text and score complete ASR alternatives."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from nepali import training_text
from rescore import sha256
from selector_features import ROOT, complete, verified_inputs
from torch import nn
from torch.nn import functional as F
from view_pool import verify_pool

DATA = Path("data/lmfull/char")
WORK = Path("data/selector")
PAD, BOS, EOS, UNK, SPACE = range(5)
NAMES = ["space_logp", "space_count", "space_rate", "space_worst", "space_gap",
         "space_disagree", "space_balance", "space_break_logp"]


class BoundaryModel(nn.Module):
    """Symmetric convolutions see up to 20 characters on each side of a gap."""

    def __init__(self, vocab: int, width: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, width, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(width, 2 * width, 3, padding=d, dilation=d)
                                   for d in (1, 2, 4, 8, 4, 1))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.convs)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        mask = x.ne(PAD).unsqueeze(-1)
        h = self.embed(x)
        for conv, norm in zip(self.convs, self.norms, strict=True):
            z = F.glu(conv(h.transpose(1, 2)), dim=1).transpose(1, 2)
            # Never let a padded state leak back across the right edge.
            h = norm(h + self.drop(z)) * mask
        return self.head(h).squeeze(-1).float()


def compact(raw: np.ndarray, device: str) -> tuple[torch.Tensor, ...]:
    """Strip spaces and label only gaps between characters, never BOS, EOS or padding."""
    keep = (raw != SPACE) & (raw != PAD)
    lengths = keep.sum(1)
    x = np.zeros((len(raw), lengths.max()), dtype=np.int64)
    y = np.zeros_like(x, dtype=bool)
    dest = keep.cumsum(axis=1) - 1
    rows, cols = np.nonzero(keep)
    x[rows, dest[rows, cols]] = raw[rows, cols]
    rows, cols = np.nonzero(raw == SPACE)
    y[rows, dest[rows, cols]] = True
    valid = (np.arange(x.shape[1])[None, :] < lengths[:, None] - 2)
    valid[:, 0] = False
    return tuple(torch.as_tensor(a, device=device) for a in (x, y, valid))


def batch(tokens, bounds, idx, device):
    start, stop = bounds[idx], bounds[idx + 1]
    cols = np.arange((stop - start).max())[None, :] + start[:, None]
    valid = cols < stop[:, None]
    raw = tokens[np.where(valid, cols, 0)]
    raw[~valid] = PAD
    return compact(raw, device)


def split(bounds, size, steps, valid, seed):
    """Draw without replacement from the deduplicated stream, then bucket by length."""
    if not 0 < valid < len(bounds) - 1 or min(size, steps) < 1:
        raise ValueError("Need positive batch, steps and a disjoint validation set")
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(bounds) - 1)
    lengths = np.diff(bounds)

    def groups(indices):
        order = indices[np.argsort(lengths[indices], kind="stable")]
        return [order[i:i + size] for i in range(0, len(order), size)]

    train = groups(ids[valid:valid + steps * size])
    rng.shuffle(train)
    return train, groups(ids[:valid])


@torch.inference_mode()
def validate(model, batches, tokens, bounds, device):
    model.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    for idx in batches:
        x, y, valid = batch(tokens, bounds, idx, device)
        logits = model(x)
        losses = F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
        pred = logits > 0
        totals += torch.stack([(losses * valid).sum(), valid.sum(), (pred & y & valid).sum(),
                               (pred & valid).sum() + (y & valid).sum()])
    loss, count, tp, denom = totals.tolist()
    return loss / count, 2 * tp / max(1, denom)


def train(args):
    import sentencepiece as spm

    start = time.monotonic()
    sp = spm.SentencePieceProcessor(model_file=str(DATA / "bpe.model"))
    if ([sp.pad_id(), sp.bos_id(), sp.eos_id(), sp.unk_id(), sp.piece_to_id("▁")] != list(range(5))
            or sp.encode("क ख", out_type=str) != ["क", "▁", "ख"]):
        raise ValueError("Expected the character tokenizer without a dummy prefix")
    vocab = [sp.id_to_piece(i) for i in range(sp.vocab_size())]
    bounds = np.load(DATA / "bounds.npy")
    tokens = np.memmap(DATA / "tokens.bin", dtype=np.uint16, mode="r")
    if (bounds[0] != 0 or bounds[-1] != len(tokens) or np.any(np.diff(bounds) < 4)
            or np.any(np.diff(bounds) > 384) or np.any(tokens[bounds[:-1]] != BOS)
            or np.any(tokens[bounds[1:] - 1] != EOS) or tokens.max() >= len(vocab)):
        raise ValueError("Invalid training stream")
    batches, valid = split(bounds, args.batch, args.steps, args.valid, args.seed)
    hashes = {p: sha256(DATA / p) for p in ("bpe.model", "tokens.bin", "bounds.npy")}
    torch.manual_seed(args.seed)
    model = BoundaryModel(len(vocab), args.width).to(args.device)
    gpu = args.device.startswith("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), fused=gpu)
    print(f"{sum(p.numel() for p in model.parameters())} parameters, {len(batches)} updates, "
          f"{args.valid} validation sentences, {time.monotonic()-start:.1f}s setup", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = math.inf
    running = torch.zeros(2, device=args.device)
    started = time.monotonic()
    warm = min(300, max(1, len(batches) // 10))
    for step, idx in enumerate(batches, 1):
        progress = max(0, step - warm) / max(1, len(batches) - warm)
        lr = args.lr * min(1., step / warm) * (0.55 + 0.45 * math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = lr
        model.train()
        x, y, mask = batch(tokens, bounds, idx, args.device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=gpu):
            logits = model(x)
        losses = F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
        total, count = (losses * mask).sum(), mask.sum()
        (total / count).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        running += torch.stack([total.detach(), count])
        check = step % args.eval_every == 0 or step == len(batches)
        if check or step == 1 or step % 100 == 0:
            s, n = running.tolist()
            elapsed = time.monotonic() - started
            print(f"{step}/{len(batches)} train_nll={s/n:.5f} lr={lr:.6f} "
                  f"{elapsed:.1f}s eta={elapsed*(len(batches)/step-1):.0f}s", flush=True)
            running.zero_()
        if check:
            loss, f1 = validate(model, valid, tokens, bounds, args.device)
            if not math.isfinite(loss):
                raise ValueError("Nonfinite validation loss")
            if loss < best:
                best = loss
                state = {"vocab": vocab, "width": args.width, "weights": model.state_dict(),
                         "data_sha256": hashes, "source_sha256": sha256(Path(__file__)),
                         "step": step, "valid_nll": loss, "valid_f1": f1,
                         "config": {k: v for k, v in vars(args).items() if k != "out"}}
                torch.save(state, args.out.with_suffix(".tmp"))
                args.out.with_suffix(".tmp").replace(args.out)
            print(f"validation step={step} nll={loss:.5f} boundary_f1={f1:.5f} "
                  f"best_nll={best:.5f} elapsed={time.monotonic()-start:.1f}s", flush=True)
    print(args.out, sha256(args.out), flush=True)


def summarize(logits, y, valid):
    """Proposed log likelihood and its gap to each character's preferred placement."""
    margin = torch.where(y, logits, -logits).masked_fill(~valid, 0)
    logp = F.logsigmoid(margin).masked_fill(~valid, 0)
    total = logp.sum(1)
    return torch.stack([total, (y & valid).sum(1), total / valid.sum(1).clamp_min(1),
                        logp.amin(1), margin.clamp_max(0).sum(1), (margin < 0).sum(1),
                        ((logits.sigmoid() - y.float()) * valid).sum(1), (logp * y).sum(1)], dim=1)


@torch.inference_mode()
def features(model, vocab: dict[str, int], texts: list[str], device: str) -> list:
    """Score each proposed spelling using characters alone, with one UNK per unseen code point."""
    if not texts:
        return []
    ids = [[BOS, *(SPACE if c == " " else vocab.get(c, UNK) for c in training_text(s)), EOS]
           for s in texts]
    raw = np.zeros((len(ids), max(map(len, ids))), dtype=np.int64)
    for row, seq in zip(raw, ids, strict=True):
        row[:len(seq)] = seq
    x, y, valid = compact(raw, device)
    return summarize(model(x), y, valid).tolist()


def score(args):
    start = time.monotonic()
    settings = ROOT / "settings.json"
    inventory = json.loads(Path("results/selection.json").read_text())["files"]
    if sha256(settings) != inventory[str(settings)]["sha256"]:
        raise ValueError("Frozen search configuration changed")
    cfg = json.loads(settings.read_text())
    _, pools = verified_inputs(args.manifest, args.nbest, cfg)
    digest = sha256(args.model)
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    vocab = {s: i for i, s in enumerate(state["vocab"])}
    model = BoundaryModel(len(vocab), state["width"])
    model.load_state_dict(state["weights"])
    model.to(args.device).eval()
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".tmp").open("w") as f:
        for i, row in enumerate(pools, 1):
            verify_pool(row["nbest"], cfg["beam"])
            texts = [c["text"] for c in complete(row["nbest"]).values()]
            values = features(model, vocab, texts, args.device)
            f.write(json.dumps({"id": row["id"], "features": values}, allow_nan=False) + "\n")
            if i % 200 == 0:
                print(i, "of", len(pools), f"{time.monotonic()-start:.1f}s", flush=True)
    out.with_suffix(".tmp").replace(out)
    meta = {"names": NAMES, "manifest_sha256": sha256(args.manifest), "nbest_sha256": sha256(args.nbest),
            "features_sha256": sha256(out), "model_sha256": digest, "source_sha256": sha256(Path(__file__)),
            "step": state["step"], "valid_nll": state["valid_nll"], "valid_f1": state["valid_f1"]}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out, len(pools), f"{time.monotonic()-start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", description="Train only on data/lmfull/char.")
    fit.add_argument("--out", type=Path, default=WORK / "spacing.pt")
    fit.add_argument("--steps", type=int, default=8000, help="Maximum updates, capped at one pass")
    fit.add_argument("--batch", type=int, default=192)
    fit.add_argument("--valid", type=int, default=2048)
    fit.add_argument("--eval-every", type=int, default=1000)
    fit.add_argument("--seed", type=int, default=20270101)
    fit.add_argument("--width", type=int, default=128)
    fit.add_argument("--lr", type=float, default=0.002)
    infer = commands.add_parser("score", description="Write one row of features per candidate pool.")
    infer.add_argument("--model", type=Path, default=WORK / "spacing.pt")
    infer.add_argument("--manifest", type=Path, required=True)
    infer.add_argument("--nbest", type=Path, required=True)
    infer.add_argument("--out", type=Path, required=True)
    for p, device in ((fit, "cuda"), (infer, "cpu")):
        p.add_argument("--device", default=device)
        p.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(WORK.resolve()):
        parser.error("Choose an output under data/selector/")
    torch.set_num_threads(args.threads)
    if args.command == "train":
        train(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
