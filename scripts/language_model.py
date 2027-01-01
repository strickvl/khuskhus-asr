"""Train a text model and calibrate offline rescoring on development audio."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from baselines import save
from nepali import normalize, training_text
from score import aligned, errors, rates, read
from torch import nn
from torch.nn import functional as F

BPE = Path("data/lm/bpe4k")


class LanguageModel(nn.Module):
    def __init__(self, vocab: int, width: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, width, padding_idx=0)
        self.rnn = nn.LSTM(width, width, 2, dropout=0.15, batch_first=True)
        self.drop = nn.Dropout(0.15)
        self.bias = nn.Parameter(torch.zeros(vocab))
        nn.init.normal_(self.embed.weight, std=0.05)

    def forward(self, tokens):
        states, _ = self.rnn(self.drop(self.embed(tokens[:, :-1])))
        return F.linear(self.drop(states), self.embed.weight, self.bias)


class TransformerLM(nn.Module):
    """Larger file-only comparison. Random initialization, no pretrained text weights."""

    def __init__(self, vocab: int, width: int):
        super().__init__()
        from transformers import LlamaConfig, LlamaForCausalLM

        if width < 64 or width % 64:
            raise ValueError("Choose a multiple of 64 for the Transformer width")
        cfg = LlamaConfig(vocab_size=vocab, hidden_size=width, intermediate_size=3 * width,
                          num_hidden_layers=8, num_attention_heads=width // 64,
                          num_key_value_heads=width // 64, max_position_embeddings=2048,
                          attention_dropout=0.05, tie_word_embeddings=True,
                          pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False)
        self.net = LlamaForCausalLM(cfg)

    def forward(self, tokens):
        return self.net(tokens[:, :-1], use_cache=False).logits


def build(architecture: str, vocab: int, width: int) -> nn.Module:
    return {"lstm": LanguageModel, "transformer": TransformerLM}[architecture](vocab, width)


def pad(tokens, bounds, idx):
    start, stop = bounds[idx], bounds[idx+1]
    cols = np.arange((stop-start).max())[None, :] + start[:, None]
    valid = cols < stop[:, None]
    array = tokens[np.where(valid, cols, 0)]
    array[~valid] = 0
    return torch.as_tensor(array.astype(np.int64))


def groups(bounds, indices, budget):
    lengths = np.diff(bounds)
    ordered = indices[np.argsort(lengths[indices], kind="stable")]
    end = len(ordered)
    result = []
    while end:
        n = max(1, min(512, budget // int(lengths[ordered[end-1]])))
        first = max(0, end-n)
        result.append(ordered[first:end])
        end = first
    return result


def nll(model, x):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1), x[:, 1:].reshape(-1),
                               ignore_index=0, reduction="none").reshape(x.shape[0], -1)


def train(args):
    bounds = np.load(args.data / "bounds.npy")
    tokens = np.fromfile(args.data / "tokens.bin", dtype=np.uint16)
    if bounds[-1] != len(tokens) or np.any(np.diff(bounds) < 3):
        raise ValueError("Invalid training offsets")
    sp = spm.SentencePieceProcessor(model_file=str(args.data / "bpe.model"))
    rng = np.random.default_rng(args.seed)
    ids = rng.permutation(len(bounds) - 1)
    valid = groups(bounds, ids[:4096], args.tokens)
    batches = groups(bounds, ids[4096:], args.tokens)
    rng.shuffle(batches)
    batches = batches[:args.steps]
    torch.manual_seed(args.seed)
    model = build(args.architecture, sp.vocab_size(), args.width).to(args.device)
    if args.architecture == "transformer":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.08,
                                betas=(0.9, 0.95), fused=args.device.startswith("cuda"))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
    print(sum(p.numel() for p in model.parameters()), "parameters", len(batches), "updates", flush=True)
    total = items = 0
    best = math.inf
    start = time.monotonic()
    args.out.mkdir(exist_ok=True, parents=True)
    for i, idx in enumerate(batches, 1):
        progress = i / len(batches)
        scale = min(1., i / min(args.warmup, len(batches))) * (0.55 + 0.45 * math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = args.lr * scale
        x = pad(tokens, bounds, idx).to(args.device)
        opt.zero_grad(set_to_none=True)
        n = int((bounds[idx + 1] - bounds[idx]).sum()) - len(idx)
        loss = nll(model, x).sum() / n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += loss.item() * n
        items += n
        if i == 1 or i % 500 == 0:
            dt = time.monotonic() - start
            print(f"{i}/{len(batches)} avg nll={total/items:.4f} tokens/s={items/dt:.0f} "
                  f"peak={torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)
        if i % 2500 == 0 or i == len(batches):
            model.eval()
            with torch.no_grad():
                vl = vn = 0
                for ids in valid:
                    x = pad(tokens, bounds, ids).to(args.device)
                    vl += nll(model, x).sum().item()
                    vn += x[:, 1:].count_nonzero().item()
            print(f"validation step={i} nll={vl/vn:.4f} perplexity={math.exp(vl/vn):.2f}", flush=True)
            if vl/vn < best:
                best = vl/vn
                portable = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
                torch.save(dict(model=portable, width=args.width, vocab=sp.vocab_size(), step=i,
                                architecture=args.architecture,
                                bpe_sha256=hashlib.sha256(sp.serialized_model_proto()).hexdigest()),
                           args.out / "best.tmp")
                (args.out / "best.tmp").replace(args.out / "best.pt")
            model.train()


@torch.inference_mode()
def score_texts(model, sp, strings: list[str], device: str) -> np.ndarray:
    pieces = sp.encode([training_text(text) for text in strings], add_bos=True, add_eos=True, num_threads=4)
    bounds = np.cumsum([0] + [len(seq) for seq in pieces])
    tokens = np.fromiter((k for seq in pieces for k in seq), dtype=np.uint16)
    out = np.zeros((len(pieces), 2))
    for ids in groups(bounds, np.arange(len(pieces)), 6144):
        x = pad(tokens, bounds, ids).to(device)
        # Match the bounded context used in the deployed ONNX scorer.
        for start in range(0, x.shape[1]-1, 256):
            lo = max(0, start-64)
            part = nll(model, x[:, lo:start+257])
            out[ids, 0] -= part[:, start-lo:].sum(1).cpu().numpy()
    out[:, 1] = np.diff(bounds) - 1
    return out


def choices(records: list, features: np.ndarray, scale: float, bonus: float, *, abstain: bool = False) -> np.ndarray:
    """Return flat indices. In the benchmark only, -1 counts a failed decode as silence."""
    combined = features[:, 0] + scale * (features[:, 1] + bonus * features[:, 2])
    if not np.isfinite(combined).all():
        raise ValueError("Nonfinite recognition score")
    ends = np.cumsum([0] + [len(r["nbest"]) for r in records])
    truncated = np.fromiter((c.get("truncated", False) for r in records for c in r["nbest"]), dtype=bool)
    if not np.all(np.diff(ends) > 0) or truncated.size != combined.size:
        raise ValueError("Expected one score per candidate and nonempty beams")
    failed = np.logical_and.reduceat(truncated, ends[:-1])
    if failed.any() and not abstain:
        raise ValueError("All alternatives reached the token limit")
    # A partial transcript is not comparable to a complete sentence.
    combined[truncated] = -np.inf
    indices = np.array([lo + np.argmax(combined[lo:hi]) for lo, hi in zip(ends[:-1], ends[1:])])
    indices[failed] = -1
    return indices


def selected_text(candidate: dict) -> str:
    if candidate.get("truncated"):
        raise ValueError("The chosen transcript reached the token limit")
    return candidate["text"]


def calibrate(refs, records, feats, counts):
    """Choose on all dev prompts. Also estimate sensitivity to leaving out groups of prompts."""
    settings = [(scale, bonus) for scale in [0., .05, .1, .2, .3, .4, .5, .6, .8, 1.]
                for bonus in [0., 1., 2., 3., 4., 5., 6., 7.] if scale or not bonus]
    outcomes = np.stack([counts[choices(records, feats, scale, bonus)] for scale, bonus in settings])

    def best(sums):
        # All candidates for an utterance share a denominator for each error rate.
        return int(np.lexsort((np.arange(len(settings)), sums[:, 2], sums[:, 0]))[0])

    totals = outcomes.sum(1)
    winner = best(totals)
    groups = sorted({r["group"] for r in refs}, key=lambda k: hashlib.sha256(str(k).encode()).digest())
    if len(groups) < 5:
        raise ValueError("Too few independent development prompts for calibration")
    fold = {g: i % 5 for i, g in enumerate(groups)}
    split = np.asarray([fold[r["group"]] for r in refs])
    out_of_fold = np.zeros(4, dtype=np.int64)
    for i in range(5):
        selected = best(outcomes[:, split != i].sum(1))
        out_of_fold += outcomes[selected, split == i].sum(0)
    return settings[winner], rates(totals[winner]), rates(out_of_fold)


def load_lm(weights: Path, tokenizer: Path, device: str):
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    model = build(ckpt.get("architecture", "lstm"), ckpt["vocab"], ckpt["width"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    if hashlib.sha256(sp.serialized_model_proto()).hexdigest() != ckpt["bpe_sha256"]:
        raise ValueError("Wrong language-model tokenizer")
    return model, sp, ckpt["step"]


def rescore(args):
    if args.fit and args.count_failures:
        raise ValueError("Calibration requires at least one complete transcript per clip")
    model, sp, step = load_lm(args.weights, args.tokenizer, args.device)
    if args.fit and (len(args.manifests) != 1 or args.manifests[0].stem != "dev_fleurs"):
        raise ValueError("Fit only on dev_fleurs")
    weights_sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    config = None if args.fit else json.loads(args.settings.read_text())
    for path in args.manifests:
        refs = read(path)
        src = args.nbest / path.name
        records = aligned(refs, src)
        details = {}
        sidecar = src.with_suffix(".meta.json")
        if sidecar.exists():
            meta = json.loads(sidecar.read_text())
            if (meta["nbest_sha256"] != hashlib.sha256(src.read_bytes()).hexdigest()
                    or meta["manifest_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
                raise ValueError(f"Stale beam data: {src}")
            details = {k: meta[k] for k in ("asr_sha256", "beam", "k")}
            if "settings" in meta:
                details["recognizer"] = meta["settings"]
            if "fusion" in meta:
                details["fusion"] = meta["fusion"]
        candidates = [s for r in records for s in r["nbest"]]
        texts = [s["text"] for s in candidates]
        lm = score_texts(model, sp, texts, args.device)
        feats = np.column_stack([[s["score"] for s in candidates], lm])
        if args.fit:
            counts = np.asarray([errors(normalize(r["text"]), normalize(s["text"]))
                                 for r, rec in zip(refs, records, strict=True) for s in rec["nbest"]])
            (scale, bonus), dev, cross = calibrate(refs, records, feats, counts)
            top = np.cumsum([0] + [len(r["nbest"]) for r in records[:-1]])
            first = rates(counts[top].sum(0))
            config = dict(scale=scale, bonus=bonus, dev_wer=dev["wer"], dev_cer=dev["cer"],
                          grouped_cv_wer=cross["wer"], grouped_cv_cer=cross["cer"], beam_wer=first["wer"],
                          beam_cer=first["cer"], model_step=step, weights_sha256=weights_sha, **details)
        if any(config.get(k) != details.get(k) for k in ("asr_sha256", "beam", "k", "fusion", "recognizer")):
            raise ValueError("Beam metadata and development calibration do not match")
        if config["model_step"] != step or config.get("weights_sha256", weights_sha) != weights_sha:
            raise ValueError("Language model and development calibration do not match")
        chosen = choices(records, feats, config["scale"], config["bonus"], abstain=args.count_failures)
        if (chosen < 0).any():
            print(f"{path.stem}: {(chosen < 0).sum()} token-limit failures scored as empty", flush=True)
        dest = Path("data/preds") / args.name / path.name
        save(dest, refs, [selected_text(candidates[i]) if i >= 0 else "" for i in chosen])
        save(Path("data/preds") / (args.name + "-top1") / path.name, refs, [r["hyp"] for r in records])
        if args.fit:
            config["calibration"] = {
                "name": args.nbest.name,
                "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "nbest_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                "predictions_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "device": args.device,
            }
            args.settings.parent.mkdir(exist_ok=True, parents=True)
            tmp = args.settings.with_suffix(".tmp")
            tmp.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.settings)
            print(config, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="action", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", type=Path, default=BPE)
    t.add_argument("--out", type=Path, default=Path("exp/lm"))
    t.add_argument("--width", type=int, default=384)
    t.add_argument("--architecture", choices=["lstm", "transformer"], default="lstm")
    t.add_argument("--warmup", type=int, default=500)
    t.add_argument("--tokens", type=int, default=6144)
    t.add_argument("--steps", type=int)
    t.add_argument("--seed", type=int, default=319)
    t.add_argument("--lr", type=float, default=0.003)
    t.add_argument("--device", default="cuda")
    r = sp.add_parser("rescore")
    r.add_argument("--weights", type=Path, default=Path("exp/lm/best.pt"))
    r.add_argument("--tokenizer", type=Path, default=BPE / "bpe.model")
    r.add_argument("--nbest", type=Path, required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--settings", type=Path, required=True)
    r.add_argument("--fit", action="store_true")
    r.add_argument("--count-failures", action="store_true",
                   help="Evaluation only. Score an all-truncated list as an empty hypothesis.")
    r.add_argument("--device", default="cpu")
    r.add_argument("manifests", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.action == "train":
        train(args)
    else:
        rescore(args)
