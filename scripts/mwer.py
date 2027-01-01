"""Compare expected word-error training with a reference-only update on the same recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import k2
import soundfile as sf
import torch
from nepali import training_text
from partition import MAN, digest, holdout_hashes, rows
from rescore import sha256
from score import aligned, errors, read
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from train_nepali import Fbank, FbankConfig, build_model, save_clean_state, setup_env

TOK = Path("data/tok_large")
MODEL = Path("models/bn-large-act.tzf.gz")
MANIFESTS = {
    "probe": "b759b7b944f7ddea0cc71a421b78134f5faa960cbeb2801adb8b342068035ce5",
    "pilot": "21243158dc13796dddbc783a2b6fa3470bb521a0da18e09f18d485859d02d732",
    "all": "f75f5b9e5d783515e0aad167362dac4e78f3d0b041fd1500b96345870fd28c24",
}


def prepare(folder: Path) -> None:
    """Reserve training-only examples and replay their manifest construction."""
    from omni_audio import training_rows

    seed = 20270101
    data = training_rows(Path("data/cuts/large"), 9., seed, False)
    if len({r["id"] for r in data}) != len(data):
        raise ValueError("Repeated training ID")
    exclusions = set(holdout_hashes()) | {"test_nepbench"}
    held_ids, held_text, held_audio = set(), set(), set()
    for name in sorted(exclusions):
        for r in rows(MAN / (name + ".jsonl")):
            held_ids.add(r["id"])
            held_text.add(training_text(r["text"]))
            held_audio.add(r.get("pcm_sha256") or digest(r))
    random.Random(seed).shuffle(data)
    for r in data:
        r["text"] = training_text(r["text"])
        if r["id"] in held_ids or r["text"] in held_text or digest(r) in held_audio:
            raise ValueError("Training overlap detected")
        r["group"] = r["id"].split("_")[0]
    folder.mkdir(exist_ok=True, parents=True)
    for name, count in (("probe", 12), ("pilot", 1500), ("all", len(data))):
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data[:count]).encode()
        if hashlib.sha256(payload).hexdigest() != MANIFESTS[name]:
            raise ValueError(f"Different audited input data for {name}")
        path = folder / f"train-risk-{name}.jsonl"
        if path.exists():
            if sha256(path) != MANIFESTS[name]:
                raise ValueError(f"Existing manifest differs: {path}")
        else:
            with path.open("xb") as out:
                out.write(payload)
        print(path, count, MANIFESTS[name])


def examples(tok, name: str, k: int):
    path = Path("data/risk") / f"train-risk-{name}.jsonl"
    beams = Path("data/nbest/risk-bn") / path.name
    meta = json.loads(beams.with_suffix(".meta.json").read_text())
    if (sha256(path) != MANIFESTS[name] or meta["manifest_sha256"] != MANIFESTS[name] or
            meta["asr_sha256"] != sha256(MODEL) or meta["nbest_sha256"] != sha256(beams) or
            meta["beam"] != 6 or meta["k"] != 8 or "fusion" in meta):
        raise ValueError("Expected the audited training recordings and their beam search")
    refs = read(path)
    ready = []
    total = Counter()
    groups = {}
    seen = Counter()
    for r, pred in zip(refs, aligned(refs, beams), strict=True):
        target = training_text(r["text"])
        first = errors(target, training_text(pred["hyp"]))
        count = groups.setdefault(r["group"], Counter())
        seen[r["group"]] += 1
        count.update(mistakes=first[0], words=first[1])
        if r["duration"] > 23 or first[0] > max(2, 0.6 * first[1]):
            total["outlier"] += 1
            continue
        labels = []
        mistakes = []
        # The reference anchors the candidate set, even when the beam missed it.
        for s in [target, *[training_text(c["text"]) for c in pred["nbest"]]]:
            pieces = tok.encode(s, "ne")
            if not pieces or 2 in pieces or pieces in labels:
                continue
            labels.append(pieces)
            mistakes.append(errors(target, s)[0])
            if len(labels) == k:
                break
        if len(labels) != k or mistakes[0] or not any(mistakes):
            total["unusable"] += 1
            continue
        ready.append((r, labels, mistakes))
        total["kept"] += 1
        total["seconds"] += r["duration"]
    print("mix", seen, "word counts", groups, "usable", total, flush=True)
    return ready


def batches(ready, seed, max_seconds, max_count):
    result, batch = [], []
    for row in sorted(ready, key=lambda x: x[0]["duration"]):
        duration = row[0]["duration"]
        if batch and (len(batch) == max_count or (len(batch) + 1) * duration > max_seconds):
            result.append(batch)
            batch = []
        batch.append(row)
    if batch:
        result.append(batch)
    random.Random(seed).shuffle(result)
    return result


class Features:
    def __init__(self, chunks):
        self.chunks = chunks
        self.fb = Fbank(FbankConfig(num_mel_bins=80))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        x, y, edits = [], [], []
        for r, candidates, counts in self.chunks[i]:
            wave, rate = sf.read(r["audio"], dtype="float32")
            if rate != 16000 or wave.ndim != 1 or abs(len(wave)/rate - r["duration"]) > .001:
                raise ValueError("Mismatched audio")
            x.append(torch.as_tensor(self.fb.extract(wave[None], rate)))
            y.extend(torch.tensor(ids, dtype=torch.long) for ids in candidates)
            edits.append(counts)
        return (pad_sequence(x, batch_first=True, padding_value=math.log(1.e-10)),
                torch.tensor(list(map(len, x))), pad_sequence(y, batch_first=True),
                torch.tensor(list(map(len, y))), torch.tensor(edits, dtype=torch.float))


def paths(m, enc, lens, dec, y, ulens, check):
    """Pruned TDT like Telegram's pruned_tdt_joint_loss, before batch reduction."""
    from pruned_tdt import _PrunedTDTDP, pruned_tdt_joint_loss

    b, t = enc.shape[:2]
    with torch.no_grad():
        lm, am = m.simple_lm_proj(dec), m.simple_am_proj(enc)
        bounds = torch.zeros(b, 4, device=enc.device, dtype=torch.long)
        bounds[:, 2], bounds[:, 3] = ulens, lens
        with torch.autocast("cuda", enabled=False):
            _, (px, py) = k2.rnnt_loss_smoothed(
                lm=lm.float(), am=am.float(), symbols=y, termination_symbol=0, boundary=bounds,
                lm_only_scale=0., am_only_scale=0., reduction="sum", return_grad=True)
        width = min(m.tdt_prune_range, y.shape[1] + 1)
        ranges = k2.get_rnnt_prune_ranges(px, py, bounds, width)

    joint = m.joiner
    a, d = k2.do_rnnt_pruning(joint.encoder_proj(enc), joint.decoder_proj(dec), ranges)
    hidden = torch.tanh(a + d)
    logits = joint.output_linear(hidden)
    norm = torch.logsumexp(logits, dim=-1).float() + m.tdt_sigma
    blanks = logits[..., 0].float() - norm
    lookup = F.pad(y, (0, 1)).gather(1, ranges.long().reshape(b, -1)).reshape(b, t, width, 1)
    labels = logits.gather(-1, lookup).squeeze(-1).float() - norm
    durations = F.log_softmax(joint.duration_linear(hidden).float(), dim=-1)
    steps = torch.tensor(m.tdt_durations, dtype=torch.int32, device=enc.device)
    costs = _PrunedTDTDP.apply(blanks, labels, durations, ranges[..., 0].contiguous(), lens.int(), ulens.int(), steps)
    if not (torch.isfinite(costs) & (costs < 1.e10)).all():
        raise ValueError("A TDT path has no finite likelihood")
    if check:
        allowed = torch.ones(b, logits.size(-1), dtype=torch.bool, device=enc.device)
        with torch.no_grad():
            original = pruned_tdt_joint_loss(joint, enc, lens, dec, y, ulens, allowed, 0,
                                             m.tdt_durations, px, py, bounds, m.tdt_sigma, m.tdt_prune_range)
            torch.testing.assert_close(costs.sum(), original, atol=.005, rtol=2.e-5)
        print("checked TDT loss", float(original), flush=True)
    return costs


def objective(costs, edits, temperature, regularizer, reference_only=False):
    """The first column is the reference. Both arms report the same diagnostic."""
    if (costs.shape != edits.shape or costs.ndim != 2 or not math.isfinite(temperature)
            or not math.isfinite(regularizer) or temperature <= 0 or regularizer < 0):
        raise ValueError("Invalid training objective")
    posterior = torch.softmax(-costs / temperature, dim=-1)
    risk = (edits * posterior).sum(-1)
    gold = costs[:, 0].mean()
    return (gold if reference_only else risk.mean() + regularizer * gold), risk.detach()


def forward(m, batch, temperature, regularizer, check=False, reference_only=False):
    x, xlens, y, ulens, edits = [v.to("cuda", non_blocking=True) for v in batch]
    size, k = edits.shape
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m._v5_lang = torch.zeros(size, device=x.device, dtype=torch.long)
        enc, lens = m.forward_encoder(x, xlens)
        enc = enc.repeat_interleave(k, dim=0)
        lens = lens.repeat_interleave(k, dim=0)
        m._v5_lang = m._v5_lang.repeat_interleave(k, dim=0)
        dec = m.decoder(F.pad(y, (1, 0)))
        dec = dec + m.lang_dec(m._v5_lang)[:, None].to(dec.dtype)
        costs = paths(m, enc, lens, dec, y, ulens, check).view(size, k)
    return objective(costs, edits, temperature, regularizer, reference_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--data", choices=MANIFESTS)
    action.add_argument("--prepare", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--init", type=Path, default=Path("exp/bn-extend/full/soup.pt"))
    parser.add_argument("--lr", type=float, default=3.e-6)
    parser.add_argument("--labels", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--seconds", type=float, default=64.)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--regularizer", type=float, default=0.02)
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--frozen-encoder", action="store_true")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.prepare:
        prepare(Path("data/risk"))
        return
    if not (2 <= args.labels <= 8 and args.batch > 0 and args.seconds > 0 and args.lr > 0):
        parser.error("Use 2 to 8 labels and positive batch, duration and learning rate")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    random.seed(args.seed)
    setup_env(TOK, "ne", 1536)
    import v5tok
    tok = v5tok.Tokenizer(str(TOK))
    ready = examples(tok, args.data, args.labels)
    chunks = batches(ready, args.seed, args.seconds, args.batch)
    if args.steps:
        chunks = chunks[:args.steps]
    if not chunks:
        raise ValueError("No training examples")
    print("training batches", len(chunks), flush=True)
    data = Features(chunks)
    if args.features_only:
        for i in [0, len(chunks) - 1]:
            print(i, [tuple(t.shape) for t in data[i]])
        return
    if not args.out:
        parser.error("--out required for training")
    device = torch.device("cuda")
    m, _ = build_model(Path("configs/zapformer_ne.json"), tok.vocab_size, device)
    orig = torch.load(args.init, map_location="cpu", weights_only=True)
    token_hash = sha256(TOK / "ne/tokenizer.model")
    if orig["tokenizer_sha256"] != token_hash:
        raise ValueError("Training labels do not match model tokenizer")
    m.load_state_dict(orig["model"])
    del orig
    m.eval()
    m.encoder.chunk_size = [16]
    m.encoder.left_context_frames = [128]
    # Keep the inference chunk geometry and disable dropout for competing hypotheses.
    for name, param in m.named_parameters():
        if name.startswith("simple_") or (args.frozen_encoder and name.startswith(("encoder.", "encoder_embed."))):
            param.requires_grad_(False)
    params = [v for v in m.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.001, betas=(.9, .98))
    args.out.mkdir(exist_ok=False, parents=True)
    dl = DataLoader(data, batch_size=None, num_workers=3, pin_memory=True)
    start = time.monotonic()
    running, total = 0., 0
    warmup = min(50, max(1, len(dl)//10))
    for step, row in enumerate(dl, 1):
        frac = (step - 1) / max(1, len(dl) - 1)
        optimizer.param_groups[0]["lr"] = args.lr * min(1., step / warmup) * (.55 + .45 * math.cos(math.pi * frac))
        optimizer.zero_grad(set_to_none=True)
        loss, risk = forward(m, row, args.temperature, args.regularizer, check=step == 1,
                             reference_only=args.reference_only)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        running += risk.sum().item()
        total += len(risk)
        if step == 1 or step % 100 == 0 or step == len(dl):
            print(step, len(dl), "avg risk", round(running / total, 4), "grad", round(norm.item(), 3),
                  "elapsed", round(time.monotonic() - start, 1), "peak", torch.cuda.max_memory_reserved()/2**30, flush=True)
        if step != len(dl) and step % 800 == 0:
            save_clean_state(m, args.out / f"checkpoint-{step}.pt", step, token_hash)
    save_clean_state(m, args.out / "final.pt", len(dl), token_hash)


if __name__ == "__main__":
    main()
