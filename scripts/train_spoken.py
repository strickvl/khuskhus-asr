"""Reproduce the interview scorer from the public 192-wide text model.

Run check_continuation.py first to verify the speech corpus. The vocabulary
and starting weights are identical to the ones in the released GPU bundle.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sentencepiece as spm
from nepali import training_text
from rescore import sha256

TRAIN = Path("data/cuts/extend/iv.jsonl.gz")
BPE = Path("models/khuskhus-accuracy/bpe.model")
BASE = Path("models/khuskhus-accuracy/best.pt")
ORIGINAL = Path("models/khuskhus-ne.tzf.gz")
HASHES = {
    BASE: "74d5f90a3ccdfe82b85de08cf70e725c4a2d7b6baa0fb17bf49d9ebce008f50b",
    BPE: "4b3a9d1ac0b4ce8b0de6e2bc56f563a81fba136acf726b2f69b3461400886707",
    ORIGINAL: "45fb64b54132ad3aa74eae5d20a6fe0aaf48a39e5f952781ec60b4128ac49cbc",
}
SALT = "khuskhus-spoken-v1/"
PROMPTS = "c74157d9b6002f40693e9231e8917f91ca24ebd56e6723e8d88f247d23b35adb"


def corpus(work: Path, report: Path) -> None:
    audit = json.loads(report.read_text())
    if audit["holdouts"] != json.loads(Path("results/selection.json").read_text())["holdouts"]:
        raise ValueError("Check holdout list")
    # Gzip headers include local timestamps. Bind the file to this audit, then
    # check the same training IDs, ordered text and token data on every machine.
    source = sha256(TRAIN)
    expected = json.loads(Path("results/extend-inputs.json").read_text())["runs"]["extend"]["iv"]
    if (audit["training_files"][str(TRAIN)] != source or audit["inputs"]["iv"] != expected
            or audit["inputs"]["iv"]["overlaps"]):
        raise ValueError("Check input overlap audit")
    if len(audit["holdouts"]) != 9 or any(
        sha256(Path(f"data/manifests/{split}.jsonl")) != digest for split, digest in audit["holdouts"].items()
    ):
        raise ValueError("Reserved data changed")
    sentences = set()
    ids = []
    with gzip.open(TRAIN, "rt") as src:
        for line in src:
            row = json.loads(line)
            (label,) = row["supervisions"]
            text = label["text"]
            if not text or training_text(text) != text:
                raise ValueError("Invalid training text")
            ids.append(row["id"])
            sentences.add(text)
    fingerprint = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if len(ids) != expected["clips"] or fingerprint != expected["id_hash"]:
        raise ValueError("Training IDs have changed")
    order = sorted(sentences, key=lambda s: hashlib.sha256((SALT + s).encode()).digest())
    if hashlib.sha256("\n".join(order).encode()).hexdigest() != PROMPTS or sha256(TRAIN) != source:
        raise ValueError("Training transcripts have changed")
    # Assign 5% of unique prompts to validation before tokenization.
    split = len(order) // 20
    tokenizer = spm.SentencePieceProcessor(model_file=str(BPE))
    pieces = tokenizer.encode(order, add_bos=True, add_eos=True, num_threads=2)
    offsets = np.cumsum([0] + [len(seq) for seq in pieces])
    flat = np.fromiter((k for seq in pieces for k in seq), dtype=np.uint16)
    if min(np.diff(offsets)) < 3 or max(flat) >= tokenizer.vocab_size() or len(flat) != offsets[-1]:
        raise ValueError("Bad encoded speech transcripts")
    work.mkdir(exist_ok=False, parents=True)
    data = work / "train.npz"
    with data.open("xb") as f:
        np.savez(f, bounds=offsets, tokens=flat)
    metadata = {
        "training_prompts": len(sentences) - split,
        "validation_prompts": split,
        "training_tokens": int(offsets[-1] - offsets[split] - (len(sentences) - split)),
        "validation_tokens": int(offsets[split] - split),
        "max_length": int(np.diff(offsets).max()),
        "input_sha256": source,
        "bpe_sha256": sha256(BPE),
        "encoded_sha256": sha256(data),
        "ordered_prompts_sha256": PROMPTS,
    }
    with (work / "train.json").open("x") as f:
        json.dump(metadata, f, indent=2)
    print(metadata, flush=True)


def fit(work: Path, smoke: bool, device: str) -> Path:
    import torch
    from language_model import groups, load_lm, nll, pad

    meta = json.loads((work / "train.json").read_text())
    data = work / "train.npz"
    if (
        meta["encoded_sha256"] != sha256(data)
        or meta["ordered_prompts_sha256"] != PROMPTS
        or meta["bpe_sha256"] != sha256(BPE)
        or meta["input_sha256"] != sha256(TRAIN)
        or (meta["training_prompts"], meta["validation_prompts"]) != (167118, 8795)
        or meta["encoded_sha256"] != "bdfd1e9af54522745eecaacf2adfbf11b640753fa969ec57291f77fb2b6e78ce"
    ):
        raise ValueError("Unverified encoded data")
    with np.load(data, allow_pickle=False) as archive:
        tokens = archive["tokens"]
        bounds = archive["bounds"]
    split = meta["validation_prompts"]
    validation = np.arange(split)
    training = np.arange(split, len(bounds) - 1)
    if smoke:
        training = training[:256]
        validation = validation[:48]
    if np.intersect1d(training, validation).size:
        raise ValueError("Text splits overlap")
    output = work / ("pilot" if smoke else "fit")
    output.mkdir(exist_ok=False)
    seed = 1207
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, _, step = load_lm(BASE, BPE, device)
    checkpoint = torch.load(BASE, map_location="cpu", weights_only=True)
    if checkpoint["width"] != 192 or checkpoint["architecture"] != "transformer":
        raise ValueError("Wrong base LM")
    budget = 1024 if smoke else 4096
    validation_batches = groups(bounds, validation, budget)
    epochs = 1 if smoke else 3
    steps = len(groups(bounds, training, budget))
    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.05, fused=device == "cuda"
    )
    start = time.perf_counter()
    best = math.inf
    history = []
    print("train", len(training), "validation", len(validation), "updates/epoch", steps, flush=True)
    # Count epoch zero. A worse adaptation must not displace the parent.
    for epoch in range(epochs + 1):
        train_loss, nt = 0.0, 0
        if epoch:
            model.train()
            batches = groups(bounds, rng.permutation(training), budget)
            rng.shuffle(batches)
            for i, ids in enumerate(batches):
                pos = (epoch - 1) * steps + i + 1
                factor = min(1.0, pos / min(80, steps)) * (
                    0.60 + 0.40 * math.cos(math.pi * pos / (epochs * steps))
                )
                opt.param_groups[0]["lr"] = 1e-4 * factor
                tokens_in_batch = int((bounds[ids + 1] - bounds[ids]).sum()) - len(ids)
                x = pad(tokens, bounds, ids).to(device)
                opt.zero_grad(set_to_none=True)
                loss = nll(model, x).sum() / tokens_in_batch
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                step += 1
                train_loss += loss.item() * tokens_in_batch
                nt += tokens_in_batch
                if (i + 1) % 500 == 0:
                    print(
                        "epoch",
                        epoch,
                        "step",
                        i + 1,
                        "nll",
                        round(train_loss / nt, 5),
                        "s",
                        round(time.perf_counter() - start, 1),
                        flush=True,
                    )
            if not smoke and nt != meta["training_tokens"]:
                raise ValueError("Training count changed")
        model.eval()
        vloss, vn = 0.0, 0
        with torch.inference_mode():
            for ids in validation_batches:
                x = pad(tokens, bounds, ids).to(device)
                vloss += nll(model, x).sum().item()
                vn += int((bounds[ids + 1] - bounds[ids]).sum()) - len(ids)
        if not math.isfinite(vloss) or (not smoke and vn != meta["validation_tokens"]):
            raise ValueError("Invalid validation")
        history.append(
            {
                "epoch": epoch,
                "step": step,
                "train_nll": train_loss / nt if nt else None,
                "valid_nll": vloss / vn,
                "elapsed_s": time.perf_counter() - start,
            }
        )
        print(history[-1], flush=True)
        if vloss / vn < best:
            best = vloss / vn
            packed = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
            torch.save(
                dict(
                    **{k: v for k, v in checkpoint.items() if k not in ("model", "step")},
                    model=packed,
                    step=step,
                    epoch=epoch,
                    speech_prompts=len(training),
                    parent=sha256(BASE),
                ),
                output / "new.pt",
            )
            (output / "new.pt").replace(output / "best.pt")
    dest = output / "best.pt"
    result = {
        "history": history,
        "parameters": sum(p.numel() for p in model.parameters()),
        "parent": sha256(BASE),
        "weights": sha256(dest),
        "best_epoch": min(range(len(history)), key=lambda i: history[i]["valid_nll"]),
        "seed": seed,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
    }
    (output / "history.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "selected", result["best_epoch"], result["weights"], "peak MiB", result["peak_reserved_mib"], flush=True
    )
    return output


def export(output: Path) -> None:
    """Apply the already selected settings. No calibration on the check speakers."""
    import torch
    from export_lm import export as convert

    weights = output / "best.pt"
    if sha256(weights) != json.loads((output / "history.json").read_text())["weights"]:
        raise ValueError("Checkpoint changed")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint["parent"] != sha256(BASE):
        raise ValueError("Unexpected parent checkpoint")
    folder = output / "bundle"
    folder.mkdir(exist_ok=False)
    cfg = output / "settings.json"
    cfg.write_text(json.dumps({"model_step": checkpoint["step"], "scale": 0.2, "bonus": 1}))
    convert(
        SimpleNamespace(
            weights=weights,
            settings=cfg,
            model=ORIGINAL,
            tokenizer=BPE,
            beam=32,
            k=64,
            output=folder,
            fusion=None,
        )
    )
    print(folder, "exported ONNX", sha256(folder / "lm.onnx"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("corpus", "pilot", "fit", "export"))
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--work", type=Path, default=Path("exp/interview"))
    p.add_argument("--audit", type=Path, default=Path("data/selector/cycle-audit.json"))
    args = p.parse_args()
    for path, digest in HASHES.items():
        if sha256(path) != digest:
            raise ValueError(f"Unexpected {path}")
    if args.action == "corpus":
        corpus(args.work, args.audit)
    elif args.action == "export":
        export(args.work / "fit")
    else:
        fitted = fit(args.work, args.action == "pilot", args.device)
        if args.action == "pilot":
            export(fitted)
