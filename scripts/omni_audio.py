"""Experimental LoRA on the upper acoustic layers, keeping the multilingual decoder fixed."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from nepali import training_text
from omni import (
    BASE,
    DEFAULT_BASE,
    MAN,
    REVISION,
    AutoProcessor,
    LoraConfig,
    OmniASRForConditionalGeneration,
    audio,
    augmented_audio,
    get_peft_model,
    prepare,
    read,
    set_seed,
    verify_base,
)
from partition import holdout_hashes


def training_rows(cuts: Path, hours: float, seed: int, smoke: bool):
    audit = json.loads((cuts / "audit.json").read_text())
    if not smoke and audit["holdouts"] != holdout_hashes():
        raise ValueError("Use audited full training cuts made with all holdouts")
    result = []
    rng = random.Random(seed)
    for corpus in ("fleurs", "slr54", "parliament", "iv"):
        # Use the same transcription convention as development. The compact
        # recognizer's labels change digit script and remove punctuation.
        original = {r["id"]: r["text"] for r in read(MAN / f"train_{corpus}.jsonl")}
        pool = []
        with gzip.open(cuts / (corpus + ".jsonl.gz"), "rt") as f:
            for line in f:
                cut = json.loads(line)
                label, = cut["supervisions"]
                src, = cut["recording"]["sources"]
                pool.append(dict(id=cut["id"], text=label["text"], duration=cut["duration"], audio=src["source"]))
        uid = hashlib.sha256("\n".join(sorted(r["id"] for r in pool)).encode()).hexdigest()
        if uid != audit["data"][corpus]["id_hash"]:
            raise ValueError(f"{corpus} training IDs do not match the audit")
        if corpus != "fleurs":
            rng.shuffle(pool)
        seconds = n = 0
        for row in pool:
            if corpus != "fleurs" and seconds >= 3600 * hours:
                break
            if row["duration"] < 1 or (corpus != "fleurs" and row["duration"] > 18):
                continue
            source = original[row["id"]]
            if training_text(source) != row["text"]:
                raise ValueError(f"{corpus} transcription does not match the screened training label")
            result.append({**row, "text": source})
            seconds += row["duration"]
            n += 1
        print(f"{corpus}: {n} clips {seconds / 3600:.3f} h", flush=True)
    return result


def pack(rows, batch, duration):
    current = []
    for row in sorted(rows, key=lambda x: x["duration"]):
        if current and (len(current) >= batch or (len(current)+1)*row["duration"] > duration):
            yield current
            current = []
        current.append(row)
    if current:
        yield current


def step(model, processor, batch, seed=None):
    waves = [audio(r) if seed is None else augmented_audio(r, seed) for r in batch]
    inputs = prepare(processor, waves, [r["text"] for r in batch]).to("cuda", dtype=torch.bfloat16)
    n = inputs.labels.ne(-100).sum().item()
    loss = model(**inputs, use_cache=False).loss
    if n < 1 or not torch.isfinite(loss):
        raise ValueError("Invalid training loss")
    return loss, n


@torch.no_grad()
def evaluate(model, processor, batches):
    model.eval()
    total = tokens = 0
    for b in batches:
        loss, n = step(model, processor, b)
        total += float(loss)*n
        tokens += n
    return total / tokens


def main(args):
    set_seed(args.seed)
    torch.set_num_threads(3)
    if args.out.exists():
        raise FileExistsError(args.out)
    train = training_rows(args.cuts, args.extra_hours, args.seed, args.smoke)
    dev = read(MAN / "dev_fleurs.jsonl")
    if args.smoke:
        if args.epochs != 1:
            raise ValueError("Smoke test requires one epoch")
        train = sorted(train, key=lambda r: r["duration"])[-2:] + train[:6]
        dev = sorted(dev, key=lambda r: r["duration"])[-1:] + dev[:2]
    batches = list(pack(train, args.batch, args.max_duration))
    valid = list(pack(dev, args.batch, args.max_duration))
    verify_base(DEFAULT_BASE)
    processor = AutoProcessor.from_pretrained(DEFAULT_BASE, local_files_only=True)
    base = OmniASRForConditionalGeneration.from_pretrained(
        DEFAULT_BASE, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True).to("cuda")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tower = base.model.audio_tower
    start_layer = len(tower.layers) - args.layers
    if not 0 <= start_layer < len(tower.layers):
        raise ValueError("Invalid number of acoustic layers")
    indices = "|".join(str(i) for i in range(start_layer, len(tower.layers)))
    pattern = rf"model\.audio_tower\.layers\.({indices})\.attention\.(q_proj|v_proj)$"
    config = LoraConfig(r=8, lora_alpha=16, target_modules=pattern, lora_dropout=0.05)
    model = get_peft_model(base, config)
    model.peft_config["default"].base_model_name_or_path = BASE
    model.peft_config["default"].revision = REVISION
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) != args.layers * 4 or any(p.dtype != torch.float32 for p in params):
        raise ValueError("Unexpected LoRA target layers or training dtype")
    model.print_trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total = math.ceil(len(batches)/args.accum) * args.epochs
    warmup = min(50, max(1, total//12))
    args.out.mkdir(parents=True)
    info = dict(clips=len(train), hours=sum(r["duration"] for r in train)/3600, seed=args.seed,
                layers=args.layers, lr=args.lr, smoke=args.smoke, steps=total,
                labels="original manifest transcription",
                training_text_sha256=hashlib.sha256(json.dumps([(r["id"], r["text"]) for r in train]).encode()).hexdigest(),
                training_ids=hashlib.sha256("\n".join(sorted(r["id"] for r in train)).encode()).hexdigest())
    (args.out / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)
    begin = time.monotonic()
    history = []
    update = 0
    for epoch in range(args.epochs+1):
        if epoch:
            # Disable layer drop in the frozen encoder. Enable checkpointing on
            # only the trainable layers and the decoder through which gradients flow.
            model.eval()
            for layer in [*tower.layers[start_layer:], *base.model.language_model.layers]:
                layer.training = True
            for name, module in model.named_modules():
                if ".lora_dropout." in name:
                    module.train()
            random.shuffle(batches)
            tokens = train_tokens = loss_total = 0
            for i, batch in enumerate(batches, 1):
                aug = args.seed+epoch if random.random() < args.augment else None
                loss, n = step(model, processor, batch, aug)
                (loss*n).backward()
                tokens += n
                train_tokens += n
                loss_total += loss.item()*n
                if i % args.accum == 0 or i == len(batches):
                    for p in params:
                        if p.grad is None:
                            raise RuntimeError("Acoustic adapter has no gradient")
                        p.grad.div_(tokens)
                    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                    if not norm.item():
                        raise RuntimeError("Zero acoustic gradient")
                    update += 1
                    progress = max(0, update-warmup)/max(total-warmup, 1)
                    scale = min(1., update/warmup) * (0.6 + 0.4*math.cos(math.pi*progress))
                    opt.param_groups[0]["lr"] = args.lr*scale
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    tokens = 0
                    if update == 1 or update % 25 == 0 or i == len(batches):
                        print(f"{epoch} step {update}/{total} nll {loss_total/train_tokens:.4f} "
                              f"grad {norm.item():.4f} time {time.monotonic()-begin:.1f} s "
                              f"peak {torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)
        valid_loss = evaluate(model, processor, valid)
        row = dict(epoch=epoch, dev_loss=valid_loss, seconds=time.monotonic()-begin)
        print(row, flush=True)
        history.append(row)
        if epoch:
            model.save_pretrained(args.out / str(epoch), save_embedding_layers=False)
        (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if epoch and valid_loss > history[0]["dev_loss"]:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cuts", type=Path, default=Path("data/cuts/full"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--extra-hours", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--max-duration", type=float, default=28.)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--accum", type=int, default=6)
    p.add_argument("--seed", type=int, default=1741)
    p.add_argument("--augment", type=float, default=0.3)
    main(p.parse_args())
