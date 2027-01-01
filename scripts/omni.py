"""Optional accuracy track. Adapt only the OmniASR decoder using frozen audio embeddings."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path

import soundfile as sf
import torch
from baselines import save
from nepali import normalize
from partition import digest, holdout_hashes
from peft import LoraConfig, PeftModel, get_peft_model
from rescore import sha256
from score import read
from transformers import AutoProcessor, OmniASRForConditionalGeneration, set_seed
from view_pool import pool_views

BASE = "hf-audio/omniasr-llm-7b-v2"
REVISION = "fb443900ac5b6eb2596459d3499657eb28690801"
DEFAULT_BASE = Path("data/raw/omni-hf")
INVENTORY = Path(__file__).resolve().parents[1] / "configs/omni.sha256"
CACHE = Path("data/cache/omni")
MAN = Path("data/manifests")


def verify_base(folder: Path, inventory: Path = INVENTORY) -> None:
    expected = {}
    for line in inventory.read_text().splitlines():
        digest, raw_path = line.split(maxsplit=1)
        expected[Path(raw_path).name] = digest
    files = {f.name for f in folder.iterdir() if f.is_file() and not f.name.startswith(".")}
    if "model.safetensors" not in expected or files != expected.keys():
        raise ValueError("Unexpected OmniASR model or processor inventory")
    for name, digest in expected.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"OmniASR file differs from the pinned revision: {name}")


def prepare(proc, waves, texts=None):
    prompts = proc.apply_transcription_request(audio=waves, language="ne", tokenize=False)
    if texts is not None:
        prompts = [p + t + proc.tokenizer.eos_token for p, t in zip(prompts, texts, strict=True)]
    x = proc(text=prompts, audio=waves, sampling_rate=16000, padding=True,
             output_labels=texts is not None, return_tensors="pt")
    if x.padding_mask.sum(-1).tolist() != [len(w) for w in waves]:
        raise ValueError("The processor truncated or changed the number of input samples")
    if texts is not None:
        valid = x.labels.ne(-100)
        if not (x.labels[:, -1] == proc.tokenizer.eos_token_id).all() or not (valid.sum(1) > 1).all():
            raise ValueError("Missing or empty transcription target")
        if (valid & (x.input_ids >= 10288)).any():
            raise ValueError("Training labels include prompt tokens")
    return x


def audio(row):
    wave, sr = sf.read(row["audio"], dtype="float32")
    if sr != 16000 or wave.ndim != 1 or not 400 <= len(wave) <= 40 * sr:
        raise ValueError(f"Expected mono 16 kHz audio up to 40 seconds: {row['audio']}")
    return wave


def augmented_audio(row: dict, seed: int):
    """A fixed, independently seeded second view of a training clip."""
    import numpy as np
    import soxr

    x = audio(row)
    key = hashlib.sha256(f"{row['id']}/{seed}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(key, "little"))
    speed = rng.choice([.92, .96, 1.04, 1.08])
    if len(x) / speed > 40 * 16000:
        speed = 1.04
    x = soxr.resample(x, 16000 * speed, 16000)
    if rng.random() < 0.12:
        x = soxr.resample(soxr.resample(x, 16000, 8000), 8000, 16000)
    snr = rng.uniform(20.0, 36.0)
    sigma = float(np.sqrt(np.mean(x ** 2))) / (10 ** (snr / 20))
    x += rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.clip(x, -1.0, 1.0)


def batches(rows, size: int):
    ordered = sorted(rows, key=lambda r: r["duration"])
    return [ordered[i:i + size] for i in range(0, len(rows), size)]


def screened(path: Path, limit: int | None):
    rows = read(path)
    if path.stem.startswith("train_"):
        hold = [r for name in holdout_hashes(pilot=path.stem == "train_fleurs")
                for r in read(MAN / f"{name}.jsonl")]
        held_text = {normalize(r["text"]) for r in hold}
        held_audio = {r.get("pcm_sha256") or digest(r) for r in hold}
        seen_ids = {r["id"] for r in hold}
        keep = []
        for r in rows:
            text = normalize(r["text"])
            if not (0.6 <= r["duration"] <= 40 and 2.5 <= len(text) / r["duration"] <= 30):
                continue
            pcm = r.get("pcm_sha256") or digest(r)
            if r["id"] in seen_ids or pcm in held_audio or text in held_text:
                continue
            held_audio.add(pcm)
            keep.append(r)
        print(f"{path}: kept {len(keep)}/{len(rows)} training clips", flush=True)
        rows = keep
    if limit:
        # Cover both ends of the duration distribution in smoke tests.
        rows = sorted(rows, key=lambda r: r["duration"])
        rows = rows[:limit//2] + rows[-(limit-limit//2):]
    return rows


def combine(model, x):
    """Project audio once per clip, before beam expansion. Mirrors the model's forward pass."""
    embedded = model.model.get_input_embeddings()(x.input_ids)
    acoustic = model.get_audio_features(x.input_values, x.padding_mask).pooler_output
    mask = model.model.get_placeholder_mask(x.input_ids, inputs_embeds=embedded, audio_features=acoustic)
    return embedded.masked_scatter(mask, acoustic.to(embedded.dtype))


@torch.no_grad()
def encode(model, proc, args, path: Path) -> None:
    if not path.stem.startswith(("train_", "dev_")):
        raise ValueError("Do not cache evaluation data for adaptation")
    if args.augment and not path.stem.startswith("train_"):
        raise ValueError("Never transform held-out clips")
    rows = screened(path, args.limit)
    model.eval()
    items = []
    t0 = time.monotonic()
    for i, batch in enumerate(batches(rows, args.batch), 1):
        waves = [augmented_audio(r, args.seed) if args.augment else audio(r) for r in batch]
        x = prepare(proc, waves, [r["text"] for r in batch])
        x = x.to(args.device, dtype=model.dtype)
        embedded = combine(model, x)
        fields = dict(inputs_embeds=embedded, labels=x.labels, attention_mask=x.attention_mask)
        if i == 1:
            raw = model(**x, use_cache=False).loss
            cached = model(**fields, use_cache=False).loss
            torch.testing.assert_close(raw, cached, rtol=1e-4, atol=1e-4)
            print(f"Checked full and cached forward losses: {raw.item():.6f} / {cached.item():.6f}", flush=True)
        items.append({k: v.cpu() for k, v in fields.items()})
        if i % 100 == 0:
            print(f"{path.stem}: encoded {i * args.batch}/{len(rows)} in {time.monotonic()-t0:.1f} s", flush=True)
    dst = args.cache / f"{path.stem}.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(manifest=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                n=len(rows), hours=sum(r["duration"] for r in rows)/3600,
                batch=args.batch, limit=args.limit, revision=REVISION,
                augmentation_seed=args.seed if args.augment else None,
                id_hash=hashlib.sha256("\n".join(sorted(r["id"] for r in rows)).encode()).hexdigest())
    torch.save({"batches": items, "meta": meta}, dst.with_suffix(".tmp"))
    dst.with_suffix(".tmp").replace(dst)
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(dst, meta, f"{time.monotonic()-t0:.1f} s", flush=True)


def load_cache(cache: Path, path: Path, limit: int | None, augmentation_seed: int | None = None) -> list:
    data = torch.load(cache / f"{path.stem}.pt", map_location="cpu", mmap=True, weights_only=True)
    meta = data["meta"]
    if (meta.get("augmentation_seed") != augmentation_seed or meta["revision"] != REVISION or meta["limit"] != limit or meta["manifest"] != path.name
            or meta["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"Stale embeddings for {path}")
    if path.stem.startswith("train_"):
        selected = screened(path, limit)
        selected_hash = hashlib.sha256("\n".join(sorted(r["id"] for r in selected)).encode()).hexdigest()
        if selected_hash != meta["id_hash"]:
            raise ValueError(f"Rebuild embeddings for {path} after holdout change")
    return data["batches"]


def batch_loss(model, batch, device):
    n = batch["labels"].ne(-100).sum().item()
    loss = model(**{k: v.to(device) for k, v in batch.items()}, use_cache=False).loss
    return loss, n


@torch.no_grad()
def validation(model, batches, device):
    model.eval()
    total = tokens = 0
    for b in batches:
        loss, n = batch_loss(model, b, device)
        tokens += n
        total += loss.item() * n
    return total / tokens


def train(model, args):
    src = args.manifests[0]
    if not src.stem.startswith("train_") or len(args.manifests) != 1:
        raise ValueError("Specify a single training manifest")
    data = load_cache(args.cache, src, args.limit, args.seed if args.augment else None)
    valid = load_cache(args.validation_cache or args.cache, MAN / "dev_fleurs.jsonl", args.limit)
    # No encoder or projector weights are used after caching.
    model.model.language_model.to(args.device)
    model.lm_head.to(args.device)
    targets = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
    if args.full_attention:
        targets = targets.replace("q_proj|v_proj", "q_proj|v_proj|k_proj|o_proj")
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=targets, lora_dropout=0.05)
    model = get_peft_model(model, cfg)
    model.peft_config["default"].base_model_name_or_path = BASE
    model.peft_config["default"].revision = REVISION
    params = [p for p in model.parameters() if p.requires_grad]
    model.print_trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(data) / args.accum) * args.epochs
    warmup = min(40, max(1, total_steps // 16))
    step = 0
    args.train.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    t0 = time.monotonic()
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            model.get_base_model().model.audio_tower.eval()
            random.shuffle(data)
            tokens = 0
            train_nll = train_tokens = 0
            for i, b in enumerate(data, 1):
                loss, n = batch_loss(model, b, args.device)
                (loss * n).backward()
                tokens += n
                train_nll += loss.item() * n
                train_tokens += n
                if i % args.accum == 0 or i == len(data):
                    for p in params:
                        p.grad.div_(tokens)
                    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    if norm.item() == 0:
                        raise RuntimeError("Zero LoRA gradient")
                    step += 1
                    stage = max(0, step-warmup) / max(1, total_steps-warmup)
                    scale = min(1.0, step/warmup) * (0.6 + 0.4 * math.cos(math.pi * stage))
                    opt.param_groups[0]["lr"] = args.lr * scale
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    tokens = 0
                    if step == 1 or step % 25 == 0 or i == len(data):
                        print(f"{epoch} step {step}/{total_steps} loss {train_nll/train_tokens:.4f} "
                              f"grad {norm.item():.3f} time {time.monotonic()-t0:.1f}s", flush=True)
        score = validation(model, valid, args.device)
        if not math.isfinite(score):
            raise ValueError("Nonfinite development loss")
        history.append(dict(epoch=epoch, dev_loss=score, seconds=time.monotonic()-t0))
        print(history[-1], flush=True)
        if epoch:
            model.save_pretrained(args.train / str(epoch), save_embedding_layers=False)
        (args.train / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if score < best:
            best, best_epoch = score, epoch
        if epoch - best_epoch >= 3:
            break
    print(f"Lowest development loss {best:.5f} at epoch {best_epoch}", flush=True)


def decoding_batches(rows, size: int, beams: int):
    if beams == 1:
        yield from batches(rows, size)
        return
    # Leave headroom for the quadratic peak of the audio encoder on long clips.
    for batch in batches(rows, size):
        seconds = max(r["duration"] for r in batch)
        n = min(size, max(1, 24 // beams))
        if seconds > 26:
            n = 1
        elif seconds > 18:
            n = min(n, 2)
        for i in range(0, len(batch), n):
            yield batch[i:i+n]


class ViewConsensus:
    """Pool conditional token probabilities at each step, keeping beams synchronized across views."""

    def __init__(self, views: int, beams: int):
        self.views = views
        self.beams = beams

    def __call__(self, input_ids, scores):
        # Batch axis is recording, then speed, then beam. Every view of a
        # recording keeps the same token prefix but its own acoustic context.
        folded = scores.reshape(-1, self.views, self.beams, scores.shape[-1])
        joint = folded.float().mean(dim=1, keepdim=True).log_softmax(dim=-1)
        return joint.expand_as(folded).reshape_as(scores).to(scores.dtype)


def audio_views(wave, views: int):
    if views == 1:
        return [wave]
    if views != 3:
        raise ValueError("Expected one or three acoustic views")
    import soxr

    # Keep every sample of clips up to 40 seconds. Limit the slow-down on
    # long clips to stay inside the encoder's supported duration.
    slow_rate = max(15200, math.ceil(len(wave) / 40))
    return [wave, soxr.resample(wave, slow_rate, 16000), soxr.resample(wave, 16800, 16000)]


@contextmanager
def release_encoder(model, device):
    """Make room for long beam histories once the acoustic inputs have been computed."""
    # Keep the first layers on-device so generation detects the correct model device.
    layers = model.model.audio_tower.layers[8:]
    layers.to("cpu")
    torch.cuda.empty_cache()
    try:
        yield
    finally:
        torch.cuda.empty_cache()
        layers.to(device)


def decode_inputs(model, proc, args, rows):
    # Never condition this choice on the transcript. Offloaded and ordinary
    # generation use the same BF16 embeddings and the same beam settings.
    waiting = []
    seconds = 0.

    def flush():
        with release_encoder(model, args.device):
            while waiting:
                group, cached = waiting.pop()
                yield group, cached.to(args.device)

    for batch in decoding_batches(rows, args.batch, args.beams * args.views):
        waves = [w for row in batch for w in audio_views(audio(row), args.views)]
        x = prepare(proc, waves).to(args.device, dtype=model.dtype)
        if not args.offload:
            yield batch, x
            continue
        x["encoded"] = combine(model, x)
        del x["input_values"], x["padding_mask"]
        waiting.append((batch, x.to("cpu")))
        seconds += sum(len(w) for w in waves) / 16000
        if seconds >= 7200:
            waiting.reverse()
            yield from flush()
            seconds = 0.
    if waiting:
        waiting.reverse()
        yield from flush()


def decode_batch(model, proc, x, beams: int, nbest: bool, length_penalty: float, views: int = 1, char_lm=None,
                 share_prefix: bool = False, pool: bool = False, prior_original_only: bool = False):
    if pool and (views != 3 or not nbest or beams < 2):
        raise ValueError("Independent searches require three views and complete beam lists")
    if prior_original_only and (not pool or char_lm is None):
        raise ValueError("A speed-specific prior requires a character model and independent searches")
    synchronized = views > 1 and not pool
    limit = 768
    if beams > 1:
        embedded = x["encoded"] if "encoded" in x else combine(model, x)
        kwargs = dict(inputs_embeds=embedded, input_ids=x.input_ids, attention_mask=x.attention_mask,
                      num_beams=beams, num_return_sequences=beams if nbest else 1, length_penalty=length_penalty)
    else:
        kwargs = dict(x)
    if synchronized:
        kwargs["logits_processor"] = [ViewConsensus(views, beams)]
    if char_lm is not None:
        from char_fusion import CharacterFusion, OriginalSpeedPrior
        prior = CharacterFusion(x.input_ids.shape[1], *char_lm)
        if prior_original_only:
            prior = OriginalSpeedPrior(prior, views, beams)
        kwargs.setdefault("logits_processor", []).append(prior)
    if share_prefix:
        from beam_cache import BeamCache

        kwargs["cache"] = BeamCache(model.config.text_config.num_hidden_layers, limit, beams)
    out = model.generate(**kwargs, max_new_tokens=limit, do_sample=False,
                         return_dict_in_generate=nbest, output_scores=nbest)
    sequences = out.sequences if nbest else out
    ids = sequences[:, x.input_ids.shape[1]:]
    if synchronized:
        grouped = ids.reshape(-1, views, beams if nbest else 1, ids.shape[1])
        if not (grouped[:, :1] == grouped).all():
            raise RuntimeError("Acoustic views diverged during beam search")
        ids = grouped[:, 0].reshape(-1, ids.shape[1])
    texts = proc.decode(ids, skip_special_tokens=True)
    reached = (ids == proc.tokenizer.eos_token_id).sum(-1).eq(0).tolist()
    if not nbest:
        return [[dict(text=t, truncated=c)] for t, c in zip(texts, reached, strict=True)]
    # Transformers divides the joint log probability by generated length (including EOS)
    # to the power length_penalty. Preserve both that rank and the original log score.
    lengths = out.beam_indices.ge(0).sum(-1).tolist()
    scores = out.sequences_scores.tolist()
    if synchronized:
        lengths = [x for i, x in enumerate(lengths) if (i // beams) % views == 0]
        scores = [x for i, x in enumerate(scores) if (i // beams) % views == 0]
    rows = []
    for t, c, k, v in zip(texts, reached, lengths, scores, strict=True):
        if not k or not math.isfinite(v):
            raise ValueError(f"Bad beam score or length {v} {k}")
        rows.append(dict(text=t, score=v * k**length_penalty, normalized_score=v, tokens=k, truncated=c))
    lists = [rows[i:i+beams] for i in range(0, len(rows), beams)]
    if not pool:
        return lists
    if len(lists) != len(x.input_ids) or len(lists) % views:
        raise ValueError("Incomplete per-recording beam lists")
    return [pool_views(lists[i:i + views]) for i in range(0, len(lists), views)]


def identity(args):
    settings = dict(base=BASE, revision=REVISION, base_inventory_sha256=sha256(INVENTORY),
                    beams=args.beams, batch=args.batch,
                    length_penalty=args.length_penalty, views=args.views)
    if getattr(args, "share_prefix", False):
        settings["share_prefix"] = True
    if getattr(args, "pool", False):
        settings["pool"] = "mean-posterior-v1"
    if args.adapter:
        for key in ["adapter_model.safetensors", "adapter_config.json"]:
            settings[key] = hashlib.sha256((args.adapter / key).read_bytes()).hexdigest()
    if getattr(args, "char_dir", None):
        from char_fusion import signature
        settings["character_lm"] = signature(args.char_dir, args.char_scale, args.char_bonus)
        if getattr(args, "prior_original_only", False):
            settings["character_lm"]["original_only"] = True
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(), settings


@torch.inference_mode()
def transcribe(model, proc, args):
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()
    char_lm = None
    if args.char_dir:
        from char_fusion import load
        char_lm = load(args.char_dir, args.char_scale, proc.tokenizer, args.device, args.char_bonus)
    for manifest in args.manifests:
        rows = read(manifest)
        hyps = {}
        start = time.monotonic()
        for i, (batch, x) in enumerate(decode_inputs(model, proc, args, rows), 1):
            alternatives = decode_batch(model, proc, x, args.beams, args.nbest, args.length_penalty, args.views,
                                        char_lm, args.share_prefix, args.pool, args.prior_original_only)
            for row, options in zip(batch, alternatives, strict=True):
                hyps[row["id"]] = options
            if i % 20 == 0:
                print(f"{manifest.stem}: {len(hyps)}/{len(rows)}", flush=True)
        dst = Path("data/preds") / args.name / manifest.name
        save(dst, rows, [hyps[r["id"]][0]["text"] for r in rows])
        if args.nbest:
            nb = Path("data/nbest") / args.name / manifest.name
            nb.parent.mkdir(parents=True, exist_ok=True)
            with nb.with_suffix(".tmp").open("w") as f:
                for r in rows:
                    opts = hyps[r["id"]]
                    f.write(json.dumps(dict(id=r["id"], hyp=opts[0]["text"], nbest=opts),
                                       ensure_ascii=False, allow_nan=False) + "\n")
            nb.with_suffix(".tmp").replace(nb)
            digest, settings = identity(args)
            count = args.beams * (args.views if args.pool else 1)
            meta = dict(asr_sha256=digest, beam=args.beams, k=count, settings=settings,
                        nbest_sha256=hashlib.sha256(nb.read_bytes()).hexdigest(),
                        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            nb.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        reached = sum(v[0]["truncated"] for v in hyps.values())
        print(dst, len(rows), "token cap", reached, f"{time.monotonic()-start:.1f}s",
              f"peak {torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--encode", action="store_true")
    action.add_argument("--train", type=Path)
    action.add_argument("--name", help="Output name for generation")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--validation-cache", type=Path)
    parser.add_argument("--augment", action="store_true", help="Use a fixed second view for training")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--full-attention", action="store_true")
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--views", type=int, choices=[1, 3], default=1,
                        help="Average token evidence across the original and two resampled versions")
    parser.add_argument("--pool", action="store_true",
                        help="Average completed transcript probabilities across independent speeds instead")
    parser.add_argument("--char-dir", type=Path, help="Optional character model for token-by-token beam scoring")
    parser.add_argument("--prior-original-only", action="store_true",
                        help="Apply the character model only to unmodified audio in an independent search")
    parser.add_argument("--char-scale", type=float, default=0.3)
    parser.add_argument("--char-bonus", type=float, default=0., help="Length correction in nats per LM character")
    parser.add_argument("--offload", action="store_true", help="Precompute embeddings and move encoder layers to RAM")
    parser.add_argument("--share-prefix", action="store_true", help="Store identical beam prompts once per view")
    parser.add_argument("--nbest", action="store_true", help="Save all returned beams for offline analysis")
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Cached smoke test, train and dev only")
    args = parser.parse_args()
    if args.beams < 1 or args.nbest and (not args.name or args.beams < 2):
        parser.error("Use --nbest for beam generation only")
    if args.views != 1 and not args.name:
        parser.error("Acoustic views are a decoding option only")
    if args.pool and (args.views != 3 or not args.nbest):
        parser.error("--pool requires --views 3 and --nbest")
    if args.prior_original_only and (not args.char_dir or not args.pool):
        parser.error("--prior-original-only requires --pool and --char-dir")
    if (args.offload or args.share_prefix) and (not args.name or args.beams < 2):
        parser.error("Offloading and prefix sharing require beam generation")
    if args.char_dir and (not args.name or args.beams < 2 or not 0 < args.char_scale <= 2):
        parser.error("--char-dir requires beam generation and a positive scale up to two")
    if not math.isfinite(args.char_bonus) or (args.char_bonus and not args.char_dir):
        parser.error("--char-bonus requires --char-dir and a finite value")
    if args.adapter and not args.name or args.limit and args.name:
        parser.error("Use an adapter for generation only and never truncate a generation manifest")
    if args.augment and args.name:
        parser.error("Use --augment only for adaptation")
    if (args.limit or args.augment) and args.cache == CACHE:
        parser.error("Use a separate --cache for smoke tests and augmentation")
    torch.set_num_threads(4)
    set_seed(args.seed)
    verify_base(args.base)
    model = OmniASRForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
    )
    if args.train:
        train(model, args)
        return
    model.to(args.device)
    proc = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    if args.encode:
        for path in args.manifests:
            encode(model, proc, args, path)
    else:
        transcribe(model, proc, args)


if __name__ == "__main__":
    main()
