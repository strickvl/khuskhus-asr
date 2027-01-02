"""Score the same candidate under three acoustic views without a text prior.

The decoder reads a fixed audio prompt and the candidate prefix. Its next-token
probabilities include the final EOS. No reference transcript enters the scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from nepali import normalize
from rescore import sha256
from score import aligned, read
from view_pool import verify_pool

NAMES = ["tf_original", "tf_slow", "tf_fast", "tf_mean", "tf_per_token",
         "tf_worst", "tf_spread", "tf_token_mixture", "tf_lowest_token", "tf_eos"]


def distinct(options: list[dict]) -> list[str]:
    unique = {}
    for candidate in options:
        if not candidate["truncated"]:
            text = candidate["text"]
            unique.setdefault(normalize(text), text)
    return list(unique.values())


def sources(manifest: Path, nbest: Path, config: dict, selection: dict) -> tuple[list, dict, dict]:
    meta = json.loads(nbest.with_suffix(".meta.json").read_text())
    if meta["manifest_sha256"] != sha256(manifest) or meta["nbest_sha256"] != sha256(nbest):
        raise ValueError("Stale selector manifest or candidates")
    if (meta["settings"] != config["recognizer"] or meta["asr_sha256"] != config["asr_sha256"]
            or meta["beam"] != 8 or meta["k"] != 24):
        raise ValueError("Expected the released three-view search")
    rows = [{k: r[k] for k in ("id", "audio", "duration", "audio_sha256") if k in r}
            for r in read(manifest)]
    files = hashlib.sha256()
    reserved = manifest.stem in selection["holdouts"]
    texts = {}
    for row, pool in zip(rows, aligned(rows, nbest), strict=True):
        verify_pool(pool["nbest"], meta["beam"])
        texts[row["id"]] = distinct(pool["nbest"])
        audio_hash = sha256(Path(row["audio"]))
        if not reserved and audio_hash != row.get("audio_sha256"):
            raise ValueError("Unexpected selector training audio")
        files.update(bytes.fromhex(audio_hash))
    if reserved and (selection["holdouts"][manifest.stem] != meta["manifest_sha256"]
                     or selection["audio"][manifest.stem] != files.hexdigest()):
        raise ValueError("Changed evaluation manifest or audio")
    return rows, texts, {**meta, "audio_sha256": files.hexdigest()}


def tokenize(tokenizer, strings: list[str], device) -> torch.Tensor:
    # Render the closing BOS too, to preserve any leading whitespace after the prompt.
    rendered = [tokenizer.bos_token + s + tokenizer.eos_token for s in strings]
    ids = tokenizer(rendered, add_special_tokens=False, padding=False)["input_ids"]
    for row in ids:
        if (len(row) < 2 or row[0] != tokenizer.bos_token_id or row[-1] != tokenizer.eos_token_id
                or any(t in (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
                       or t >= 10288 for t in row[1:-1])):
            raise ValueError("Invalid transcription tokens or EOS")
    width = max(map(len, ids))
    return torch.tensor([r + [tokenizer.pad_token_id] * (width - len(r)) for r in ids],
                        dtype=torch.long, device=device)


def log_probs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def summarize(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Reduce log probabilities of shape [three speeds, candidates, tokens]."""
    scores = scores.masked_fill(~valid, 0)
    lengths = valid.sum(-1)
    totals = scores.sum(-1)
    mean = totals.mean(0)
    token_mean = scores.mean(0)
    # Mix the three conditional probabilities before taking logs at each token.
    mixture = (scores.logsumexp(0) - math.log(3)).masked_fill(~valid, 0).sum(-1)
    lowest = token_mean.masked_fill(~valid, torch.inf).amin(-1)
    eos = token_mean.gather(1, (lengths - 1)[:, None]).squeeze(1)
    return torch.stack([*totals, mean, mean / lengths, totals.amin(0), totals.std(0, correction=0),
                        mixture, lowest, eos], dim=1)


def cached_scores(model, cache, prefix_mask, ids, pad):
    """Each batch gets a fresh copy of the three prompt states, ordered by view then candidate."""
    from transformers import DynamicCache

    n = len(ids)
    local = DynamicCache(ddp_cache_data=cache)
    local.batch_repeat_interleave(n)
    inputs = ids[:, :-1].repeat(3, 1)
    mask = torch.cat((prefix_mask.repeat_interleave(n, 0), inputs.ne(pad)), 1)
    logits = model(input_ids=inputs, attention_mask=mask, cache=local, use_cache=True).logits
    return log_probs(logits, ids[:, 1:].repeat(3, 1)).reshape(3, n, -1)


def direct_scores(model, encoded, mask, row):
    """Independent uncached forward pass for one candidate across all views."""
    # The prompt already ends in BOS. Each following token predicts the next one.
    text = model.model.get_input_embeddings()(row[1:-1]).expand(3, -1, -1)
    inputs = torch.cat((encoded, text), 1)
    full_mask = torch.cat((mask, mask.new_ones((3, text.shape[1]))), 1)
    logits = model(inputs_embeds=inputs, attention_mask=full_mask, use_cache=False,
                   logits_to_keep=len(row) - 1).logits
    return log_probs(logits, row[1:].expand(3, -1))


def check_tokenization(proc, row, x, strings):
    """Compare split prompt + continuation with the official training processor."""
    from omni import audio, audio_views, prepare

    sample = next(s for s in strings if s)
    batch = prepare(proc, audio_views(audio(row), 3), [sample] * 3)
    suffix = tokenize(proc.tokenizer, [sample], "cpu")[0, 1:].expand(3, -1)
    prompt = x.input_ids.cpu()
    if (not torch.equal(batch.input_ids, torch.cat([prompt, suffix], dim=1))
            or not torch.equal(batch.labels[:, prompt.shape[1]:], suffix)
            or not batch.labels[:, :prompt.shape[1]].eq(-100).all()):
        raise ValueError("Transcript tokenization differs from the original processor")


def features(model, tokenizer, x, strings: list[str], batch: int, check: bool = False) -> list:
    if not strings:
        return []
    encoded, mask = x["encoded"], x.attention_mask
    if (len(encoded) != 3 or not mask[:, -1].all()
            or not x.input_ids[:, -1].eq(tokenizer.bos_token_id).all()):
        raise ValueError("Expected three left-padded prompts ending in BOS")
    ids = tokenize(tokenizer, strings, encoded.device)
    # Precompute the audio and language prompt through the token just before BOS.
    prefix_mask = mask[:, :-1]
    prefix = model(inputs_embeds=encoded[:, :-1], attention_mask=prefix_mask,
                   use_cache=True, logits_to_keep=1).cache
    pad = tokenizer.pad_token_id
    # Bound KV memory even for a 40-second recording with 24 long alternatives.
    batch = min(batch, max(1, 12000 // (3 * (encoded.shape[1] + ids.shape[1]))))
    parts = []
    for chunk in ids.split(batch):
        scores = cached_scores(model, prefix, prefix_mask, chunk, pad)
        if check:
            for i, row in enumerate(chunk):
                row = row[row.ne(pad)]
                direct = direct_scores(model, encoded, mask, row)
                diff = (direct - scores[:, i, :len(row) - 1]).abs()
                # BF16 kernels can differ slightly between cached and uncached shapes.
                if not torch.isfinite(diff).all() or diff.mean(-1).max() > 0.05:
                    raise ValueError(f"Cached and single-candidate scores differ by {diff.mean(-1).tolist()}")
        parts.append(summarize(scores, chunk[:, 1:].ne(pad)))
    result = torch.cat(parts)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite teacher-forced scores")
    return result.tolist()


@torch.inference_mode()
def run(args) -> None:
    from omni import (
        AutoProcessor,
        OmniASRForConditionalGeneration,
        decode_inputs,
        verify_base,
    )

    sidecar = args.out.with_suffix(".meta.json")
    if args.out.suffix != ".jsonl" or args.out.exists() or sidecar.exists() or args.batch < 1:
        raise ValueError("Use a new .jsonl output and a positive candidate batch size")
    selection = json.loads(Path("results/selection.json").read_text())
    settings = Path("models/khuskhus-accuracy/settings.json")
    if sha256(settings) != selection["files"][str(settings)]["sha256"]:
        raise ValueError("Settings differ from the frozen release")
    cfg = json.loads(settings.read_text())
    rows, texts, meta = sources(args.manifest, args.nbest, cfg, selection)
    verify_base(args.base)
    proc = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    model = OmniASRForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
    ).to("cuda").eval()
    opts = SimpleNamespace(views=3, beams=8, batch=1, offload=True, device="cuda")
    start = time.monotonic()
    out = {}
    checked = False
    for group, x in decode_inputs(model, proc, opts, rows):
        row, = group
        key = row["id"]
        check = args.check_batch and not checked and len(texts[key]) >= 2
        if check:
            check_tokenization(proc, row, x, texts[key])
        out[key] = features(model, proc.tokenizer, x, texts[key], args.batch, check)
        if check:
            checked = True
            print(f"Checked {len(texts[key])} candidates against uncached single forwards", flush=True)
        if len(out) % 20 == 0:
            print(f"{len(out)}/{len(rows)} recordings, {time.monotonic()-start:.1f}s", flush=True)
    if args.check_batch and not checked:
        raise ValueError("No recording with multiple complete candidates to check")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "features": out[r["id"]]}, allow_nan=False) + "\n")
    meta.update(features_sha256=sha256(args.out), script_sha256=sha256(Path(__file__)),
                names=NAMES, batch=args.batch, checked_batch=checked, n=len(rows))
    with sidecar.open("x") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(args.out, len(rows), f"{time.monotonic()-start:.1f}s",
          f"peak {torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--nbest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("data/raw/omni-hf"))
    p.add_argument("--batch", type=int, default=8, help="Maximum candidates per speed per forward pass")
    p.add_argument("--check-batch", action="store_true", help="Compare one recording with uncached singleton runs")
    torch.set_num_threads(4)
    run(p.parse_args())
