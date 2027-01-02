"""Score complete alternatives on the original audio with a frozen Nepali Whisper.

Scores include EOS and exclude the forced prompt. If any alternative or the
recording exceeds context, every alternative gets the same all-zero vector.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from baselines import RATE, WHISPER
from nepali import training_text
from rescore import sha256
from selector_acoustic import log_probs, sources

NAMES = ["whisper_total", "whisper_tokens", "whisper_mean", "whisper_weakest", "whisper_eos"]


@torch.inference_mode()
def score_batch(model, mel, prefix: list[int], targets: list[list[int]], batch: int, check: bool) -> list:
    """Share one encoder result across this recording's right-padded alternatives."""
    hidden = model.model.encoder(mel).last_hidden_state
    width = max(map(len, targets))
    # Keep the vocabulary-sized fp32 log-softmax temporaries small on a shared GPU.
    batch = min(batch, 1024 // (len(prefix) + width - 1))
    parts = []
    for start in range(0, len(targets), batch):
        group = targets[start:start + batch]
        lengths = torch.tensor(list(map(len, group)), device=mel.device)
        ids = torch.tensor([prefix + row + [model.config.pad_token_id] * (width - len(row))
                            for row in group], device=mel.device)
        logits = model(encoder_outputs=(hidden.expand(len(group), -1, -1),),
                       decoder_input_ids=ids[:, :-1], use_cache=False).logits
        scores = log_probs(logits[:, len(prefix) - 1:], ids[:, len(prefix):])
        del logits
        if check:
            for i, row in enumerate(group):
                # Let Whisper shift this candidate itself and recompute its encoder.
                candidate = torch.tensor([prefix[1:] + row], device=mel.device)
                full = model(input_features=mel, labels=candidate, use_cache=False).logits
                direct = log_probs(full[:, -len(row):], candidate[:, -len(row):])
                diff = (direct[0] - scores[i, :len(row)]).abs().mean()
                if not diff.isfinite() or diff > 0.02:
                    raise ValueError(f"Whisper singleton and batch disagree by {diff.item():.4f} nats/token")
        # PAD and EOS can share an ID. Only the original lengths identify padding.
        valid = torch.arange(width, device=mel.device) < lengths[:, None]
        totals = scores.masked_fill(~valid, 0).sum(-1)
        weakest = scores.masked_fill(~valid, torch.inf).amin(-1)
        eos = scores.gather(1, (lengths - 1)[:, None]).squeeze(1)
        parts.append(torch.stack([totals, lengths, totals / lengths, weakest, eos], dim=1))
    result = torch.cat(parts)
    if not result.isfinite().all():
        raise ValueError("Nonfinite Whisper scores")
    return result.tolist()


def features(model, proc, audio, texts: list[str], prefix: list[int], batch: int, check: bool):
    if not texts:
        return [], "no_candidates"
    if len(audio) > RATE * 30:
        return [[0.] * len(NAMES) for _ in texts], "audio_over_30s"
    tok = proc.tokenizer
    ids = tok([training_text(t) for t in texts], add_special_tokens=False, truncation=False)["input_ids"]
    if len(prefix) + max(map(len, ids)) > model.config.max_target_positions:
        return [[0.] * len(NAMES) for _ in texts], "decoder_over_context"
    targets = [row + [tok.eos_token_id] for row in ids]
    mel = proc(audio, sampling_rate=RATE, truncation=False, padding="max_length",
               return_tensors="pt").input_features.to(model.device, model.dtype)
    return score_batch(model, mel, prefix, targets, batch, check), None


def run(args) -> None:
    import soundfile as sf
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    sidecar = args.out.with_suffix(".meta.json")
    if args.out.suffix != ".jsonl" or args.out.exists() or sidecar.exists() or args.batch < 1:
        raise ValueError("Use a new .jsonl output and a positive candidate batch size")
    selection = json.loads(Path("results/selection.json").read_text())
    settings = Path("models/khuskhus-accuracy/settings.json")
    if sha256(settings) != selection["files"][str(settings)]["sha256"]:
        raise ValueError("Settings differ from the frozen release")
    rows, texts, meta = sources(args.manifest, args.nbest, json.loads(settings.read_text()), selection)
    repo, rev = WHISPER[args.model]
    proc = WhisperProcessor.from_pretrained(repo, revision=rev, local_files_only=True)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(
        repo, revision=rev, local_files_only=True, use_safetensors=True, dtype=dtype,
    ).to(args.device).eval()
    proc.tokenizer.set_prefix_tokens(language="ne", task="transcribe", predict_timestamps=False)
    prefix = proc.tokenizer.prefix_tokens
    if len(prefix) != 4 or prefix[0] != model.config.decoder_start_token_id:
        raise ValueError("Unexpected Nepali Whisper prompt")

    start = time.monotonic()
    out = []
    neutral = {"audio_over_30s": 0, "decoder_over_context": 0, "no_candidates": 0}
    checked = False
    for row in rows:
        key = row["id"]
        audio, rate = sf.read(row["audio"], dtype="float32")
        if rate != RATE or audio.ndim != 1 or not len(audio):
            raise ValueError(f"Expected nonempty 16 kHz mono audio for {key}")
        check = args.check_batch and not checked and len(texts[key]) >= 2
        values, reason = features(model, proc, audio, texts[key], prefix, args.batch, check)
        if reason:
            neutral[reason] += 1
        elif check:
            checked = True
            print(f"Checked {len(values)} candidates against individual full forwards", flush=True)
        out.append({"id": key, "features": values})
        if len(out) % 20 == 0:
            print(f"{len(out)}/{len(rows)} recordings, {time.monotonic()-start:.1f}s", flush=True)
    if args.check_batch and not checked:
        raise ValueError("No recording with multiple in-context candidates to check")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for item in out:
            f.write(json.dumps(item, allow_nan=False) + "\n")
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
    meta.update(features_sha256=sha256(args.out), script_sha256=sha256(Path(__file__)), names=NAMES,
                model=repo, revision=rev, prompt_ids=prefix, normalizer="nepali.training_text",
                neutral=neutral, n=len(rows), batch=args.batch, checked_batch=checked,
                device=args.device, peak_allocated_bytes=peak)
    with sidecar.open("x") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(args.out, len(rows), neutral, f"{time.monotonic()-start:.1f}s", f"peak {peak/2**30:.2f} GiB")


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--nbest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=["ngo-v3", "himalaya"], default="ngo-v3")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--batch", type=int, default=8, help="Maximum candidates per decoder pass")
    p.add_argument("--check-batch", action="store_true", help="Check the first eligible multi-choice clip")
    torch.set_num_threads(4)
    run(p.parse_args())
