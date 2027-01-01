"""Transcribe short audio locally with the optional OmniASR and Nepali text models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from language_model import choices, load_lm, score_texts, selected_text
from omni import (
    DEFAULT_BASE,
    AutoProcessor,
    OmniASRForConditionalGeneration,
    PeftModel,
    audio_views,
    combine,
    decode_batch,
    identity,
    prepare,
    release_encoder,
    verify_base,
)
from transcribe import load_audio


def rerank(options, model, sp, config):
    lm = score_texts(model, sp, [o["text"] for o in options], "cpu")
    feats = np.column_stack([[o["score"] for o in options], lm])
    if not np.isfinite(feats).all():
        raise ValueError("Nonfinite recognition score")
    idx, = choices([{"nbest": options}], feats, config["scale"], config["bonus"])
    return selected_text(options[idx])


def load_settings(settings: Path, adapter: Path | None, weights: Path, tokenizer: Path, char_dir: Path | None = None):
    cfg = json.loads(settings.read_text())
    spec = cfg["recognizer"]
    opts = SimpleNamespace(beams=spec["beams"], batch=spec["batch"], views=spec["views"],
                           share_prefix=spec.get("share_prefix", False), pool=bool(spec.get("pool")),
                           prior_original_only=spec.get("character_lm", {}).get("original_only", False),
                           length_penalty=spec["length_penalty"], adapter=adapter, char_dir=None)
    if "character_lm" in spec:
        opts.char_dir = char_dir or settings.parent / "char"
        opts.char_scale = spec["character_lm"]["scale"]
        opts.char_bonus = spec["character_lm"]["bonus"]
    elif char_dir is not None:
        raise ValueError("This calibration did not use character fusion")
    digest, expected = identity(opts)
    count = opts.beams * (opts.views if opts.pool else 1)
    if spec != expected or cfg["asr_sha256"] != digest or cfg["k"] != count or cfg["beam"] != opts.beams:
        raise ValueError("Use the pinned recognizer and adapter from calibration")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != cfg["weights_sha256"]:
        raise ValueError("Incorrect text weights")
    lm, sp, step = load_lm(weights, tokenizer, "cpu")
    if cfg["model_step"] != step:
        raise ValueError("Incorrect text checkpoint")
    return opts, cfg, lm, sp


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--settings", type=Path, required=True, help="Calibration JSON from language_model.py rescore")
    p.add_argument("--weights", type=Path, help="Defaults to best.pt beside the calibration")
    p.add_argument("--tokenizer", type=Path, required=True, help="Text model's bpe.model")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--char-dir", type=Path, help="Defaults to char/ beside the calibration if used")
    p.add_argument("--base", type=Path, default=DEFAULT_BASE)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("audio", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    weights = args.weights or args.settings.with_name("best.pt")
    opts, cfg, lm, sp = load_settings(args.settings, args.adapter, weights, args.tokenizer, args.char_dir)
    verify_base(args.base)
    proc = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    char_lm = None
    if opts.char_dir:
        from char_fusion import load
        char_lm = load(opts.char_dir, opts.char_scale, proc.tokenizer, "cuda", opts.char_bonus)
    model = OmniASRForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
    ).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    for path in args.audio:
        wave = load_audio(path)
        if not 400 <= len(wave) <= 40 * 16000:
            raise ValueError("The research decoder accepts 0.025 to 40 seconds per file")
        x = prepare(proc, audio_views(wave, opts.views)).to("cuda", dtype=model.dtype)
        x["encoded"] = combine(model, x)
        with release_encoder(model, "cuda"):
            options, = decode_batch(model, proc, x, opts.beams, True, opts.length_penalty, opts.views,
                                    char_lm, opts.share_prefix, opts.pool, opts.prior_original_only)
        print(rerank(options, lm, sp, cfg), flush=True)


if __name__ == "__main__":
    run()
