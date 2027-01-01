#!/usr/bin/env python3
"""Wrapper around upstream export_tzf_zapformer.py that unwraps QAT parametrizations and exports deterministic .tzf.gz."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import struct
import sys
from pathlib import Path

import sentencepiece as spm
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "upstream/tinyasr/train"
SUPPORT_DIR = TRAIN_DIR / "support"
sys.path.insert(0, str(SUPPORT_DIR))
sys.path.insert(0, str(TRAIN_DIR))



def _load_model_state(path: str, expected_tokenizer: str | None = None) -> dict[str, torch.Tensor]:
    p = Path(path)
    if p.suffix == ".safetensors":
        sd = load_file(str(p), device="cpu")
    else:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        if expected_tokenizer and ckpt.get("tokenizer_sha256", expected_tokenizer) != expected_tokenizer:
            raise ValueError("Wrong tokenizer for this checkpoint")
        sd = ckpt.get("model_avg") or ckpt.get("model") or ckpt if isinstance(ckpt, dict) else ckpt
    clean = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if ".parametrizations." in k:
            if not k.endswith(".parametrizations.weight.original"):
                continue
            k = k.replace(".parametrizations.weight.original", ".weight")
        k = k.replace("._orig_mod.", ".")
        if k.startswith("module."):
            k = k[len("module."):]
        clean[k] = v
    return clean


# Telegram's pinned exporter imports a loader absent from its training snapshot.
import model_io  # noqa: E402

model_io.load_model_state = _load_model_state
import export_tzf_zapformer  # noqa: E402


def nepali_rules(data: bytes) -> bytes:
    """Add the danda to upstream TZF7 text settings, preserving tensor alignment."""
    f = io.BytesIO(data)
    if f.read(4) != b"TZF7":
        raise ValueError("Expected TZF7")
    for _ in range(struct.unpack("<I", f.read(4))[0]):
        f.seek(struct.unpack("<H", f.read(2))[0] + 4, 1)
    offset = f.tell()
    count = struct.unpack("<I", f.read(4))[0]
    extra = bytearray()
    for key, value in (("lang.0.full_stop", "।"), ("lang.0.ends", "।.?!")):
        export_tzf_zapformer.write_str(extra, key)
        export_tzf_zapformer.write_str(extra, value)
    if len(extra) % 4:
        raise ValueError("Unaligned language metadata")
    return data[:offset] + struct.pack("<I", count + 2) + extra + data[offset+4:]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", type=Path)
    p.add_argument("tok_dir", type=Path)
    p.add_argument("out_tzf_gz", type=Path)
    p.add_argument("--langs", default="ne")
    p.add_argument("--int4", action=argparse.BooleanOptionalAction, default=True)
    methods = p.add_mutually_exclusive_group()
    methods.add_argument("--fit-scales", action="store_true", help="Minimize INT4 group reconstruction error")
    methods.add_argument("--activation-cuts", type=Path, help="Audited training directory for CUDA INT4 calibration")
    p.add_argument("--blank-penalty", type=float, default=0.0,
                   help="Subtract from the TDT blank logit at export. Tune on development data only.")
    args = p.parse_args()
    calibrated = {}
    if not args.int4 and (args.fit_scales or args.activation_cuts):
        p.error("Scale fitting and activation calibration require INT4")
    if args.activation_cuts and args.langs != "ne":
        p.error("Activation calibration requires the Nepali model")

    def calibrated_state(path: str) -> dict[str, torch.Tensor]:
        digest = hashlib.sha256((args.tok_dir / "ne/tokenizer.model").read_bytes()).hexdigest()
        state = _load_model_state(path, digest)
        if args.activation_cuts:
            from activation_quant import calibrate

            calibrated.update(calibrate(state, args.activation_cuts, args.tok_dir))
        if args.blank_penalty:
            bias = state["joiner.output_linear.bias"].clone()
            bias[0] -= args.blank_penalty
            state["joiner.output_linear.bias"] = bias
        return state

    export_tzf_zapformer.load_model_state = calibrated_state
    if args.fit_scales or args.activation_cuts:
        from int4 import quantize
        original = export_tzf_zapformer.quant_row

        def optimized(arr, bits, group):
            if bits == 4 and args.activation_cuts:
                from activation_quant import GROUP, key

                if group != GROUP:
                    raise ValueError("Unexpected INT4 group size")
                return calibrated.pop(key(arr))
            return quantize(arr, group) if bits == 4 else original(arr, bits, group)

        export_tzf_zapformer.quant_row = optimized

    out_gz = args.out_tzf_gz
    assert out_gz.name.endswith(".tzf.gz"), "Output must end in .tzf.gz"
    out_raw = out_gz.with_suffix("")
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    out_raw.unlink(missing_ok=True)

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    os.environ["V5_LANGS"] = args.langs
    export_tzf_zapformer.export_zap(
        str(args.ckpt),
        str(args.tok_dir),
        str(out_raw),
        langs=langs,
        tok_size=spm.SentencePieceProcessor(model_file=str(args.tok_dir / "ne/tokenizer.model")).get_piece_size(),
        own_pieces=args.langs,
        use_int8=not args.int4,
        use_int4=args.int4,
    )
    if calibrated:
        raise ValueError("The exporter skipped calibrated weights")
    temp = out_gz.with_suffix(".tmp")
    with out_raw.open("rb") as src, temp.open("wb") as raw_dst:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_dst, compresslevel=9, mtime=0) as dst:
            dst.write(nepali_rules(src.read()))
    temp.replace(out_gz)
    out_raw.unlink()
    sz = out_gz.stat().st_size / (1024 * 1024)
    print(f"Exported {out_gz} ({sz:.2f} MiB, int4={args.int4}, blank_penalty={args.blank_penalty})")


if __name__ == "__main__":
    main()
