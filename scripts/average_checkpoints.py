#!/usr/bin/env python3
"""Average model weights across icefall checkpoints into a pure tensor-only .pt file (weights_only=True safe)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def load_model_state(path: Path) -> tuple[dict[str, torch.Tensor], str | None]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict):
        state = ckpt.get("model_avg") or ckpt.get("model") or ckpt
    else:
        raise TypeError(f"Unexpected checkpoint object in {path}: {type(ckpt)}")
    return {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}, ckpt.get("tokenizer_sha256")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--step", type=int, default=0)
    args = p.parse_args()

    acc: dict[str, torch.Tensor] | None = None
    orig_dtypes: dict[str, torch.dtype] = {}
    for path in args.inputs:
        state, digest = load_model_state(path)
        if not state:
            raise ValueError(f"No weights in {path}")
        if acc is None:
            tokenizer_sha256 = digest
            orig_dtypes = {k: v.dtype for k, v in state.items()}
            acc = {k: (v.float().clone() if v.is_floating_point() else v.clone()) for k, v in state.items()}
        else:
            if digest != tokenizer_sha256 or state.keys() != acc.keys():
                raise ValueError(f"Different tokenizer or model keys in {path}")
            for k, v in state.items():
                if acc[k].shape != v.shape:
                    raise ValueError(f"Different shape for {k} in {path}")
                if v.is_floating_point():
                    acc[k].add_(v.float())
                else:
                    acc[k] = v.clone()
    assert acc is not None
    n = len(args.inputs)
    out_state = {}
    for k, v in acc.items():
        if v.is_floating_point():
            out_state[k] = (v / n).to(orig_dtypes[k])
            if not torch.isfinite(out_state[k]).all():
                raise ValueError(f"Nonfinite average: {k}")
        else:
            out_state[k] = v

    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = {"tokenizer_sha256": tokenizer_sha256} if tokenizer_sha256 else {}
    temp = args.output.with_suffix(".tmp")
    torch.save({"model": out_state, "batch_idx_train": args.step, **meta}, temp)
    temp.replace(args.output)
    print(f"Averaged {n} checkpoints ({len(out_state)} tensors) -> {args.output}")


if __name__ == "__main__":
    main()
