"""Export an optional INT4 model with lower linear reconstruction error on training audio.

Use the ordinary activation-calibrated exporter, then refine only the signed
codes and FP16 scales it would store. The TZF reader and inference are unchanged.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from activation_quant import DAMPING, GROUP, compensate


def _search_block(w, h, gradient, before, codes, scale):
    """Try joint code and scale moves that a single coordinate cannot reach."""
    import torch

    # TZF stores the signed range -8..7 as 0..15, low nibble first.
    peak = torch.maximum(-w.amin(-1, keepdim=True) / 8, w.amax(-1, keepdim=True) / 7)
    factors = w.new_tensor([.70, .75, .80, .85, .875, .90, .925, .95, .975, 1., 1.025, 1.05, 1.10])
    scales = (factors[:, None, None] * peak).clamp(2**-24, 65504.).half().float()
    trial = (w / scales).round().clamp(-8, 7)
    # If e = w - q*s, replacing q*s by q*s + delta reduces e H e' by
    # 2 delta H e' - delta H delta'. The gradient includes the other groups.
    delta = trial * scales - before
    gain = (delta * (2 * gradient - delta @ h)).sum(-1)
    best, choice = gain.max(dim=0)
    rows = torch.arange(len(w), device=w.device)
    codes.copy_(torch.where(best[:, None] > 0, trial[choice, rows], codes))
    scale.copy_(torch.where(best[:, None] > 0, scales[choice, rows], scale))


def _sweep(weights, h, codes, scales, *, reverse: bool, search: bool) -> None:
    """Minimize each integer coordinate, then refit its group's FP16 scale."""
    import torch

    gradient = (weights - (codes * scales).reshape_as(weights)) @ h
    groups = range(codes.shape[1])
    order = range(GROUP)
    if reverse:
        groups, order = groups[::-1], order[::-1]
    for group in groups:
        start = group * GROUP
        end = start + GROUP
        block = slice(start, end)
        gram = h[block, block]
        local = gradient[:, block]
        q, s = codes[:, group], scales[:, group]
        original = q * s
        if search:
            _search_block(weights[:, block], gram, local, original, q, s)
            local.addmm_(original - q * s, gram)
        # A code change only needs a rank-one update inside this block.
        # Apply its effect on all still-unvisited groups in one matmul below.
        for j in order:
            old = q[:, j]
            new = (old + local[:, j] / (s[:, 0] * gram[j, j])).round().clamp(-8, 7)
            local.addcmul_(((old - new) * s[:, 0])[:, None], gram[j])
            old.copy_(new)
        denom = ((q @ gram) * q).sum(-1, keepdim=True)
        trial = s + (q * local).sum(-1, keepdim=True) / denom.clamp_min(1e-10)
        trial = trial.half().float()
        s.copy_(torch.where((trial > 0) & torch.isfinite(trial), trial, s))
        future = slice(0, start) if reverse else slice(end, h.shape[0])
        if future.start < future.stop:
            gradient[:, future].addmm_(original - q * s, h[block, future])


def refine(weights, moment, *, report=None) -> tuple[bytes, bytes]:
    """Keep the original row unless both its measured and damped costs improve."""
    import torch

    packed, raw = compensate(weights, moment)
    nibbles = np.frombuffer(packed, np.uint8)
    values = np.column_stack((nibbles & 15, nibbles >> 4)).astype(np.float32) - 8
    q0 = torch.tensor(values, device=weights.device).reshape(len(weights), -1, GROUP)
    s0 = torch.tensor(np.frombuffer(raw, "<f2").astype(np.float32), device=weights.device)
    s0 = s0.reshape(len(weights), -1, 1)
    h = moment / moment.diag().mean()
    damped = h.clone()
    damped.diagonal().add_(DAMPING)
    q, s = q0.clone(), s0.clamp_min(2**-24)
    # The released compensation proceeds left to right. Start at its last
    # column and change direction between sweeps.
    for i in range(3):
        _sweep(weights, damped, q, s, reverse=i % 2 == 0, search=i == 0)

    def costs(codes, scales):
        residual = weights - (codes * scales).reshape_as(weights)
        output = ((residual @ h) * residual).sum(-1)
        return output, output + DAMPING * residual.square().sum(-1)

    old, old_reg = costs(q0, s0)
    new, new_reg = costs(q, s)
    keep = (new < old) & (new_reg < old_reg)
    q = torch.where(keep[:, None, None], q, q0)
    s = torch.where(keep[:, None, None], s, s0)
    if report is not None:
        report.append((len(weights), int(keep.sum()), float(old.sum()), float(torch.where(keep, new, old).sum())))
    values = (q.cpu().numpy().reshape(-1) + 8).astype(np.uint8)
    return (values[::2] | (values[1::2] << 4)).tobytes(), s.cpu().numpy().astype("<f2").tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("tok_dir", type=Path)
    parser.add_argument("out_tzf_gz", type=Path)
    parser.add_argument("--activation-cuts", type=Path, required=True, help="Audited training cuts")
    args = parser.parse_args()
    dest = args.out_tzf_gz
    if not dest.name.endswith(".tzf.gz") or any(p.exists() for p in (dest, dest.with_suffix(""), dest.with_suffix(".tmp"))):
        parser.error("Choose a new .tzf.gz path without existing outputs")

    from functools import partial

    import activation_quant
    import export_zapformer

    # This process uses the original audited calibration path and exporter.
    # Its sole change is the per-matrix packing callback.
    report = []
    activation_quant.compensate = partial(refine, report=report)
    try:
        export_zapformer.main()
    finally:
        activation_quant.compensate = compensate
    rows, changed, before, after = np.sum(report, axis=0)
    print(f"Refined {int(changed)}/{int(rows)} rows. Normalized training output error {before:.6g} to {after:.6g}.")


if __name__ == "__main__":
    main()
