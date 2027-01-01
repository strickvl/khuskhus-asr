"""Fit the symmetric scale of each TinyASR INT4 group using the weights alone."""
from __future__ import annotations

import numpy as np


def quantize(weights: np.ndarray, group: int) -> tuple[bytes, bytes]:
    if weights.ndim != 2 or group <= 0 or group % 2 or weights.shape[1] % group:
        raise ValueError("Expected complete, even quantization groups within each matrix row")
    values = weights.astype(np.float32).reshape(-1, group)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite weights")
    peak = np.abs(values).max(1, keepdims=True)
    initial = np.where(peak > 0, peak / 7., 1.)

    def candidate(scale):
        # Score the actual FP16 scale the decoder will read.
        scale = scale.astype(np.float16).astype(np.float32)
        codes = np.rint(values / np.maximum(scale, 1e-10)).clip(-7, 7)
        error = ((values - codes * scale) ** 2).sum(1, keepdims=True)
        return scale, codes, error

    scale, codes, error = candidate(initial)
    # Try limited clipping, then alternate between least-squares fitting
    # for the current codes and rounding for the proposed scale.
    for factor in (1.025, .975, .95, .925, .9, .875, .85, .825, .8, .75, .70, None, None):
        if factor is None:
            trial = (codes * values).sum(1, keepdims=True) / np.maximum((codes * codes).sum(1, keepdims=True), 1)
        else:
            trial = initial * factor
        s, q, e = candidate(trial)
        better = e < error
        scale = np.where(better, s, scale)
        codes = np.where(better, q, codes)
        error = np.minimum(error, e)
    if not np.isfinite(error).all():
        raise ValueError("Weights exceed the FP16 scale range")
    nibbles = (codes.reshape(-1) + 8).astype(np.uint8)
    packed = nibbles[::2] | (nibbles[1::2] << 4)
    return packed.tobytes(), scale.astype("<f2").tobytes()
