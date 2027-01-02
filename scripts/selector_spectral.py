"""Small, training-only speaker and microphone perturbations of log-mel filterbanks."""

from __future__ import annotations

import torch


def bend(rows: torch.Tensor, offset: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
    """Warp 80 bins smoothly, fixing each endpoint. Tilt is in natural-log energy."""
    if rows.ndim != 3 or rows.shape[2] != 80 or offset.shape != tilt.shape or len(offset) != len(rows):
        raise ValueError("Expected 80-channel features and one pair of parameters per recording")
    bins = torch.arange(80, device=rows.device, dtype=rows.dtype)
    t = bins / 79.
    # Monotonic even at the largest displacement (2.5/79 of the frequency range).
    x = bins + offset[:, None] * (4 * t * (1 - t))
    lo = x.floor().long().clamp(0, 78)
    mix = x - lo
    index = lo[:, None, :].expand_as(rows)
    warped = torch.lerp(rows.gather(2, index), rows.gather(2, index + 1), mix[:, None, :])
    return warped + tilt[:, None, None] * (2 * t - 1)


class SpectralAugment:
    """Run on CPU before SpecAugment. Use a private random sequence in each worker."""

    def __init__(self):
        self.rng = None

    def __call__(self, x: torch.Tensor, *, supervision_segments: torch.Tensor) -> torch.Tensor:
        if self.rng is None:
            self.rng = torch.Generator().manual_seed(torch.initial_seed() ^ 0x7F42A1)
        if x.ndim != 3 or x.size(2) != 80 or x.device.type != "cpu":
            raise ValueError("Expected a CPU log-mel batch")
        size = len(x)
        if supervision_segments.shape != (size, 3):
            raise ValueError("Use one supervision per recording")
        index, start, length = supervision_segments.long().unbind(1)
        if not torch.equal(index.sort().values, torch.arange(size)) or start.any() or (length <= 0).any():
            raise ValueError("Use complete single-utterance training cuts")
        n = torch.empty(size, dtype=torch.long).scatter_(0, index, length)
        coin, warp, slope = torch.rand(3, size, generator=self.rng)
        active = coin < .5
        if not active.any():
            return x
        width = x.shape[1]
        changed = bend(x[active], (warp[active] - .5) * 5, (slope[active] - .5) * .92)
        mask = torch.arange(width)[None, :] < n[active, None]
        out = x.clone()
        out[active] = torch.where(mask[..., None], changed, x[active])
        return out
