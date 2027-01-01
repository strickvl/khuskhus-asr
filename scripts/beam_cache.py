"""Store the audio prompt once per view while decoding multiple text beams."""
from __future__ import annotations

import torch
from transformers.cache_utils import Cache, DynamicLayer


class SharedLayer(DynamicLayer):
    def __init__(self, beams: int, limit: int):
        super().__init__()
        self.beams = beams
        self.limit = limit
        self.generated = self.context = 0

    def get_seq_length(self):
        return self.context + self.generated

    def update(self, key_states, value_states, *args, **kwargs):
        pair = key_states, value_states
        if not self.is_initialized:
            self.device = key_states.device
            self.context = key_states.shape[2]
            # The first call processes the entire prompt after beam expansion.
            self.prefix = [t[::self.beams].clone(memory_format=torch.contiguous_format) for t in pair]
            for t, prefix in zip(pair, self.prefix, strict=True):
                grouped = t.unflatten(0, (-1, self.beams))
                if not torch.equal(grouped, prefix[:, None].expand_as(grouped)):
                    raise ValueError("Beam prompts differ within an acoustic view")
            self.keys, self.values = [t.new_empty(*t.shape[:2], self.limit, t.shape[-1]) for t in pair]
            self.is_initialized = True
            return pair

        end = self.generated + key_states.shape[2]
        if end > self.limit:
            raise ValueError("Text exceeded the allocated beam cache")
        result = []
        # Materialize the exact dense attention inputs only for this layer.
        for current, storage, prefix in zip(pair, (self.keys, self.values), self.prefix, strict=True):
            storage[:, :, self.generated:end].copy_(current)
            combined = current.new_empty(*current.shape[:2], self.context + end, current.shape[-1])
            combined.unflatten(0, (-1, self.beams))[:, :, :, :self.context].copy_(prefix[:, None])
            combined[:, :, self.context:].copy_(storage[:, :, :end])
            result.append(combined)
        self.generated = end
        return tuple(result)

    def reorder_cache(self, beam_idx):
        if self.generated:
            for buf in (self.keys, self.values):
                tail = buf[:, :, :self.generated]
                tail.copy_(tail.index_select(0, beam_idx))


class BeamCache(Cache):
    """Single-use cache for ordinary beam search, with a fixed maximum generated length."""
    def __init__(self, layers: int, limit: int, beams: int):
        super().__init__(layers=[SharedLayer(beams, limit) for _ in range(layers)])
        self.beams = beams
        self.groups = None

    def reorder_cache(self, beam_idx):
        if self.groups is None:
            self.groups = torch.arange(len(beam_idx), device=beam_idx.device) // self.beams
        torch._assert_async(((beam_idx // self.beams) == self.groups).all(), "Mixed recording beams")
        super().reorder_cache(beam_idx)
