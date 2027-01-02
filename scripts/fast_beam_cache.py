"""Keep a resident KV prefix for a single call to the optional speech decoder.

The released cache trades bandwidth for memory. Here each beam keeps its own
copy of the immutable speech prefix. Only the generated suffix moves when a
beam branches. The search, character prior and finalization stay in generate().
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from beam_cache import BeamCache, SharedLayer


class ResidentLayer(SharedLayer):
    """Single-use cache with one allocation for the prefix and bounded text."""

    def update(self, key_states, value_states, *args, **kwargs):
        pair = key_states, value_states
        if not self.is_initialized:
            batch, heads, length, width = key_states.shape
            self.device = key_states.device
            self.context = length
            self.storage = key_states.new_empty(2, batch, heads, length + self.limit, width)
            self.keys, self.values = self.storage.unbind(0)
            for dest, source in zip((self.keys, self.values), pair, strict=True):
                grouped = source.unflatten(0, (-1, self.beams))
                torch._assert_async((grouped == grouped[:, :1]).all(), "Beam prompts differ")
                dest[:, :, :length].copy_(source)
            self.is_initialized = True
            return pair

        start = self.context + self.generated
        end = start + key_states.shape[2]
        if end > self.context + self.limit:
            raise ValueError("Text exceeded the allocated beam cache")
        self.keys[:, :, start:end].copy_(key_states)
        self.values[:, :, start:end].copy_(value_states)
        self.generated = end - self.context
        return self.keys[:, :, :end], self.values[:, :, :end]

    def reorder_cache(self, beam_idx):
        if self.generated:
            # An index can occur more than once. Read the parents before writing
            # any children. The released BeamCache checks view boundaries.
            tail = self.storage[:, :, :, self.context:self.context + self.generated]
            tail.copy_(tail.index_select(1, beam_idx))


@contextmanager
def fast_beams(model):
    """Accelerate one decode_batch call using precomputed inputs_embeds and BeamCache.

    The model-local hook replaces only the empty cache layers and removes itself
    before the first forward pass. Retain the full beam batch even during prefill
    to preserve BF16 rounding. Use a dedicated model without concurrent generation.
    """
    if model.training:
        raise ValueError("Use an evaluation model")
    used = False

    def prefill(module, args, kwargs):
        nonlocal used
        cache = kwargs.get("cache")
        if (args or not isinstance(cache, BeamCache) or cache.get_seq_length()
                or kwargs.get("inputs_embeds") is None or kwargs.get("input_ids") is not None):
            raise ValueError("Expected a fresh BeamCache and precomputed audio embeddings")
        hook.remove()
        used = True
        cache.layers = [ResidentLayer(cache.beams, layer.limit) for layer in cache.layers]

    with model.register_forward_pre_hook(prefill, with_kwargs=True) as hook:
        yield model
    if not used:
        raise RuntimeError("The decoder did not enter the expected prefill")
