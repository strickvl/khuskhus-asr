"""Accelerate repeated one-file, three-view searches on the pinned CUDA stack."""
from __future__ import annotations

from itertools import chain

import torch
import transformers
from language_model import TransformerLM

# Longer beam histories use the original transformer without allocating more graphs.
MAX_PREFIX = 128


class _MaskedModel:
    """Replace only the stock per-step torch.isin with the same mask computed once."""

    def __init__(self, model):
        self._source = model
        self.config = model.config
        policy = model.generation_config
        if not policy.suppress_tokens or policy.begin_suppress_tokens is not None:
            raise ValueError("Expected the pinned OmniASR suppression policy")
        self._ids = tuple(policy.suppress_tokens)
        device = model.lm_head.weight.device
        vocab = torch.arange(model.config.text_config.vocab_size, device=device)
        self._mask = torch.isin(vocab, torch.tensor(self._ids, device=device))

    def __call__(self, input_ids, scores):
        return torch.where(self._mask, -float("inf"), scores)

    def generate(self, *, logits_processor, **kwargs):
        if self._mask is None:
            raise RuntimeError("Fast prior has been closed")
        policy = self._source.generation_config
        if ("suppress_tokens" in kwargs or "generation_config" in kwargs
                or tuple(policy.suppress_tokens or ()) != self._ids or policy.begin_suppress_tokens is not None):
            raise ValueError("Cannot override the cached OmniASR suppression policy")
        return self._source.generate(**kwargs, suppress_tokens=None, logits_processor=[self, *logits_processor])

    def close(self):
        self._mask = None


def _character_logits(model, prefix):
    # CharacterFusion packs one continuous sequence per beam. The pinned Llama
    # normally tests for multiple sequences by reading a CUDA bool on the host.
    # Run its same causal SDPA layers with continuous positions fixed in advance.
    lm = model.net.model
    hidden = lm.embed_tokens(prefix[:, :-1])
    positions = torch.arange(hidden.size(1), device=hidden.device).unsqueeze(0)
    rotary = lm.rotary_emb(hidden, position_ids=positions)
    for layer in lm.layers:
        hidden = layer(hidden, attention_mask=None, position_embeddings=rotary,
                       position_ids=positions, cache=None, use_cache=False)
    return model.net.lm_head(lm.norm(hidden))


class _CharacterGraphs:
    """One graph per exact input length. CharacterFusion consumes logits before the next replay."""

    def __init__(self, model, device, max_prefix):
        self._model = model
        self._device = device
        self._limit = max_prefix
        self._owner = torch.cuda.current_stream(device)
        self._capture = torch.cuda.Stream(device=device)
        # All replays are serial. The output is consumed before another width
        # reuses the temporary storage, and no graph reads another's output.
        self._pool = torch.cuda.graph_pool_handle()
        self._graphs = {}
        self._addresses = self._weights()

    def _weights(self):
        return tuple(t.data_ptr() for t in chain(self._model.parameters(), self._model.buffers()))

    def _record(self, prefix):
        self._capture.wait_stream(self._owner)
        with torch.cuda.stream(self._capture):
            slot = prefix.clone(memory_format=torch.contiguous_format)
            expected = self._model(slot)  # Warm up this exact shape and check its first replay.
            graph = torch.cuda.CUDAGraph()
            # The higher-level context manager empties the CUDA allocator on every capture.
            graph.capture_begin(pool=self._pool)
            try:
                output = _character_logits(self._model, slot)
            finally:
                graph.capture_end()
        self._owner.wait_stream(self._capture)
        graph.replay()
        if not torch.equal(expected, output):
            raise RuntimeError("CUDA replay changed character logits. Disable fast prior and retry.")
        return graph, slot, output

    def __call__(self, prefix):
        if self._owner is None:
            raise RuntimeError("Fast prior has been closed")
        if torch.cuda.current_stream() != self._owner:
            raise RuntimeError("Use the fast prior on its original CUDA stream")
        if (prefix.ndim != 2 or prefix.size(0) != 8 or prefix.size(1) < 2
                or prefix.dtype != torch.long or prefix.device != self._device):
            raise ValueError("Expected one CUDA character prefix for each of the eight original-speed beams")
        width = prefix.size(1) - 1  # Ignore the unused training target column.
        # Every recording starts with BOS alone. Captured kernels refer to
        # absolute addresses, so moving the prior invalidates existing graphs.
        if width == 1 and (self._model.training or self._weights() != self._addresses):
            raise RuntimeError("The fast prior requires fixed character weights in eval mode")
        if width > self._limit:
            return self._model(prefix)
        if width not in self._graphs:
            self._graphs[width] = self._record(prefix)
        else:
            graph, slot, _ = self._graphs[width]
            slot.copy_(prefix)
            graph.replay()
        return self._graphs[width][2]

    def close(self):
        if self._owner is not None:
            try:
                # The last replay may still be using its private pool and input slot.
                self._owner.synchronize()
            finally:
                self._graphs.clear()
                self._owner = None


class FastPrior:
    """Pass .model and .prior to decode_batch. Keep fast_beams on the original speech model.

    Use a single CUDA stream in inference mode and keep the prior weights fixed.
    The audio encoder can be offloaded between files. Call close() after the final file.
    """

    def __init__(self, model, prior, *, max_prefix: int = MAX_PREFIX):
        if not 1 <= max_prefix <= MAX_PREFIX:
            raise ValueError(f"Choose a maximum prefix length between 1 and {MAX_PREFIX}")
        if torch.__version__ != "2.9.1+cu128" or transformers.__version__ != "5.27.1":
            raise RuntimeError("Fast prior requires CUDA PyTorch 2.9.1+cu128 and Transformers 5.27.1")
        device = model.lm_head.weight.device
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise RuntimeError("Fast prior requires the speech decoder on the current CUDA device")
        lm, mapping, *settings = prior
        if (not isinstance(lm, TransformerLM) or lm.net.config._attn_implementation != "sdpa"
                or model.training or lm.training):
            raise ValueError("Use the released character Transformer with SDPA and both models in eval mode")
        if mapping.device != device or any(p.device != device for p in lm.parameters()):
            raise ValueError("Keep the character model and token mapping on the decoder's CUDA device")
        self.model = _MaskedModel(model)
        self.prior = (_CharacterGraphs(lm, device, max_prefix), mapping, *settings)

    def close(self):
        try:
            self.prior[0].close()
        finally:
            self.model.close()
