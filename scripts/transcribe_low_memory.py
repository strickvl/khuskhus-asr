"""Run the frozen Nepali selector with the audio tower's weights in system memory."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from itertools import chain
from pathlib import Path

import torch
import transformers
from beam_cache import BeamCache, SharedLayer
from selector_features import ROOT
from transcribe import load_audio
from transcribe_selector import Search, Selector, emit, parallel
from transformers.masking_utils import create_bidirectional_mask


class DeferredLayer(SharedLayer):
    """Share the audio prefix. Allocate text storage only after prefill."""

    def __init__(self, beams: int, limit: int):
        super().__init__(beams, 0)
        self.maximum = limit

    def update(self, key_states, value_states, *args, **kwargs):
        if self.is_initialized:
            end = self.generated + key_states.shape[2]
            if end > self.maximum:
                raise ValueError("Text exceeded the allocated beam cache")
            if end > self.limit:
                self.limit = min(self.maximum, max(end, 128, self.limit * 2))
                self.keys, self.values = self._grow(self.keys), self._grow(self.values)
        return super().update(key_states, value_states, *args, **kwargs)

    def _grow(self, previous):
        result = previous.new_empty(*previous.shape[:2], self.limit, previous.shape[-1])
        result[:, :, :self.generated].copy_(previous[:, :, :self.generated])
        return result


@contextmanager
def deferred_cache(model):
    """Change the cache allocation for one complete beam search."""
    applied = False

    def prefill(module, args, kwargs):
        nonlocal applied
        cache = kwargs.get("cache")
        if not isinstance(cache, BeamCache) or cache.get_seq_length() or not cache.layers:
            raise ValueError("Expected a fresh beam cache")
        hook.remove()
        cache.layers = [DeferredLayer(cache.beams, layer.limit) for layer in cache.layers]
        applied = True

    with model.register_forward_pre_hook(prefill, with_kwargs=True) as hook:
        yield
    if not applied:
        raise RuntimeError("The decoder did not enter the expected prefill")


def prepare_audio(tower, values, padding):
    """Run the pinned audio encoder up to the first transformer layer."""
    hidden = tower.subsampling(values)
    mask = tower._get_output_attention_mask(padding, target_length=hidden.shape[1]).to(hidden.device)
    hidden = hidden.masked_fill(~mask[..., None], 0.0)
    attention = create_bidirectional_mask(config=tower.config, inputs_embeds=hidden, attention_mask=mask)
    return tower.encode_positions(hidden), attention, mask


@torch.inference_mode()
def encode_group(model, layers, rows):
    """Keep the original three-view matrix shapes while sharing transfers across files."""
    if model.training or not rows or not layers:
        raise ValueError("Need a nonempty audio group and an evaluation model")
    tower = model.model.audio_tower
    device = model.lm_head.weight.device
    prepared = []
    for row in rows:
        row.to(device, dtype=model.dtype)
        prepared.append(prepare_audio(tower, row.pop("input_values"), row.pop("padding_mask")))
    # Drop references to the original hidden states once processing starts.
    states, attn, masks = map(list, zip(*prepared, strict=True))
    del prepared
    for layer in layers:
        tensors = chain(layer.named_parameters(), layer.named_buffers())
        weights = {k: v.to(device) for k, v in tensors}
        for i in range(len(rows)):
            states[i] = torch.func.functional_call(
                layer, weights, (states[i],), {"attention_mask": attn[i]}, strict=True
            )
        del weights
    for row, hidden, mask in zip(rows, states, masks, strict=True):
        acoustic = model.model.multi_modal_projector(tower.layer_norm(hidden))[mask.bool()]
        tokens = model.model.get_input_embeddings()(row.input_ids)
        where = model.model.get_placeholder_mask(row.input_ids, inputs_embeds=tokens, audio_features=acoustic)
        row["encoded"] = tokens.masked_scatter(where, acoustic.to(tokens.dtype))
        row.to("cpu")
    return rows


class LowMemorySearch(Search):
    def __init__(self, base: Path, cfg: dict):
        from char_fusion import load
        from omni import AutoProcessor, OmniASRForConditionalGeneration, verify_base

        if transformers.__version__ != "5.27.1":
            raise ValueError("Use the pinned Transformers version from requirements/selector.txt")
        verify_base(base)
        self.shared_prefix = True
        self.spec = cfg["recognizer"]
        self.proc = AutoProcessor.from_pretrained(base, local_files_only=True)
        char = self.spec["character_lm"]
        self.prior = load(ROOT / "char", char["scale"], self.proc.tokenizer, "cuda", char["bonus"])
        self.model = OmniASRForConditionalGeneration.from_pretrained(
            base, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
        ).eval()
        tower = self.model.model.audio_tower
        # The whole model must never move to CUDA, even briefly during setup.
        self.layers = tower.layers
        tower.layers = torch.nn.ModuleList()
        self.model.to("cuda")

    def encode(self, pcm):
        return self.encode_files([pcm])[0]

    def encode_files(self, waves):
        from omni import audio_views, prepare

        if any(not 400 <= len(pcm) <= 40 * 16000 for pcm in waves):
            raise ValueError("Each recording must be between 0.025 and 40 seconds")
        rows = [prepare(self.proc, audio_views(pcm, self.spec["views"])) for pcm in waves]
        return encode_group(self.model, self.layers, rows)

    def decode(self, data):
        with deferred_cache(self.model):
            return super().decode(data)

    def recognize(self, paths, selector, group_size):
        with ThreadPoolExecutor(max_workers=1) as cpu:
            pending = None
            for start in range(0, len(paths), group_size):
                waves = [load_audio(p) for p in paths[start:start + group_size]]
                encoded = self.encode_files(waves)
                for pcm, row in zip(waves, encoded, strict=True):
                    options = self.decode(row)
                    row.to("cpu")  # Search moves the input tensors in place.
                    if pending is not None:
                        yield pending.result()
                    pending = cpu.submit(selector.choose, options, pcm)
            if pending is not None:
                yield pending.result()


def allocate(gib):
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    torch.cuda.set_per_process_memory_fraction(min(gib * 2**30 / total, 1.0))


def recognize(args, paths):
    torch.set_num_threads(args.threads)
    allocate(args.allocator_gib)
    selector = Selector(args.weights_dir, args.threads)
    search = LowMemorySearch(args.base, selector.cfg)
    yield from search.recognize(paths, selector, args.group_size)
    if args.stats:
        print(json.dumps({"gpu": torch.cuda.current_device(),
                          "peak_allocated": torch.cuda.max_memory_allocated(),
                          "peak_reserved": torch.cuda.max_memory_reserved()}), file=sys.stderr, flush=True)


def worker(args, rank, sender):
    with sender:
        torch.cuda.set_device(rank)
        for i, row in enumerate(recognize(args, args.audio[rank::args.gpus])):
            sender.send((rank + i * args.gpus, row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/raw/omni-hf"))
    parser.add_argument("--weights-dir", type=Path, default=Path("data/selector"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--allocator-gib", type=float, default=10.5, help="PyTorch allocation limit per device")
    parser.add_argument("--stats", action="store_true", help="Print peak PyTorch GPU memory in bytes to stderr")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("audio", nargs="+", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.gpus, args.group_size) <= 0 or not 0 < args.allocator_gib < float("inf"):
        parser.error("Use positive group size, thread count, GPU count and memory budget")
    if args.gpus > min(len(args.audio), torch.cuda.device_count()):
        parser.error("Use at most one GPU per recording and check CUDA_VISIBLE_DEVICES")
    os.environ["HF_HUB_OFFLINE"] = "1"
    with closing(parallel(args, worker) if args.gpus > 1 else recognize(args, args.audio)) as rows:
        for index, row in enumerate(rows, 1):
            emit(index, row, args.json)


if __name__ == "__main__":
    main()
