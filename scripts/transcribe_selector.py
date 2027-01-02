"""Transcribe short Nepali recordings with the locally trained, frozen GPU selector."""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from language_model import load_lm, score_texts
from rescore import sha256
from selector import LOCK as RELEASE
from selector_features import ROOT, complete
from selector_final import check
from selector_indic import FILES, REV, decode, features, load_encoder
from selector_report import repeats
from transcribe import load_audio
from view_pool import verify_pool

LOCK = Path("results/selector-frozen.json")
DIGEST = "919499becf52fde032a06f583c5e7990b403b3aa40065cdcb0b1200f09fa4a62"


def verify_search(spec: dict) -> None:
    """Bind the base model inventory and the original search helpers to the release."""
    inventory = Path(__file__).resolve().parents[1] / "configs/omni.sha256"
    if sha256(inventory) != spec["base_inventory_sha256"]:
        raise ValueError("Unexpected OmniASR inventory")
    pinned = json.loads(RELEASE.read_text())["decoder_hashes"]
    for path in ("scripts/beam_cache.py", "scripts/char_fusion.py", "scripts/transcribe.py"):
        if sha256(Path(path)) != pinned[path]:
            raise ValueError(f"Unexpected released decoder component {path}")


def select(candidates: list[dict], cfg: dict, weights: dict, bpe, char, adapted_bpe, adapted_char, ctc):
    """Apply the four frozen coefficients to one representative of each complete text."""
    acoustic = np.asarray([c["score"] for c in candidates])
    baseline = acoustic + cfg["scale"] * (bpe[:, 0] + cfg["bonus"] * bpe[:, 1])
    scores = (weights["baseline"] * baseline
              + weights["style_bpe"] * (adapted_bpe[:, 0] - bpe[:, 0])
              + weights["style_char"] * (adapted_char[:, 0] - char[:, 0])
              + weights["ctc_logp"] * ctc)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError("Invalid selector scores")
    return candidates[int(scores.argmax())]["text"]


class Selector:
    def __init__(self, weights_dir: Path, threads: int):
        if sha256(LOCK) != DIGEST:
            raise ValueError("Unexpected selector lock")
        lock = json.loads(LOCK.read_text())
        check(lock)
        expected = lock["models"]
        if any(sha256(Path(p)) != h for p, h in expected["published"].items()):
            raise ValueError("Unexpected released settings or language models")
        if expected["indic"] != FILES["model.int8.onnx"] or expected["indic_revision"] != REV:
            raise ValueError("Wrong IndicConformer revision")
        self.cfg = json.loads((ROOT / "settings.json").read_text())
        verify_search(self.cfg["recognizer"])
        self.weights = lock["weights"]
        self.models = []
        for kind, root in (("bpe", ROOT), ("char", ROOT / "char")):
            adapted = weights_dir / f"style-{kind}.pt"
            if sha256(adapted) != expected["style"][kind]:
                raise ValueError(f"Incorrect adapted {kind} weights")
            for path in (root / "best.pt", adapted):
                self.models.append(load_lm(path, root / "bpe.model", "cpu")[:2])
        self.encoder = load_encoder(threads)

    @torch.inference_mode()
    def choose(self, options: list[dict], pcm: np.ndarray) -> dict:
        verify_pool(options, self.cfg["beam"])
        choices = complete(options)
        if not choices:
            raise ValueError("All candidate transcripts reached the token limit")
        candidates = list(choices.values())
        texts = [c["text"] for c in candidates]
        if len(texts) == 1:
            return {"text": texts[0], "choices": 1, "ctc": "unneeded"}
        # A floating-point WAV keeps every sample from the local media loader.
        # Use the frozen feature extractor unchanged and never write audio to disk.
        buf = io.BytesIO()
        sf.write(buf, pcm, 16000, format="WAV", subtype="FLOAT")
        buf.seek(0)
        acoustic, neutral = features(*decode(self.encoder, buf, check=False), texts)
        # Match the two frozen extractors, including combining marks that can
        # become adjacent only after a format control has been removed.
        normalized = list(choices)
        original_bpe, new_bpe, original_char, new_char = (
            score_texts(model, tok, strings, "cpu")
            for (model, tok), strings in zip(self.models, (texts, normalized, texts, normalized), strict=True)
        )
        text = select(candidates, self.cfg, self.weights, original_bpe, original_char, new_bpe,
                      new_char, np.asarray(acoustic)[:, 0])
        return {"text": text, "choices": len(texts), "ctc": "neutral" if neutral else "scored"}


class Search:
    """Encode several files once, then make room for the original three-view beam search."""

    def __init__(self, base: Path, cfg: dict, *, shared_prefix: bool = False):
        from char_fusion import load
        from omni import AutoProcessor, OmniASRForConditionalGeneration, verify_base

        verify_base(base)
        self.shared_prefix = shared_prefix
        self.spec = cfg["recognizer"]
        self.proc = AutoProcessor.from_pretrained(base, local_files_only=True)
        char = self.spec["character_lm"]
        self.prior = load(ROOT / "char", char["scale"], self.proc.tokenizer, "cuda", char["bonus"])
        self.model = OmniASRForConditionalGeneration.from_pretrained(
            base, dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
        ).to("cuda").eval()

    @torch.inference_mode()
    def encode(self, pcm):
        from omni import audio_views, combine, prepare

        if not 400 <= len(pcm) <= 40 * 16000:
            raise ValueError("Each recording must be between 0.025 and 40 seconds")
        data = prepare(self.proc, audio_views(pcm, self.spec["views"])).to("cuda", dtype=self.model.dtype)
        data["encoded"] = combine(self.model, data)
        del data["input_values"], data["padding_mask"]
        return data.to("cpu")

    @torch.inference_mode()
    def decode(self, data, accelerated=None):
        from fast_beam_cache import fast_beams
        from omni import decode_batch

        spec = self.spec
        model, prior = ((accelerated.model, accelerated.prior) if accelerated is not None
                        else (self.model, self.prior))
        with nullcontext() if self.shared_prefix else fast_beams(self.model):
            options, = decode_batch(
                model, self.proc, data.to("cuda"), spec["beams"], True, spec["length_penalty"],
                spec["views"], prior, spec["share_prefix"], bool(spec["pool"]),
                spec["character_lm"]["original_only"],
            )
        return options

    def transcribe(self, paths, selector, group_size, *, cuda_graphs=False):
        from omni import release_encoder

        if group_size < 1:
            raise ValueError("Group size must be positive")
        cache = nullcontext()
        if cuda_graphs:
            from fast_prior import FastPrior

            cache = closing(FastPrior(self.model, self.prior))
        # Overlap CPU scoring for one file with the next file's GPU search.
        # Keep at most one outstanding score and preserve input order.
        with cache as accelerated, ThreadPoolExecutor(max_workers=1) as cpu:
            pending = None
            for start in range(0, len(paths), group_size):
                group = deque()
                for path in paths[start:start + group_size]:
                    pcm = load_audio(path)
                    group.append((pcm, self.encode(pcm)))
                with release_encoder(self.model, "cuda"):
                    while group:
                        pcm, data = group.popleft()
                        choices = self.decode(data, accelerated)
                        del data
                        if pending is not None:
                            yield pending.result()
                        pending = cpu.submit(selector.choose, choices, pcm)
                    if start + group_size >= len(paths) and pending is not None:
                        # The final transcript needn't wait for the encoder to return to the GPU.
                        yield pending.result()


def one_gpu(args, paths):
    torch.set_num_threads(args.threads)
    selector = Selector(args.weights_dir, args.threads)
    search = Search(args.base, selector.cfg, shared_prefix=args.shared_prefix)
    yield from search.transcribe(paths, selector, args.group_size, cuda_graphs=args.cuda_graphs)


def _worker(args, rank, sender):
    with sender:
        torch.cuda.set_device(rank)
        paths = args.audio[rank::args.gpus]
        for index, row in enumerate(one_gpu(args, paths)):
            sender.send((rank + index * args.gpus, row))


def parallel(args, worker=_worker):
    """Keep one private model per GPU and read each bounded pipe in input order."""
    ctx = multiprocessing.get_context("spawn")
    children = []
    try:
        for rank in range(args.gpus):
            output, sender = ctx.Pipe(duplex=False)
            with sender:
                proc = ctx.Process(target=worker, args=(args, rank, sender))
                proc.start()
                children.append((proc, output))
        for index in range(len(args.audio)):
            rank = index % args.gpus
            proc, output = children[rank]
            try:
                received, row = output.recv()
            except EOFError as exc:
                raise RuntimeError(f"GPU {rank} stopped before delivering recording {index + 1}") from exc
            if received != index:
                raise RuntimeError(f"Unexpected result order from GPU {rank}")
            yield row
        for rank, (proc, _) in enumerate(children):
            proc.join()
            if proc.exitcode:
                raise RuntimeError(f"GPU {rank} worker exited {proc.exitcode}")
    finally:
        for proc, output in children:
            output.close()
            if proc.is_alive():
                proc.terminate()
            proc.join()
            proc.close()


def emit(index: int, row: dict, as_json: bool) -> None:
    """Flag the same repetition pattern as the evaluation, leaving text intact."""
    warning = repeats(row["text"]) >= 5
    if as_json:
        print(json.dumps({**row, "repeated_phrase": warning}, ensure_ascii=False), flush=True)
    else:
        if warning:
            print(f"Check recording {index}. The same four words occurred at least five times.",
                  file=sys.stderr, flush=True)
        print(row["text"], flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("data/raw/omni-hf"))
    p.add_argument("--weights-dir", type=Path, default=Path("data/selector"))
    p.add_argument("--threads", type=int, default=4, help="CPU scoring threads per GPU")
    p.add_argument("--gpus", type=int, default=1, help="First N visible GPUs, one model per GPU")
    p.add_argument("--group-size", type=int, default=16, help="Files encoded before each GPU offload")
    p.add_argument("--shared-prefix", action="store_true", help="Use the slower original cache for lower memory use")
    p.add_argument("--cuda-graphs", action="store_true",
                   help="Capture character-model steps once per length. Best for batches on the pinned CUDA stack")
    p.add_argument("--json", action="store_true")
    p.add_argument("audio", nargs="+", type=Path)
    args = p.parse_args(argv)
    if min(args.threads, args.group_size, args.gpus) <= 0:
        p.error("--threads, --group-size and --gpus must be positive")
    if args.gpus > min(len(args.audio), torch.cuda.device_count()):
        p.error("Use at most one GPU per recording and check CUDA_VISIBLE_DEVICES")
    os.environ["HF_HUB_OFFLINE"] = "1"
    with closing(parallel(args) if args.gpus > 1 else one_gpu(args, args.audio)) as rows:
        for index, row in enumerate(rows, 1):
            emit(index, row, args.json)


if __name__ == "__main__":
    main()
