"""Use the separately built CPU runtime for one recording or an ordered batch."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import chain, islice, pairwise
from pathlib import Path
from queue import SimpleQueue

from build_fast import OUTPUT, PATCHES
from cpu_cli import check_runtime, cli_errors, read_recording

with cli_errors(__name__):
    from transcribe import (
        Recognizer,
        decode,
        decode_at_pauses,
        options,
        pause_boundaries,
        runtime,
    )


def binary_path(variant: str, rescore: bool) -> Path:
    return OUTPUT / variant / ("nbest" if rescore else "tinyasr-eval")


@contextmanager
def fast_runtime(args: argparse.Namespace) -> Iterator[Recognizer]:
    args = argparse.Namespace(**vars(args))
    args.bin = args.bin or binary_path(args.variant, bool(args.rescore))
    if not args.bin.is_file():
        raise FileNotFoundError(
            f"Missing {args.bin}. Run python scripts/build_fast.py --variant {args.variant}"
        )
    args.bin = args.bin.absolute()
    with runtime(args) as rec:
        if args.rescore and not args.stock_rescore:
            from fast_rescore import PrefixChooser

            rec.rescorer = PrefixChooser(rec.rescorer, args.rescore, args.threads)
            if rec.rescorer.disabled_reason:
                print(f"Using original rescorer. {rec.rescorer.disabled_reason}", file=sys.stderr)
        yield rec


@contextmanager
def extra_decoder(first: Recognizer) -> Iterator[Recognizer]:
    # The first context keeps the uncompressed model alive. Each Rust process
    # has its own decoder and pipes. ONNX sessions accept concurrent run calls.
    with subprocess.Popen(first.process.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            yield replace(first, process=proc)
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"Decoder exited {proc.returncode}")


@contextmanager
def workers(args: argparse.Namespace, jobs: int) -> Iterator[list[Recognizer]]:
    if jobs <= 0:
        raise ValueError("Use a positive job count")
    with ExitStack() as stack:
        first = stack.enter_context(fast_runtime(args))
        yield [first, *(stack.enter_context(extra_decoder(first)) for _ in range(jobs - 1))]


def transcribe(
    decoders: Sequence[Recognizer], paths: Sequence[Path], detector=None, *, keep_first_pass: bool = False,
) -> Iterator[dict]:
    """Keep one request per decoder in flight and print results in input order."""
    if not decoders:
        raise ValueError("At least one decoder is required")

    def run(rec, path):
        pcm = read_recording(path)
        if rec.mode == "draft":
            from transcribe_live import replay

            return replay(rec, pcm)
        if detector is not None:
            return decode_at_pauses(rec, pcm, detector)
        return decode(rec, pcm, keep_first_pass=keep_first_pass)

    yield from _ordered(decoders, paths, run)


def _ordered(decoders, items, run) -> Iterator[dict]:
    """Keep the original order while bounding the number of pending requests."""
    if len(decoders) == 1:
        for item in items:
            yield run(decoders[0], item)
        return

    free = SimpleQueue()
    for decoder in decoders:
        free.put(decoder)

    def process(item):
        rec = free.get()
        try:
            return run(rec, item)
        finally:
            free.put(rec)

    # Bound reordering memory when a long first recording finishes last.
    with ThreadPoolExecutor(max_workers=len(decoders)) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(process, item))
            if len(pending) == 2 * len(decoders):
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def parallel_segments(args: argparse.Namespace, path: Path, detector) -> dict:
    """Decode independent turns from one recording, at exactly the usual cuts."""
    pcm = read_recording(path)
    started = time.perf_counter()
    bounds = chain([0], pause_boundaries(pcm, detector), [len(pcm)])
    pieces = (pcm[a:b] for a, b in pairwise(bounds))
    # Avoid loading extra model copies if there are fewer pauses than workers.
    initial = list(islice(pieces, args.jobs))
    texts = []
    rescore_s = 0.0
    with workers(args, len(initial)) as pool:
        for row in _ordered(pool, chain(initial, pieces), decode):
            texts.append(row["text"])
            rescore_s += row.get("rescore_s", 0.0)
    output = {"text": " ".join(t for t in texts if t), "mode": "file",
              "audio_s": len(pcm) / 16000, "segment_count": len(texts),
              "elapsed_s": time.perf_counter() - started}
    if args.rescore:
        output["rescore_s"] = rescore_s
    return output


def results(args, detector) -> Iterator[dict]:
    if detector is not None and len(args.audio) == 1 and args.jobs > 1:
        yield parallel_segments(args, args.audio[0], detector)
        return
    with workers(args, min(args.jobs, len(args.audio))) as pool:
        yield from transcribe(pool, args.audio, detector)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--variant", choices=PATCHES, default="native", help="Build selected by build_fast.py")
    p.add_argument("--stock-rescore", action="store_true", help="Turn off shared-prefix rescoring")
    p.add_argument("--jobs", type=int, default=1,
                   help="Files in parallel, or segments for one file with --split-on-pauses. Each uses --threads")
    p.add_argument("--split-on-pauses", action="store_true", help="Split file search at long pauses")
    p.add_argument("--json", action="store_true")
    p.add_argument("audio", nargs="+", type=Path)
    args = p.parse_args(argv)
    if args.jobs <= 0 or args.threads <= 0:
        p.error("--jobs and --threads must be positive")
    if args.mode == "stream" and (args.rescore or args.split_on_pauses):
        p.error("Rescoring and splitting on pauses require file mode")
    args.bin = args.bin or binary_path(args.variant, bool(args.rescore))
    check_runtime(args.model, args.vad, args.bin, args.rescore)
    detector = None
    if args.split_on_pauses:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        try:
            detector = ort.InferenceSession(str(args.vad), opts, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ValueError(f"Cannot load voice detector {args.vad}. {exc}") from exc
    for row in results(args, detector):
        print(json.dumps(row, ensure_ascii=False) if args.json else row["text"], flush=True)


if __name__ == "__main__":
    with cli_errors(__name__):
        main()
