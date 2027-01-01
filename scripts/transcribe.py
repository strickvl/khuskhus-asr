#!/usr/bin/env python3
"""Transcribe local files with the Rust TinyASR runtime or replay the live session."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import struct
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    from rescore import Rescorer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/khuskhus-ne.tzf.gz"
DEFAULT_BIN = ROOT / "tools/tinyasr-eval/target/release/tinyasr-eval"
NBEST_BIN = ROOT / "tools/nbest/target/release/nbest"
DEFAULT_VAD = ROOT / "upstream/tinyasr/models/silero_vad.onnx"


def load_audio(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Expected a local recording at {path}")
    if path.suffix.lower() in {".wav", ".flac"}:
        with sf.SoundFile(path) as audio:
            if audio.samplerate == 16000 and audio.channels == 1:
                pcm = audio.read(dtype="float32")
            else:
                # Downmix and resample in blocks so a long stereo recording never
                # needs a full copy in memory at the original rate.
                converter = None
                if audio.samplerate != 16000:
                    import soxr
                    converter = soxr.ResampleStream(audio.samplerate, 16000, 1)
                chunks = []
                for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
                    mono = block.mean(axis=1)
                    chunks.append(converter.resample_chunk(mono) if converter else mono)
                if converter:
                    chunks.append(converter.resample_chunk(np.empty(0, np.float32), last=True))
                pcm = np.concatenate(chunks) if chunks else np.array([])
    else:
        import av
        # A local media container can itself reference network resources.
        with av.open(str(path.absolute()), options={"protocol_whitelist": "file"}) as container:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            chunks = [out.to_ndarray().reshape(-1) for frame in container.decode(audio=0)
                      for out in resampler.resample(frame)]
            chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]
        pcm = np.concatenate(chunks) if chunks else np.array([])
    if not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError(f"No valid samples in {path}")
    return np.ascontiguousarray(pcm, dtype="<f4")


@dataclass
class Recognizer:
    process: subprocess.Popen
    rescorer: Rescorer | None
    beam: int
    mode: str = "file"


def validate_result(result: dict, mode: str, samples: int) -> None:
    # Older file-only runners accepted extra arguments and omitted the mode.
    if result.get("mode", "file") != mode:
        raise ValueError(f"TinyASR returned the wrong mode for {mode} recognition. Rebuild the runtime.")
    if (not isinstance(result.get("text"), str)
            or not math.isclose(result["audio_s"], samples / 16000, abs_tol=.0001)
            or not math.isfinite(result["elapsed_s"]) or result["elapsed_s"] <= 0):
        raise ValueError("Invalid runtime output")
    if mode == "stream":
        chunk_ms = result.get("chunk_ms", 0)
        partials = result.get("partial_count", -1)
        first = result.get("first_partial_audio_s")
        if (result.get("final_pass") != "redecoded" or chunk_ms <= 0
                or result.get("chunks") != math.ceil(samples / (16 * chunk_ms))
                or not 0 <= result.get("tail_partial_count", -1) <= partials
                or "first_partial_audio_s" not in result
                or (first is None) != (partials == 0)
                or (first is not None and not 0 < first <= samples / 16000 + .0001)):
            raise ValueError("Invalid streaming diagnostics")


def decode(rec: Recognizer, pcm: np.ndarray, *, keep_first_pass: bool = False) -> dict:
    proc = rec.process
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(struct.pack("<I", len(pcm)))
    proc.stdin.write(memoryview(pcm).cast("B"))
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"TinyASR terminated before returning a result ({proc.poll()})")
    result = json.loads(line)
    if rec.rescorer:
        first = result["hyp"]
        if not result["nbest"] or result["nbest"][0]["text"] != first:
            raise ValueError("Beam transcript differs from the first candidate")
        start = time.perf_counter()
        text = rec.rescorer.choose(result["nbest"])
        extra = time.perf_counter() - start
        result = {"audio_s": result["audio_s"], "text": text, "mode": "file",
                  "elapsed_s": result["elapsed_s"] + extra, "rescore_s": extra}
        if keep_first_pass:
            result["beam_hyp"] = first
    validate_result(result, rec.mode, len(pcm))
    return result


def pause_boundaries(pcm: np.ndarray, detector) -> Iterator[int]:
    """Split only between two stretches of speech. Leave all samples in the audio."""
    # Silero takes a 32 ms frame and the last 64 samples of the previous frame.
    state = np.zeros((2, 1, 128), dtype=np.float32)
    window = np.zeros((1, 64 + 512), dtype=np.float32)
    rate = np.array(16000, dtype=np.int64)
    heard_speech = False
    quiet = 0
    for start in range(0, len(pcm) - 511, 512):
        window[0, 64:] = pcm[start:start + 512]
        probability, state = detector.run(None, {"input": window, "state": state, "sr": rate})
        window[0, :64] = window[0, -64:]
        value = probability.item()
        if not 0 <= value <= 1:
            raise ValueError("Invalid voice detector probability")
        if value <= 0.25:
            quiet += 1
            continue
        if heard_speech and quiet >= 25:  # Midpoint of a pause of at least 800 ms.
            yield start - quiet * 512 // 2
        quiet = 0
        heard_speech = True


def decode_at_pauses(rec: Recognizer, pcm: np.ndarray, detector) -> dict:
    """Give each stretch of speech an independent search and rescoring budget."""
    if rec.mode != "file":
        raise ValueError("Pause splitting needs a complete file")
    started = time.perf_counter()
    previous = 0
    texts = []
    rescore_s = 0.0
    for end in chain(pause_boundaries(pcm, detector), [len(pcm)]):
        result = decode(rec, pcm[previous:end])
        texts.append(result["text"])
        rescore_s += result.get("rescore_s", 0.0)
        previous = end
    output = {"text": " ".join(t for t in texts if t), "mode": "file",
              "audio_s": len(pcm) / 16000, "segment_count": len(texts),
              "elapsed_s": time.perf_counter() - started}
    if rec.rescorer:
        output["rescore_s"] = rescore_s
    return output


@contextmanager
def runtime(args: argparse.Namespace) -> Iterator[Recognizer]:
    if (args.beam is not None and args.beam <= 0) or args.threads <= 0:
        raise ValueError("Beam and thread count must be positive")
    lm = None
    if args.rescore:
        if args.mode != "file":
            raise ValueError("Offline rescoring needs complete recordings")
        from rescore import Rescorer

        lm = Rescorer(args.rescore, args.model, args.threads)
        if args.beam is not None and args.beam != lm.beam:
            raise ValueError("Use the beam width calibrated with this rescorer")
    beam = lm.beam if lm else args.beam or 4
    with tempfile.TemporaryDirectory() as work:
        model = args.model
        if model.suffix == ".gz":
            model = Path(work) / "model.tzf"
            with gzip.open(args.model, "rb") as src, model.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        binary = args.bin or (NBEST_BIN if lm else DEFAULT_BIN)
        cmd = [str(binary), str(model), str(args.vad), "ne", str(beam)]
        if lm:
            cmd.extend([str(lm.k), str(args.threads), *lm.fusion, "--pcm"])
        else:
            cmd.extend([str(args.threads), "0", args.mode])
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                yield Recognizer(proc, lm, beam, args.mode)
            finally:
                proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"tinyasr-eval exited {proc.returncode}")


def options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--beam", type=int, help="Defaults to 4, or the calibrated beam with --rescore")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bin", type=Path)
    p.add_argument("--rescore", type=Path, help="Optional offline language model directory")
    p.add_argument("--vad", type=Path, default=DEFAULT_VAD)
    p.add_argument("--mode", choices=["file", "stream"], default="file")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--json", action="store_true")
    p.add_argument("--split-on-pauses", action="store_true",
                   help="Decode both sides of long pauses independently in file mode. Needs setup.sh nbest.")
    args = p.parse_args()
    detector = None
    if args.split_on_pauses:
        if args.mode != "file":
            p.error("--split-on-pauses requires file mode")
        try:
            import onnxruntime as ort
        except ModuleNotFoundError:
            p.error("--split-on-pauses needs ONNX Runtime. Run bash scripts/setup.sh nbest")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        detector = ort.InferenceSession(str(args.vad), opts, providers=["CPUExecutionProvider"])
    with runtime(args) as proc:
        for path in args.audio:
            pcm = load_audio(path)
            row = decode_at_pauses(proc, pcm, detector) if detector is not None else decode(proc, pcm)
            print(json.dumps(row, ensure_ascii=False) if args.json else row["text"])


if __name__ == "__main__":
    main()
