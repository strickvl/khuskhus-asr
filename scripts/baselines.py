"""Decode Nepali manifests with pinned baselines. Run from the repository root.

python scripts/baselines.py --model ngo-v3 data/manifests/test_fleurs.jsonl

Whisper uses transformers 5.27.1. Use a separate omnilingual-asr 0.2.0
environment for OmniASR or onnx-asr[cpu,hub] 0.14.0 for IndicConformer.
All audio backends require soundfile. Kriti imports published hypotheses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RATE = 16_000
WHISPER = {
    "ngo-v3": ("nepalgetonline/ngo-nepali-asr-v3", "d3cf2a1409b50e349a4f9e408fc5d768da2993c2"),
    "himalaya": ("himalaya-ai/whisper-large-v3-turbo", "f67b76d6dbe9b29d7b633886e1e5618be92ba4c7"),
    "slr54-turbo": ("sumanpaudel1997/nepali-asr-whisper-turbo", "00071400f501e001c1610b2921483353933aa14a"),
    "buzz": ("BuzzASR/nepali", "4741c1bb6d270f2a67d8da91ac4df19bc75b777c"),
    "whisper-tiny": ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"),
    "whisper-turbo": ("openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"),
}
KRITI_BASE = (
    "https://raw.githubusercontent.com/Naamche-Labs/kriti-telephony/"
    "7de2cdb55296390d2b6974c966e516eede108994/benchmark/outputs/"
)
KRITI_SHA256 = "3910794be16c048d9915817fe7586b3256d818730475bc9a6713089b9c07e610"
KRITI_PHONE_SHA256 = "fd4af1d593bd67145baa6bc2791ed92cddb79cfe1e36081689befb884a24a264"


def kriti(rows: list[dict], *, neptel: bool = False) -> list[str]:
    if neptel:
        filename, key, digest = "kriti-telephony-v2.beam4.neptel-0.2.json", "seg", KRITI_PHONE_SHA256
    else:
        filename, key, digest = "kriti-telephony-v2.fleurs-ne-test.json", "file", KRITI_SHA256
    with urllib.request.urlopen(KRITI_BASE + filename, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected Kriti v2 prediction file")
    items = json.loads(raw)
    by_file = {r[key]: r["text"] for r in items}
    if len(items) != len(rows) or len(by_file) != len(rows) or {r["filename"] for r in rows} != by_file.keys():
        raise ValueError("Kriti v2 requires the complete FLEURS Nepali or NepTel v0.2 test split")
    return [by_file[r["filename"]] for r in rows]


def load_decoder(name: str, device: str) -> Callable[[list[np.ndarray]], list[str]]:
    if name == "shruti":
        os.environ["CACTUS_TELEMETRY"] = "0"
        from cactus import Whistle
        from cactus.agent import fetch
        from huggingface_hub import snapshot_download

        base = ROOT / "data/raw/shruti"
        snapshot_download("udgamlabs/shruti-nepali", revision="4866313819c08dc58cceacde4696649c9a12c8b8",
                          local_dir=base, allow_patterns=["*.cact", "config.json", "NOTICE", "LICENSE"])
        weights = base / "shruti-nepali.cact"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != "af3bf553a1448a468a376e491eedfaf5f53ee16ed9c6855173baa3d6c21aa7a0":
            raise ValueError("Unexpected Shruti model")
        os.environ["CACTUS_LIB_PATH"] = str(fetch.fetch_library(dest_dir=str(base / "native")))
        recognizer = Whistle(str(weights))
        return lambda audio: [recognizer.transcribe(samples, language="ne")["text"] for samples in audio]

    if name == "ratna":
        import sherpa_onnx

        # Ampixa Labs' Ratna model card prescribes a 0.5 s padded tail.
        base = ROOT / "data/raw/ratna"
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(base / "tokens.txt"), encoder=str(base / "encoder.int8.onnx"),
            decoder=str(base / "decoder.int8.onnx"), joiner=str(base / "joiner.int8.onnx"),
            num_threads=1, sample_rate=RATE, feature_dim=80,
            decoding_method="greedy_search", model_type="zipformer2",
        )

        def ratna(audio: list[np.ndarray]) -> list[str]:
            out = []
            for x in audio:
                stream = rec.create_stream()
                stream.accept_waveform(RATE, x)
                stream.accept_waveform(RATE, [0.0] * (RATE // 2))
                stream.input_finished()
                while rec.is_ready(stream):
                    rec.decode_stream(stream)
                out.append(rec.get_result(stream))
            return out

        return ratna

    if name == "canary-int8":
        import sherpa_onnx

        base = ROOT / "data/raw/canary-int8"
        tokens = base / "tokens.txt"
        # This specific conversion remaps the Nepali token to the English slot.
        if "<|en|> 143" not in tokens.read_text().splitlines():
            raise ValueError("Check Indic Canary language tokens before decoding")
        rec = sherpa_onnx.OfflineRecognizer.from_nemo_canary(
            encoder=str(base / "encoder.int8.onnx"), decoder=str(base / "decoder.int8.onnx"),
            tokens=str(tokens), src_lang="en", tgt_lang="en", num_threads=4,
        )

        def canary(audio: list[np.ndarray]) -> list[str]:
            out = []
            for x in audio:
                stream = rec.create_stream()
                stream.accept_waveform(RATE, x)
                rec.decode_stream(stream)
                out.append(stream.result.text)
            return out

        return canary

    if name == "indic-int8":
        import onnx_asr
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        model = onnx_asr.load_model(
            "OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx",
            revision="5b29dcf7cf27dfc6dbd2e5d2f72583cb9001ddb6",
            quantization="int8", providers=["CPUExecutionProvider"], sess_options=options,
        )
        return lambda audio: list(model.recognize(audio, sample_rate=RATE))

    import torch

    torch.set_num_threads(4)
    if name == "seamless-v2":
        from transformers import SeamlessM4TProcessor, SeamlessM4Tv2ForSpeechToText

        repo, rev = "facebook/seamless-m4t-v2-large", "5f8cc790b19fc3f67a61c105133b20b34e3dcb76"
        processor = SeamlessM4TProcessor.from_pretrained(repo, revision=rev)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
            repo, revision=rev, dtype=dtype, use_safetensors=True,
        ).to(device).eval()

        @torch.inference_mode()
        def seamless(audio: list[np.ndarray]) -> list[str]:
            batch = processor(audio=audio, sampling_rate=RATE, padding=True, return_tensors="pt")
            tokens = model.generate(
                input_features=batch.input_features.to(device, dtype),
                attention_mask=batch.attention_mask.to(device), tgt_lang="npi",
                do_sample=False, num_beams=4, max_new_tokens=384,
            )
            return processor.batch_decode(tokens.cpu(), skip_special_tokens=True)

        return seamless

    if name == "omni-7b-v2":
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        pipeline = ASRInferencePipeline(model_card="omniASR_LLM_7B_v2", device=device)
        return lambda audio: pipeline.transcribe(
            [{"waveform": x, "sample_rate": RATE} for x in audio],
            lang=["nep_Deva"] * len(audio), batch_size=len(audio),
        )

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    repo, rev = WHISPER[name]
    processor = WhisperProcessor.from_pretrained(repo, revision=rev)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    whisper = WhisperForConditionalGeneration.from_pretrained(
        repo, revision=rev, dtype=dtype, use_safetensors=True,
    ).to(device).eval()
    # Whisper 5.27 compares PAD and EOS as scalars. A singleton list in
    # slr54-turbo otherwise strips the only token of an empty prediction.
    eos = whisper.generation_config.eos_token_id
    if isinstance(eos, list) and len(eos) == 1:
        whisper.generation_config.eos_token_id = eos[0]
    # Buzz uses a replacement tokenizer and supplies the prompt in generation_config.
    if name == "buzz":
        prompt = {"no_repeat_ngram_size": 3, "repetition_penalty": 1.2}
    else:
        prompt = {"language": "ne", "task": "transcribe", "max_new_tokens": 440}

    @torch.inference_mode()
    def decode(audio: list[np.ndarray]) -> list[str]:
        inputs = processor(
            audio, sampling_rate=RATE, truncation=False, padding="max_length",
            return_attention_mask=True, return_tensors="pt",
        )
        tokens = whisper.generate(
            input_features=inputs.input_features.to(device, dtype),
            attention_mask=inputs.attention_mask.to(device),
            do_sample=False, num_beams=1, **prompt,
        )
        return processor.batch_decode(tokens.cpu(), skip_special_tokens=True)

    return decode


def windows(rows: list[dict], seconds: int) -> Iterator[tuple[int, np.ndarray]]:
    import numpy as np
    import soundfile as sf

    # Group similar lengths for batched decoding, then restore manifest order.
    for i in sorted(range(len(rows)), key=lambda j: rows[j]["duration"]):
        path = ROOT / rows[i]["audio"]
        audio, rate = sf.read(path, dtype="float32")
        if rate != RATE or audio.ndim != 1 or not len(audio):
            raise ValueError(f"{path}: expected nonempty 16 kHz mono audio")
        # Divide long clips evenly, without overlap, truncation or a tiny final tail.
        n = 1 + (len(audio) - 1) // (seconds * RATE)
        for part in np.array_split(audio, n):
            yield i, part


def transcribe(rows: list[dict], decode: Callable, batch_size: int, seconds: int) -> list[str]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    parts = [[] for _ in rows]
    chunks = windows(rows, seconds)
    while batch := tuple(islice(chunks, batch_size)):
        predictions = decode([audio for _, audio in batch])
        for (i, _), text in zip(batch, predictions, strict=True):
            parts[i].append(text.strip())
    return [" ".join(words).strip() for words in parts]


def save(path: Path, rows: list[dict], hypotheses: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        with tmp.open("w", encoding="utf-8") as f:
            for row, hyp in zip(rows, hypotheses, strict=True):
                f.write(json.dumps({"id": row["id"], "hyp": hyp}, ensure_ascii=False) + "\n")
        tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=[*WHISPER, "kriti-v2", "omni-7b-v2", "seamless-v2",
                                                     "indic-int8", "ratna", "canary-int8", "shruti"])
    p.add_argument("--device", default="cuda", help="Torch device, e.g. cuda:1 or cpu")
    p.add_argument("--batch-size", type=int, help="Defaults to 8 for Whisper, otherwise 1")
    p.add_argument("manifests", type=Path, nargs="+")
    args = p.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        p.error("--batch-size must be positive")
    batch_size = args.batch_size or (8 if args.model in WHISPER else 1)
    decode = None
    for manifest in args.manifests:
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"{manifest}: empty manifest or duplicate IDs")
        if args.model != "kriti-v2" and decode is None:
            decode = load_decoder(args.model, args.device)
        start = time.monotonic()
        if decode is None:
            hypotheses = kriti(rows, neptel=manifest.stem == "test_neptel")
        else:
            seconds = 30 if args.model in WHISPER else 40
            hypotheses = transcribe(rows, decode, batch_size, seconds)
        dst = ROOT / "data/preds" / args.model / f"{manifest.stem}.jsonl"
        save(dst, rows, hypotheses)
        print(f"{dst}: {len(rows)} rows, {hypotheses.count('')} empty, "
              f"{time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
