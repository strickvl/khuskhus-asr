"""Score the same transcript options with the frozen IndicConformer CTC encoder."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from nepali import training_text
from rapidfuzz.distance import Levenshtein
from rescore import sha256
from selector_acoustic import sources
from selector_features import ROOT

REPO = "OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-ne-onnx"
REV = "5b29dcf7cf27dfc6dbd2e5d2f72583cb9001ddb6"
FILES = {
    "model.int8.onnx": "d0ebb2298f49af137296169a9b2e7511e0aae62a780649a941ec7e10d2071513",
    "vocab.txt": "97d1001258ae296946245cc69fc75780273db0b663fc55ccd9a36047ee134ec0",
    "config.json": "4bfb1d53736f8b675b784d6ece61f5b8e7ae73ca2c0ed4c232e9135ac44ab909",
}
NAMES = ["ctc_logp", "ctc_rate", "ctc_we", "ctc_ce", "ctc_joined"]


def load_encoder(threads: int):
    import onnx_asr
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    for name, fingerprint in FILES.items():
        path = Path(hf_hub_download(REPO, name, revision=REV, local_files_only=True))
        if sha256(path) != fingerprint:
            raise ValueError(f"Unexpected IndicConformer asset {name}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return onnx_asr.load_model(REPO, revision=REV, quantization="int8",
                               providers=["CPUExecutionProvider"], sess_options=options)


def decode(adapter, path: str, *, check: bool):
    data, rate = sf.read(path, dtype="float32")
    if rate != 16000 or data.ndim != 1:
        raise ValueError("Expected 16 kHz mono audio")
    # onnx-asr 0.14.0 exposes frame scores before greedy CTC collapse.
    encoder = adapter.asr
    feats = encoder._preprocessor(data[None, :], np.array([len(data)], dtype=np.int64))
    out, lengths = encoder._encode(*feats)
    logp = out[0, :lengths[0]].astype(float)
    if not np.allclose(np.exp(logp).sum(axis=1), 1.) or not np.isfinite(logp).all():
        raise ValueError("Invalid frame probabilities")
    blank = encoder._blank_idx
    vocab = [encoder._vocab[i] for i in range(logp.shape[1])]
    best = logp.argmax(1)
    emitted = (best != blank) & np.r_[True, best[1:] != best[:-1]]
    greedy = "".join(vocab[j] for j in best[emitted]).strip()
    if check and greedy != adapter.recognize(data, sample_rate=rate):
        raise ValueError("Independent CTC collapse disagrees with public decoder")
    return logp, vocab, blank, greedy


def features(logp, vocab, blank, greedy, texts: list[str]):
    from selector_ctc import marginals

    texts = [training_text(t) for t in texts]
    greedy = training_text(greedy)
    # The tokenizer inserts a leading word marker. The loader maps ▁ to a space.
    targets = [(" " + t) if t else "" for t in texts]
    scores = np.asarray(marginals(logp, vocab, targets, blank))
    if scores.shape != (len(texts),) or np.any(scores > .001) or np.isnan(scores).any():
        raise ValueError("Invalid CTC probability")
    neutral = not np.isfinite(scores).all()
    if neutral:
        # A foreign spelling can be unrepresentable. Suppress the likelihood
        # for all contenders, while keeping distances to the greedy transcript.
        scores = np.zeros(len(texts))
    result = []
    for text, value in zip(texts, scores, strict=True):
        result.append([float(value), float(value / max(1, len(text))),
                       Levenshtein.distance(text.split(), greedy.split()),
                       Levenshtein.distance(text, greedy),
                       Levenshtein.distance(text.replace(" ", ""), greedy.replace(" ", ""))])
    return result, neutral


def extract(args):
    start = time.monotonic()
    settings = ROOT / "settings.json"
    lock = json.loads(Path("results/selection.json").read_text())
    if sha256(settings) != lock["files"][str(settings)]["sha256"]:
        raise ValueError("Frozen search configuration changed")
    rows, texts, meta = sources(args.manifest, args.nbest, json.loads(settings.read_text()), lock)
    out = args.out
    if out.exists() or not out.resolve().is_relative_to(Path("data/selector").resolve()):
        raise ValueError("Choose a new feature output under data/selector")
    out.parent.mkdir(parents=True, exist_ok=True)
    adapter = load_encoder(args.threads)
    skipped = 0
    with out.with_suffix(".tmp").open("w") as f:
        for i, row in enumerate(rows, 1):
            scores = decode(adapter, row["audio"], check=i == 1)
            values, neutral = features(*scores, texts[row["id"]])
            skipped += neutral
            f.write(json.dumps({"id": row["id"], "features": values}, allow_nan=False) + "\n")
            if i == 1 or i % 25 == 0:
                print(i, "of", len(rows), f"{time.monotonic()-start:.1f}s", flush=True)
    out.with_suffix(".tmp").replace(out)
    meta.update(names=NAMES, features_sha256=sha256(out), neutral=skipped, revision=REV,
                model_sha256=FILES["model.int8.onnx"], source_sha256=sha256(Path(__file__)),
                ctc_sha256=sha256(Path(__file__).with_name("selector_ctc.py")))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out, len(rows), "neutral likelihood", skipped, f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--nbest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    extract(p.parse_args())
