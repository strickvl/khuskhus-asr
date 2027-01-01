"""Portable CPU rescoring for the file recognizer. No network or GPU."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from nepali import normalize, training_text


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Rescorer:
    def __init__(self, path: Path, model: Path, threads: int):
        cfg = json.loads((path / "config.json").read_text())
        if sha256(model) != cfg["asr_sha256"]:
            raise ValueError("Rescorer settings do not match this acoustic model")
        # Pilot bundles predate the ONNX digest. New bundles bind all three files.
        if "lm_sha256" in cfg and sha256(path / "lm.onnx") != cfg["lm_sha256"]:
            raise ValueError("Incorrect rescoring language model")
        if "lm_sha256" in cfg and sha256(path / "bpe.model") != cfg["bpe_sha256"]:
            raise ValueError("Incorrect rescoring tokenizer")
        self.fusion = []
        if "fusion" in cfg:
            trigram = path / "trigram.bin"
            settings = cfg["fusion"]
            if sha256(trigram) != settings["sha256"]:
                raise ValueError("Incorrect trigram model")
            self.fusion = ["--fusion", str(trigram), str(settings["scale"]), str(settings["bonus"])]
        import onnxruntime as ort
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(path / "bpe.model"))
        if "lm_sha256" not in cfg and hashlib.sha256(self.sp.serialized_model_proto()).hexdigest() != cfg["bpe_sha256"]:
            raise ValueError("Incorrect rescoring tokenizer")
        self.beam, self.k = cfg["beam"], cfg["k"]
        self.scale, self.bonus = cfg["scale"], cfg["bonus"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path / "lm.onnx"), opts, providers=["CPUExecutionProvider"])

    def scores(self, texts: list[str]) -> np.ndarray:
        pieces = self.sp.encode([training_text(t) for t in texts], add_bos=True, add_eos=True, num_threads=1)
        n = len(pieces)
        output = np.zeros((n, 2))
        # Bound memory for long files. Score each continuation with 64 preceding pieces.
        for start in range(0, max(map(len, pieces))-1, 256):
            lo = max(0, start-64)
            windows = [p[lo:start+257] for p in pieces]
            x = np.zeros((n, max(map(len, windows))), dtype=np.int64)
            for i, win in enumerate(windows):
                x[i, :len(win)] = win
            values = self.session.run(["scores"], {"ids": x[:, :-1], "targets": x[:, 1:]})[0]
            valid = x[:, 1:] != 0
            valid[:, :start-lo] = False
            output[:, 0] += (values * valid).sum(1)
            output[:, 1] += valid.sum(1)
        return output

    def choose(self, candidates: list[dict]) -> str:
        unique = {}
        for c in candidates:
            unique.setdefault(normalize(c["text"]), c)
        texts = [c["text"] for c in unique.values()]
        base = np.asarray([c["score"] for c in unique.values()])
        lm = self.scores(texts)
        scores = base + self.scale * (lm[:, 0] + self.bonus * lm[:, 1])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite recognition score")
        return texts[np.argmax(scores)]
