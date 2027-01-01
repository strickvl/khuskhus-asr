"""Use training activations to compensate INT4 rounding error in the speech encoder."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from int4 import quantize
from partition import MAN, holdout_hashes, rows

GROUP = 64
DAMPING = 0.1


def training_files(cuts: Path, tokenizer: Path, count: int = 192) -> list[Path]:
    """Select whole training clips by path hash, independently of labels or predictions."""
    audit = json.loads((cuts / "audit.json").read_text())
    if audit["tokenizer_sha256"] != hashlib.sha256(tokenizer.read_bytes()).hexdigest():
        raise ValueError("Calibration cuts have a different tokenizer")
    if audit["holdouts"] != holdout_hashes():
        raise ValueError("Require training cuts screened against every holdout")
    train = {r["id"]: r["audio"] for r in rows(MAN / "train_fleurs.jsonl")}
    with gzip.open(cuts / "fleurs.jsonl.gz", "rt") as source:
        items = [json.loads(line) for line in source]
    ids = sorted(r["id"] for r in items)
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != audit["data"]["fleurs"]["id_hash"]:
        raise ValueError("FLEURS training IDs differ from the audited set")
    paths = []
    for r in items:
        source, = r["recording"]["sources"]
        path = source["source"]
        if (train.get(r["id"]) != path or r["start"] != 0
                or Path(path).parent != Path("data/audio/fleurs/train")):
            raise ValueError("Expected complete training recordings")
        paths.append(path)
    if len(set(paths)) != len(paths) or not 1 <= count <= len(paths):
        raise ValueError("Need distinct training recordings for calibration")
    return [Path(p) for p in sorted(paths, key=lambda p: hashlib.sha256(p.encode()).digest())[:count]]


def collect(model, paths: list[Path]) -> dict:
    import torch
    from lhotse import Fbank, FbankConfig

    moments = {}
    hooks = []

    def record(name, dim):
        def accumulate(module, inputs):
            x = inputs[0].reshape(-1, dim)
            if name not in moments:
                moments[name] = torch.zeros(dim, dim, device=x.device)
            moments[name].addmm_(x.T, x)
        return accumulate

    try:
        # Only the encoder's eligible matrices use 4-bit groups in the pinned exporter.
        for module_name, module in model.named_modules():
            name = module_name + ".weight"
            w = module._parameters.get("weight")
            if (w is not None and w.ndim == 2 and name.startswith("encoder.")
                    and not name.endswith((".proj.weight", ".rel_pos.weight"))
                    and w.shape[1] % GROUP == 0 and w.shape[0] >= 64):
                hooks.append(module.register_forward_pre_hook(record(name, w.shape[1])))
        fbank = Fbank(FbankConfig(num_mel_bins=80))
        for path in paths:
            audio, sr = sf.read(path, dtype="float32")
            if sr != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
                raise ValueError("Expected finite 16 kHz mono training audio")
            frames = torch.tensor(fbank.extract(audio[None], sr), device="cuda")
            model.forward_encoder(frames[None], torch.tensor([len(frames)], device=frames.device))
        if not hooks or len(moments) != len(hooks):
            raise ValueError("Missing encoder activations")
    finally:
        for hook in hooks:
            hook.remove()
    return moments


def compensate(weights, moment) -> tuple[bytes, bytes]:
    """Apply GPTQ-style column compensation, retaining the better solution per output."""
    import torch

    if (weights.ndim != 2 or weights.shape[1] % GROUP or moment.shape != (weights.shape[1],) * 2
            or not torch.isfinite(moment).all() or moment.diag().mean() <= 0):
        raise ValueError("Invalid input second moment for INT4 compensation")
    # Use the scales passed to the runtime, including rounding to FP16.
    _, raw = quantize(weights.cpu().numpy(), GROUP)
    scales = np.frombuffer(raw, dtype="<f2").astype("float32").reshape(len(weights), -1)
    scales = torch.tensor(scales, device=weights.device).clamp(min=1e-10)
    fitted = (weights.reshape(len(weights), -1, GROUP) / scales[:, :, None]).round().clamp(-7, 7)
    h = moment / moment.diag().mean()
    h.diagonal().add_(DAMPING)
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    remaining = weights.clone()
    codes = torch.empty_like(weights)
    for start in range(0, weights.shape[1], GROUP):
        end = start + GROUP
        block = remaining[:, start:end].clone()
        residuals = torch.empty_like(block)
        scale = scales[:, start // GROUP]
        for offset in range(GROUP):
            i = start + offset
            column = block[:, offset]
            current = (column / scale).round().clamp(-7, 7)
            codes[:, i] = current
            residual = (column - current * scale) / inverse[i, i]
            residuals[:, offset] = residual
            block[:, offset:].addcmul_(residual[:, None], inverse[i, i:end], value=-1.)
        if end < weights.shape[1]:
            remaining[:, end:] -= residuals @ inverse[start:end, end:]

    def cost(q):
        diff = weights - (q.reshape_as(fitted) * scales[:, :, None]).reshape_as(weights)
        return ((diff @ h) * diff).sum(-1)

    selected = torch.where((cost(codes) < cost(fitted))[:, None], codes, fitted.reshape_as(weights))
    nibbles = (selected.cpu().numpy().reshape(-1) + 8).astype("uint8")
    return (nibbles[::2] | (nibbles[1::2] << 4)).tobytes(), raw


def key(array: np.ndarray) -> str:
    # The upstream packing callback receives arrays without their state-dict keys.
    return hashlib.sha256(array.tobytes()).hexdigest()


def calibrate(state: dict, cuts: Path, tok_dir: Path) -> dict:
    import sentencepiece as spm
    import torch
    from train_nepali import build_model, setup_env

    tokenizer = tok_dir / "ne/tokenizer.model"
    paths = training_files(cuts, tokenizer)
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    setup_env(tok_dir, "ne", sp.get_piece_size())
    import v5tok

    tok = v5tok.Tokenizer(str(tok_dir))
    torch.set_num_threads(2)
    torch.manual_seed(246)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = build_model(Path("configs/zapformer_ne.json"), tok.vocab_size, torch.device("cuda"))
    model.load_state_dict(state)
    model.eval()
    model.encoder.chunk_size = [16]
    model.encoder.left_context_frames = [128]
    model._v5_lang = torch.zeros(1, device="cuda", dtype=torch.long)
    with torch.no_grad():
        moments = collect(model, paths)
        params = model.state_dict()
        packed = {}
        for name, moment in moments.items():
            w = params[name]
            digest = key(w.cpu().numpy())
            if digest in packed:
                raise ValueError("Ambiguous INT4 weight mapping")
            packed[digest] = compensate(w, moment)
    print(f"Calibrated {len(packed)} matrices with {len(paths)} FLEURS training recordings")
    return packed
