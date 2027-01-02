"""Use a frozen Nepali RoBERTa to score complete choices one masked piece at a time."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from nepali import training_text
from rescore import sha256
from selector_features import ROOT, complete, verified_inputs
from view_pool import verify_pool

REVISION = "d51e126737ef2f99c1eea7ef2a59567d3f99f05b"
MODEL = Path("data/selector/roberta-base-ne")
FILES = {
    "config.json": "18db4b8617a41a6f094ee7c3c0a6257d8466e4dc152e12fec76af2b3093b488c",
    "vocab.json": "2ea4f3caa2f0298f4965505e81fdd394916e5f1b3f9ee6efdfb31f0cfb95ddf7",
    "merges.txt": "8931d13cc3906afb925de41e6b2e79244b6c44d35a47890e720a929f9bac34b5",
    "model.safetensors": "83c52154f7554668e59ecdacc214a308d56e48a6498149de0d4391b6cfd5ea39",
}
NAMES = ["mlm_logp", "mlm_pieces", "mlm_rate", "mlm_worst", "mlm_tail", "mlm_bad"]


def load_model(device):
    from transformers import RobertaForMaskedLM, RobertaTokenizer

    if any(sha256(MODEL / name) != expected for name, expected in FILES.items()):
        raise ValueError("Check amitness/roberta-base-ne files at " + REVISION)
    tok = RobertaTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    if (tok.encode("तिमीलाई कस्तो छ") != [0, 274, 269, 273, 277, 272, 264, 319, 525, 265, 274, 271, 306, 2]
            or tok.mask_token_id != 4 or tok.pad_token_id != 1):
        raise ValueError("Unexpected tokenizer")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = RobertaForMaskedLM.from_pretrained(str(MODEL), local_files_only=True,
                                                 use_safetensors=True, dtype=dtype)
    return model.eval().to(device), tok


def aggregate(logp: np.ndarray) -> list:
    if not len(logp):
        return [0.] * len(NAMES)
    return [float(logp.sum()), len(logp), float(logp.mean()), float(logp.min()),
            float(np.sort(logp)[:3].sum()), int((logp < -5).sum())]


@torch.inference_mode()
def score_batch(model, tok, pieces: list[list[int]], batch: int, check: bool = False) -> list:
    """Pool masks of near-equal length. Exclude both special tokens and all padding."""
    device = model.device
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in pieces], batch_first=True,
                                         padding_value=tok.pad_token_id).to(device)
    keep = ids.ne(tok.pad_token_id)
    rows, cols = (keep & ids.ne(tok.bos_token_id) & ids.ne(tok.eos_token_id)).nonzero(as_tuple=True)
    values = torch.zeros_like(ids, dtype=torch.float)
    for r, c in zip(rows.split(batch), cols.split(batch), strict=True):
        if not len(r):
            continue
        x = ids[r]
        i = torch.arange(len(r), device=device)
        x[i, c] = tok.mask_token_id
        # A full [masks, length, vocabulary] activation would dominate memory.
        hidden = model.roberta(input_ids=x, attention_mask=keep[r]).last_hidden_state
        logits = model.lm_head(hidden[i, c]).float()
        lp = logits.log_softmax(-1)[i, ids[r, c]]
        if check:
            length = int(keep[r[0]].sum())
            single = model(input_ids=x[:1, :length]).logits[0, c[0]].float()
            torch.testing.assert_close(lp[0], single.log_softmax(-1)[ids[r[0], c[0]]],
                                       atol=0.035, rtol=0.01)
            check = False
        values[r, c] = lp
    scores = values.cpu().numpy()
    return [aggregate(row[1:len(seq)-1]) for row, seq in zip(scores, pieces, strict=True)]


def features(model, tok, texts: list[str], batch: int, check: bool) -> list:
    if not texts:
        return []
    ids = tok(texts, add_special_tokens=True)["input_ids"]
    if any(len(x) > 512 or x[0] != tok.bos_token_id or x[-1] != tok.eos_token_id for x in ids):
        raise ValueError("Invalid RoBERTa input length or special tokens")
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    result = [None] * len(ids)
    start = time.monotonic()
    for j in range(0, len(order), 64):
        group = order[j:j + 64]
        scores = score_batch(model, tok, [ids[i] for i in group], batch, check and j == 0)
        for i, s in zip(group, scores, strict=True):
            result[i] = s
        if j % 1024 == 0:
            print(j + len(group), "of", len(order), f"{time.monotonic()-start:.1f}s", flush=True)
    return result


def extract(args) -> None:
    start = time.monotonic()
    settings = ROOT / "settings.json"
    lock = json.loads(Path("results/selection.json").read_text())
    if sha256(settings) != lock["files"][str(settings)]["sha256"]:
        raise ValueError("Frozen search configuration changed")
    cfg = json.loads(settings.read_text())
    _, pools = verified_inputs(args.manifest, args.nbest, cfg)
    texts = []
    for row in pools:
        verify_pool(row["nbest"], cfg["beam"])
        texts.append([training_text(t) for t in complete(row["nbest"])])
    model, tok = load_model(args.device)
    values = features(model, tok, [t for group in texts for t in group], args.batch, args.check_batch)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    with out.with_suffix(".tmp").open("w") as f:
        for row, group in zip(pools, texts, strict=True):
            block = values[offset:offset+len(group)]
            f.write(json.dumps({"id": row["id"], "features": block}, allow_nan=False) + "\n")
            offset += len(group)
    if offset != len(values):
        raise ValueError("Wrong number of masked scores")
    out.with_suffix(".tmp").replace(out)
    meta = {"names": NAMES, "manifest_sha256": sha256(args.manifest), "nbest_sha256": sha256(args.nbest),
            "features_sha256": sha256(out), "model_sha256": FILES["model.safetensors"],
            "revision": REVISION, "source_sha256": sha256(Path(__file__)), "batch": args.batch,
            "dtype": str(model.dtype)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out, len(pools), f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--nbest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--check-batch", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.out.resolve().is_relative_to(Path("data/selector").resolve()):
        p.error("Choose an output under data/selector/")
    extract(args)
