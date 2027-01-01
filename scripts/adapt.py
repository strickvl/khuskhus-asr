"""Retain TinyASR-ne's original 1,056 global IDs and add 32 code-switch characters."""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import string
import struct
import sys
from pathlib import Path

import sentencepiece as spm
import torch
from make_encoder_init import VOCAB_INDEXED_PREFIXES
from sentencepiece import sentencepiece_model_pb2 as pb

SOURCE = Path("data/raw/tiny-ne")
PT_HASH = "bbc0231f31ccb0c4e7076b6c239949658c7ca65db8dee82d3625b570c9dba2b2"
TZF_HASH = "fc395db25f492385739826d0a018418535eaf18aa17d8deab9b9c9da274b0f31"
EXTRA = string.ascii_lowercase + "ãõáéíó"


def verified(path: Path, expected: str) -> Path:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"{path}: wrong revision")
    return path


def pieces_from_export(path: Path) -> list[str]:
    with gzip.open(path) as src:
        data = src.read()
    if data[:4] != b"TZF7":
        raise ValueError("Expected a TZF7 file")
    # TZF7 stores the global ID table last, as count + length-prefixed UTF-8.
    start = data.rindex(struct.pack("<IH", 1056, 5) + b"<blk>")
    f = io.BytesIO(data[start+4:])
    result = []
    for _ in range(1056):
        size = struct.unpack("<H", f.read(2))[0]
        result.append(f.read(size).decode())
    if f.read() or result[:4] != ["<blk>", "<sos/eos>", "<unk>", "▁"]:
        raise ValueError("Unexpected token layout")
    return result


def make_tokenizer(pieces: list[str], output: Path, extra: str) -> None:
    local = [s[8:-1] if s.startswith("<dup:ne:") else s for s in pieces[32:]] + list(extra)
    if len(set(local)) != len(local) or local[0] != "<unk>":
        raise ValueError("Duplicate or unknown token")
    model = pb.ModelProto()
    spec = model.trainer_spec
    spec.model_type = pb.TrainerSpec.BPE
    spec.vocab_size = len(local)
    spec.character_coverage = 1.0
    spec.split_digits = True
    spec.unk_id = 0
    spec.bos_id = spec.eos_id = spec.pad_id = -1
    spec.user_defined_symbols.extend(local[1:10])
    model.normalizer_spec.name = "identity"
    P = pb.ModelProto.SentencePiece
    # SentencePiece BPE ranks merges by descending score. The export keeps
    # the complete original ID order, but not the original training corpus.
    for i, piece in enumerate(local):
        kind = P.UNKNOWN if i == 0 else P.USER_DEFINED if i < 10 else P.NORMAL
        model.pieces.add(piece=piece, type=kind, score=float(min(0, 10-i)))
    dst = output / "ne/tokenizer.model"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(model.SerializeToString())
    tokenizer = spm.SentencePieceProcessor(model_file=str(dst))
    for example in ["काठमाडौं नेपालको राजधानी हो", "२०८३ साल"] + (["अंग्रेजी gps र भाषा"] if extra else []):
        ids = tokenizer.encode(example)
        if tokenizer.unk_id() in ids or tokenizer.decode(ids) != example:
            raise ValueError("SentencePiece round trip failed")
    sys.path.insert(0, "upstream/tinyasr/train/support")
    os.environ.update(V5_LANGS="ne", V5_TOK_SIZE=str(len(local)), V5_OWN_PIECES="ne", V5_TOK_ALIAS="")
    import v5tok

    tok = v5tok.Tokenizer(str(output))
    if tok.pieces != pieces + list(extra):
        raise ValueError("Reconstructed tokenizer changed the inherited global ID table")
    print(f"Checked all {len(pieces)} original IDs, appended {len(extra)} Latin characters")


def main() -> None:
    pieces = pieces_from_export(verified(SOURCE / "ne.tzf.gz", TZF_HASH))
    make_tokenizer(pieces, Path("data/tok_ne"), EXTRA)
    ckpt = torch.load(verified(SOURCE / "model_fp32.pt", PT_HASH), map_location="cpu", weights_only=True)
    state = ckpt["model"]
    torch.manual_seed(2026)
    changed = []
    for name, value in list(state.items()):
        if not name.startswith(VOCAB_INDEXED_PREFIXES):
            continue
        if value.shape[0] != len(pieces):
            raise ValueError(name)
        # Match the statistics of the learned single-character rows.
        chars = value[-84:]
        shape = (len(EXTRA), *value.shape[1:])
        extra = chars.mean(dim=0) + .25 * chars.std(dim=0) * torch.randn(shape)
        state[name] = torch.cat([value, extra], 0)
        changed.append(name)
    if len(changed) != 7:
        raise ValueError(f"Expected seven vocabulary tensors, got {changed}")
    dst = Path("data/init/ne_plus.pt")
    dst.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(Path("data/tok_ne/ne/tokenizer.model").read_bytes()).hexdigest()
    torch.save({"model": state, "tokenizer_sha256": digest}, dst)
    print(f"{len(state)} tensors, extended {len(changed)} output/embedding matrices or biases")


if __name__ == "__main__":
    main()
