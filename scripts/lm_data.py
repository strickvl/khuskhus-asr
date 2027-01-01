"""Train a small text tokenizer and store a compact ragged array for the optional file rescoring model."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm


def build(src: Path, dest: Path, vocab: int = 4096, workers: int = 8, *, character=False, limit=None):
    expected = json.loads((src.parent / "filter.json").read_text())
    with src.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected["output_sha256"]:
            raise ValueError("Text does not match the recorded overlap filter")
    dest.mkdir(exist_ok=True, parents=True)
    prefix = dest / "bpe"
    if not prefix.with_suffix(".model").exists():
        spm.SentencePieceTrainer.Train(
            input=str(src), model_prefix=str(prefix), vocab_size=vocab,
            model_type="char" if character else "bpe", character_coverage=1.0, split_digits=True,
            hard_vocab_limit=not character, add_dummy_prefix=not character,
            normalization_rule_name="identity", num_threads=workers,
            input_sentence_size=500000, shuffle_input_sentence=True,
            max_sentence_length=2048, train_extremely_large_corpus=True,
            pad_id=0, bos_id=1, eos_id=2, unk_id=3,
        )
    sp = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))
    if (not character and sp.vocab_size() != vocab) or sp.vocab_size() >= 65536:
        raise ValueError("Unexpected vocabulary size")
    if character and sp.encode("क ख", out_type=str) != ["क", "▁", "ख"]:
        raise ValueError("Expected one character per token and no initial space")
    end = [0]
    with src.open() as f, (dest / "tokens.tmp").open("wb") as out:
        iterator = itertools.islice(f, limit)
        while lines := list(itertools.islice(iterator, 16384)):
            seqs = sp.encode([s.rstrip() for s in lines], add_bos=True, add_eos=True, num_threads=workers)
            keep = [s for s in seqs if len(s) <= (384 if character else 192) and sp.unk_id() not in s]
            if keep:
                packed = np.fromiter((k for seq in keep for k in seq), dtype=np.uint16)
                packed.tofile(out)
                for seq in keep:
                    end.append(end[-1] + len(seq))
        if end[-1] * 2 != out.tell() or len(end) < 5000:
            raise ValueError("No usable text or corrupt token offsets")
    (dest / "tokens.tmp").replace(dest / "tokens.bin")
    np.save(dest / "bounds.npy", np.array(end, dtype=np.int64))
    print("Encoded", len(end) - 1, "sentences and", end[-1], "tokens", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("data/lm/ne.txt"))
    p.add_argument("--dest", type=Path, default=Path("data/lm/bpe4k"))
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--character", action="store_true", help="Train a character vocabulary for OmniASR fusion")
    p.add_argument("--limit", type=int, help="Limit encoded training sentences after fitting the tokenizer")
    args = p.parse_args()
    build(args.source, args.dest, args.vocab, args.workers, character=args.character, limit=args.limit)
