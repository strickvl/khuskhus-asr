"""Estimate a compact, interpolated trigram model for optional TDT beam search."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import sentencepiece as spm


def encode(src: Path, sp, output: Path, workers: int):
    metadata = json.loads((src.parent / "filter.json").read_text())
    with src.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != metadata["output_sha256"]:
            raise ValueError("Text corpus hash mismatch")
    # On normalized Nepali text only UNK and the word boundary are shared.
    mapping = np.arange(32, 32 + sp.get_piece_size(), dtype=np.uint16)
    if sp.id_to_piece(sp.piece_to_id("▁")) != "▁":
        raise ValueError("Missing word-boundary token")
    mapping[sp.piece_to_id("▁")] = 3
    mapping[sp.unk_id()] = 2
    count = 0
    with src.open() as f, output.with_suffix(".tmp").open("wb") as out:
        while lines := f.readlines(4 * 1024**2):
            seqs = sp.encode([s.strip() for s in lines], num_threads=workers)
            keep = [s for s in seqs if s and sp.unk_id() not in s]
            if keep:
                total = sum(len(s) + 2 for s in keep)
                # Repeated start symbols make the history independent of the preceding line.
                flat = np.fromiter((i for s in keep for i in [-1, -1, *s]), dtype=np.int16, count=total)
                values = mapping[flat]
                values[flat < 0] = 1
                values.tofile(out)
                count += len(keep)
    output.with_suffix(".tmp").replace(output)
    print(f"Encoded {count:,} sentences", flush=True)


def quantize(prob):
    return np.minimum(255, np.rint(-np.log(np.clip(prob, 1e-10, 1)) * 12)).astype(np.uint8)


def count_triples(tokens: np.ndarray, vocab: int, block: int = 16_000_000):
    """Keep a bounded working set even for a memory-mapped multi-billion token corpus."""
    if (not np.issubdtype(tokens.dtype, np.integer) or not 3 <= vocab <= 65535 or block <= 0 or len(tokens) < 3 or
            not (tokens[:2] == 1).all() or tokens.max() >= vocab or tokens.min() < 0):
        raise ValueError("Incompatible token stream or oversized vocabulary")
    wide = vocab**3 > 2**32
    if wide:
        # A dense table for 3,104 symbols would need 119 GB. Sort only the
        # keys that actually occur, using eight bytes per input token.
        observed = np.empty(len(tokens) - 2, dtype=np.int64)
        used = 0
    elif len(tokens) > block + 2:
        # A count cannot exceed the number of input tokens, including resets.
        dense = np.zeros(vocab**3, dtype=np.uint32 if len(tokens) < 2**32 else np.uint64)
    for pos in range(2, len(tokens), block):
        x = tokens[pos-2:pos+block]
        keys = x[:-2].astype(np.int64 if wide else np.uint32)
        keys *= vocab
        keys += x[1:-1].astype(np.uint32, copy=False)
        keys *= vocab
        keys += x[2:].astype(np.uint32, copy=False)
        keys = keys[x[2:] != 1]
        if wide:
            observed[used:used+len(keys)] = keys
            used += len(keys)
            continue
        keys, counts = np.unique(keys, return_counts=True)
        if len(tokens) <= block + 2:
            return keys, counts
        dense[keys] += counts.astype(dense.dtype)
    if wide:
        observed = observed[:used]
        if not used:
            return observed, np.empty(0, np.int64)
        observed.sort()
        starts = np.concatenate(([0], np.flatnonzero(observed[:-1] != observed[1:]) + 1, [used]))
        return observed[starts[:-1]], np.diff(starts)
    keys = np.flatnonzero(dense).astype(np.uint32)
    return keys, dense[keys].astype(np.int64)


def estimate(tokens: np.ndarray, vocab: int, limit: int):
    if limit <= 0:
        raise ValueError("The trigram limit must be positive")
    keys, counts = count_triples(tokens, vocab)
    if not len(keys):
        raise ValueError("No complete trigrams")
    print(f"{len(keys):,} unique trigrams", flush=True)
    # Back off to the diversity of the word piece's left contexts. Interpolate
    # discounted counts at every order, assigning pruned mass to the lower order.
    pair = keys % (vocab**2)
    diversity = np.bincount(pair, minlength=vocab**2).reshape(vocab, vocab)
    unigram = (diversity > 0).sum(axis=0) + 0.1
    unigram /= unigram.sum()
    kept = np.maximum(0, diversity - 0.75) / np.maximum(1, diversity.sum(axis=1, keepdims=True))
    bigram = kept + (1 - kept.sum(axis=1, keepdims=True)) * unigram
    hist = keys // vocab
    totals = np.bincount(hist, weights=counts, minlength=vocab**2)
    if len(keys) > limit:
        # Keep equally frequent keys together for deterministic pruning.
        cutoff = np.partition(counts, len(keys) - limit - 1)[len(keys) - limit - 1]
        keep = counts > cutoff
        counts, keys, hist, pair = counts[keep], keys[keep], hist[keep], pair[keep]
    extra = np.maximum(counts - 0.95, 0) / totals[hist]
    backoff = np.clip(1 - np.bincount(hist, weights=extra, minlength=vocab**2), 0, 1)
    probs = extra + backoff[hist] * bigram.ravel()[pair]
    print(f"Keeping {len(keys):,} trigrams", flush=True)
    return quantize(bigram), quantize(backoff), keys.astype("<u8" if vocab**3 > 2**32 else "<u4"), quantize(probs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("data/lm/ne.txt"))
    p.add_argument("--tokenizer", type=Path, default=Path("data/tok_ne/ne/tokenizer.model"))
    p.add_argument("--dest", type=Path, default=Path("data/lm/ngram"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=850000)
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    vocab = sp.get_piece_size() + 32
    with tempfile.TemporaryDirectory(dir=args.dest) as scratch:
        encoded = Path(scratch) / "tokens.bin"
        encode(args.source, sp, encoded, args.workers)
        arrays = estimate(np.memmap(encoded, dtype=np.uint16, mode="r"), vocab, args.limit)
    dst = args.dest / "trigram.bin"
    with dst.with_suffix(".tmp").open("wb") as out:
        version = b"NE02" if arrays[2].itemsize == 8 else b"NE01"
        out.write(struct.pack("<4sII", version, vocab, len(arrays[2])))
        for a in arrays:
            a.tofile(out)
    dst.with_suffix(".tmp").replace(dst)
    print(dst, dst.stat().st_size, hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
