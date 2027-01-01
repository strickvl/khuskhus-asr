"""Restrict a KhusKhus trigram to the inherited TinyASR-ne IDs without changing their scores."""
from __future__ import annotations

import argparse
import gzip
import struct
from pathlib import Path

import numpy as np
from adapt import EXTRA, SOURCE, TZF_HASH, pieces_from_export, verified


def project(source: Path, model: Path, target: Path):
    original = pieces_from_export(verified(SOURCE / "ne.tzf.gz", TZF_HASH))
    new_pieces = original + list(EXTRA)
    expected = struct.pack("<I", len(new_pieces))
    for text in new_pieces:
        encoded = text.encode("utf-8")
        expected += struct.pack("<H", len(encoded)) + encoded
    with gzip.open(model) as f:
        if not f.read().endswith(expected):
            raise ValueError("The adapted model does not extend exactly the original vocabulary")
    data = source.read_bytes()
    marker, v, count = struct.unpack_from("<4sII", data)
    if marker != b"NE01" or v != len(new_pieces) or len(data) != 12 + v*v*2 + 5*count:
        raise ValueError("Unexpected trigram model")
    n = len(original)
    costs = np.frombuffer(data, np.uint8, 2*v*v, 12).reshape(2, v, v)
    key = np.frombuffer(data, "<u4", count, 12 + 2*v*v)
    value = np.frombuffer(data, np.uint8, count, 12 + 2*v*v + 4*count)
    a, b, c = key // (v*v), (key // v) % v, key % v
    select = (a < n) & (b < n) & (c < n)
    recoded = (a[select]*n + b[select])*n + c[select]
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("wb") as f:
        f.write(struct.pack("<4sII", marker, n, len(recoded)))
        costs[:, :n, :n].tofile(f)
        recoded.astype("<u4").tofile(f)
        value[select].tofile(f)
    print(f"Identical scores on {n} shared IDs. Excluded {count-len(recoded)} out-of-vocabulary triples.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    project(args.source, args.model, args.target)
