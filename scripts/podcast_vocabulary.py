"""Check which Latin-script reference words can be built from individual acoustic tokens."""

from __future__ import annotations

import gzip
import io
import json
import string
import struct
import unicodedata
from collections import Counter
from pathlib import Path

from podcast_report import MANIFEST, latin
from prepare_podcasts import TEST_MANIFEST
from rescore import sha256
from score import read

MODEL = Path("models/khuskhus-ne.tzf.gz")
SHA256 = "45fb64b54132ad3aa74eae5d20a6fe0aaf48a39e5f952781ec60b4128ac49cbc"


def acoustic_pieces() -> set[str]:
    """Read only the pinned TZF7 release's single-language output table."""
    if sha256(MODEL) != SHA256:
        raise ValueError("Expected the released compact speech model")
    with gzip.open(MODEL) as src:
        data = src.read()
    # The 32 shared and 1,536 Nepali output rows are stored in ID order.
    size = 32 + 1536
    offset = data.rindex(struct.pack("<IH", size, 5) + b"<blk>")
    table = io.BytesIO(data[offset + 4:])
    pieces = [table.read(int.from_bytes(table.read(2), "little")).decode() for _ in range(size)]
    if (data[:4] != b"TZF7" or table.read() or pieces[:4] != ["<blk>", "<sos/eos>", "<unk>", "▁"]
            or any(not p for p in pieces)):
        raise ValueError("Unexpected token layout")
    # Ignore control tokens, unused positions and duplicate ID labels.
    return {p for p in pieces if not p.startswith("<")}


def coverage(words: Counter, pieces: set[str]) -> dict:
    """A constructive lower bound. No decoder scores, general transliteration or text LM."""
    if "▁" not in pieces:
        raise ValueError("Missing word boundary")
    letters = {p for p in pieces if any("LATIN" in unicodedata.name(c, "") for c in p)}
    return {
        "ascii_lowercase_letters": len(set(string.ascii_lowercase) & pieces),
        "individual_latin_letters": sum(len(p) == 1 for p in letters),
        "longer_pieces_with_latin_letters": sum(len(p) > 1 for p in letters),
        "reference_occurrences": words.total(),
        "distinct_spellings": len(words),
        "ascii_only_alphabetic": sum(n for word, n in words.items() if word.isascii() and word.isalpha()),
        "spellable_letter_by_letter": sum(n for word, n in words.items() if set(word) <= pieces),
    }


if __name__ == "__main__":
    if sha256(MANIFEST) != TEST_MANIFEST:
        raise ValueError("Check podcast test references")
    counts = Counter()
    for ref in read(MANIFEST):
        counts.update(latin(ref["text"]))
    print(json.dumps({"model_sha256": SHA256, **coverage(counts, acoustic_pieces())}, indent=2))
