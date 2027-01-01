"""Recompute saved ASR totals using only the Python standard library.

From the experiment directory, run python tests/audit_scores.py results/test_fleurs.json.
This deliberately does not import the training, normalization or scoring modules.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path

KEPT = frozenset("Lu Ll Lt Lm Lo Mc Mn Me Nd Nl No".split())


def fold(text: str) -> str:
    pieces = []
    for c in unicodedata.normalize("NFC", text.casefold()):
        if c in "०१२३४५६७८९":
            pieces.append(str(unicodedata.digit(c)))
        elif unicodedata.category(c) in KEPT:
            pieces.append(c)
        elif unicodedata.category(c) != "Cf":
            pieces.append(" ")
    return " ".join("".join(pieces).split())


def distance(a: Sequence[str], b: Sequence[str]) -> int:
    if a == b:
        return 0
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end_a, end_b = len(a), len(b)
    while end_a > start and end_b > start and a[end_a - 1] == b[end_b - 1]:
        end_a -= 1
        end_b -= 1
    a, b = a[start:end_a], b[start:end_b]
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]


def records(path: Path, digest: str) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} changed")
    items = list(map(json.loads, data.splitlines()))
    index = {row["id"]: row for row in items}
    if not items or len(index) != len(items):
        raise ValueError(f"{path} has duplicate IDs or no rows")
    return index


def check(path: Path) -> None:
    data = json.loads(path.read_text())
    manifest = data["manifest"] + ".jsonl"
    refs = records(Path("data/manifests") / manifest, data["manifest_sha256"])
    if not data["results"]:
        raise ValueError("No results to verify")
    for name, stats in data["results"].items():
        predictions = records(
            Path("data/preds") / name / manifest, stats["predictions_sha256"]
        )
        if predictions.keys() != refs.keys() or stats["n"] != len(refs):
            raise ValueError(f"{name} has a different recording inventory")
        for raw in (False, True):
            table = stats["raw"] if raw else stats
            we = wn = ce = cn = 0
            for key, ref in refs.items():
                a, b = ref["text"], predictions[key]["hyp"]
                if not raw:
                    a, b = fold(a), fold(b)
                words = a.split()
                we += distance(words, b.split())
                wn += len(words)
                ce += distance(a, b)
                cn += len(a)
            keys = ("word_errors", "words", "character_errors", "characters")
            if (we, wn, ce, cn) != tuple(table[k] for k in keys):
                raise ValueError(f"{name} raw={raw} mismatched counts")
            if not (
                abs(we * 100 / wn - table["wer"]) <= 1e-10
                and abs(ce * 100 / cn - table["cer"]) <= 1e-10
            ):
                raise ValueError(f"{name} raw={raw} mismatched rates")
    print(
        path,
        len(data["results"]),
        "systems",
        len(refs),
        "clips each. Raw and normalized counts agree.",
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass at least one score report")
    for report in sys.argv[1:]:
        check(Path(report))
