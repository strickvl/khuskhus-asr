"""Re-score frozen Nepali test predictions with LTDI's 60-minute protocol.

python scripts/ltdi.py MODEL [MODEL ...] --out results/ltdi.json
See docs/ltdi.md for the pinned upstream protocol and limitations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata as ud
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
LTDI = "ca96f0c835c61dd04a67e273108ac48b8217d1d9"
FLEURS = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TEST_SHA = "49c316f56b01887cd581f701b913545a42dcf22ca00af8cb306b9e25066cebbf"


def normalize(text: str) -> str:
    # Unlike the primary scorer, LTDI distinguishes ASCII and Devanagari digits.
    text = ud.normalize("NFC", ud.normalize("NFKC", text).lower())
    chars = []
    for ch in text:
        category = ud.category(ch)
        if category != "Cf":
            chars.append(ch if category[0] in "LMN" else " ")
    return " ".join("".join(chars).split())


def remove_glosses(raw: str) -> tuple[str, list[str]]:
    glosses = []

    def replace(match):
        body = match[1]
        letters = [c for c in body if c.isalpha()]
        if letters and all(ud.name(c, "").startswith("LATIN") for c in letters):
            glosses.append(normalize(body))
            return ""
        return match[0]

    return re.sub(r"\s*[(（]([^()（）]*)[)）]", replace, raw), glosses


def hypothesis(text: str, glosses: list[str]) -> str:
    text = normalize(text)
    for phrase in glosses:
        # Upstream removes just the first literal occurrence, even inside a word.
        text = " ".join(text.replace(phrase, " ", 1).split())
    return text


def test_references() -> tuple[set[str], list[tuple], float]:
    # prepare.py builds the recording ID from the filename. The manifest's normalized
    # text discards bracket information, so take raw references and order from the TSV.
    source = (ROOT / "data/raw/fleurs/test.tsv").read_bytes()
    if hashlib.sha256(source).hexdigest() != TEST_SHA:
        raise ValueError("Expected the pinned FLEURS ne_np test.tsv")
    all_ids, subset, seconds = set(), [], 0.0
    for line in source.decode("utf-8").splitlines():
        _, filename, raw, _, _, samples, _ = line.split("\t")
        key = "fleurs_" + Path(filename).stem
        all_ids.add(key)
        if seconds < 3600:
            clean, glosses = remove_glosses(raw.strip())
            subset.append((key, normalize(clean), glosses, not any(c.isdigit() for c in clean)))
            seconds += round(int(samples) / 16000, 3)
    coverage = (len(all_ids), len(subset), round(seconds, 1),
                sum(bool(g) for _, _, g, _ in subset), sum(d for _, _, _, d in subset))
    if coverage != (726, 334, 3608.1, 7, 262):
        raise ValueError(f"Unexpected LTDI Nepali coverage: {coverage}")
    return all_ids, subset, round(seconds, 1)


def predictions(path: Path, expected: set[str]) -> tuple[dict[str, str], str]:
    payload = path.read_bytes()
    hyps = {}
    for line in payload.splitlines():
        row = json.loads(line)
        key = row.get("id")
        if key not in expected or key in hyps or not isinstance(row.get("hyp"), str):
            raise ValueError(f"{path}: unexpected or repeated ID or invalid prediction for {key!r}")
        hyps[key] = row["hyp"]
    if hyps.keys() != expected:
        raise ValueError(f"{path}: need all {len(expected)} frozen test predictions, got {len(hyps)}")
    return hyps, hashlib.sha256(payload).hexdigest()


def percent(pairs):
    edits, lengths = zip(*pairs, strict=True)
    total = sum(lengths)
    return 100 * sum(edits) / total if total else 0.0


def half_width(pairs):
    # Repeat LTDI's clip bootstrap, including the exact rank indices.
    rng = random.Random(42)
    n = len(pairs)
    if n < 5:
        return 0.0
    draws = sorted(percent([pairs[rng.randrange(n)] for _ in range(n)]) for _ in range(1000))
    return round((draws[975] - draws[25]) / 2, 2)


def score(subset: list[tuple], hyps: dict[str, str]) -> dict:
    words, chars, uncapped, digit_free = [], [], [], []
    empty = 0
    for key, ref, glosses, no_digits in subset:
        hyp = hypothesis(hyps[key], glosses)
        empty += not hyp
        edits = Levenshtein.distance(ref.split(), hyp.split())
        n = len(ref.split())
        uncapped.append((edits, n))
        pair = min(edits, n), n
        words.append(pair)
        if no_digits:
            digit_free.append(pair)
        r, h = ref.replace(" ", ""), hyp.replace(" ", "")
        chars.append((min(Levenshtein.distance(r, h), len(r)), len(r)))
    return {
        "wer": round(percent(words), 2), "cer": round(percent(chars), 2),
        "ci95": half_width(words), "empty": empty,
        "error_rate_uncapped": round(percent(uncapped), 2),
        "n_capped_clips": sum(e > n for e, n in uncapped),
        "error_rate_digit_free": round(percent(digit_free), 2) if digit_free else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", help="Frozen prediction directories under data/preds/")
    p.add_argument("--out", type=Path, help="Optional aggregate JSON report")
    args = p.parse_args()
    if args.out and args.out.suffix != ".json":
        p.error("--out must be a .json report")
    if len(set(args.names)) != len(args.names):
        p.error("Duplicate model names")
    expected, subset, duration = test_references()
    results = {}
    for name in args.names:
        path = ROOT / "data/preds" / name / "test_fleurs.jsonl"
        hyps, digest = predictions(path, expected)
        results[name] = {**score(subset, hyps), "predictions_sha256": digest}
    report = {
        "protocol": "cap60min_clipcap_nogloss", "ltdi_revision": LTDI,
        "fleurs_revision": FLEURS, "test_tsv_sha256": TEST_SHA, "fleurs_locale": "ne_np",
        "n_utterances": len(subset), "duration_sec": duration,
        "n_glossed_clips": sum(bool(g) for _, _, g, _ in subset),
        "n_digit_free": sum(d for _, _, _, d in subset), "results": results,
    }
    data = json.dumps(report, indent=2)
    print(data)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
