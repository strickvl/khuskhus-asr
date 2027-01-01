"""Prepare IndicCorpV2 Nepali text for LM training, excluding held-out speech prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

if __package__:
    from .nepali import training_text
else:
    from nepali import training_text

BOUNDARY = re.compile(r"[।॥!?…]+|(?<!\.)\.+(?=\s|$)")
CONTACT = re.compile(r"https?://|www\.|@|\.(?:com|org|net|np)\b|<[/a-z]|\d(?:[\s()+./-]*\d){8}", re.IGNORECASE)
DEVANAGARI = re.compile(r"[\u0904-\u0939\u0958-\u095f\u0972-\u097f]")
NOISE = re.compile(r"[^a-zãõáéíó\u0900-\u097f ]|(\S)\1{4,}|\S{42}")
WORD_SPAN = 6
CHAR_SPAN = 40


def windows(seq, width):
    return (seq[i:i + width] for i in range(len(seq) - width + 1))


def holdout(paths: list[Path]) -> tuple[set[str], dict[str, str]]:
    prompts, hashes = set(), {}
    for path in paths:
        digest = hashlib.sha256()
        usable = 0
        with path.open("rb") as src:
            for line in src:
                digest.update(line)
                text = training_text(json.loads(line)["text"])
                if text:
                    prompts.add(text)
                    usable += 1
        if not usable:
            raise ValueError(f"No usable reference text in {path}")
        hashes[str(path)] = digest.hexdigest()
    if not prompts:
        raise ValueError("Provide at least one held-out manifest")
    return prompts, hashes


def init_worker(prompts: set[str]) -> None:
    # Build once per process, not once per input batch.
    global EXACT, WORDS, CHARS
    EXACT = prompts
    WORDS = {}
    for prompt in prompts:
        words = tuple(prompt.split())
        # Also catch whole 3–5 word prompts embedded in longer sentences.
        # Very short replies would blacklist common single words and phrases.
        if len(words) >= 3:
            width = min(len(words), WORD_SPAN)
            WORDS.setdefault(width, set()).update(windows(words, width))
    CHARS = {w for p in prompts for w in windows(p.replace(" ", ""), CHAR_SPAN)}


def filter_batch(lines: list[bytes]) -> tuple[list[bytes], Counter]:
    kept, stats = [], Counter()
    for raw in lines:
        stats["lines"] += 1
        # A byte-range download can end in the middle of a UTF-8 code point.
        if not raw.endswith(b"\n"):
            stats["partial_tail_bytes"] += len(raw)
            continue
        paragraph = raw.decode("utf-8").strip()
        if not paragraph:
            stats["blank_lines"] += 1
            continue
        if CONTACT.search(paragraph):
            stats["contact_or_markup_lines"] += 1
            continue
        sentences = [s for part in BOUNDARY.split(paragraph) if (s := training_text(part))]
        # Scan the entire line so an inserted sentence break cannot hide a match.
        whole = " ".join(sentences)
        if whole in EXACT or not EXACT.isdisjoint(sentences):
            stats["exact_prompt_lines"] += 1
            continue
        tokens = tuple(whole.split())
        if any(not blocked.isdisjoint(windows(tokens, n)) for n, blocked in WORDS.items()):
            stats["word_overlap_lines"] += 1
            continue
        if not CHARS.isdisjoint(windows(whole.replace(" ", ""), CHAR_SPAN)):
            stats["character_overlap_lines"] += 1
            continue
        for sentence in sentences:
            words = sentence.split()
            stats["candidate_sentences"] += 1
            if not 3 <= len(words) <= 64 or len(sentence) > 480:
                stats["length_sentences"] += 1
            elif (NOISE.search(sentence) or 2 * len(set(words)) < len(words)
                  or 2 * sum(bool(DEVANAGARI.search(w)) for w in words) < len(words)):
                stats["noise_sentences"] += 1
            else:
                kept.append((sentence + "\n").encode())
    return kept, stats


def prepare(source: Path, output: Path, exclude: list[Path], workers: int) -> dict:
    if output.resolve() in {p.resolve() for p in [source, *exclude]}:
        raise ValueError("Output must be distinct from all inputs")
    prompts, hashes = holdout(exclude)
    stats = Counter(exact_prompt_lines=0, word_overlap_lines=0, character_overlap_lines=0)
    seen = set()
    raw_hash, clean_hash = hashlib.sha256(), hashlib.sha256()
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage, source.open("rb") as src:
        temp = Path(stage) / "train.txt"

        def batches():
            while lines := src.readlines(1024**2):
                raw_hash.update(b"".join(lines))
                yield lines

        with temp.open("wb") as dst, mp.Pool(workers, init_worker, (prompts,)) as pool:
            # Ordered results and first-occurrence deduplication are independent of worker count.
            for cleaned, counts in pool.imap(filter_batch, batches()):
                stats.update(counts)
                for line in cleaned:
                    if line in seen:
                        stats["duplicate_sentences"] += 1
                        continue
                    seen.add(line)
                    stats["words"] += line.count(b" ") + 1
                    clean_hash.update(line)
                    dst.write(line)
        if not seen:
            raise ValueError(f"No clean training sentences: {dict(stats)}")
        temp.replace(output)
    return {
        **stats, "sentences": len(seen), "held_prompts": len(prompts),
        "word_span": WORD_SPAN, "character_span": CHAR_SPAN, "min_embedded_prompt_words": 3,
        "source_sha256": raw_hash.hexdigest(), "output_sha256": clean_hash.hexdigest(),
        "manifest_sha256": hashes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="UTF-8 ne.txt or a prefix of that file")
    parser.add_argument("output", type=Path, help="One normalized training sentence per line")
    parser.add_argument("--exclude", type=Path, nargs="+", required=True, help="Dev and test JSONL manifests")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.exclude, args.workers), indent=2, sort_keys=True))
