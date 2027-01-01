"""Audit audio content, screen Parliament labels and reserve whole speaker groups."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from nepali import normalize
from rapidfuzz.distance import Levenshtein

MAN = Path("data/manifests")

PRIMARY = ("dev_fleurs", "test_fleurs", "test_neptel", "test_pvspeech", "test_slr43")
SUPPLEMENTARY = ("test_slr54", "dev_iv", "test_iv")


def holdout_hashes(man: Path = MAN, *, pilot: bool = False) -> dict[str, str]:
    """The pilot can precede supplementary diagnostics. Full runs require every set."""
    names = PRIMARY + tuple(n for n in SUPPLEMENTARY if not pilot or (man / f"{n}.jsonl").is_file())
    result = {}
    for name in names:
        path = man / f"{name}.jsonl"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty holdout {path}")
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def rows(path: Path) -> list:
    with path.open() as f:
        return [json.loads(line) for line in f]


def write(name: str, items: list) -> None:
    if not items:
        raise ValueError(f"No records for {name}")
    dst = MAN / f"{name}.jsonl"
    with dst.with_suffix(".tmp").open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    dst.with_suffix(".tmp").replace(dst)
    print(f"{name}: {len(items):,} clips / {sum(i['duration'] for i in items)/3600:.3f} h", flush=True)


def digest(row: dict, *, verify_iv: bool = False) -> str:
    """Compare audio as 16 kHz PCM16 regardless of file type or name."""
    path = Path(row["audio"])
    is_iv = row["id"].startswith("iv_v")
    if is_iv and not verify_iv:
        # prepare_iv writes each clip using its PCM digest as its name.
        return path.stem
    x, rate = sf.read(path, dtype="int16" if is_iv else "float32")
    if rate != 16000 or x.ndim != 1 or len(x) != round(row["duration"] * rate):
        raise ValueError(path)
    pcm = x.astype("<i2", copy=False) if is_iv else np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")
    result = hashlib.sha256(pcm).hexdigest()
    if is_iv and path.stem != result:
        raise ValueError(f"PCM checksum mismatch: {path}")
    return result


def fingerprints(items: list) -> None:
    with ThreadPoolExecutor(6) as pool:
        for r, value in zip(items, pool.map(digest, items), strict=True):
            r["pcm_sha256"] = value


def qa_inputs() -> None:
    recs = rows(MAN / "pool_parliament.jsonl")
    random.Random(31).shuffle(recs)
    for i in range(4):
        write(f"qa_parl_{i}", recs[i::4])


def parliament_reason(ref: str, hyp: str, *, pilot: bool = False) -> str:
    ref = normalize(ref)
    if ref in {"whisper needed", "error", ""}:
        return "missing_label"
    ref, hyp = ref.replace(" ", ""), normalize(hyp).replace(" ", "")
    if not hyp:
        return "empty_prediction"
    short_limit = 0.90 if pilot else 0.50
    if Levenshtein.distance(ref, hyp) > (0.65 if len(ref) >= 10 else short_limit) * len(ref):
        return "disagreement"
    return ""


def parliament(*, pilot: bool = False) -> None:
    items = rows(MAN / "pool_parliament.jsonl")
    hyps = {}
    for i in range(4):
        for r in rows(Path("data/preds/tiny-ne-qa") / f"qa_parl_{i}.jsonl"):
            if r["id"] in hyps:
                raise ValueError("Duplicate QA prediction")
            hyps[r["id"]] = r["hyp"]
    if {r["id"] for r in items} != hyps.keys() or len(items) != len(hyps):
        raise ValueError("Inconsistent QA prediction IDs")
    removed = Counter()
    keep = []
    for r in items:
        reason = parliament_reason(r["text"], hyps[r["id"]], pilot=pilot)
        if reason:
            removed[reason] += 1
        else:
            keep.append(r)  # Keep the original label, never a recognizer's replacement.
    print("Parliament QA removals", dict(removed), flush=True)
    fingerprints(keep)
    write("train_parliament", keep)


def hold_out(items: list, names: list[str], seconds: float = 3600.0, *,
             train_prefixes: tuple[str, ...] = ()) -> dict[str, list]:
    """Group IDs link conversation sides. Speakers link sessions across versions."""
    parent = {}

    def find(k: str) -> str:
        root = parent.setdefault(k, k)
        while root != parent[root]:
            root = parent[root]
        while k != root:
            parent[k], k = root, parent[k]
        return root

    for r in items:
        if not r["speaker"] or not r["group"]:
            raise ValueError(f"Unidentified speaker or group in {r['id']}")
        speaker = "s" + r["speaker"]
        for key in ("g" + r["group"], "p" + r["pcm_sha256"]):
            parent[find(key)] = find(speaker)
    groups = defaultdict(list)
    for r in items:
        groups[find("s" + r["speaker"])].append(r)
    # The first experiment used v4 and v5 while the older archives downloaded.
    # Exclude every speaker and call linked to those pilots from new holdouts.
    pinned = {find("s" + r["speaker"]) for r in items if train_prefixes and r["id"].startswith(train_prefixes)}
    keys = sorted(set(groups) - pinned)
    random.Random(31957).shuffle(keys)
    splits = {}
    for name in names:
        used = 0.0
        take = []
        for k in keys:
            g = groups.get(k)
            if not g:
                continue
            duration = sum(r["duration"] for r in g)
            if duration > seconds:
                continue
            take.extend(groups.pop(k))
            used += duration
            if used >= seconds:
                break
        if used < seconds:
            raise ValueError(f"Not enough separate speaker groups for {name}")
        splits[name] = take
    splits["train"] = [r for r in items if find("s" + r["speaker"]) in groups]
    if sum(map(len, splits.values())) != len(items) or not splits["train"]:
        raise ValueError("Bad partition")
    return splits


def split(source: str) -> None:
    if source == "iv":
        items = [r for v in range(1, 6) for r in rows(MAN / f"iv_v{v}.jsonl")]
    else:
        items = rows(MAN / "pool_slr54.jsonl")
    if len(set(r["id"] for r in items)) != len(items):
        raise ValueError(f"Duplicate {source} ID")
    fingerprints(items)
    # One hour of IndicVoices only covered three or four speakers per set.
    # Use longer, independent groups for these supplementary diagnostics.
    parts = hold_out(items, ["test", "dev"] if source == "iv" else ["test"],
                     seconds=(8 if source == "iv" else 1) * 3600,
                     train_prefixes=("iv_v4_", "iv_v5_") if source == "iv" else ())
    seen = set()
    for part, group in parts.items():
        unique = []
        for r in group:
            key = r["pcm_sha256"]
            if key not in seen:
                unique.append(r)
                seen.add(key)
        write(f"{part}_{source}", unique)
        print(f"  {len(set(r['speaker'] for r in unique))} speakers, {len(group)-len(unique)} duplicate clips removed")


def iv_report(folder: Path = MAN) -> dict:
    """Verify persisted partitions without disclosing any speaker identifiers."""
    seen = {key: set() for key in ("id", "speaker", "group", "pcm_sha256")}
    report = {}
    for part in ("test", "dev", "train"):
        manifest = folder / f"{part}_iv.jsonl"
        data = rows(manifest)
        if not data or (part != "train" and any(r["id"].startswith(("iv_v4_", "iv_v5_")) for r in data)):
            raise ValueError(f"Empty split or pilot data present in {part}")
        sizes = {}
        for key in seen:
            values = {r[key] for r in data}
            if not all(values) or values & seen[key]:
                raise ValueError(f"{part}: missing or shared {key}")
            if key in {"id", "pcm_sha256"} and len(values) != len(data):
                raise ValueError(f"{part}: duplicate {key}")
            sizes[key] = len(values)
            seen[key].update(values)
        scenarios = Counter()
        for row in data:
            scenarios[row["scenario"]] += row["duration"] / 3600
        report[part] = dict(clips=len(data), hours=sum(scenarios.values()), speakers=sizes["speaker"],
                            groups=sizes["group"], scenario_hours=dict(scenarios),
                            sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["iv", "slr54", "parliament", "qa-inputs", "iv-report"])
    p.add_argument("--pilot", action="store_true", help="Reproduce the initial Parliament filter")
    args = p.parse_args()
    name = args.name
    if name == "iv-report":
        print(json.dumps(iv_report(), indent=2))
    elif name == "qa-inputs":
        qa_inputs()
    elif name == "parliament":
        parliament(pilot=args.pilot)
    else:
        split(name)
