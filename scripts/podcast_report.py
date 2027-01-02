"""Score all podcast clips, without treating repeated episodes as independent clips."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_cpu import artifacts
from benchmark_fast import settings
from freeze import audio_hash
from nepali import normalize
from partition import MAN
from podcast_overlap import BASE
from prepare_podcasts import REVISION, TEST_AUDIO, TEST_MANIFEST, TEST_SIGNATURES
from rescore import sha256
from score import aligned, compare, rates, read, score

MANIFEST = MAN / "test_podcast.jsonl"
CHOICE = Path("results/spoken-choice.json")
MODES = ("file", "rescore", "interview")


def latin(text: str) -> Counter:
    return Counter(
        word for word in normalize(text).split() if any("LATIN" in unicodedata.name(c, "") for c in word)
    )


def latin_overlap(refs: list[dict], preds: list[dict]) -> dict:
    tokens = predicted = matched = 0
    for ref, out in zip(refs, preds, strict=True):
        expected, actual = latin(ref["text"]), latin(out["hyp"])
        tokens += expected.total()
        predicted += actual.total()
        matched += (expected & actual).total()
    return {"reference": tokens, "predicted": predicted, "matched_within_clip": matched}


def subset(refs: list[dict], counts: dict[str, np.ndarray], indices: list[int]) -> dict:
    rows = [refs[i] for i in indices]
    if not rows:
        raise ValueError("No clips for this comparison")
    by_show = [{"group": r["show"]} for r in rows]
    selected = {name: values[indices] for name, values in counts.items()}
    new, old = selected["interview"], selected["file"]
    savings = Counter()
    for ref, before, after in zip(rows, old, new, strict=True):
        savings[ref["group"]] += int(before[0] - after[0])
    return {
        "n": len(rows),
        "scores": {name: rates(values.sum(0)) for name, values in selected.items()},
        "episodes_improved": sum(n > 0 for n in savings.values()),
        "episodes_worsened": sum(n < 0 for n in savings.values()),
        "episodes_tied": sum(n == 0 for n in savings.values()),
        "interview_minus_file_by_episode": compare(rows, new, old),
        "interview_minus_file_by_show": compare(by_show, new, old),
    }


def verify_mode(mode: str, refs: list[dict], aggregate: dict) -> tuple[dict, np.ndarray]:
    original = artifacts(settings("stock", mode, 4))
    native = artifacts(settings("native", mode, 4))
    name = f"pod-{mode}"
    path = Path("data/preds") / name / MANIFEST.name
    meta = json.loads(path.with_suffix(".run.json").read_text())
    fast = json.loads((BASE / f"{mode}-fast.json").read_text())
    if (fast["artifacts"] != native or fast["manifest_sha256"] != TEST_MANIFEST
            or fast["audio_sha256"] != TEST_AUDIO or fast["mode"] != mode
            or fast["threads"] != 4 or fast["original_binary_sha256"] != original["binary"]
            or fast["original_predictions_sha256"] != sha256(path)):
        raise ValueError("Optimized replay used different files")
    pins = {
        "n": len(refs), "binary_sha256": original["binary"], "manifest_sha256": TEST_MANIFEST,
        "beam": 4 if mode == "file" else 32, "threads": 4, "mode": "file",
        "sha256": original["model"], "vad_sha256": original["vad"], "predictions_sha256": sha256(path),
    }
    text_model = {k: v for k, v in original.items() if k not in ("model", "binary", "vad")}
    if any(meta[k] != v for k, v in pins.items()) or text_model != meta.get("rescorer", {}):
        raise ValueError("Incorrect prediction inputs")
    preds = aligned(refs, path)
    result, counts = score(refs, preds)
    saved = aggregate["results"][name]
    if (fast["original"] != result or saved["predictions_sha256"] != sha256(path)
            or any(saved[k] != v for k, v in result.items())):
        raise ValueError("Replayed scores differ")
    identity = hashlib.sha256()
    for p in preds:
        identity.update((json.dumps([p["id"], p["hyp"]], ensure_ascii=False) + "\n").encode())
    if (identity.hexdigest() == fast["new_id_text_sha256"]) != (fast["changed"] == 0):
        raise ValueError("Replay agreement inconsistent with output digest")
    result["latin"] = latin_overlap(refs, preds)
    result["original"] = original
    result["output_sha256"] = identity.hexdigest()
    result["accelerated"] = {
        "binary": native["binary"],
        **{k: fast[k] for k in ("changed", "changed_first_pass", "changed_normalized", "new_id_text_sha256")},
    }
    return result, counts


def report() -> dict:
    summary = json.loads((BASE / "summary.json").read_text())
    overlap = json.loads((BASE / "overlap.json").read_text())
    if (summary["revision"] != REVISION or summary["pilot"] or sha256(MANIFEST) != TEST_MANIFEST
            or summary["manifest_sha256"] != TEST_MANIFEST or summary["audio_sha256"] != TEST_AUDIO
            or summary["fingerprints_sha256"] != TEST_SIGNATURES or audio_hash(MANIFEST) != TEST_AUDIO
            or sha256(BASE / "hashes.json") != TEST_SIGNATURES or overlap["fingerprints_sha256"] != TEST_SIGNATURES
            or sum(overlap["clips"].values()) != 360933):
        raise ValueError("Unexpected test recordings or overlap report")
    if sha256(CHOICE) != "4b6b8c7e5d7859d76eaadcad02da3ccd5f3a035d2927cabbdc8f36c47f6239ff":
        raise ValueError("Interview settings changed")
    for filename, digest in json.loads(CHOICE.read_text())["files"].items():
        if sha256(Path("models/khuskhus-ne-spoken") / filename) != digest:
            raise ValueError("Interview model changed")
    files = json.loads(Path("results/selection.json").read_text())["files"]
    for filename, spec in files.items():
        if (filename.startswith(("models/khuskhus-ne-lm/", "models/khuskhus-ne.tzf.gz"))
                and sha256(Path(filename)) != spec["sha256"]):
            raise ValueError("Public compact weights changed")
    refs = read(MANIFEST)
    official = json.loads((BASE / "scores.json").read_text())
    if (len(refs) != 10214 or official["manifest_sha256"] != TEST_MANIFEST
            or official["first"] != "pod-interview"):
        raise ValueError("Missing or different evaluation")
    totals, counts = {}, {}
    for mode in MODES:
        totals[mode], counts[mode] = verify_mode(mode, refs, official)
    ids = set(range(len(refs)))
    mixed = {i for i, r in enumerate(refs) if latin(r["text"])}
    seen = set(overlap["audio"]) | set(overlap["prompt"])
    if not seen <= ids:
        raise ValueError("Unexpected overlap indices")
    overall = subset(refs, counts, sorted(ids))
    if overall["interview_minus_file_by_episode"] != official["results"]["pod-file"]["first_minus_this"]:
        raise ValueError("Paired comparison changed")
    return {
        "dataset": summary, "systems": totals, "all": overall,
        "with_latin": subset(refs, counts, sorted(mixed)),
        "without_latin": subset(refs, counts, sorted(ids - mixed)),
        "training_script_counts": overlap["training"],
        "matching_speech_training_clips": {k: len(overlap[k]) for k in ("audio", "prompt")},
        "without_exact_training_matches": subset(refs, counts, sorted(ids - seen)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = report()
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out, sha256(args.out))
