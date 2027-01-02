"""Check a second compact model on the mixed Nepali-English podcast task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_cpu import artifacts
from benchmark_fast import settings
from download import ROOT, downloads
from freeze import audio_hash
from nepali import normalize
from partition import MAN
from podcast_report import latin, latin_overlap
from prepare_podcasts import REVISION, TEST_AUDIO, TEST_MANIFEST
from rescore import sha256
from score import compare, rates, read, score

PILOT_MANIFEST = "519670fcb1cf1437b971cc94e9906d811539e0c1287e0dfb9a867e5ed2d39885"
PILOT_AUDIO = "3f719e6d109caabfe7941c0ada4d0e1a8352d144484fbb760562905b827236c1"


def check_order(refs: list[dict], predictions: list[dict]) -> None:
    if ([r["id"] for r in refs] != [p["id"] for p in predictions]
            or any(not isinstance(p["hyp"], str) for p in predictions)):
        raise ValueError("Missing or out-of-order predictions")


def changes(before: list[dict], after: list[dict]) -> dict:
    check_order(before, after)
    pairs = [(p["hyp"], q["hyp"]) for p, q in zip(before, after, strict=True)]
    return {
        "changed": sum(a != b for a, b in pairs),
        "changed_normalized": sum(normalize(a) != normalize(b) for a, b in pairs),
    }


def report(pilot: bool, scores: Path) -> dict:
    manifest = MAN / ("pilot_podcast.jsonl" if pilot else "test_podcast.jsonl")
    digest, audio = (PILOT_MANIFEST, PILOT_AUDIO) if pilot else (TEST_MANIFEST, TEST_AUDIO)
    audit = json.loads(scores.read_text())
    if (sha256(manifest) != digest or audio_hash(manifest) != audio
            or audit["manifest_sha256"] != digest or audit["first"] != "pod-v3"):
        raise ValueError("Unexpected recordings or score report")
    refs = read(manifest)
    mixed = np.array([bool(latin(r["text"])) for r in refs])
    sources = downloads()
    if "tiny-v3" not in sources:
        raise ValueError("Use the download.py from the KhusKhus release with TinyASR v3 support")
    url, filename, expected = sources["tiny-v3"][0]
    public = json.loads(Path("results/selection.json").read_text())["files"]
    systems, counts, outputs = {}, {}, {}
    for name in ("pod-file", "pod-v3", "pod-v3-fast"):
        path = Path("data/preds") / name / manifest.name
        meta = json.loads(path.with_suffix(".run.json").read_text())
        config = settings("native" if name.endswith("-fast") else "stock", "file", 4)
        if name != "pod-file":
            config.model = ROOT / filename
        source = artifacts(config)
        pins = {
            "sha256": public["models/khuskhus-ne.tzf.gz"]["sha256"] if name == "pod-file" else expected,
            "vad_sha256": source["vad"], "binary_sha256": source["binary"], "mode": "file",
            "threads": 4, "beam": 4, "n": len(refs), "warmup": True,
            "manifest_sha256": digest, "predictions_sha256": sha256(path),
        }
        if (source["model"] != pins["sha256"] or "rescorer" in meta
                or any(meta[k] != v for k, v in pins.items())):
            raise ValueError(f"{name}: different files or decoder settings")
        rows = outputs[name] = read(path)
        check_order(refs, rows)
        result, values = score(refs, rows)
        saved = audit["results"][name]
        if (saved["predictions_sha256"] != pins["predictions_sha256"]
                or any(saved[k] != v for k, v in result.items())):
            raise ValueError(f"{name}: scores differ from audit")
        counts[name] = values
        systems[name] = {
            **result, "files": source, "predictions_sha256": pins["predictions_sha256"],
            "latin": latin_overlap(refs, rows),
            "with_latin": rates(values[mixed].sum(0)) if mixed.any() else None,
            "without_latin": rates(values[~mixed].sum(0)) if (~mixed).any() else None,
        }
    a, b = counts["pod-v3"], counts["pod-file"]
    episodes = compare(refs, a, b)
    if audit["results"]["pod-file"]["first_minus_this"] != episodes:
        raise ValueError("Paired comparison changed")
    return {
        "revision": REVISION, "split": manifest.stem, "v3_revision": url.rsplit("/", 2)[-2],
        "manifest_sha256": digest, "audio_sha256": audio, "threads": 4, "beam": 4, "language": "ne",
        "clips_with_latin": int(mixed.sum()), "systems": systems,
        "v3_minus_file_by_episode": episodes,
        "v3_minus_file_by_show": compare([{"group": r["show"]} for r in refs], a, b),
        "v3_native_replay": changes(outputs["pod-v3"], outputs["pod-v3-fast"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = report(args.pilot, args.scores)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out, sha256(args.out))
