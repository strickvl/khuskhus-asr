"""Compare an optimized local build with the same host's recorded release predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from benchmark_cpu import artifacts
from benchmark_fast import live_summary, settings
from build_fast import PATCHES
from freeze import audio_hash
from nepali import normalize
from rescore import sha256
from score import aligned, compare, read, score
from transcribe import decode, load_audio
from transcribe_fast import transcribe, workers
from transcribe_live import replay


def verify(manifest: Path, baseline: Path, variant: str, mode: str, jobs: int) -> dict:
    split = manifest.stem
    if split == "test_podcast":
        from prepare_podcasts import TEST_AUDIO, TEST_MANIFEST

        ref_sha, audio_sha = TEST_MANIFEST, TEST_AUDIO
    else:
        lock = json.loads(Path("results/selection.json").read_text())
        ref_sha, audio_sha = lock["holdouts"][split], lock["audio"][split]
    meta = json.loads(baseline.with_suffix(".run.json").read_text())
    if (sha256(manifest) != ref_sha or meta["manifest_sha256"] != ref_sha
            or audio_hash(manifest) != audio_sha
            or sha256(baseline) != meta["predictions_sha256"]):
        raise ValueError("Check the original audio, manifest and predictions")
    refs = read(manifest)
    if not 1 <= jobs <= len(refs):
        raise ValueError("Expect at most one worker per clip")
    before = aligned(refs, baseline)
    cfg = settings(variant, mode, meta["threads"])
    hashes = artifacts(cfg)
    expected_mode = "file" if mode == "live" else cfg.mode
    if (meta["sha256"] != hashes["model"] or meta["vad_sha256"] != hashes["vad"]
            or meta["mode"] != expected_mode):
        raise ValueError("Different speech weights, detector or recognition mode")
    if {k: v for k, v in hashes.items() if k not in ("model", "binary", "vad")} != meta.get("rescorer", {}):
        raise ValueError("Language model artifacts differ")
    reference = settings("stock", "file" if mode == "live" else mode, cfg.threads)
    if split.startswith("test_") and sha256(reference.bin) != meta["binary_sha256"]:
        raise ValueError("Use the original predictions from this host")
    paths = [Path(row["audio"]) for row in refs]
    with workers(cfg, jobs) as pool:
        first = pool[0]
        if first.beam != meta["beam"]:
            raise ValueError("Beam changed")
        if cfg.rescore and first.rescorer.disabled_reason:
            raise ValueError(first.rescorer.disabled_reason)
        if meta["warmup"]:
            for worker in pool:
                (replay if mode == "live" else decode)(worker, load_audio(paths[0]))
        if cfg.rescore:
            first.rescorer.counts.clear()
        start = time.perf_counter()
        after = []
        for r, prediction in zip(refs, transcribe(pool, paths, keep_first_pass=True), strict=True):
            if not math.isclose(r["duration"], prediction["audio_s"], abs_tol=.001):
                raise ValueError("Wrong audio duration or out-of-order results")
            after.append({"id": r["id"], "hyp": prediction.pop("text"), **prediction})
            if len(after) % 100 == 0:
                print(f"{split} {variant} {mode} {len(after)}/{len(refs)}", flush=True)
        wall = time.perf_counter() - start
    if hashes != artifacts(cfg) or sha256(manifest) != ref_sha or audio_hash(manifest) != audio_sha:
        raise ValueError("Model or recordings changed")
    old, a = score(refs, before)
    new, b = score(refs, after)
    if mode == "live":
        preview, latency = live_summary(refs, after)
        new.update(preview)
        new.update(latency)
    identity = hashlib.sha256()
    for row in after:
        identity.update((json.dumps([row["id"], row["hyp"]], ensure_ascii=False) + "\n").encode())
    pairs = list(zip(before, after, strict=True))
    return {
        "variant": variant, "mode": mode, "threads": cfg.threads, "jobs": jobs,
        "manifest_sha256": ref_sha, "audio_sha256": audio_sha,
        "artifacts": hashes, "original_binary_sha256": meta["binary_sha256"],
        "original_predictions_sha256": sha256(baseline), "new_id_text_sha256": identity.hexdigest(),
        "original": old, "optimized": new, "optimized_minus_original": compare(refs, b, a),
        "changed": sum(x["hyp"] != y["hyp"] for x, y in pairs),
        "changed_normalized": sum(normalize(x["hyp"]) != normalize(y["hyp"]) for x, y in pairs),
        "changed_first_pass": sum(x.get("beam_hyp") != y.get("beam_hyp") for x, y in pairs),
        "changed_first_preview": sum(x.get("first_partial_audio_s") != y.get("first_partial_audio_s")
                                     for x, y in pairs),
        "changed_preview_count": sum(x.get("partial_count") != y.get("partial_count") for x, y in pairs),
        "prefix_counts": dict(first.rescorer.counts) if cfg.rescore else {},
        "wall_s": wall, "wall_x": new["audio_s"] / wall,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("--variant", choices=PATCHES, default="native")
    p.add_argument("--mode", choices=("file", "stream", "rescore", "interview", "live"), default="file")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new private report path")
    report = verify(args.manifest, args.baseline, args.variant, args.mode, args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out, report["changed"], "changed", report["optimized"]["word_errors"], "errors")
