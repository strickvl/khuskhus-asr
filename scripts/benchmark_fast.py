"""Time stock and optional local runners in rotating order on development recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from benchmark_cpu import artifacts, cpu_seconds, host_info, summarize
from build_fast import OUTPUT, PATCHES, ROOT
from rescore import sha256
from score import read, score
from transcribe import (
    DEFAULT_BIN,
    DEFAULT_MODEL,
    DEFAULT_VAD,
    NBEST_BIN,
    decode,
    load_audio,
)
from transcribe_fast import binary_path, transcribe, workers
from transcribe_live import replay

DEV = ROOT / "data/manifests/dev_fleurs.jsonl"
BUNDLE = ROOT / "models/khuskhus-ne-lm"
SPOKEN = ROOT / "models/khuskhus-ne-spoken"


def settings(name: str, mode: str, threads: int, stock_rescore=False) -> argparse.Namespace:
    lm = mode in ("rescore", "interview")
    scorer = SPOKEN if mode == "interview" else BUNDLE
    binary = (NBEST_BIN if lm else DEFAULT_BIN) if name == "stock" else binary_path(name, lm)
    if mode == "live":
        if name == "stock":
            raise ValueError("There is no original live runner. Compare the finals with file mode.")
        binary = OUTPUT / name / "live"
        mode = "draft"
    return argparse.Namespace(
        variant=name, threads=threads, model=DEFAULT_MODEL, vad=DEFAULT_VAD, bin=binary,
        mode="file" if lm else mode, beam=None if lm else 4, rescore=scorer if lm else None,
        stock_rescore=name == "stock" or stock_rescore,
    )


def corpus(rows: list[dict]) -> dict:
    inputs = hashlib.sha256()
    samples = 0
    for row in rows:
        pcm = load_audio(Path(row["audio"]))
        if not math.isclose(len(pcm) / 16000, row["duration"], abs_tol=.001):
            raise ValueError("Duration mismatch")
        samples += len(pcm)
        inputs.update(len(pcm).to_bytes(4, "little"))
        inputs.update(memoryview(pcm))
    return {"clips": len(rows), "audio_s": samples / 16000, "pcm_sha256": inputs.hexdigest()}


def live_summary(rows: list[dict], results: list[dict]) -> tuple[dict, dict]:
    drafts = [r["first_draft_audio_s"] for r in results if r["draft_count"]]
    before, _ = score(rows, [{"hyp": r["draft_text"]} for r in results])
    return {
        "before_finish": before, "clips_with_draft": len(drafts),
        "median_first_draft_audio_s": median(drafts) if drafts else None,
    }, {
        "median_finish_s": median(r["finish_s"] for r in results),
        "max_finish_s": max(r["finish_s"] for r in results),
        "max_chunk_s": max(r["max_chunk_s"] for r in results),
    }


def measure(config: argparse.Namespace, rows: list[dict], audio_s: float, jobs: int, warmup: int):
    paths = [Path(row["audio"]) for row in rows]
    cpu = cpu_seconds()
    start = time.perf_counter()
    with workers(config, jobs) as pool:
        first = pool[0]
        shared = config.rescore and not config.stock_rescore
        if shared and first.rescorer.disabled_reason:
            raise ValueError(first.rescorer.disabled_reason)
        for i in range(warmup):
            wave = load_audio(paths[i % len(paths)])
            for worker in pool:
                (replay if config.mode == "draft" else decode)(worker, wave)
        if shared:
            first.rescorer.counts.clear()
        tick = time.perf_counter()
        results = list(transcribe(pool, paths))
        wall = time.perf_counter() - tick
    total = time.perf_counter() - start
    consumed = cpu_seconds() - cpu
    if any(not math.isclose(r["duration"], p["audio_s"], abs_tol=.001)
           for r, p in zip(rows, results, strict=True)):
        raise ValueError("Missing or reordered results")
    outputs = [r["text"] for r in results]
    digest = hashlib.sha256()
    for row in results:
        digest.update((json.dumps(row["text"], ensure_ascii=False) + "\n").encode())
    quality, _ = score(rows, [dict(p, hyp=p["text"]) for p in results])
    metrics = {
        "wall_x": audio_s / wall, "wall_s": wall, "setup_warmup_s": tick - start,
        "total_wall_s": total, "total_cpu_s": consumed,
        "sum_decoder_s": sum(r["elapsed_s"] for r in results),
        "sum_rescore_s": sum(r.get("rescore_s", 0.) for r in results),
    }
    if config.mode == "draft":
        preview, latency = live_summary(rows, results)
        quality.update(preview)
        metrics.update(latency)
    return {
        "metrics": metrics, "quality": quality, "output_sha256": digest.hexdigest(),
        "prefix_counts": dict(first.rescorer.counts) if shared else {},
        "beam": first.beam, "k": first.rescorer.k if first.rescorer else None,
    }, outputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", choices=("stock", *PATCHES), default=["stock", "native"])
    p.add_argument("--modes", nargs="+", choices=("file", "rescore", "interview", "stream", "live"), default=["file"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--warmup", type=int, default=1, help="Recordings per worker before timing")
    p.add_argument("--clips", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--stock-rescore", action="store_true", help="Isolate the Rust changes")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if min(args.threads, args.jobs, args.rounds, args.clips) <= 0 or args.warmup < 0 or args.jobs > args.clips:
        p.error("Use positive settings, at most one worker per clip and nonnegative warmup")
    if any(len(set(v)) != len(v) for v in (args.variants, args.modes)):
        p.error("Do not repeat a variant or mode")
    if args.out.exists():
        p.error("Choose a new private report path")
    manifest_hash = sha256(DEV)
    if manifest_hash != json.loads((ROOT / "results/selection.json").read_text())["manifest_sha256"]:
        raise ValueError("Development manifest changed")
    all_rows = sorted(read(DEV), key=lambda x: x["id"])
    sample = random.Random(args.seed).sample(all_rows, args.clips)
    recordings = corpus(sample)
    variants = {f"{m}/{v}": settings(v, m, args.threads, args.stock_rescore)
                for m in args.modes for v in args.variants if (m, v) != ("live", "stock")}
    if not variants:
        p.error("Live previews require a separate build, e.g. --variants native")
    fingerprints = {name: artifacts(v) for name, v in variants.items()}
    report = {
        "started_utc": datetime.now(UTC).isoformat(), "host": host_info(), "corpus": recordings,
        "manifest_sha256": manifest_hash, "settings": {k: v for k, v in vars(args).items() if k != "out"},
        "artifacts": fingerprints, "runs": [], "summary": {},
    }
    first = {}
    for i in range(args.rounds):
        names = list(variants)
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            variant = variants[name]
            row, outputs = measure(variant, sample, recordings["audio_s"], args.jobs, args.warmup)
            initial = first.setdefault(name, outputs)
            if initial != outputs and variant.mode != "stream":
                raise ValueError(f"{name} returned different file transcripts on repeat")
            changes = sum(x != y for x, y in zip(initial, outputs, strict=True))
            report["runs"].append({"name": name, "round": i+1, "changed_from_first": changes, **row})
            print(f"{i+1}/{args.rounds} {name}  {row['metrics']['wall_x']:.2f}x  "
                  f"{row['quality']['word_errors']} word errors  {changes} repeat changes", flush=True)
    report["host"]["loadavg_end"] = os.getloadavg()
    if sha256(DEV) != manifest_hash or corpus(sample) != recordings:
        raise ValueError("Manifest or audio changed during measurement")
    for name, variant in variants.items():
        if artifacts(variant) != fingerprints[name]:
            raise ValueError("Runtime artifacts changed during measurement")
        rows = [r["metrics"] for r in report["runs"] if r["name"] == name]
        baseline = first.get("file/stock" if variant.mode == "draft" else name.split("/")[0] + "/stock")
        changed = None if baseline is None else sum(a != b for a, b in zip(first[name], baseline, strict=True))
        report["summary"][name] = {
            "first_changes_vs_stock": changed, **{k: summarize([r[k] for r in rows]) for k in rows[0]},
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        output = Path(tmp) / "report.json"
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        output.chmod(0o600)
        output.replace(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
