"""Compare local TinyASR runtimes on one seeded sample of development FLEURS."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from rescore import sha256
from score import read
from transcribe import DEFAULT_BIN, DEFAULT_VAD, NBEST_BIN, decode, load_audio, runtime


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", nargs=2, action="append", default=[], metavar=("NAME", "MODEL"))
    p.add_argument("--stream", nargs=2, action="append", default=[], metavar=("NAME", "MODEL"))
    p.add_argument("--rescore", nargs=3, action="append", default=[], metavar=("NAME", "MODEL", "BUNDLE"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/dev_fleurs.jsonl"))
    p.add_argument("--clips", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1, help="Warm-up clips before each measured batch")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--beam", type=int, default=4, help="Plain file and stream only. Bundles use their own beam.")
    p.add_argument("--vad", type=Path, default=DEFAULT_VAD)
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--nbest-bin", type=Path, default=NBEST_BIN)
    p.add_argument("--out", type=Path, default=Path("data/benchmarks/cpu.json"))
    args = p.parse_args(argv)
    if min(args.clips, args.rounds, args.threads, args.beam) <= 0 or args.warmup < 0:
        p.error("Use positive clips, rounds, threads and beam, and nonnegative warmup")
    if args.manifest.stem != "dev_fleurs":
        p.error("Use the dev_fleurs manifest")
    variants = {}
    for mode, entries in (("file", args.file), ("stream", args.stream), ("file", args.rescore)):
        for name, model, *bundle in entries:
            if not name or name in variants:
                p.error("Each variant needs a unique nonempty name")
            variants[name] = argparse.Namespace(
                model=Path(model), mode=mode, vad=args.vad, threads=args.threads,
                beam=None if bundle else args.beam, rescore=Path(bundle[0]) if bundle else None,
                bin=args.nbest_bin if bundle else args.bin,
            )
    if not variants:
        p.error("Specify at least one --file, --stream or --rescore variant")
    return args, variants


def host_info() -> dict:
    cpu = platform.processor()
    if platform.system() == "Linux":
        info = Path("/proc/cpuinfo")
        if info.is_file():
            cpu = next((s.split(":", 1)[1].strip() for s in info.read_text().splitlines()
                        if s.startswith("model name") and ":" in s), cpu)
    elif platform.system() == "Darwin":
        cpu = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return {"os": platform.system(), "kernel": platform.release(), "arch": platform.machine(),
            "cpu": cpu, "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "available_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "loadavg_start": os.getloadavg()}


def cpu_seconds() -> float:
    # Query after the context manager reaps the Rust process. Its threads are
    # then included in RUSAGE_CHILDREN. process_time also counts ONNX workers.
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + child.ru_utime + child.ru_stime


def artifacts(variant) -> dict:
    files = {"model": variant.model, "binary": variant.bin, "vad": variant.vad}
    if variant.rescore:
        for name in ("config.json", "lm.onnx", "bpe.model"):
            files[name] = variant.rescore / name
        if "fusion" in json.loads(files["config.json"].read_text()):
            files["trigram.bin"] = variant.rescore / "trigram.bin"
    return {key: sha256(path) for key, path in files.items()}


def run_once(variant, rows: list[dict], warmup: int) -> tuple[dict, dict, dict]:
    inputs = hashlib.sha256()
    outputs = hashlib.sha256()
    decoder = wall = 0.0
    samples = empty = 0
    cpu_start = cpu_seconds()
    start = time.perf_counter()
    with runtime(variant) as rec:
        for i in range(warmup):
            decode(rec, load_audio(Path(rows[i % len(rows)]["audio"])))
        for row in rows:
            tick = time.perf_counter()
            pcm = load_audio(Path(row["audio"]))
            result = decode(rec, pcm)
            wall += time.perf_counter() - tick
            if not math.isclose(len(pcm) / 16000, row["duration"], abs_tol=.001):
                raise ValueError("Manifest duration differs from decoded audio")
            decoder += result["elapsed_s"]
            samples += len(pcm)
            empty += not result["text"].strip()
            # Frame each item so different clip boundaries cannot hash identically.
            inputs.update(len(pcm).to_bytes(4, "little"))
            inputs.update(memoryview(pcm))
            outputs.update((json.dumps(result["text"], ensure_ascii=False) + "\n").encode())
    total_wall = time.perf_counter() - start
    total_cpu = cpu_seconds() - cpu_start
    audio = samples / 16000
    corpus = {"clips": len(rows), "audio_s": audio, "pcm_sha256": inputs.hexdigest()}
    identity = {"mode": variant.mode, "beam": rec.beam, "empty": empty,
                "predictions": len(rows), "output_sha256": outputs.hexdigest()}
    if rec.rescorer:
        identity.update(k=rec.rescorer.k, fusion=bool(rec.rescorer.fusion))
    metrics = {"decoder_s": decoder, "decoder_x": audio / decoder, "wall_s": wall, "wall_x": audio / wall,
               "total_wall_s": total_wall, "total_cpu_s": total_cpu}
    return corpus, identity, metrics


def summarize(values: list[float]) -> dict:
    return {"median": median(values), "min": min(values), "max": max(values)}


def main(argv=None):
    args, variants = options(argv)
    manifest_hash = sha256(args.manifest)
    rows = sorted(read(args.manifest), key=lambda row: row["id"])
    if args.clips > len(rows):
        raise ValueError("Manifest has fewer clips than requested")
    sample = random.Random(args.seed).sample(rows, args.clips)
    report = {"started_utc": datetime.now(UTC).isoformat(), "host": host_info(), "seed": args.seed,
              "threads": args.threads, "warmup": args.warmup, "rounds": args.rounds,
              "manifest_sha256": manifest_hash, "runs": [], "variants": {}}
    hashes = {name: artifacts(v) for name, v in variants.items()}
    names = list(variants)
    drift = {name: [] for name in names}
    for i in range(args.rounds):
        # A complete cycle places every variant in every position exactly once.
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            corpus, identity, metrics = run_once(variants[name], sample, args.warmup)
            if report.setdefault("corpus", corpus) != corpus:
                raise RuntimeError(f"Audio changed in round {i+1} for {name}")
            first = report["variants"].setdefault(name, identity)
            if first != identity:
                # Session schedules work using elapsed wall time. Report every
                # differing result. The ordinary and reranked file modes must agree.
                allowed = {"output_sha256", "empty"} if variants[name].mode == "stream" else set()
                if any(first.get(k) != identity.get(k) for k in (first.keys() | identity.keys()) - allowed):
                    raise RuntimeError(f"Predictions or settings changed in round {i+1} for {name}")
                drift[name].append({"round": i+1, "output_sha256": identity["output_sha256"], "empty": identity["empty"]})
                print(f"Live output differed from round 1 in round {i+1} for {name}", flush=True)
            report["runs"].append({"round": i+1, "name": name, **metrics})
            print(f"{i+1}/{args.rounds} {name}  decoder {metrics['decoder_x']:.2f}x  "
                  f"wall {metrics['wall_x']:.2f}x", flush=True)
    report["host"]["loadavg_end"] = os.getloadavg()
    if manifest_hash != sha256(args.manifest):
        raise RuntimeError("Manifest changed during measurement")
    for name, variant in variants.items():
        if hashes[name] != artifacts(variant):
            raise RuntimeError(f"Model or runtime changed during measurement for {name}")
        runs = [r for r in report["runs"] if r["name"] == name]
        stats = {key: summarize([r[key] for r in runs]) for key in runs[0] if key not in {"round", "name"}}
        report["variants"][name].update(sha256=hashes[name], repeat_checks=len(runs)-1,
                                        differing_outputs=drift[name], summary=stats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        report_path = Path(tmp) / "report.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        report_path.chmod(0o600)
        report_path.replace(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
