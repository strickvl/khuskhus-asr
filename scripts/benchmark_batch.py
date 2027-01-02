"""Benchmark the actual CPU CLIs, including startup, file I/O and process exit.

Requires psutil for an approximate peak of combined resident memory. Each
child is sampled, so shared pages may be counted twice and short peaks missed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
from benchmark_cpu import artifacts, cpu_seconds, host_info, summarize
from benchmark_fast import DEV, ROOT, corpus, settings
from rescore import sha256
from score import read
from transcribe import load_audio


def run(cmd: list[str], seconds: list[float]) -> tuple[dict, list[str]]:
    peak = 0
    interval = .005 if len(seconds) == 1 and seconds[0] <= 30 else .025
    with tempfile.TemporaryFile(mode="w+b") as output:
        start_cpu = cpu_seconds()
        start = time.perf_counter()
        with subprocess.Popen(cmd, stdout=output, cwd=ROOT) as p:
            parent = psutil.Process(p.pid)
            while p.poll() is None:
                try:
                    children = parent.children(recursive=True)
                    peak = max(peak, sum(c.memory_info().rss for c in [parent, *children]))
                except psutil.NoSuchProcess:
                    pass
                try:
                    p.wait(timeout=interval)
                except subprocess.TimeoutExpired:
                    continue
            if p.returncode:
                raise RuntimeError(f"CLI exited {p.returncode}")
        wall = time.perf_counter() - start
        cpu = cpu_seconds() - start_cpu
        output.seek(0)
        rows = [json.loads(line) for line in output]
    if not all(math.isclose(s, row["audio_s"], abs_tol=.001)
               for s, row in zip(seconds, rows, strict=True)):
        raise ValueError("Recording duration or order changed")
    return {
        "wall_s": wall, "wall_x": sum(seconds) / wall, "cpu_s": cpu,
        "sampled_peak_rss_mib": peak / 2**20, "segments": sum(r.get("segment_count", 1) for r in rows),
    }, [row["text"] for row in rows]


def compare(args, directory: Path) -> dict:
    manifest_hash = sha256(DEV)
    if manifest_hash != json.loads((ROOT / "results/selection.json").read_text())["manifest_sha256"]:
        raise ValueError("Development manifest changed")
    sample = random.Random(args.seed).sample(sorted(read(DEV), key=lambda r: r["id"]), args.clips)
    inputs = corpus(sample)
    paths = [str(ROOT / r["audio"]) for r in sample]
    seconds = [r["duration"] for r in sample]
    if args.join:
        target = directory / "joined.wav"
        with sf.SoundFile(target, "w", 16000, 1, subtype="FLOAT") as f:
            for i, path in enumerate(paths):
                if i:
                    f.write(np.zeros(19200, dtype=np.float32))
                f.write(load_audio(Path(path)))
        paths = [str(target)]
        seconds = [sf.info(target).duration]
        inputs["joined_pcm_sha256"] = hashlib.sha256(load_audio(target)).hexdigest()
    commands = {}
    configs = {}
    for mode in args.modes:
        variants = [("stock", 1, 4), *(("native", j, t) for j, t in args.workers)]
        if args.prepared:
            variants.append(("prepared", 1, 4))
        if args.quick and mode == "file":
            variants.append(("quick", 1, 4))
        if args.standalone and mode == "file":
            variants.append(("khuskhus", 1, 4))
        for runner, jobs, threads in variants:
            if jobs > len(paths) and not (len(paths) == 1 and args.split):
                raise ValueError("Too many workers for the number of files")
            name = f"{mode}/{runner}/{jobs}x{threads}"
            cmd = [sys.executable]
            if runner == "stock":
                cmd.append("scripts/transcribe.py")
            else:
                cmd.extend(["scripts/transcribe_fast.py", "--jobs", str(jobs)])
            config = settings("native" if runner in ("prepared", "quick", "khuskhus") else runner, mode, threads)
            if runner in ("quick", "khuskhus"):
                config.model = ROOT / "models/khuskhus-ready/model.tzf"
                config.bin = ROOT / "tools/fast/native" / runner
                commands[name] = [str(config.bin), "--json", *paths]
                configs[name] = config
                continue
            if runner == "prepared":
                config.model = args.prepared / "model.tzf"
                cmd.extend(["--model", str(config.model)])
                if mode == "rescore":
                    config.rescore = args.prepared
            if mode == "rescore":
                cmd.extend(["--rescore", str(config.rescore)])
            if args.split:
                cmd.append("--split-on-pauses")
            commands[name] = [*cmd, "--json", "--threads", str(threads), *paths]
            configs[name] = config
    before = {name: artifacts(c) for name, c in configs.items()}
    report = {
        "host": host_info(), "inputs": inputs, "audio_s": sum(seconds), "manifest_sha256": manifest_hash,
        "settings": {k: v for k, v in vars(args).items()
                     if k not in ("out", "prepared") and (k not in ("quick", "standalone") or v)},
        "artifacts": before, "runs": [], "summary": {},
    }
    reference = {}
    for i in range(args.rounds):
        names = list(commands)
        rotate = i % len(names)
        for name in names[rotate:] + names[:rotate]:
            mode = name.split("/")[0]
            measurements, output = run(commands[name], seconds)
            if measurements["segments"] < int(name.split("/")[2].split("x")[0]):
                raise ValueError("Too few independent segments for the requested workers")
            release = reference.setdefault(mode, output)
            changes = sum(a != b for a, b in zip(output, release, strict=True))
            digest = hashlib.sha256(json.dumps(output, ensure_ascii=False).encode()).hexdigest()
            report["runs"].append({"name": name, "round": i+1, "changes": changes,
                                   "sha256": digest, **measurements})
            print(f"{i+1}/{args.rounds} {name} {measurements['wall_x']:.2f}x, "
                  f"{measurements['sampled_peak_rss_mib']:.0f} MiB, {changes} changes", flush=True)
    report["host"]["loadavg_end"] = os.getloadavg()
    if sha256(DEV) != manifest_hash or any(artifacts(c) != before[n] for n, c in configs.items()):
        raise RuntimeError("Manifest or runtime changed during measurement")
    if corpus(sample)["pcm_sha256"] != inputs["pcm_sha256"]:
        raise RuntimeError("Audio changed during measurement")
    for name in commands:
        runs = [r for r in report["runs"] if r["name"] == name]
        report["summary"][name] = {
            "max_changes": max(r["changes"] for r in runs),
            **{k: summarize([r[k] for r in runs]) for k in ("wall_s", "wall_x", "cpu_s", "sampled_peak_rss_mib")},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--prepared", type=Path, help="Also test the directory from prepare_fast.py")
    parser.add_argument("--quick", action="store_true", help="Include the native WAV/FLAC command in file mode")
    parser.add_argument("--standalone", action="store_true", help="Include the executable with embedded weights")
    parser.add_argument("--workers", nargs=2, action="append", type=int, metavar=("JOBS", "THREADS"))
    parser.add_argument("--modes", nargs="+", choices=("file", "rescore"), default=["file", "rescore"])
    parser.add_argument("--join", action="store_true", help="Concatenate clips with 1.2 s of silence between")
    parser.add_argument("--split", action="store_true", help="Use pause detection in both CLIs")
    args = parser.parse_args()
    args.workers = args.workers or [[1, 4]]
    if (args.quick or args.standalone) and (args.split or "file" not in args.modes):
        parser.error("The native commands need file mode without pause splitting")
    if args.out.exists() or min(args.clips, args.rounds, *(n for pair in args.workers for n in pair)) <= 0:
        parser.error("Use positive settings and a new report path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        report = compare(args, Path(work))
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
