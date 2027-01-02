"""Compare thread counts on the three recordings selected by benchmark_long."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from benchmark_cpu import artifacts, host_info
from benchmark_fast import settings
from benchmark_long import examples
from rescore import sha256


def order(i: int) -> list[int]:
    """Rotate three settings and reverse the second pass to cover all six orders."""
    counts = [4, 6, 8]
    row = counts[i % 3:] + counts[:i % 3]
    return row if i % 6 < 3 else row[::-1]


def measure(threads: int, row: dict, reference: dict) -> tuple[float, float]:
    def cpu():
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_utime + usage.ru_stime

    cmd = [sys.executable, "scripts/transcribe_fast.py", "--jobs", "1",
           "--json", "--threads", str(threads), row["audio"]]
    start_cpu = cpu()
    start = time.perf_counter()
    output = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90)
    wall = time.perf_counter() - start
    cost = cpu() - start_cpu
    result = json.loads(output.stdout)
    digest = hashlib.sha256(result["text"].encode()).hexdigest()
    if (result["audio_s"] != row["duration"] or result["audio_s"] != reference["audio_s"]
            or digest != reference["timings"]["whole/stock/1"]["text_sha256"]):
        raise ValueError(f"{threads} threads changed recording duration or transcript")
    return wall, cost


def compare(sample: dict, reference: Path, pilot: bool) -> dict:
    checked = json.loads(reference.read_text())
    inputs = artifacts(settings("native", "file", 4))
    if (inputs != checked["inputs"]["native"] or checked["threads_per_worker"] != 4
            or set(sample) != set(checked["results"])):
        raise ValueError("Check file decoder and the benchmark_long report")
    trials = []
    for i in range(1 if pilot else 6):
        trial = {}
        for j, (name, row) in enumerate(sample.items()):
            trial[name] = {n: measure(n, row, checked["results"][name]) for n in order(i + 2 * j)}
        print("Matched original text in round", i + 1, flush=True)
        trials.append(trial)
    if inputs != artifacts(settings("native", "file", 4)):
        raise ValueError("Runtime changed during timing")
    summary = {}
    for n in order(0):
        times = [sum(v[n][0] for v in group.values()) for group in trials]
        costs = [sum(v[n][1] for v in group.values()) for group in trials]
        summary[n] = {"rounds_s": times, "median_wall_s": median(times), "median_cpu_s": median(costs)}
    return {"host": host_info(), "inputs": inputs, "reference_sha256": sha256(reference),
            "clips": len(sample), "audio_s": sum(row["duration"] for row in sample.values()),
            "rounds": len(trials), "threads": summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/selector/natural"))
    p.add_argument("--reference", type=Path, required=True, help="Local output from benchmark_long.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="Run one rotation to check the commands")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output path")
    clips = examples(args.root)
    result = compare(clips, args.reference, args.pilot)
    if clips != examples(args.root):
        raise ValueError("Recordings changed during timing")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out)
