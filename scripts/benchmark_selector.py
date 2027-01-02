"""Time the actual GPU CLI, including loading and exit, against locked FLEURS outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import psutil
from freeze import audio_hash
from rescore import sha256
from score import aligned, read
from selector_report import repeats

LOCK = Path("results/selector-frozen.json")
SOURCES = ("transcribe_selector", "fast_prior", "fast_beam_cache", "benchmark_selector")


def process_memory(proc: subprocess.Popen, stop: threading.Event, peaks: dict) -> None:
    """Sample summed RSS and maximum NVIDIA process allocation. Measurements are approximate."""
    smi = shutil.which("nvidia-smi")
    while not stop.wait(1.0):
        try:
            root = psutil.Process(proc.pid)
            processes = [root, *root.children(recursive=True)]
            rss = sum(p.memory_info().rss for p in processes)
        except psutil.NoSuchProcess:
            continue
        peaks["sampled_tree_rss_mib"] = max(peaks["sampled_tree_rss_mib"], rss / 2**20)
        if not smi:
            continue
        pids = {p.pid for p in processes}
        try:
            report = subprocess.check_output(
                [smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True, timeout=3, stderr=subprocess.DEVNULL,
            )
            for line in report.splitlines():
                pid, mib = map(int, line.split(","))
                if pid in pids:
                    peaks["sampled_gpu_process_mib"] = max(peaks["sampled_gpu_process_mib"] or 0, mib)
        except (ValueError, OSError, subprocess.SubprocessError):
            smi = None  # The vendor utility may lack per-process accounting.


def verify_outputs(lines, refs, predictions, start, progress=True):
    counts, digest = Counter(), hashlib.sha256()
    first = last = None
    for i, line in enumerate(lines):
        last = time.perf_counter() - start
        if not i:
            first = last
        row = json.loads(line)
        if i >= len(refs) or row["text"] != predictions[i]["hyp"]:
            raise ValueError(f"Different or unexpected transcript at position {i + 1}")
        if row.get("repeated_phrase") is not (repeats(row["text"]) >= 5):
            raise ValueError(f"Incorrect repetition flag at position {i + 1}")
        if row["ctc"] not in ("scored", "neutral", "unneeded") or not 1 <= row["choices"] <= 24:
            raise ValueError(f"Unexpected selector metadata at position {i + 1}")
        counts[row["ctc"]] += 1
        entry = {"id": refs[i]["id"], "hyp": row["text"]}
        digest.update((json.dumps(entry, ensure_ascii=False) + "\n").encode())
        if progress and (i == 0 or (i + 1) % 20 == 0 or i + 1 == len(refs)):
            print(f"{i + 1}/{len(refs)} matched in {last:.2f} s", flush=True)
    if counts.total() != len(refs) or not refs:
        raise ValueError(f"Expected {len(refs)} results, got {counts.total()}")
    return {"n": len(refs), "sha256": digest.hexdigest(), "first_s": first, "last_s": last, "counts": counts}


def run(args) -> dict:
    split = args.split
    lock = json.loads(LOCK.read_text())
    release = Path("results/selection.json")
    pins = json.loads(release.read_text())
    if sha256(release) != lock["release_sha256"]:
        raise ValueError("Check the baseline inventory")
    manifest = Path("data/manifests") / f"{split}.jsonl"
    pred = Path("data/preds") / lock["name"] / manifest.name
    if split == "dev_fleurs":
        expected = lock["development_predictions_sha256"]
    else:
        results = json.loads(Path("results/selector-test.json").read_text())
        if results["selector_sha256"] != sha256(LOCK):
            raise ValueError("Incorrect comparison")
        expected = results["tests"][split][lock["name"]]["predictions_sha256"]

    def verify():
        if (sha256(pred) != expected or sha256(manifest) != pins["holdouts"][split]
                or audio_hash(manifest) != pins["audio"][split]):
            raise ValueError("Original predictions, manifest or audio changed")
        sources = SOURCES + (("transcribe_low_memory",) if args.low_memory else ())
        return {p: sha256(Path(p)) for p in (f"scripts/{k}.py" for k in sources)}

    code = verify()
    refs = read(manifest)
    predictions = aligned(refs, pred)
    if args.pilot:
        by_length = sorted(range(len(refs)), key=lambda i: refs[i]["duration"])
        indices = list(dict.fromkeys([0, by_length[0], by_length[-1], 1, 2, 7, 5, 3, 8]))
        refs, predictions = ([items[i] for i in indices] for items in (refs, predictions))
    program = "transcribe_low_memory.py" if args.low_memory else "transcribe_selector.py"
    command = [sys.executable, "-u", f"scripts/{program}", "--gpus", str(args.gpus),
               "--group-size", str(args.group_size), "--threads", str(args.threads), "--json"]
    if args.low_memory:
        command.append("--stats")
    if args.shared_prefix:
        command.append("--shared-prefix")
    if args.cuda_graphs:
        command.append("--cuda-graphs")
    total = sum(r["duration"] for r in refs)
    print(split, len(refs), f"{total:.2f} s", command[2:], flush=True)
    peaks = {"sampled_tree_rss_mib": 0.0, "sampled_gpu_process_mib": None}
    stop = threading.Event()
    started = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    with subprocess.Popen([*command, *(r["audio"] for r in refs)], stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as proc:
        sampler = threading.Thread(target=process_memory, args=(proc, stop, peaks))
        sampler.start()
        try:
            result = verify_outputs(proc.stdout, refs, predictions, start)
            if proc.wait():
                raise RuntimeError(f"Selector exited {proc.returncode}")
        finally:
            stop.set()
            if proc.poll() is None:
                # Let the CLI close both GPU workers on its next write.
                proc.stdout.close()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    for child in psutil.Process(proc.pid).children(recursive=True):
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    proc.terminate()
            sampler.join()
    elapsed = time.perf_counter() - start
    if verify() != code or (not args.pilot and result["sha256"] != expected):
        raise ValueError("Inputs or runtime changed, or the prediction hash is wrong")
    return {
        "started_utc": started, "split": split, "pilot": args.pilot, "code": code,
        "selector_sha256": sha256(LOCK), "threads": args.threads, "gpus": args.gpus,
        "group_size": args.group_size, "shared_prefix": args.shared_prefix or args.low_memory,
        "cuda_graphs": args.cuda_graphs, "low_memory": args.low_memory,
        "audio_s": total, "elapsed_s": elapsed, "wall_x": total / elapsed, **result, **peaks,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("dev_fleurs", "test_fleurs"), default="dev_fleurs")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--group-size", type=int, default=32)
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--shared-prefix", action="store_true")
    p.add_argument("--low-memory", action="store_true", help="Run the layer-at-a-time encoder and deferred cache")
    p.add_argument("--pilot", action="store_true", help="Short development check including the longest file")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.low_memory and (args.cuda_graphs or args.shared_prefix):
        p.error("The low-memory runner uses its own cache and no CUDA graphs")
    if args.pilot and args.split != "dev_fleurs":
        p.error("Use development recordings for the pilot")
    if args.out.exists() or min(args.threads, args.gpus, args.group_size) <= 0:
        p.error("Use positive settings and a new path")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out, report["n"], f"exact in {report['elapsed_s']:.2f} s, {report['wall_x']:.2f}x")
