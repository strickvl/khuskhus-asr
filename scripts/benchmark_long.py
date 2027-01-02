"""Time the published and faster file commands on three unspliced development recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from benchmark_batch import run
from benchmark_cpu import artifacts, host_info
from benchmark_fast import settings
from rescore import sha256
from score import read
from transcribe import load_audio

# Compare transcripts only *within* a pause policy. Cutting changes the search.
VARIANTS = [
    ("whole", "stock", 1), ("whole", "native", 1),
    ("split", "stock", 1), ("split", "native", 1), ("split", "native", 4),
]


def examples(folder: Path) -> dict[str, dict]:
    """Take the upper median by duration per scenario and the longest recording."""
    expected = json.loads(Path("results/selection.json").read_text())["holdouts"]["dev_iv"]
    rows = []
    for version in (1, 2, 3):
        path = folder / "all" / f"v{version}"
        meta = json.loads((path / "summary.json").read_text())
        manifest = path / "windows.jsonl"
        if meta["pilot"] or meta["dev"] != expected or sha256(manifest) != meta["windows"]:
            raise ValueError("Check long-form recordings")
        rows.extend(r for r in read(manifest) if r["part"] == "fit")
    if len(rows) != 89 or len({r["id"] for r in rows}) != 89:
        raise ValueError("Expected 89 distinct calibration windows")
    ordered = sorted(rows, key=lambda r: (r["duration"], r["id"]))
    selected = {}
    for scenario in ("Conversation", "Extempore"):
        group = [r for r in ordered if r["scenario"] == scenario]
        selected[scenario] = group[len(group) // 2]
    selected["longest"] = ordered[-1]
    for row in selected.values():
        pcm = load_audio(Path(row["audio"]))
        digest = hashlib.sha256(np.rint(pcm * 32768).astype("<i2")).hexdigest()
        if row["duration"] != len(pcm)/16000 or row["id"] != "window_" + digest:
            raise ValueError("Window audio changed")
    return selected


def compare(rows: dict[str, dict], pilot: bool) -> dict:
    def fingerprints():
        return {name: artifacts(settings(name, "file", 4)) for name in ("stock", "native")}

    files = fingerprints()
    rounds = 1 if pilot else len(VARIANTS)
    measures = {tag: {} for tag in rows}
    answers = {}
    for i in range(rounds):
        for tag, row in rows.items():
            for policy, runner, jobs in VARIANTS[i:] + VARIANTS[:i]:
                cmd = [sys.executable]
                if runner == "stock":
                    cmd.append("scripts/transcribe.py")
                else:
                    cmd.extend(["scripts/transcribe_fast.py", "--jobs", str(jobs)])
                if policy == "split":
                    cmd.append("--split-on-pauses")
                cmd.extend(["--json", "--threads", "4", row["audio"]])
                values, texts = run(cmd, [row["duration"]])
                digest = hashlib.sha256(texts[0].encode()).hexdigest()
                key = (tag, policy)
                if answers.setdefault(key, (digest, values["segments"])) != (digest, values["segments"]):
                    raise ValueError(f"{tag} {policy}: changed transcript or split")
                name = f"{policy}/{runner}/{jobs}"
                measures[tag].setdefault(name, []).append(values)
            print(f"{tag} {i+1}/{rounds} matched", flush=True)
    if files != fingerprints():
        raise ValueError("Runtime artifacts changed")
    results = {}
    for tag, records in measures.items():
        systems = {}
        for name, timings in records.items():
            policy = name.split("/")[0]
            systems[name] = {
                "text_sha256": answers[tag, policy][0],
                "segments": answers[tag, policy][1],
                "rounds_s": [m["wall_s"] for m in timings],
                "median_s": median(m["wall_s"] for m in timings),
                "median_cpu_s": median(m["cpu_s"] for m in timings),
                "median_sampled_rss_mib": median(m["sampled_peak_rss_mib"] for m in timings),
            }
        results[tag] = {"audio_s": rows[tag]["duration"], "scenario": rows[tag]["scenario"], "timings": systems}
    return {"host": host_info(), "inputs": files, "rounds": rounds, "threads_per_worker": 4, "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/selector/natural"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="Run once per condition before the five-round measurement")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new report path")
    sample = examples(args.root)
    result = compare(sample, args.pilot)
    if sample != examples(args.root):
        raise ValueError("Recordings changed during timing")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out)
