"""Check live text and timestamps, then time preview delivery at the source's cadence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import median

from build_fast import OUTPUT
from check_live_long import LIVE, MODEL, compare_words, runner
from freeze import audio_hash
from prepare_fast import UNPACKED_SHA256
from rescore import sha256
from score import read
from transcribe import DEFAULT_VAD, load_audio
from transcribe_live import chunks, events

PACED = OUTPUT / "native/paced"


def replay(rec, wave, paced: bool) -> tuple[dict, list, dict]:
    """Print nothing during the measurement. Include a late wake in the delivery delay."""
    scheduled = sent = 0.0
    trace, response, delays = [], [], []

    def data():
        nonlocal scheduled, sent
        zero = time.perf_counter()
        samples = 0
        for block in chunks(wave):
            samples += len(block)
            scheduled = zero + samples / 16000
            lead = scheduled - time.perf_counter()
            if paced and lead > 0:
                time.sleep(lead)
            sent = time.perf_counter()
            yield block

    for row in events(rec, data()):
        now = time.perf_counter()
        if row["event"] == "final":
            timing = {
                "updates": len(trace), "active_s": row["elapsed_s"],
                "finish_from_last_send_s": now - sent, "worst_update_work_s": row["max_chunk_s"],
            }
            if paced:
                if not delays:
                    raise ValueError("No visible updates to time")
                timing.update(max_visible_s=max(delays), median_visible_s=median(delays),
                              max_round_trip_s=max(response), finish_from_audio_end_s=now-scheduled)
            return row, trace, timing
        if not math.isfinite(row["audio_s"]):
            raise ValueError("Non-finite audio time")
        trace.append([row["audio_s"], row["delta"]])
        response.append(now - sent)
        delays.append(now - scheduled)
    raise RuntimeError("Missing final")


def inputs(split: str):
    lock = json.loads(Path("results/selection.json").read_text())
    manifest = Path("data/manifests") / f"{split}.jsonl"
    if (sha256(manifest) != lock["holdouts"][split] or audio_hash(manifest) != lock["audio"][split]
            or sha256(MODEL) != UNPACKED_SHA256):
        raise ValueError("Check recordings and prepared weights")
    files = {"model": MODEL, "vad": DEFAULT_VAD, "live": LIVE, "paced": PACED, "manifest": manifest}
    return read(manifest), {k: sha256(v) for k, v in files.items()}


def same(before, after, index):
    compare_words(before[0], after[0], "paced", index)
    if before[1] != after[1]:
        raise ValueError(f"Different draft text or position at input {index}")


def measure(split: str, mode: str) -> dict:
    rows, files = inputs(split)
    ranked = sorted(rows, key=lambda row: row["duration"])
    if mode == "timing":
        rows = [ranked[-1]]
    elif mode == "pilot":
        rows = [ranked[i] for i in (0, len(rows) // 2, -1)]

    digest = hashlib.sha256()
    words = hashlib.sha256()
    updates = word_count = 0
    records = []
    with runner(LIVE, "draft") as live, runner(PACED, "draft") as paced:
        for i, row in enumerate(rows, 1):
            wave = load_audio(Path(row["audio"]))
            before = replay(live, wave, False)
            same(before, replay(paced, wave, False), i)
            updates += len(before[1])
            final = before[0]
            word_count += len(final["words"])
            entry = [row["id"], final["text"], final["words"]]
            words.update((json.dumps(entry, ensure_ascii=False) + "\n").encode())
            digest.update((json.dumps([row["id"], before[1]], ensure_ascii=False) + "\n").encode())
            if i % 100 == 0:
                print(i, "matched", flush=True)
            if mode != "timing":
                continue
            # Warm-up above uses the identical audio. Reverse order on round two.
            configs = [("live", live), ("paced", paced)]
            for order in (configs, configs[::-1]):
                for name, rec in order:
                    observed = replay(rec, wave, True)
                    same(before, observed, i)
                    records.append({"runner": name, **observed[2]})
                    print(name, "max visible delay", round(observed[2]["max_visible_s"], 4), flush=True)
    if files != inputs(split)[1]:
        raise ValueError("Inputs or executables changed")
    return {
        "split": split, "mode": mode, "files": files, "clips": len(rows),
        "audio_s": sum(r["duration"] for r in rows), "updates_matched": updates,
        "output_words": word_count, "word_trace_sha256": words.hexdigest(),
        "update_trace_sha256": digest.hexdigest(), "timings": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev_fleurs", "test_fleurs"), default="dev_fleurs")
    parser.add_argument("--mode", choices=("pilot", "all", "timing"), default="pilot",
                        help="Check three clips, check a full split or time the longest development recording twice")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.split != "dev_fleurs" and args.mode != "all":
        parser.error("Use development recordings to check setup or measure latency")
    if args.out.exists():
        parser.error("Choose a new report path")
    report = measure(args.split, args.mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["clips"], "matched,", report["updates_matched"], "updates")
