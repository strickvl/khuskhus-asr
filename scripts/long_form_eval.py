"""Check the frozen interview scorer on long recordings from development speakers."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from iv_compare import components, dev_parts
from long_form_data import IV
from rescore import sha256
from score import breakdown, compare, read, score
from transcribe import DEFAULT_MODEL, DEFAULT_VAD, load_audio

SPOKEN = Path("models/khuskhus-ne-spoken")
LOCK = Path("results/spoken-choice.json")


def recordings(root: Path, pilot: bool, *, calibration: bool = False) -> list[dict]:
    """Check selected source labels, speakers, order, audio and durations."""
    if sha256(IV) != json.loads(Path("results/selection.json").read_text())["holdouts"]["dev_iv"]:
        raise ValueError("Unexpected development speech")
    refs = read(IV)
    roles = dev_parts(refs)
    groups = components(refs)
    part = "fit" if pilot or calibration else "check"
    wanted = {refs[i]["id"]: refs[i] for i in roles["calibration" if part == "fit" else "check"]}
    selected = []
    used = set()
    for version in [1] if pilot else [1, 2, 3]:
        folder = root / ("pilot" if pilot else "all") / f"v{version}"
        meta = json.loads((folder / "summary.json").read_text())
        path = folder / "windows.jsonl"
        if meta["windows"] != sha256(path) or meta["dev"] != sha256(IV) or meta["pilot"] != pilot:
            raise ValueError("Unexpected long-form manifest")
        for row in read(path):
            if row["part"] != part:
                continue
            sources = [wanted[key] for key in row["source_ids"]]
            if len(sources) < 2 or len(sources) != row["labels"]:
                raise ValueError("Unexpected source count")
            for src in sources:
                if src["id"] in used or groups[src["speaker"]] != row["group"]:
                    raise ValueError("Duplicate or misassigned source")
                used.add(src["id"])
            if (any(len({s[k] for s in sources}) != 1 for k in ("group", "speaker", "scenario"))
                    or sources[0]["scenario"] != row["scenario"]
                    or " ".join(s["text"] for s in sources) != row["text"]):
                raise ValueError("Incorrect reference")
            pcm = load_audio(Path(row["audio"]))
            digest = hashlib.sha256(np.rint(pcm * 32768).astype("<i2")).hexdigest()
            if "window_" + digest != row["id"] or len(pcm) / 16000 != row["duration"]:
                raise ValueError("Unexpected audio")
            selected.append(row)
    expected = 2 if pilot else {"fit": 89, "check": 101}[part]
    if len(selected) != expected or len({r["id"] for r in selected}) != len(selected):
        raise ValueError("Wrong number of recordings")
    return selected


def command(rows, *, split: bool, interview: bool, stock: bool = False, share: bool = True):
    script = "scripts/transcribe.py" if stock else "scripts/transcribe_fast.py"
    args = [sys.executable, script, "--json", "--threads", "4"]
    if not stock:
        args.extend(["--jobs", "2"])
        if not share:
            args.append("--stock-rescore")
    if split:
        args.append("--split-on-pauses")
    if interview:
        args.extend(["--rescore", str(SPOKEN)])
    start = time.monotonic()
    proc = subprocess.run([*args, *(r["audio"] for r in rows)], capture_output=True, check=True, text=True)
    if "Using original rescorer." in proc.stderr:
        raise ValueError("Prefix sharing was not active")
    predictions = []
    for row, line in zip(rows, proc.stdout.splitlines(), strict=True):
        result = json.loads(line)
        if abs(row["duration"] - result["audio_s"]) > .001:
            raise ValueError("Unexpected recording length")
        predictions.append({"hyp": result["text"]})
    print(script, "split", split, "interview", interview, "shared", share and not stock,
          round(time.monotonic() - start, 1), "s", flush=True)
    return predictions


def check_weights() -> None:
    if sha256(LOCK) != "4b6b8c7e5d7859d76eaadcad02da3ccd5f3a035d2927cabbdc8f36c47f6239ff":
        raise ValueError("Different interview settings")
    choice = json.loads(LOCK.read_text())
    if any(sha256(SPOKEN / k) != v for k, v in choice["files"].items()):
        raise ValueError("Changed interview scorer")
    if (sha256(DEFAULT_MODEL) != "45fb64b54132ad3aa74eae5d20a6fe0aaf48a39e5f952781ec60b4128ac49cbc"
            or sha256(DEFAULT_VAD) != "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"):
        raise ValueError("Changed speech model or voice detector")


def metrics(rows: list[dict], pilot: bool) -> dict:
    check_weights()
    systems = {}
    for split, name in [(False, "whole"), (True, "original")]:
        baseline = None
        for interview in (False, True):
            key = name + ("_spoken" if interview else "")
            records = command(rows, split=split, interview=interview)
            if pilot and records != command(rows, split=split, interview=interview, stock=True):
                raise ValueError(f"{key} pilot differed from original decoder")
            if interview and records != command(rows, split=split, interview=True, share=False):
                raise ValueError(f"{key} prefix sharing changed words")
            item, counts = score(rows, records)
            item["by_scenario"] = breakdown(rows, counts, "scenario")
            item["output_sha256"] = hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest()
            if baseline is None:
                baseline = counts
            else:
                item["vs_file"] = compare(rows, counts, baseline)
            systems[key] = item
    return {"pilot": pilot, "choice_sha256": sha256(LOCK), "recordings": len(rows),
            "groups": len({r["group"] for r in rows}), "source_labels": sum(r["labels"] for r in rows),
            "systems": systems}


def compare_pieces(root: Path, pilot: bool) -> dict:
    """Score only the calibration recordings, keeping speech segmentation unchanged."""
    check_weights()
    rows = recordings(root, pilot, calibration=True)
    control = command(rows, split=False, interview=True)
    cmd = [sys.executable, "scripts/transcribe_pieces.py", "--json", *(r["audio"] for r in rows)]
    proc = subprocess.run(cmd, capture_output=True, check=True, text=True)
    if "Using original rescorer." in proc.stderr:
        raise ValueError("Prefix sharing was not active")
    local, pieces = [], 0
    for row, full, line in zip(rows, control, proc.stdout.splitlines(), strict=True):
        result = json.loads(line)
        if result["audio_s"] != row["duration"] or (result["pieces"] < 2 and result["text"] != full["hyp"]):
            raise ValueError("Duration or single-piece output changed")
        pieces += result["pieces"]
        local.append({"hyp": result["text"]})
    a, first = score(rows, control)
    b, second = score(rows, local)
    for summary, preds in ((a, control), (b, local)):
        summary["output_sha256"] = hashlib.sha256(json.dumps(preds, ensure_ascii=False).encode()).hexdigest()
    result = {"pilot": pilot, "part": "calibration", "recordings": len(rows), "pieces": pieces,
              "changed": sum(x != y for x, y in zip(control, local, strict=True)), "global": a, "local": b}
    if not pilot:
        result["paired"] = compare(rows, second, first)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/selector/natural"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="Check two calibration examples first")
    p.add_argument("--pieces", action="store_true", help="Compare section choices on calibration recordings only")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new report path")
    report = compare_pieces(args.root, args.pilot) if args.pieces else metrics(recordings(args.root, args.pilot), args.pilot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out, report["recordings"], "recordings")
