"""Repeat the compact input audit with NepASR-Bench and check actual DDP batches."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from check_cuts import held_records, verify
from nepali import normalize
from partition import MAN, digest, rows
from rescore import sha256
from sampler_coverage import verify_consumption


def audit(workers: int) -> dict:
    if workers < 1:
        raise ValueError("Choose a positive worker count")
    original, reserved = held_records(False)
    release = json.loads(Path("results/selection.json").read_text())["holdouts"]
    if set(release) != set(original) | {"test_nepbench"}:
        raise ValueError("Expected the original holdouts plus NepASR-Bench")
    for key, expected in release.items():
        if sha256(MAN / f"{key}.jsonl") != expected:
            raise ValueError(f"Different holdout manifest for {key}")
    refs = rows(MAN / "test_nepbench.jsonl")
    reserved["test_nepbench"] = {
        "id": {r["id"] for r in refs}, "audio": {digest(r) for r in refs},
        "prompt": {normalize(r["text"]) for r in refs},
        "speaker": {r["speaker"] for r in refs if r.get("speaker")},
    }
    folder = Path("data/cuts/extend")
    files = [*sorted(folder.glob("*.jsonl.gz")), folder / "mix.json",
             folder / "audit.json", Path("data/tok_large/ne/tokenizer.model")]
    inputs = {str(f): sha256(f) for f in files}
    with mp.Pool(workers) as pool:
        details, problems = verify("extend", reserved, original, False, pool)
    if (problems or details != json.loads(Path("results/extend-inputs.json").read_text())["runs"]["extend"]
            or any(sha256(Path(f)) != expected for f, expected in inputs.items())
            or any(sha256(MAN / f"{k}.jsonl") != expected for k, expected in release.items())):
        raise ValueError("Input audit changed or found overlaps")
    return {"holdouts": release, "training_files": inputs, "inputs": details}


def check(directory: Path, plan: Path) -> dict:
    replay = json.loads(plan.read_text())
    if (replay["mix_sha256"] != sha256(Path("data/cuts/extend/mix.json"))
            or (replay["ranks"], replay["steps"], replay["duration"], replay["seed"]) != (2, 16800, 142, 73)):
        raise ValueError("Expected the matched continuation sampler plan")
    return verify_consumption(replay, directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4, help="Audio audit processes")
    p.add_argument("--training", type=Path, help="Check actual batches from this experiment instead")
    p.add_argument("--plan", type=Path, help="Independent sampler replay from sampler_coverage.py")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if bool(args.training) != bool(args.plan):
        p.error("Supply --training and --plan together")
    if args.out.exists():
        p.error("Choose a new report path")
    report = check(args.training, args.plan) if args.training else audit(args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    print(args.out, sha256(args.out))
