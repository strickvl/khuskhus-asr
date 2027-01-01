"""Generate an ordered n-best list on each audio file, without sending references to the decoder."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from nepali import normalize
from score import read
from transcribe import DEFAULT_VAD, ROOT


def distinct(record: dict) -> list:
    candidates = []
    seen = set()
    for c in record["nbest"]:
        text = normalize(c["text"])
        if not math.isfinite(c["score"]):
            raise ValueError(f"{record['id']}: nonfinite score")
        if text not in seen:
            candidates.append(c)
            seen.add(text)
    if not candidates or candidates[0]["text"] != record["hyp"]:
        raise ValueError(f"{record['id']}: top-1 does not match the first hypothesis")
    return candidates


def generate(args: argparse.Namespace) -> None:
    dest = ROOT / "data/nbest" / args.name
    dest.mkdir(parents=True, exist_ok=True)
    with args.model.open("rb") as f:
        settings = dict(asr_sha256=hashlib.file_digest(f, "sha256").hexdigest(), beam=args.beam, k=args.k)
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "model.tzf"
        with gzip.open(args.model, "rb") as src, model.open("wb") as out:
            shutil.copyfileobj(src, out)
        cmd = [str(ROOT / "tools/nbest/target/release/nbest"), str(model), str(DEFAULT_VAD),
               "ne", str(args.beam), str(args.k), str(args.threads)]
        if args.fusion:
            if args.check_top1 or not 0 <= args.lm_scale <= 2 or not math.isfinite(args.lm_bonus):
                raise ValueError("Check the fusion scale, bonus and top-1 options")
            settings["fusion"] = dict(sha256=hashlib.sha256(args.fusion.read_bytes()).hexdigest(),
                                      scale=args.lm_scale, bonus=args.lm_bonus)
            cmd.extend(["--fusion", str(args.fusion), str(args.lm_scale), str(args.lm_bonus)])
        if args.check_top1:
            cmd.append("--check-top1")
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8") as proc:
            try:
                for path in args.manifests:
                    out = dest / path.name
                    rows = read(path)
                    count = 0
                    with out.with_suffix(".tmp").open("w") as f:
                        for i, row in enumerate(rows, 1):
                            request = {"id": row["id"], "audio": str(ROOT / row["audio"])}
                            proc.stdin.write(json.dumps(request) + "\n")
                            proc.stdin.flush()
                            record = json.loads(proc.stdout.readline())
                            if record.get("id") != row["id"] or "error" in record:
                                raise ValueError(record)
                            record["nbest"] = distinct(record)
                            count += len(record["nbest"])
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                            if i % 200 == 0:
                                print(f"{out}: {i}/{len(rows)}", flush=True)
                    out.with_suffix(".tmp").replace(out)
                    metadata = dict(**settings, nbest_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                                    manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
                    print(f"{out}: {len(rows)} rows, {count/len(rows):.2f} distinct options on average", flush=True)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"nbest exited with code {proc.returncode}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--beam", type=int, default=8)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fusion", type=Path)
    p.add_argument("--lm-scale", type=float, default=0.25)
    p.add_argument("--lm-bonus", type=float, default=3.0)
    p.add_argument("--check-top1", action="store_true")
    p.add_argument("manifests", type=Path, nargs="+")
    generate(p.parse_args())
