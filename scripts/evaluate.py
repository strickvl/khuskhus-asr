"""Run a TZF model on manifests. Never silently skip a failed decode."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rescore import sha256
from transcribe import DEFAULT_BIN, NBEST_BIN, decode, load_audio, options, runtime


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--name", required=True, help="Local output directory name")
    p.add_argument("--limit", type=int)
    p.add_argument("--warmup", action="store_true")
    p.add_argument("manifests", type=Path, nargs="+")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    if len({path.stem for path in args.manifests}) != len(args.manifests):
        p.error("Manifest names must be distinct to avoid overwriting predictions")
    dest = Path("data/preds") / args.name
    dest.mkdir(parents=True, exist_ok=True)
    binary = args.bin or (NBEST_BIN if args.rescore else DEFAULT_BIN)
    metadata = {"sha256": sha256(args.model), "bytes": args.model.stat().st_size,
                "binary_sha256": sha256(binary), "vad_sha256": sha256(args.vad),
                "threads": args.threads, "mode": args.mode, "warmup": args.warmup}
    with runtime(args) as proc:
        metadata["beam"] = proc.beam
        if args.rescore:
            metadata["rescorer"] = {
                name: sha256(args.rescore / name)
                for name in ("config.json", "bpe.model", "lm.onnx")
            }
            if proc.rescorer.fusion:
                metadata["rescorer"]["trigram.bin"] = sha256(args.rescore / "trigram.bin")
        for path in args.manifests:
            rows = [json.loads(line) for line in path.read_text().splitlines()][:args.limit]
            if not rows or len({r["id"] for r in rows}) != len(rows):
                raise ValueError("Invalid or empty manifest")
            out = dest / (path.stem + (f".first{args.limit}" if args.limit else "") + ".jsonl")
            if args.warmup:
                decode(proc, load_audio(Path(rows[0]["audio"])))
            start = time.perf_counter()
            elapsed = seconds = 0.0
            empty = 0
            tmp = out.with_suffix(".tmp")
            with tmp.open("w") as f:
                for i, row in enumerate(rows, 1):
                    pcm = load_audio(Path(row["audio"]))
                    if abs(len(pcm)/16000 - row["duration"]) > .001:
                        raise ValueError(f"Audio duration mismatch: {row['id']}")
                    result = decode(proc, pcm, keep_first_pass=True)
                    hyp = result.pop("text")
                    elapsed += result["elapsed_s"]
                    seconds += len(pcm)/16000
                    empty += not hyp.strip()
                    f.write(json.dumps({"id": row["id"], "hyp": hyp, **result}, ensure_ascii=False) + "\n")
                    if i % 200 == 0:
                        print(f"{path.stem} {i}/{len(rows)} ({seconds/elapsed:.1f}x)", flush=True)
            wall = time.perf_counter() - start
            summary = dict(metadata, n=len(rows), empty=empty, audio_s=seconds,
                           elapsed_s=elapsed, wall_s=wall, speed_x=seconds/elapsed, wall_x=seconds/wall,
                           manifest_sha256=sha256(path), predictions_sha256=sha256(tmp))
            meta = out.with_suffix(".run.tmp")
            meta.write_text(json.dumps(summary, indent=2) + "\n")
            tmp.replace(out)
            meta.replace(out.with_suffix(".run.json"))
            print(out, summary, flush=True)


if __name__ == "__main__":
    main()
