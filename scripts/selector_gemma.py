"""Use local Gemma 4 next-token scores as additional Nepali language evidence."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from nepali import training_text
from rescore import sha256
from selector_features import ROOT, complete, verified_inputs
from view_pool import verify_pool

WORK = Path("data/selector")
MODEL_SHA = "d208665ab1cd3a69f7a9a4bc59430e8448c8093d9b06334f566ac59d6d504a03"
NAMES = ["gemma_logp", "gemma_tokens", "gemma_rate", "gemma_worst",
         "gemma_tail", "gemma_eot", "gemma_internal", "gemma_capped"]


def summarize(values: list[float]) -> list[float]:
    if not values or not np.isfinite(values).all() or max(values) > .001:
        raise ValueError("Invalid next-token log probability")
    # Keep end of turn separate. Starting a new sentence is less constrained
    # than predicting a word inside it, so also supply the internal sum.
    x = values[:-1]
    return [sum(x), len(x), sum(x) / max(1, len(x)), min(x, default=0.),
            sum(sorted(x)[:3]), values[-1], sum(x[1:]), sum(max(v, -8.) for v in x)]


def score(process, text: str) -> list:
    process.stdin.write(training_text(text) + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("The local language model stopped before returning a score")
    return summarize([float(s) for s in line.split()])


def extract(process, manifest: Path, nbest: Path, out: Path, binary_hash: str) -> None:
    start = time.monotonic()
    settings = ROOT / "settings.json"
    lock = json.loads(Path("results/selection.json").read_text())
    if sha256(settings) != lock["files"][str(settings)]["sha256"]:
        raise ValueError("Frozen search configuration changed")
    cfg = json.loads(settings.read_text())
    _, pools = verified_inputs(manifest, nbest, cfg)
    if out.exists() or out.with_suffix(".meta.json").exists() or not out.resolve().is_relative_to(WORK.resolve()):
        raise ValueError("Choose a new feature output under data/selector")
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.with_suffix(".tmp").open("w") as f:
        for i, row in enumerate(pools, 1):
            verify_pool(row["nbest"], cfg["beam"])
            values = [score(process, text) for text in complete(row["nbest"])]
            n += len(values)
            f.write(json.dumps({"id": row["id"], "features": values}, allow_nan=False) + "\n")
            if i == 1 or i % 20 == 0:
                print(manifest.stem, f"{i}/{len(pools)}", n, "candidates", f"{time.monotonic()-start:.1f}s",
                      flush=True)
    out.with_suffix(".tmp").replace(out)
    meta = {"names": NAMES, "manifest_sha256": sha256(manifest), "nbest_sha256": sha256(nbest),
            "features_sha256": sha256(out), "model_sha256": MODEL_SHA, "binary_sha256": binary_hash,
            "cpp_sha256": sha256(Path(__file__).with_name("selector_likelihood.cpp")),
            "source_sha256": sha256(Path(__file__))}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out, len(pools), n, f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--binary", type=Path, default=WORK / "selector-likelihood")
    p.add_argument("--files", type=Path, nargs=3, action="append", required=True,
                   metavar=("MANIFEST", "NBEST", "OUTPUT"))
    args = p.parse_args()
    if sha256(args.model) != MODEL_SHA:
        p.error("Expected the pinned Gemma 4 26B A4B Q4_0 weights")
    binary_hash = sha256(args.binary)
    with subprocess.Popen([str(args.binary), str(args.model), "1"], text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for paths in args.files:
            extract(proc, *paths, binary_hash)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Local scorer returned {proc.returncode}")
