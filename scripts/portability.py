"""Compare transcripts from two native builds on the same recordings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from freeze import audio_hash
from nepali import normalize
from rescore import sha256
from score import aligned, compare, read, score


def compare_builds(manifest: Path, names: list[str], prefix: str, expected_audio: str) -> dict:
    refs = read(manifest)
    if not prefix or audio_hash(manifest) != expected_audio:
        raise ValueError("Check the run prefix and the reference host's audio digest")
    manifest_sha = sha256(manifest)
    experiments = {}
    for name in names:
        predictions, counts, runs = [], [], []
        for label in (name, prefix + name):
            path = Path("data/preds") / label / manifest.name
            meta = json.loads(path.with_suffix(".run.json").read_text())
            if (meta["predictions_sha256"] != sha256(path) or meta["manifest_sha256"] != manifest_sha
                    or meta["n"] != len(refs)):
                raise ValueError(f"Stale outputs for {label}")
            pred = aligned(refs, path)
            metrics, errors = score(refs, pred)
            predictions.append([p["hyp"] for p in pred])
            counts.append(errors)
            runs.append(dict(name=label, metrics=metrics, run=meta))
        for k in ("sha256", "vad_sha256", "mode", "threads", "beam", "rescorer"):
            if runs[0]["run"].get(k) != runs[1]["run"].get(k):
                raise ValueError(f"Different {k} for {name}")
        pairs = list(zip(*predictions, strict=True))
        experiments[name] = dict(runs=runs, changed=sum(a != b for a, b in pairs),
                                 changed_normalized=sum(normalize(a) != normalize(b) for a, b in pairs),
                                 second_minus_first=compare(refs, counts[1], counts[0]))
    return dict(manifest_sha256=manifest_sha, audio_sha256=expected_audio, n=len(refs), results=experiments)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--prefix", default="mac-")
    parser.add_argument("--audio-sha256", required=True, help="Audio digest recorded on the first host")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare_builds(args.manifest, args.names, args.prefix, args.audio_sha256)
    for name, row in result["results"].items():
        print(name, row["changed"], "changed,", row["changed_normalized"], "after normalization, WER",
              *(round(r["metrics"]["wer"], 3) for r in row["runs"]))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
