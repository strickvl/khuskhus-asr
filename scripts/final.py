"""Decode held-out recordings only with the artifacts and settings chosen on dev."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from freeze import DECODERS, RUNTIME, audio_hash, evaluation_hashes
from partition import MAN
from rescore import sha256
from score import aligned, read
from transcribe import ROOT
from view_pool import verify_pool


def verify(selection: dict, manifests=()) -> None:
    if evaluation_hashes() != selection["holdouts"]:
        raise ValueError("The evaluation inputs changed after selection")
    checks = {name: v["sha256"] for name, v in selection["files"].items()}
    checks.update({name: selection["decoder_hashes"][name] for name in DECODERS})
    for path in RUNTIME:
        checks[path] = selection["runtime"][str(path.relative_to(ROOT))]
    checks["scripts/score.py"] = selection["scorer_sha256"]
    checks["scripts/nepali.py"] = selection["normalizer_sha256"]
    for path, digest in checks.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"{path} changed after selection")
    for manifest in manifests:
        if audio_hash(manifest) != selection["audio"][manifest.stem]:
            raise ValueError(f"Audio changed for {manifest.stem}")


def run(script, *args):
    subprocess.run([sys.executable, "-u", f"scripts/{script}.py", *map(str, args)], check=True)


def accuracy(manifests, *, control=False):
    folder = Path("models/khuskhus-accuracy")
    settings = folder / "settings.json"
    cfg = json.loads(settings.read_text())["recognizer"]
    cache = ["--share-prefix"] if cfg.get("share_prefix") else []
    if cfg.get("pool"):
        cache.append("--pool")
    adapter = ["--adapter", folder / "adapter"] if "adapter_model.safetensors" in cfg else []
    fusion = []
    if "character_lm" in cfg:
        fusion = ["--char-dir", folder / "char", "--char-scale", cfg["character_lm"]["scale"],
                  "--char-bonus", cfg["character_lm"]["bonus"]]
        if cfg["character_lm"].get("original_only"):
            fusion.append("--prior-original-only")
    name = "khuskhus-accuracy"
    if control:
        if not adapter and not fusion:
            raise ValueError("The accuracy beam output is already the unmodified matched control")
        run("omni", "--name", "control-accuracy-beam", "--beams", cfg["beams"], "--views", cfg["views"],
            "--length-penalty", cfg["length_penalty"], "--batch", cfg["batch"], "--offload", "--nbest", *cache, *manifests)
        return ["control-accuracy-beam"]
    run("omni", "--name", name + "-beam", "--beams", cfg["beams"], "--views", cfg["views"],
        "--length-penalty", cfg["length_penalty"], "--batch", cfg["batch"], "--offload", "--nbest",
        *cache, *adapter, *fusion, *manifests)
    run("language_model", "rescore", "--device", "cpu", "--name", name, "--count-failures",
        "--weights", folder / "best.pt",
        "--tokenizer", folder / "bpe.model", "--settings", settings,
        "--nbest", "data/nbest/" + name + "-beam", *manifests)
    return [name, name + "-beam"]


def generation(manifest: Path, beam: str, rescored: str | None, recognizer: dict | None = None) -> dict:
    """Check that the deployed system never uses an incomplete transcript."""
    refs = read(manifest)
    path = Path("data/nbest") / beam / manifest.name
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    if meta["manifest_sha256"] != sha256(manifest) or meta["nbest_sha256"] != sha256(path):
        raise ValueError("Changed beam file or source")
    if recognizer is not None:
        expected = recognizer.copy()
        if rescored is None:
            for key in ("character_lm", "adapter_model.safetensors", "adapter_config.json"):
                expected.pop(key, None)
        digest = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        count = expected["beams"] * (expected["views"] if expected.get("pool") else 1)
        if (meta["settings"] != expected or meta["asr_sha256"] != digest or
                meta["beam"] != expected["beams"] or meta["k"] != count):
            raise ValueError("Beam search does not match the selected recognizer or its control")
    records = aligned(refs, path)
    first = aligned(refs, Path("data/preds") / beam / manifest.name)
    final = aligned(refs, Path("data/preds") / rescored / manifest.name) if rescored else None
    capped = failures = failed_views = 0
    for i, record in enumerate(records):
        options = record["nbest"]
        if "k" in meta and len(options) != meta["k"]:
            raise ValueError("Incomplete beam list")
        if meta.get("settings", {}).get("pool"):
            failed_views += verify_pool(options, meta["beam"])
        if not options or first[i]["hyp"] != options[0]["text"] or record["hyp"] != first[i]["hyp"]:
            raise ValueError("Beam head does not match the recorded first pass")
        complete = {c["text"] for c in options if not c["truncated"]}
        capped += options[0]["truncated"]
        failures += not complete
        if final is not None and final[i]["hyp"] not in (complete or {""}):
            raise ValueError("Chosen output is not a completed beam or an explicit failure")
    return dict(nbest_sha256=meta["nbest_sha256"], top_truncated=capped, all_truncated=failures,
                failed_views=failed_views)


def compact(mode, manifests, threads, selection):
    parent = mode.startswith("parent-")
    kind = mode.removeprefix("parent-")
    stem = "control-ne" if parent else "khuskhus-ne"
    name = "parent" if parent else "khuskhus"
    if kind == "bengali":
        if "models/control-bn.tzf.gz" not in selection["files"]:
            raise ValueError("The compact result already uses this Bengali checkpoint")
        stem, name, kind = "control-bn", "control-bn", "file"
    suffix = {"file": "", "stream": "-stream", "rescore": "-lm"}[kind]
    options = (["--rescore", f"models/{stem}-lm"] if kind == "rescore"
               else ["--mode", kind, "--beam", 4])
    run("evaluate", "--name", name + suffix, "--model", f"models/{stem}.tzf.gz",
        "--warmup", "--threads", threads, *options, *manifests)
    return [name + suffix]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["file", "stream", "rescore", "accuracy", "parent-file",
                                   "parent-stream", "parent-rescore", "bengali", "accuracy-control"])
    p.add_argument("sets", nargs="+", help="Frozen test manifests or the dev_iv diagnostic")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    lock = Path("results/selection.json")
    digest = sha256(lock)
    selection = json.loads(lock.read_text())
    if len(set(args.sets)) != len(args.sets) or any(
        name not in selection["holdouts"] or not (name.startswith("test_") or name == "dev_iv")
        for name in args.sets
    ):
        p.error("Use each frozen test set or dev_iv at most once per invocation")
    manifests = [MAN / (name + ".jsonl") for name in args.sets]
    verify(selection, manifests)
    if args.mode.startswith("accuracy"):
        if "accuracy" not in selection["selection"]:
            p.error("No high-accuracy recognizer was selected")
        names = accuracy(manifests, control=args.mode == "accuracy-control")
    else:
        names = compact(args.mode, manifests, args.threads, selection)
    verify(selection, manifests)
    if sha256(lock) != digest:
        raise ValueError("The frozen selection changed during decoding")
    folder = Path("results/verification")
    folder.mkdir(exist_ok=True)
    for manifest in manifests:
        outputs = {n: sha256(Path("data/preds") / n / manifest.name) for n in names}
        details = dict(mode=args.mode, selection_sha256=digest, predictions_sha256=outputs)
        if args.mode.startswith("accuracy"):
            spec = selection["selection"]["accuracy"]["fit"]["settings"]["recognizer"]
            details["generation"] = generation(manifest, names[-1], names[0] if len(names) == 2 else None, spec)
        dest = folder / f"{args.mode}-{manifest.stem}.json"
        dest.write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    main()
